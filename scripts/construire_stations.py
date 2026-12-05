"""Construit le fichier des stations de métro et de tramway (France) à partir d'OpenStreetMap.

    uv run python scripts/construire_stations.py
    uv run python scripts/construire_stations.py --ouvertures scripts/ouvertures_stations.csv

À lancer hors ligne, sur une machine qui a accès à Internet. Le résultat
(`src/estimateur_dvf/data/stations_tc.parquet`, quelques centaines de Ko) est commité
et embarqué dans le conteneur : l'application ne fait aucun appel réseau pour les transports.

Sélection OSM : stations de métro (railway=station + station=subway / light_rail,
ou public_transport=station + subway=yes) et arrêts de tramway (railway=tram_stop).
Le RER, le Transilien et les TER (station=train) ne sont pas retenus.

Dates d'ouverture : tags OSM `opening_date` puis `start_date` (« 2022 », « 2022-09-20 »…),
souvent absents. Pour éviter qu'une vente antérieure à l'ouverture d'une ligne soit
considérée comme desservie, compléter le CSV `--ouvertures` (colonnes : nom, lat, lon,
rayon_m, ouverture) : toute station dans le rayon autour du point prend la date indiquée
(une ligne par ligne récente, centrée sur son tracé, ou une ligne par station).
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from estimateur_dvf.geo import haversine_m
from estimateur_dvf.transport import SCHEMA, STATIONS_PATH

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
ENTETES = {"User-Agent": "estimmo/0.1 (estimation immobiliere, github.com/lehelud/estimmo)", "Accept": "application/json"}
REQUETE = """
[out:json][timeout:600];
area["ISO3166-1"="FR"][admin_level=2]->.fr;
(
  node["railway"="station"]["station"~"^(subway|light_rail)$"](area.fr);
  node["public_transport"="station"]["subway"="yes"](area.fr);
  node["railway"="tram_stop"](area.fr);
);
out body;
"""
RAYON_DOUBLON_M = 80.0  # quais d'un même arrêt cartographiés séparément


def _date_osm(tags: dict[str, str]) -> date | None:
    for k in ("opening_date", "start_date"):
        m = re.match(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", tags.get(k, ""))
        if m:
            return date(int(m[1]), int(m[2] or 1), int(m[3] or 1))
    return None


def telecharger() -> pl.DataFrame:
    erreurs = []
    for url in OVERPASS_URLS:
        try:
            r = httpx.post(url, data={"data": REQUETE}, headers=ENTETES, timeout=900)
            r.raise_for_status()
            elements = r.json()["elements"]
            break
        except (httpx.HTTPError, ValueError, KeyError) as e:
            erreurs.append(f"{url} : {e}")
            print(f"Échec {url} : {e}", flush=True)
    else:
        raise SystemExit("Aucun serveur Overpass n'a répondu :\n" + "\n".join(erreurs))
    rows = []
    for el in elements:
        t = el.get("tags", {})
        mode = "tram" if t.get("railway") == "tram_stop" else "metro"
        rows.append({"nom": t.get("name"), "mode": mode, "lat": el["lat"], "lon": el["lon"], "ouverture": _date_osm(t)})
    return pl.DataFrame(rows, schema=SCHEMA)


def dedoublonner(df: pl.DataFrame) -> pl.DataFrame:
    """Fusionne les nœuds d'un même arrêt (même nom, même mode, à moins de RAYON_DOUBLON_M)."""
    garde = np.ones(len(df), dtype=bool)
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    noms, modes = df["nom"].to_list(), df["mode"].to_list()
    for i in range(len(df)):
        if not garde[i]:
            continue
        d = haversine_m(lat[i], lon[i], lat, lon)
        dup = (d < RAYON_DOUBLON_M) & (np.arange(len(df)) > i)
        dup &= np.array([(n == noms[i] or n is None or noms[i] is None) and m == modes[i] for n, m in zip(noms, modes, strict=True)])
        garde[dup] = False
    return df.filter(pl.Series(garde))


def appliquer_ouvertures(df: pl.DataFrame, path: Path) -> pl.DataFrame:
    ov = pl.read_csv(path, try_parse_dates=True, comment_prefix="#")
    ouv = df["ouverture"].to_list()
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    for r in ov.iter_rows(named=True):
        dans = haversine_m(float(r["lat"]), float(r["lon"]), lat, lon) <= float(r["rayon_m"])
        for i in np.flatnonzero(dans):
            ouv[i] = r["ouverture"]
    return df.with_columns(pl.Series("ouverture", ouv, dtype=pl.Date))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ouvertures", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=STATIONS_PATH)
    a = ap.parse_args()
    df = dedoublonner(telecharger())
    if a.ouvertures:
        df = appliquer_ouvertures(df, a.ouvertures)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.sort("lat", "lon").write_parquet(a.out)
    print(df.group_by("mode").agg(pl.len(), pl.col("ouverture").is_not_null().sum().alias("avec_date")))
    print(f"{len(df)} stations -> {a.out}")


if __name__ == "__main__":
    main()
