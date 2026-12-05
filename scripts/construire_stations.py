"""Construit le fichier des stations de métro et de tramway (France) à partir d'OpenStreetMap.

    uv run python scripts/construire_stations.py
    uv run python scripts/construire_stations.py --ouvertures scripts/ouvertures_stations.csv

À lancer hors ligne, sur une machine qui a accès à Internet. Le résultat
(`src/estimateur_dvf/data/stations_tc.parquet`, quelques centaines de Ko) est commité
et embarqué dans le conteneur : l'application ne fait aucun appel réseau pour les transports.

Sélection OSM (France métropolitaine, par tuiles) : stations de métro (railway=station + station=subway / light_rail,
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
import time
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
# France métropolitaine découpée en tuiles : une requête nationale dépasse les limites des serveurs.
EMPRISE = (41.3, -5.2, 51.2, 9.6)  # sud, ouest, nord, est
TUILES = 4
REQUETE = """
[out:json][timeout:300][bbox:{s},{w},{n},{e}];
(
  node["station"~"^(subway|light_rail)$"];
  node["public_transport"~"^(station|stop_position)$"]["subway"="yes"];
  node["railway"="stop"]["subway"="yes"];
  node["railway"="tram_stop"];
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


def _requete(q: str) -> list[dict]:
    erreurs = []
    for essai in range(3):
        for url in OVERPASS_URLS:
            try:
                r = httpx.post(url, data={"data": q}, headers=ENTETES, timeout=400)
                r.raise_for_status()
                return list(r.json()["elements"])
            except (httpx.HTTPError, ValueError, KeyError) as e:
                erreurs.append(f"{url} : {e}")
                print(f"Échec {url} (essai {essai + 1}) : {e}", flush=True)
        time.sleep(30 * (essai + 1))
    raise SystemExit("Aucun serveur Overpass n'a répondu :\n" + "\n".join(erreurs))


def telecharger() -> pl.DataFrame:
    s0, w0, n0, e0 = EMPRISE
    dl, dw = (n0 - s0) / TUILES, (e0 - w0) / TUILES
    elements: dict[int, dict] = {}
    for i in range(TUILES):
        for j in range(TUILES):
            box = dict(s=s0 + i * dl, w=w0 + j * dw, n=s0 + (i + 1) * dl, e=w0 + (j + 1) * dw)
            els = _requete(REQUETE.format(**box))
            elements.update({el["id"]: el for el in els})
            print(f"tuile {i},{j} : {len(els)} nœuds", flush=True)
            time.sleep(2)
    rows = []
    for el in elements.values():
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
    noms = np.array([(n or "").casefold() for n in df["nom"].to_list()])
    for r in ov.iter_rows(named=True):
        dans = haversine_m(float(r["lat"]), float(r["lon"]), lat, lon) <= float(r["rayon_m"])
        if r["nom"]:
            dans &= noms == str(r["nom"]).casefold()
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
