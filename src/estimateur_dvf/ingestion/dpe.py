"""Accès à la base DPE logements existants de l'ADEME (API data-fair)."""

from __future__ import annotations

import time

import httpx
import polars as pl

from estimateur_dvf.config import DPE_DATASET_URL, HTTP_TIMEOUT, USER_AGENT

CHAMPS = [
    "numero_dpe",
    "date_etablissement_dpe",
    "etiquette_dpe",
    "type_batiment",
    "periode_construction",
    "type_energie_principale_chauffage",
    "type_generateur_chauffage_principal",
    "type_installation_chauffage",
    "surface_habitable_logement",
    "identifiant_ban",
    "adresse_ban",
    "_geopoint",
]

SCHEMA = {
    "numero_dpe": pl.Utf8,
    "date_dpe": pl.Date,
    "etiquette_dpe": pl.Utf8,
    "type_batiment": pl.Utf8,
    "periode_construction": pl.Utf8,
    "energie_chauffage": pl.Utf8,
    "type_installation_chauffage": pl.Utf8,
    "surface_dpe": pl.Float64,
    "identifiant_ban": pl.Utf8,
    "adresse_ban": pl.Utf8,
    "lat": pl.Float64,
    "lon": pl.Float64,
}


def categorie_energie(energie: str | None, generateur: str | None) -> str | None:
    """Regroupe l'énergie / le générateur DPE dans les catégories du modèle."""
    gen = (generateur or "").lower()
    e = (energie or "").lower()
    if "pompe à chaleur" in gen or "pac" in gen.replace("/", " ").split():
        return "Pompe à chaleur"
    if not e or e == "non affecté":
        return None
    if e.startswith("électricité"):
        return "Électricité"
    if "gaz naturel" in e:
        return "Gaz"
    if "fioul" in e:
        return "Fioul"
    if e.startswith("bois"):
        return "Bois"
    if "réseau de chauffage" in e:
        return "Réseau de chaleur"
    return "Autre"


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    recs = []
    for r in rows:
        gp = r.get("_geopoint")
        try:
            lat, lon = (float(x) for x in gp.split(",")) if gp else (None, None)
        except ValueError:
            lat, lon = None, None
        inst = (r.get("type_installation_chauffage") or "").lower()
        recs.append(
            {
                "numero_dpe": r.get("numero_dpe"),
                "date_dpe": r.get("date_etablissement_dpe"),
                "etiquette_dpe": r.get("etiquette_dpe"),
                "type_batiment": (r.get("type_batiment") or "").lower() or None,
                "periode_construction": r.get("periode_construction"),
                "energie_chauffage": categorie_energie(
                    r.get("type_energie_principale_chauffage"),
                    r.get("type_generateur_chauffage_principal"),
                ),
                "type_installation_chauffage": "collectif"
                if "collectif" in inst
                else ("individuel" if "individuel" in inst else None),
                "surface_dpe": r.get("surface_habitable_logement"),
                "identifiant_ban": r.get("identifiant_ban"),
                "adresse_ban": r.get("adresse_ban"),
                "lat": lat,
                "lon": lon,
            }
        )
    if not recs:
        return pl.DataFrame(schema=SCHEMA)
    df = pl.DataFrame(recs, infer_schema_length=None)
    return df.with_columns(
        pl.col("date_dpe").cast(pl.Utf8).str.to_date(strict=False),
        pl.col("surface_dpe").cast(pl.Float64, strict=False),
    ).select(list(SCHEMA))


def _get(params: dict, essais: int = 3) -> list[dict]:
    """GET sur l'API ADEME, relancé en cas d'erreur passagère (délai, 5xx, 429)."""
    for i in range(essais):
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}) as c:
                r = c.get(DPE_DATASET_URL, params=params)
                r.raise_for_status()
                return r.json().get("results", [])
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            definitif = isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500 and e.response.status_code != 429
            if definitif or i == essais - 1:
                raise
            time.sleep(1.5 * (i + 1))
    return []


def dpe_autour(lat: float, lon: float, rayon_m: float, max_n: int = 10_000) -> pl.DataFrame:
    """DPE dans un rayon autour d'un point (les plus proches d'abord, au plus max_n)."""
    rows = _get(
        {
            "geo_distance": f"{lon},{lat},{int(rayon_m)}m",
            "size": min(max_n, 10_000),
            "select": ",".join(CHAMPS),
        }
    )
    return _rows_to_frame(rows)


def dpe_adresse(id_ban: str) -> pl.DataFrame:
    """DPE enregistrés à une adresse BAN (pour pré-remplir « Est-ce votre logement ? »)."""
    rows = _get({"qs": f'identifiant_ban:"{id_ban}"', "size": 100, "select": ",".join(CHAMPS)})
    return _rows_to_frame(rows).sort("date_dpe", descending=True, nulls_last=True)
