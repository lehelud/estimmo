"""Téléchargement des DVF géolocalisées (Etalab).

Deux modes :
- à la demande (app) : fichiers CSV par commune et par année ;
- batch : fichiers par département, convertis en parquet partitionné.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import polars as pl

from estimateur_dvf.config import DVF_BASE_URL, HTTP_TIMEOUT, USER_AGENT

COLONNES = {
    "id_mutation": pl.Utf8,
    "date_mutation": pl.Utf8,
    "nature_mutation": pl.Utf8,
    "valeur_fonciere": pl.Float64,
    "adresse_nom_voie": pl.Utf8,
    "code_postal": pl.Utf8,
    "code_commune": pl.Utf8,
    "nom_commune": pl.Utf8,
    "code_departement": pl.Utf8,
    "id_parcelle": pl.Utf8,
    "type_local": pl.Utf8,
    "surface_reelle_bati": pl.Float64,
    "nombre_pieces_principales": pl.Float64,
    "code_nature_culture": pl.Utf8,
    "surface_terrain": pl.Float64,
    "longitude": pl.Float64,
    "latitude": pl.Float64,
}


def _client() -> httpx.Client:
    return httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=True)


def annees_disponibles() -> list[int]:
    with _client() as c:
        r = c.get(f"{DVF_BASE_URL}/")
        r.raise_for_status()
    return sorted({int(y) for y in re.findall(r">(\d{4})/<", r.text)})


def parse_csv(content: bytes) -> pl.DataFrame:
    if not content:
        return empty_frame()
    df = pl.read_csv(
        io.BytesIO(content),
        columns=list(COLONNES),
        schema_overrides=COLONNES,
        infer_schema_length=0,
        ignore_errors=True,
    )
    return df.select([pl.col(k).cast(v, strict=False) for k, v in COLONNES.items()])


def empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=COLONNES)


def _fetch(c: httpx.Client, url: str) -> bytes:
    r = c.get(url)
    if r.status_code == 404:
        return b""
    r.raise_for_status()
    return r.content


def commune_url(annee: int, code_insee: str) -> str:
    dep = code_insee[:3] if code_insee.startswith("97") else code_insee[:2]
    return f"{DVF_BASE_URL}/{annee}/communes/{dep}/{code_insee}.csv"


def telecharger_communes(codes_insee: Iterable[str], annees: Iterable[int]) -> pl.DataFrame:
    """Télécharge et concatène les mutations de plusieurs communes et années."""
    urls = [commune_url(a, c) for c in codes_insee for a in annees]
    with _client() as c, ThreadPoolExecutor(max_workers=8) as ex:
        contents = list(ex.map(lambda u: _fetch(c, u), urls))
    frames = [parse_csv(b) for b in contents if b]
    if not frames:
        return empty_frame()
    return pl.concat(frames, how="vertical_relaxed")


def telecharger_departement(dep: str, annees: Iterable[int], dest: Path) -> list[Path]:
    """Batch : télécharge un département (CSV gz) et l'écrit en parquet partitionné."""
    out: list[Path] = []
    with _client() as c:
        for a in annees:
            url = f"{DVF_BASE_URL}/{a}/departements/{dep}.csv.gz"
            raw = _fetch(c, url)
            if not raw:
                continue
            import gzip

            df = parse_csv(gzip.decompress(raw))
            p = dest / f"departement={dep}" / f"annee={a}.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(p)
            out.append(p)
    return out
