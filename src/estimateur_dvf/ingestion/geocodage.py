"""Géocodage (Géoplateforme IGN) et communes voisines (geo.api.gouv.fr)."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import numpy as np

from estimateur_dvf.config import GEO_API_URL, GEOCODE_URL, HTTP_TIMEOUT, USER_AGENT
from estimateur_dvf.geo import haversine_m


@dataclass(frozen=True)
class Adresse:
    label: str
    lat: float
    lon: float
    code_insee: str
    code_departement: str
    id_ban: str | None
    score: float
    type: str


def _client() -> httpx.Client:
    return httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=True)


def geocoder(q: str, limit: int = 5) -> list[Adresse]:
    """Retourne les meilleures adresses correspondant à la saisie."""
    q = q.strip()
    if len(q) < 3:
        return []
    with _client() as c:
        r = c.get(GEOCODE_URL, params={"q": q, "limit": limit, "index": "address"})
        r.raise_for_status()
        feats = r.json().get("features", [])
    out: list[Adresse] = []
    for f in feats:
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"]
        citycode = str(p.get("citycode", ""))
        dep = str(p.get("depcode") or (citycode[:3] if citycode.startswith("97") else citycode[:2]))
        out.append(
            Adresse(
                label=p.get("label", ""),
                lat=float(lat),
                lon=float(lon),
                code_insee=citycode,
                code_departement=dep,
                id_ban=p.get("id"),
                score=float(p.get("score", 0)),
                type=p.get("type", ""),
            )
        )
    return out


def communes_voisines(
    lat: float, lon: float, code_departement: str, code_insee: str, rayon_km: float, max_n: int
) -> list[str]:
    """Codes INSEE (communes / arrondissements municipaux) dont le centre est proche du point.

    La commune du point est toujours incluse en premier.
    """
    with _client() as c:
        r = c.get(
            f"{GEO_API_URL}/communes",
            params={
                "codeDepartement": code_departement,
                "fields": "code,centre",
                "type": "commune-actuelle,arrondissement-municipal",
            },
        )
        r.raise_for_status()
        data = r.json()
    # Paris/Lyon/Marseille : DVF est publié par arrondissement, pas pour la commune globale
    plm = {"75056", "69123", "13055"}
    data = [d for d in data if d.get("centre") and d["code"] not in plm]
    if not data:
        return [code_insee]
    lats = np.array([d["centre"]["coordinates"][1] for d in data])
    lons = np.array([d["centre"]["coordinates"][0] for d in data])
    dist = haversine_m(lat, lon, lats, lons)
    order = np.argsort(dist)
    codes = [code_insee] if code_insee not in plm else []
    for i in order:
        if dist[i] > rayon_km * 1000 and codes:
            break
        if data[i]["code"] not in codes:
            codes.append(data[i]["code"])
        if len(codes) >= max_n:
            break
    return codes
