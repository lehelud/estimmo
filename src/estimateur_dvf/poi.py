"""Points d'intérêt autour du bien (OpenStreetMap, via l'API Overpass).

Une seule requête Overpass, résultat mis en cache par position arrondie (~100 m).
Distances à vol d'oiseau ; temps à pied estimé avec un détour de 30 % à 4,8 km/h.
Sert à l'avis de valeur (section Environnement), pas au modèle de prix.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Any

import httpx
import numpy as np

from estimateur_dvf.config import USER_AGENT
from estimateur_dvf.geo import haversine_m

# serveur principal souvent saturé (502/504/429) : on essaie des miroirs publics dans l'ordre
log = logging.getLogger("estimateur_dvf.poi")

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
RAYON_M = 1_000
VITESSE_M_MIN = 80.0
DETOUR = 1.3

# catégorie -> (libellé, filtres Overpass)
CATEGORIES: dict[str, tuple[str, list[str]]] = {
    "metro_tram": ("Métro / tram", [
        'node["railway"="tram_stop"]', 'nwr["station"="subway"]', 'nwr["public_transport"="station"]["subway"="yes"]',
    ]),
    "train": ("Gare", ['node["railway"~"^(station|halt)$"]["station"!="subway"]']),
    "bus": ("Arrêt de bus", ['node["highway"="bus_stop"]']),
    "ecole": ("École / collège / lycée", ['nwr["amenity"~"^(kindergarten|school|college)$"]']),
    "commerce": ("Commerce alimentaire", ['nwr["shop"~"^(supermarket|convenience|bakery|butcher|greengrocer)$"]']),
    "sante": ("Santé", ['nwr["amenity"~"^(doctors|pharmacy|clinic|hospital|dentist)$"]']),
    "parc": ("Espace vert", ['nwr["leisure"="park"]["access"!="private"]']),
}


def _requete(lat: float, lon: float, rayon: int) -> str:
    parts = []
    for _, filtres in CATEGORIES.values():
        parts += [f"{f}(around:{rayon},{lat:.6f},{lon:.6f});" for f in filtres]
    return f"[out:json][timeout:25];({''.join(parts)});out center tags 2000;"


def _categorie(tags: dict[str, str]) -> str | None:
    rw, am, shop, le = tags.get("railway"), tags.get("amenity"), tags.get("shop"), tags.get("leisure")
    if rw == "tram_stop" or tags.get("station") == "subway" or tags.get("subway") == "yes":
        return "metro_tram"
    if rw in ("station", "halt"):
        return "train"
    if tags.get("highway") == "bus_stop":
        return "bus"
    if am in ("kindergarten", "school", "college"):
        return "ecole"
    if shop:
        return "commerce"
    if am in ("doctors", "pharmacy", "clinic", "hospital", "dentist"):
        return "sante"
    if le == "park":
        return "parc"
    return None


def classer(elements: list[dict[str, Any]], lat: float, lon: float) -> list[dict[str, Any]]:
    """Regroupe les éléments Overpass par catégorie : nombre à 500 m / 1 km, le plus proche."""
    pts: dict[str, list[tuple[float, str]]] = {k: [] for k in CATEGORIES}
    for e in elements:
        tags = e.get("tags") or {}
        c = _categorie(tags)
        if c is None:
            continue
        la = e.get("lat", (e.get("center") or {}).get("lat"))
        lo = e.get("lon", (e.get("center") or {}).get("lon"))
        if la is None or lo is None:
            continue
        d = float(haversine_m(lat, lon, np.array([la]), np.array([lo]))[0])
        pts[c].append((d, tags.get("name") or ""))
    out = []
    for c, (libelle, _) in CATEGORIES.items():
        ds = sorted(pts[c])
        # les arrêts de même nom (deux quais) comptent une fois
        vus: set[str] = set()
        uniques = []
        for d, nom in ds:
            cle = nom or f"_{d:.0f}"
            if cle in vus:
                continue
            vus.add(cle)
            uniques.append((d, nom))
        proche = uniques[0] if uniques else None
        out.append({
            "categorie": c,
            "libelle": libelle,
            "n_500m": sum(1 for d, _ in uniques if d <= 500),
            "n_1km": len(uniques),
            "plus_proche": proche[1] if proche else None,
            "distance_m": round(proche[0]) if proche else None,
            "minutes_pied": math.ceil(proche[0] * DETOUR / VITESSE_M_MIN) if proche else None,
        })
    return out


@lru_cache(maxsize=64)
def _elements(lat_r: float, lon_r: float) -> list[dict[str, Any]]:
    """Éléments OSM autour d'une position arrondie (rayon élargi de 150 m pour couvrir l'arrondi)."""
    q = _requete(lat_r, lon_r, RAYON_M + 150)
    derniere: Exception | None = None
    # IPv4 forcé : depuis le conteneur Vercel, la route IPv6 vers overpass-api.de est injoignable
    transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=1)
    with httpx.Client(timeout=25.0, headers={"User-Agent": USER_AGENT}, transport=transport) as c:
        for url in OVERPASS_URLS:
            try:
                r = c.post(url, data={"data": q})
                r.raise_for_status()
                try:
                    d = r.json()
                except ValueError as e:  # page HTML d'erreur ou de limitation de débit
                    raise ValueError(f"réponse non JSON : {r.text[:200]!r}") from e
                if "elements" not in d:  # réponse d'erreur au format JSON (requête trop lourde, timeout)
                    raise ValueError(d.get("remark", "réponse Overpass sans éléments"))
                return list(d["elements"])
            except Exception as e:
                log.warning("Overpass %s : %s", url, str(e)[:300])
                derniere = e
    raise RuntimeError(f"Overpass indisponible ({derniere})")


def points_interet(lat: float, lon: float) -> list[dict[str, Any]]:
    els = _elements(round(lat, 3), round(lon, 3))
    proches = []
    for e in els:
        la = e.get("lat", (e.get("center") or {}).get("lat"))
        lo = e.get("lon", (e.get("center") or {}).get("lon"))
        if la is not None and lo is not None and haversine_m(lat, lon, np.array([la]), np.array([lo]))[0] <= RAYON_M:
            proches.append(e)
    return classer(proches, lat, lon)
