"""Prix calculé par chaque méthode, et lecture « micro-secteur vs commune vs code postal ».

Sert à l'onglet « Par méthode » et à l'avis de valeur : on montre côte à côte ce que donnerait
chaque méthode pour le même bien, avec son erreur mesurée en validation temporelle quand elle existe.

Méthodes :
- comparables pondérés (niveau 0) et LightGBM (niveau 1) : les deux méthodes du modèle ;
- comparables ajustés DPE : comparables × effet DPE/chauffage estimé par le ML (si comparables retenus) ;
- médianes « naïves » du prix/m² actualisé (500 m, commune, code postal) × surface : ce que font
  beaucoup de rapports d'estimation. Elles servent de point de comparaison.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from estimateur_dvf.geo import haversine_m

if TYPE_CHECKING:
    from estimateur_dvf.pipeline import Bien, Estimation, Zone

RAYON_MICRO_M = 500
FENETRE_MOIS = 24
N_MIN_MEDIANE = 5

# libellés utilisés aussi dans le tableau de validation temporelle
NOM_MICRO = "Médiane 500 m"
NOM_COMMUNE = "Médiane commune"
NOM_CP = "Médiane code postal"


@dataclass
class Mediane:
    ppm2: float
    p25: float
    p75: float
    n: int


def mediane_locale(
    ventes: pl.DataFrame,
    lat: float,
    lon: float,
    type_local: str,
    date_ref: date,
    *,
    rayon_m: float | None = None,
    code_commune: str | None = None,
    code_postal: str | None = None,
    mois: int = FENETRE_MOIS,
    col: str = "ppm2_idx",
) -> Mediane | None:
    """Médiane du prix/m² des ventes du même type, passées, sur `mois` mois, dans un périmètre.

    Périmètre : rayon autour du point, ou commune, ou code postal (un seul des trois).
    """
    if ventes.is_empty():
        return None
    debut = date_ref - timedelta(days=int(mois * 30.44))
    v = ventes.filter(
        (pl.col("type_local") == type_local) & (pl.col("date") <= date_ref) & (pl.col("date") > debut)
    )
    if code_commune is not None:
        v = v.filter(pl.col("code_commune") == code_commune)
    elif code_postal is not None:
        if "code_postal" not in v.columns:
            return None
        v = v.filter(pl.col("code_postal") == code_postal)
    elif rayon_m is not None and len(v):
        d = haversine_m(lat, lon, v["lat"].to_numpy(), v["lon"].to_numpy())
        v = v.filter(pl.Series(d <= rayon_m))
    if len(v) < N_MIN_MEDIANE:
        return None
    y = v[col].to_numpy()
    return Mediane(float(np.median(y)), float(np.quantile(y, 0.25)), float(np.quantile(y, 0.75)), len(v))


def plus_proche(ventes: pl.DataFrame, lat: float, lon: float) -> dict[str, Any]:
    """Commune et code postal de la vente la plus proche (le code INSEE du géocodage peut être
    celui de Paris / Lyon / Marseille entier, alors que DVF est par arrondissement)."""
    if ventes.is_empty():
        return {}
    d = haversine_m(lat, lon, ventes["lat"].to_numpy(), ventes["lon"].to_numpy())
    r = ventes.row(int(np.argmin(d)), named=True)
    return {"code_commune": r.get("code_commune"), "nom_commune": r.get("nom_commune"), "code_postal": r.get("code_postal")}


def _mdape(zone: Zone, nom: str, type_local: str) -> float | None:
    bt = zone.bt
    if bt is None or bt.tableau.is_empty():
        return None
    for seg in (type_local, "Ensemble"):
        t = bt.tableau.filter((pl.col("segment") == seg) & (pl.col("methode") == nom) & (pl.col("n") >= 20))
        if len(t):
            v = t["MdAPE"][0]
            return float(v) if v is not None and np.isfinite(v) else None
    return None


def prix_par_methode(zone: Zone, b: Bien, est: Estimation) -> list[dict[str, Any]]:
    """Une ligne par méthode : prix, fourchette, prix/m², nombre de ventes, erreur mesurée, retenue ou non."""
    S = b.surface
    lignes: list[dict[str, Any]] = []
    retenue_dpe = zone.methode == "Comparables" and est.effet_dpe is not None

    lignes.append({
        "code": "comparables",
        "nom": "Comparables pondérés",
        "description": (
            f"Médiane pondérée (distance, surface, ancienneté) du prix/m² actualisé de {est.n_comparables} ventes "
            + (f"dans un rayon de {int(est.rayon_m)} m" if est.rayon_m else "de la zone élargie")
            + " sur 24 mois, × surface."
        ),
        "prix": est.prix_comparables, "bas": est.comparables_bas, "haut": est.comparables_haut,
        "n": est.n_comparables, "fourchette": "80 % calibrée",
        "mdape": _mdape(zone, "Comparables", b.type_local),
        "retenue": zone.methode == "Comparables" and not retenue_dpe,
    })
    if retenue_dpe:
        k = 1 + float(est.effet_dpe)  # type: ignore[arg-type]
        lignes.append({
            "code": "comparables_dpe",
            "nom": "Comparables ajustés DPE / chauffage",
            "description": f"Comparables × effet des informations DPE / chauffage estimé par LightGBM ({k - 1:+.1%}).",
            "prix": est.prix_comparables * k,
            "bas": est.comparables_bas * k if est.comparables_bas else None,
            "haut": est.comparables_haut * k if est.comparables_haut else None,
            "n": est.n_comparables, "fourchette": "80 % calibrée", "mdape": None, "retenue": True,
        })
    if est.prix_gbm is not None:
        lignes.append({
            "code": "gbm",
            "nom": "Modèle LightGBM",
            "description": "Gradient boosting quantile sur log(prix/m²) : localisation, prix du quartier, surface, pièces, "
            "terrain, DPE, chauffage, date.",
            "prix": est.prix_gbm, "bas": est.gbm_bas, "haut": est.gbm_haut,
            "n": len(zone.ventes), "fourchette": "80 % calibrée",
            "mdape": _mdape(zone, "LightGBM", b.type_local),
            "retenue": zone.methode == "LightGBM",
        })

    d_ref = zone.date_ref
    pp = plus_proche(zone.ventes, b.lat, b.lon)
    perimetres = [
        ("mediane_micro", NOM_MICRO, f"ventes à moins de {RAYON_MICRO_M} m", {"rayon_m": RAYON_MICRO_M}),
        ("mediane_commune", NOM_COMMUNE, f"ventes de la commune ({pp.get('nom_commune') or '?'})",
         {"code_commune": pp.get("code_commune")}),
        ("mediane_cp", NOM_CP, f"ventes du code postal {pp.get('code_postal') or '?'}", {"code_postal": pp.get("code_postal")}),
    ]
    for code, nom, libelle, kw in perimetres:
        if not any(v is not None for v in kw.values()):
            continue
        m = mediane_locale(zone.ventes, b.lat, b.lon, b.type_local, d_ref, **kw)  # type: ignore[arg-type]
        if code == "mediane_cp" and m and lignes[-1]["code"] == "mediane_commune" and lignes[-1]["n"] == m.n:
            lignes[-1]["nom"] += " (= code postal)"  # même périmètre : une seule ligne
            continue
        lignes.append({
            "code": code,
            "nom": nom,
            "description": f"Prix/m² médian actualisé des {b.type_local.lower()}s, {libelle}, 24 mois, × surface. "
            "Aucun ajustement à la taille, au DPE ou à la position exacte.",
            "prix": m.ppm2 * S if m else None,
            "bas": m.p25 * S if m else None,
            "haut": m.p75 * S if m else None,
            "n": m.n if m else 0,
            "fourchette": "écart interquartile des ventes",
            "mdape": _mdape(zone, nom, b.type_local),
            "retenue": False,
        })
    for li in lignes:
        li["prix_m2"] = li["prix"] / S if li.get("prix") else None
        li["ecart_retenue"] = li["prix"] / est.prix - 1 if li.get("prix") else None
    return lignes


def marche_local(zone: Zone, lat: float, lon: float, type_local: str) -> list[dict[str, Any]]:
    """Double lecture micro-secteur / commune / code postal : prix/m² médian brut 12 mois et évolution."""
    d_ref = zone.date_ref
    pp = plus_proche(zone.ventes, lat, lon)
    rows = []
    for libelle, kw in (
        (f"Micro-secteur ({RAYON_MICRO_M} m)", {"rayon_m": RAYON_MICRO_M}),
        (f"Commune ({pp.get('nom_commune') or '?'})", {"code_commune": pp.get("code_commune")}),
        (f"Code postal {pp.get('code_postal') or '?'}", {"code_postal": pp.get("code_postal")}),
    ):
        if not any(v is not None for v in kw.values()):
            continue
        rec = mediane_locale(zone.ventes, lat, lon, type_local, d_ref, mois=12, col="ppm2", **kw)  # type: ignore[arg-type]
        prec = mediane_locale(
            zone.ventes, lat, lon, type_local, d_ref - timedelta(days=365), mois=12, col="ppm2", **kw  # type: ignore[arg-type]
        )
        rows.append({
            "perimetre": libelle,
            "prix_m2_12m": rec.ppm2 if rec else None,
            "ventes_12m": rec.n if rec else 0,
            "prix_m2_12m_prec": prec.ppm2 if prec else None,
            "evol_12m": rec.ppm2 / prec.ppm2 - 1 if rec and prec else None,
        })
    return rows
