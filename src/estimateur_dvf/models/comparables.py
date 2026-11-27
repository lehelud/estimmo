"""Niveau 0 : méthode des comparables (spécification §3.1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from estimateur_dvf.config import SETTINGS, ComparablesParams
from estimateur_dvf.geo import haversine_m
from estimateur_dvf.models.intervals import poids_quantile


@dataclass
class ResultatComparables:
    ppm2: float
    ppm2_bas: float
    ppm2_haut: float
    rayon_m: float | None  # None = toute la zone chargée
    n: int
    comparables: pl.DataFrame

    @property
    def ok(self) -> bool:
        return self.n > 0 and np.isfinite(self.ppm2)


def estimer(
    ventes: pl.DataFrame,
    lat: float,
    lon: float,
    type_local: str,
    surface: float,
    date_ref: date,
    p: ComparablesParams | None = None,
) -> ResultatComparables:
    """`ventes` doit contenir `ppm2_idx` (prix/m² actualisé) et ne contenir que le passé."""
    p = p or SETTINGS.comparables
    d0 = np.datetime64(date_ref, "D")
    v = ventes.filter(pl.col("type_local") == type_local)
    if v.is_empty():
        return ResultatComparables(np.nan, np.nan, np.nan, None, 0, v)
    dates = v["date"].to_numpy().astype("datetime64[D]")
    age_mois = (d0 - dates).astype(float) / 30.44
    dist = haversine_m(lat, lon, v["lat"].to_numpy(), v["lon"].to_numpy())
    recent = (age_mois >= 0) & (age_mois <= p.fenetre_mois)

    sel, rayon = None, None
    for r in p.rayons_m:
        m = recent & (dist <= r)
        if m.sum() >= p.n_min:
            sel, rayon = m, r
            break
    if sel is None:  # toute la zone : on élargit aussi la fenêtre temporelle si besoin
        sel = recent if recent.sum() >= p.n_min else (age_mois >= 0) & (age_mois <= 2 * p.fenetre_mois)
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return ResultatComparables(np.nan, np.nan, np.nan, rayon, 0, v.head(0))

    ref_r = rayon or max(float(np.median(dist[idx])), 300.0)
    s = v["surface"].to_numpy()
    w = (
        np.exp(-((dist[idx] / ref_r) ** 2))
        * np.exp(-np.abs(np.log(s[idx] / surface)) / p.echelle_surface_log)
        * np.exp(-age_mois[idx] / p.echelle_age_mois)
    )
    # on garde les n_max plus pondérés
    keep = np.argsort(-w)[: p.n_max]
    idx, w = idx[keep], w[keep]
    y = v["ppm2_idx"].to_numpy()[idx]
    comp = v[idx.tolist()].with_columns(
        pl.Series("distance_m", dist[idx]), pl.Series("poids", w / w.sum())
    ).sort("poids", descending=True)
    return ResultatComparables(
        ppm2=poids_quantile(y, w, 0.5),
        ppm2_bas=poids_quantile(y, w, 0.1),
        ppm2_haut=poids_quantile(y, w, 0.9),
        rayon_m=rayon,
        n=len(idx),
        comparables=comp,
    )
