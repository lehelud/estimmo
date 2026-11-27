"""Rapprochement DVF ↔ DPE (spécification §2.3).

DVF n'a pas d'identifiant BAN : on rapproche sur la proximité géographique
(rayon ~30 m entre le centroïde de parcelle DVF et le point BAN du DPE), puis on
désambiguïse par type de bien, surface (±10 %) et date (DPE dans les 18 mois
précédant la vente). En collectif, la surface joue le rôle de code-barres.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from estimateur_dvf.config import SETTINGS, MatchingParams
from estimateur_dvf.geo import R_TERRE_M, balltree

COLS_DPE = ["etiquette_dpe", "energie_chauffage", "type_installation_chauffage", "periode_construction"]


def rapprocher(ventes: pl.DataFrame, dpe: pl.DataFrame, p: MatchingParams | None = None) -> pl.DataFrame:
    """Ajoute à chaque vente les colonnes DPE du meilleur candidat (ou null)."""
    p = p or SETTINGS.matching
    n = len(ventes)
    res: dict[str, list[object]] = {c: [None] * n for c in [*COLS_DPE, "surface_dpe", "numero_dpe"]}
    dpe = dpe.filter(pl.col("lat").is_not_null() & pl.col("date_dpe").is_not_null())
    if n and len(dpe):
        tree = balltree(dpe["lat"].to_numpy(), dpe["lon"].to_numpy())
        q = np.radians(np.column_stack([ventes["lat"].to_numpy(), ventes["lon"].to_numpy()]))
        idxs = tree.query_radius(q, r=max(p.rayon_m_maison, p.rayon_m_appartement) / R_TERRE_M)
        d_lat, d_lon = np.radians(dpe["lat"].to_numpy()), np.radians(dpe["lon"].to_numpy())
        d_type = dpe["type_batiment"].to_list()
        d_surf = dpe["surface_dpe"].to_numpy()
        d_date = dpe["date_dpe"].to_numpy().astype("datetime64[D]")
        v_type = [t.lower() for t in ventes["type_local"].to_list()]
        v_surf = ventes["surface"].to_numpy()
        v_date = ventes["date"].to_numpy().astype("datetime64[D]")
        d_cols = {c: dpe[c].to_list() for c in [*COLS_DPE, "surface_dpe", "numero_dpe"]}
        avant = np.timedelta64(int(p.fenetre_mois_avant_vente * 30.44), "D")
        apres = np.timedelta64(int(p.tolerance_mois_apres_vente * 30.44), "D")
        for i, cand in enumerate(idxs):
            if len(cand) == 0:
                continue
            best, best_gap = -1, np.inf
            r_max = (p.rayon_m_maison if v_type[i] == "maison" else p.rayon_m_appartement) / R_TERRE_M
            la, lo = q[i]
            dist = 2 * np.arcsin(np.sqrt(np.sin((d_lat[cand] - la) / 2) ** 2 + np.cos(la) * np.cos(d_lat[cand]) * np.sin((d_lon[cand] - lo) / 2) ** 2))
            for j in cand[dist <= r_max]:
                if d_type[j] != v_type[i] or not np.isfinite(d_surf[j]):
                    continue
                if not (v_date[i] - avant <= d_date[j] <= v_date[i] + apres):
                    continue
                gap = abs(d_surf[j] - v_surf[i]) / v_surf[i]
                if gap <= p.tolerance_surface and gap < best_gap:
                    best, best_gap = j, gap
            if best >= 0:
                for c, vals in d_cols.items():
                    res[c][i] = vals[best]
    return ventes.with_columns(
        [pl.Series(c, v, dtype=pl.Float64 if c == "surface_dpe" else pl.Utf8) for c, v in res.items()]
    )


def taux_rapprochement(
    ventes: pl.DataFrame, masque_zone: np.ndarray | None = None, depuis: str = "2021-07-01"
) -> pl.DataFrame:
    """Taux de rapprochement par type, sur les ventes postérieures à la réforme du DPE
    et situées dans la zone où les DPE ont été chargés (`masque_zone`)."""
    from datetime import date

    d0 = date.fromisoformat(depuis)
    v = ventes if masque_zone is None else ventes.filter(pl.Series(masque_zone))
    return (
        v.filter(pl.col("date") >= d0)
        .group_by("type_local")
        .agg(
            pl.len().alias("ventes"),
            pl.col("numero_dpe").is_not_null().sum().alias("avec_dpe"),
        )
        .with_columns((pl.col("avec_dpe") / pl.col("ventes")).alias("taux"))
        .sort("type_local")
    )
