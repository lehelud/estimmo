"""Analyses descriptives du secteur : ventes autour du bien (agrégées H3) et tendances récentes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from estimateur_dvf.geo import haversine_m, to_h3

RES_H3 = 9  # ≈ 0,1 km² : pas de position de vente individuelle (CGU DVF)


def _autour(ventes: pl.DataFrame, lat: float, lon: float, rayon_m: float) -> pl.DataFrame:
    d = haversine_m(lat, lon, ventes["lat"].to_numpy(), ventes["lon"].to_numpy())
    return ventes.with_columns(pl.Series("distance_m", d)).filter(pl.col("distance_m") <= rayon_m)


def ventes_autour(
    ventes: pl.DataFrame,
    lat: float,
    lon: float,
    rayon_m: float = 1_000,
    mois: int = 24,
    type_local: str | None = None,
) -> pl.DataFrame:
    """Ventes récentes autour du bien, agrégées par carreau H3 (aucune position individuelle)."""
    d_max = ventes["date"].max()
    v = _autour(ventes, lat, lon, rayon_m).filter(pl.col("date") > d_max - timedelta(days=int(mois * 30.44)))  # type: ignore[operator]
    if type_local:
        v = v.filter(pl.col("type_local") == type_local)
    if v.is_empty():
        return pl.DataFrame()
    v = v.with_columns(
        pl.Series("carreau_h3", [to_h3(a, b, RES_H3) for a, b in zip(v["lat"], v["lon"], strict=True)])
    )
    col = "ppm2_idx" if "ppm2_idx" in v.columns else "ppm2"
    return (
        v.group_by("carreau_h3")
        .agg(
            pl.len().alias("ventes"),
            (pl.col("type_local") == "Maison").sum().alias("maisons"),
            (pl.col("type_local") == "Appartement").sum().alias("appartements"),
            pl.col(col).median().alias("prix_m2"),
            pl.col("surface").median().alias("surface_med"),
            pl.col("date").max().alias("derniere"),
        )
        .with_columns(
            (pl.col("prix_m2") / 10).round() * 10,
            (pl.col("surface_med") / 5).round() * 5,
            pl.col("derniere").dt.strftime("%m/%Y"),
        )
        .sort("ventes", descending=True)
    )


def transactions_autour(
    ventes: pl.DataFrame,
    lat: float,
    lon: float,
    rayon_m: float = 1_000,
    mois: int = 24,
    type_local: str | None = None,
    ids_comparables: list[str] | None = None,
    max_n: int = 3_000,
) -> pl.DataFrame:
    """Ventes individuelles autour du bien, pour la carte cliquable.

    Position = centroïde de la parcelle DVF. Pas de numéro de rue (seulement le nom de la voie).
    """
    d_max = ventes["date"].max()
    v = _autour(ventes, lat, lon, rayon_m).filter(pl.col("date") > d_max - timedelta(days=int(mois * 30.44)))  # type: ignore[operator]
    if type_local:
        v = v.filter(pl.col("type_local") == type_local)
    if v.is_empty():
        return pl.DataFrame()
    ids = set(ids_comparables or [])
    v = v.sort("distance_m").head(max_n)
    # nombre de ventes au même emplacement (immeuble) : utile car les points se superposent
    v = v.with_columns(
        pl.len().over(pl.col("lat").round(5), pl.col("lon").round(5)).alias("ventes_meme_lieu"),
        pl.col("id_mutation").is_in(list(ids)).alias("comparable"),
    )
    cols = {
        "id_mutation": "id_mutation",
        "date": "date",
        "type_local": "type",
        "surface": "surface",
        "pieces": "pieces",
        "terrain": "terrain",
        "prix": "prix",
        "ppm2": "prix_m2",
        "ppm2_idx": "prix_m2_actualise",
        "voie": "voie",
        "nom_commune": "commune",
        "etiquette_dpe": "dpe",
        "distance_m": "distance_m",
        "lat": "lat",
        "lon": "lon",
        "ventes_meme_lieu": "ventes_meme_lieu",
        "comparable": "comparable",
    }
    return v.select([pl.col(k).alias(n) for k, n in cols.items() if k in v.columns]).sort("date", descending=True)


@dataclass
class Tendances:
    perimetre: str
    date_ref: date
    par_type: pl.DataFrame  # type, ventes 12m, ventes 12m préc., évol volume, prix/m² 12m, préc., évol
    indice: pl.DataFrame  # type, évol 1 an, évol 3 ans (indice lissé, secteur)
    dpe: dict[str, float] | None
    volumes: pl.DataFrame  # trimestre, type, ventes


def _evol(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not b or np.isnan(a) or np.isnan(b):
        return None
    return a / b - 1


def tendances(
    ventes: pl.DataFrame,
    lat: float,
    lon: float,
    serie_indice: pl.DataFrame | None = None,
    rayon_m: float = 1_500,
    min_ventes: int = 60,
) -> Tendances:
    d_ref: date = ventes["date"].max()  # type: ignore[assignment]
    a1, a2 = d_ref - timedelta(days=365), d_ref - timedelta(days=730)
    v = _autour(ventes, lat, lon, rayon_m)
    perimetre = f"ventes à moins de {rayon_m / 1000:.1f} km du bien".replace(".", ",")
    if v.filter(pl.col("date") > a2).height < min_ventes:
        v, perimetre = ventes, "ensemble du secteur chargé (trop peu de ventes à proximité)"

    rows = []
    for t in ("Appartement", "Maison", None):
        s = v if t is None else v.filter(pl.col("type_local") == t)
        r = s.filter(pl.col("date") > a1)
        p = s.filter((pl.col("date") > a2) & (pl.col("date") <= a1))
        if r.height + p.height == 0:
            continue
        m_r = r["ppm2"].median() if r.height >= 5 else None
        m_p = p["ppm2"].median() if p.height >= 5 else None
        rows.append(
            {
                "type": t or "Ensemble",
                "ventes_12m": r.height,
                "ventes_12m_prec": p.height,
                "evol_volume": _evol(r.height, p.height),
                "prix_m2_12m": m_r,
                "prix_m2_12m_prec": m_p,
                "evol_prix_m2": _evol(m_r, m_p),  # type: ignore[arg-type]
                "prix_median_12m": r["prix"].median() if r.height >= 5 else None,
                "surface_mediane_12m": r["surface"].median() if r.height >= 5 else None,
            }
        )
    par_type = pl.DataFrame(rows, infer_schema_length=None)

    ind_rows = []
    if serie_indice is not None and len(serie_indice):
        for t in ("Appartement", "Maison"):
            s = serie_indice.filter(pl.col("type_local") == t).sort("q")
            if s.height < 2:
                continue
            last = s["log_idx"][-1]
            qmax = s["q"][-1]

            def _at(dq: int, s: pl.DataFrame = s, qmax: int = qmax) -> float | None:
                x = s.filter(pl.col("q") == qmax - dq)["log_idx"]
                return float(x[0]) if len(x) else None

            y1, y3 = _at(4), _at(12)
            ind_rows.append(
                {
                    "type": t,
                    "evol_1an": float(np.exp(last - y1) - 1) if y1 is not None else None,
                    "evol_3ans": float(np.exp(last - y3) - 1) if y3 is not None else None,
                }
            )
    indice = pl.DataFrame(ind_rows, infer_schema_length=None)

    dpe = None
    if "etiquette_dpe" in v.columns:
        m = v.filter(pl.col("etiquette_dpe").is_not_null() & (pl.col("date") > a2))
        if m.height >= 30:
            fg = m.filter(pl.col("etiquette_dpe").is_in(["F", "G"]))
            ad = m.filter(pl.col("etiquette_dpe").is_in(["A", "B", "C", "D"]))
            dpe = {
                "n": float(m.height),
                "part_fg": fg.height / m.height,
                "ecart_fg_vs_ad": _evol(fg["ppm2"].median(), ad["ppm2"].median())  # type: ignore[arg-type]
                if fg.height >= 10 and ad.height >= 10
                else None,
            }

    volumes = (
        v.with_columns(pl.col("date").dt.truncate("1q").alias("trimestre"))
        .group_by("trimestre", "type_local")
        .agg(pl.len().alias("ventes"))
        .sort("trimestre")
    )
    return Tendances(perimetre, d_ref, par_type, indice, dpe, volumes)
