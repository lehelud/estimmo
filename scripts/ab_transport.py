"""Comparaison du modèle avec et sans la distance métro/tram, dans les conditions de l'application.

    uv run python scripts/ab_transport.py --dep 35 --dep 69 --dep 33 --secteurs 12

Pour chaque département : télécharge DVF (5 ans, mis en cache dans data/), puis tire des
secteurs comme le fait l'application (les ~2 000 ventes les plus proches d'un point) :
la moitié centrés sur une station métro/tram, l'autre moitié sur une vente au hasard.
Sur chaque secteur, le backtest temporel de l'application est lancé deux fois, à
l'identique, avec et sans la variable. Sorties : un tableau par secteur et un résumé.

Lecture : la variable mérite d'être activée si le gain de MdAPE du LightGBM est positif
en médiane, surtout sur les secteurs desservis, sans dégrader les autres. Rappel : en
production le LightGBM n'est retenu que s'il bat les comparables d'au moins 1 pt.
Limite : pas de rapprochement DPE ici (comme `estimateur_dvf.batch`).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from estimateur_dvf.cleaning.dvf import nettoyer
from estimateur_dvf.config import SETTINGS
from estimateur_dvf.evaluation.backtest import backtest
from estimateur_dvf.geo import haversine_m
from estimateur_dvf.ingestion import dvf
from estimateur_dvf.transport import charger_stations, distance_station


def _ventes(dep: str, cache: Path) -> pl.DataFrame:
    paths = sorted((cache / "raw" / f"departement={dep}").glob("annee=*.parquet"))
    if not paths:
        paths = dvf.telecharger_departement(dep, dvf.annees_disponibles()[-5:], cache / "raw")
    return nettoyer(pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed"))


def _mdape(bt: object, methode: str, segment: str = "Ensemble") -> float:
    tab = bt.tableau  # type: ignore[attr-defined]
    r = tab.filter((pl.col("methode") == methode) & (pl.col("segment") == segment))
    return float(r["MdAPE"][0]) if len(r) else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dep", action="append", required=True)
    ap.add_argument("--secteurs", type=int, default=12, help="par département (moitié desservis)")
    ap.add_argument("--taille", type=int, default=SETTINGS.ventes_cibles)
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    st = charger_stations()
    if st is None:
        raise SystemExit("Fichier des stations absent : lancer d'abord scripts/construire_stations.py")
    avec = SETTINGS
    sans = replace(SETTINGS, gbm=replace(SETTINGS.gbm, transport=False))
    rng = np.random.default_rng(a.seed)
    rows = []
    for dep in a.dep:
        v = _ventes(dep, a.cache)
        lat, lon = v["lat"].to_numpy(), v["lon"].to_numpy()
        # stations situées dans l'emprise des ventes du département
        dans = (st.lat > lat.min()) & (st.lat < lat.max()) & (st.lon > lon.min()) & (st.lon < lon.max())
        ist = np.flatnonzero(dans)
        n_st = min(len(ist), a.secteurs // 2)
        centres = [("desservi", st.lat[i], st.lon[i]) for i in rng.choice(ist, n_st, replace=False)] if n_st else []
        for i in rng.choice(len(v), a.secteurs - n_st, replace=False):
            centres.append(("aléatoire", lat[i], lon[i]))
        for k, (type_c, clat, clon) in enumerate(centres):
            d = haversine_m(clat, clon, lat, lon)
            zone = v.with_columns(pl.Series("_d", d)).sort("_d").head(a.taille).drop("_d").sort("date")
            try:
                r_sans, r_avec = backtest(zone, sans), backtest(zone, avec)
            except Exception as e:  # un secteur atypique ne doit pas arrêter la comparaison
                print(f"secteur {dep}/{k} ignoré : {e}", flush=True)
                continue
            if r_sans is None or r_avec is None or not len(r_avec.tableau):
                continue
            ligne = {
                "dep": dep,
                "secteur": k,
                "centre": type_c,
                "n": len(zone),
                "dist_med_m": float(np.median(distance_station(zone["lat"].to_numpy(), zone["lon"].to_numpy(), zone["date"].to_numpy()))),
                "comparables": _mdape(r_avec, "Comparables"),
                "gbm_sans": _mdape(r_sans, "LightGBM"),
                "gbm_avec": _mdape(r_avec, "LightGBM"),
                "retenu_sans": r_sans.retenir_gbm,
                "retenu_avec": r_avec.retenir_gbm,
            }
            ligne["gain_pt"] = ligne["gbm_sans"] - ligne["gbm_avec"]
            rows.append(ligne)
            print(ligne, flush=True)

    res = pl.DataFrame(rows)
    a.cache.mkdir(parents=True, exist_ok=True)
    res.write_csv(a.cache / "ab_transport.csv")
    print(res)
    print(
        res.group_by("centre").agg(
            pl.len().alias("secteurs"),
            pl.col("gain_pt").median().alias("gain_median_pt"),
            (pl.col("gain_pt") > 0).mean().alias("part_secteurs_gagnants"),
            pl.col("retenu_sans").sum(),
            pl.col("retenu_avec").sum(),
        )
    )


if __name__ == "__main__":
    main()
