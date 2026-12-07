"""Validation temporelle et métriques (spécification §3.3).

On entraîne / on cherche les comparables sur les ventes jusqu'à T, on teste sur
les `test_mois` mois suivants. Les variables « marché local » et l'indice de prix
du jeu de test ne voient QUE les ventes antérieures à T.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import polars as pl

from estimateur_dvf.config import SETTINGS, Settings
from estimateur_dvf.features.build import VoisinageRef, construire
from estimateur_dvf.methodes import NOM_COMMUNE, NOM_CP, NOM_MICRO, RAYON_MICRO_M, mediane_locale
from estimateur_dvf.models import comparables
from estimateur_dvf.models.gbm import GBMQuantile
from estimateur_dvf.models.price_index import PriceIndex


def metriques(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, float]:
    ape = np.abs(y_pred - y_true) / y_true
    out = {
        "n": float(len(y_true)),
        "MdAPE": float(np.median(ape) * 100) if len(ape) else np.nan,
        "pct_10": float(np.mean(ape <= 0.10) * 100) if len(ape) else np.nan,
        "pct_20": float(np.mean(ape <= 0.20) * 100) if len(ape) else np.nan,
    }
    if lo is not None and hi is not None and len(ape):
        out["couverture_80"] = float(np.mean((y_true >= lo) & (y_true <= hi)) * 100)
    return out


@dataclass
class ResultatBacktest:
    cutoff: object
    test: pl.DataFrame  # une ligne par vente test, prédictions des deux méthodes
    marge_comp: float
    marge_gbm: float
    tableau: pl.DataFrame = field(default_factory=pl.DataFrame)
    retenir_gbm: bool = False
    motif: str = ""


def _segments(test: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    segs = [("Ensemble", test)]
    segs += [(t, test.filter(pl.col("type_local") == t)) for t in ("Maison", "Appartement")]
    if "numero_dpe" in test.columns:
        segs.append(("Avec DPE rapproché", test.filter(pl.col("numero_dpe").is_not_null())))
    return segs


def backtest(ventes: pl.DataFrame, s: Settings = SETTINGS, max_test: int = 800, seed: int = 0) -> ResultatBacktest | None:
    """`ventes` : ventes nettoyées (avec colonnes DPE éventuelles), toutes dates."""
    if ventes.is_empty():
        return None
    # ordre déterministe : le résultat ne doit pas dépendre de l'ordre dans lequel les ventes arrivent
    ventes = ventes.sort(["date", "id_mutation"])
    dmax = ventes["date"].max()
    cutoff = dmax - timedelta(days=int(s.test_mois * 30.44))  # type: ignore[operator]
    train = ventes.filter(pl.col("date") <= cutoff)
    test = ventes.filter(pl.col("date") > cutoff)
    if len(test) > max_test:
        test = test.sample(max_test, seed=seed)
    if len(train) < 50 or len(test) < 20:
        return None

    idx = PriceIndex.fit(train)
    train = idx.actualiser(train)
    ref = VoisinageRef.from_ventes(train)

    # --- Niveau 0 : comparables (passé = train uniquement)
    preds = []
    naives: dict[str, list[float]] = {NOM_MICRO: [], NOM_COMMUNE: [], NOM_CP: []}
    a_cp = "code_postal" in train.columns
    for row in test.iter_rows(named=True):
        r = comparables.estimer(train, row["lat"], row["lon"], row["type_local"], row["surface"], cutoff, s.comparables)
        preds.append((r.ppm2, r.ppm2_bas, r.ppm2_haut, r.n))
        # médianes « naïves » de référence (mêmes données passées)
        for nom, kw in (
            (NOM_MICRO, {"rayon_m": RAYON_MICRO_M}),
            (NOM_COMMUNE, {"code_commune": row.get("code_commune")}),
            (NOM_CP, {"code_postal": row.get("code_postal") if a_cp else None}),
        ):
            m = None
            if any(v is not None for v in kw.values()):
                m = mediane_locale(train, row["lat"], row["lon"], row["type_local"], cutoff, **kw)  # type: ignore[arg-type]
            naives[nom].append(m.ppm2 if m else np.nan)
    pc = np.array(preds, dtype=float)
    test = test.with_columns(
        pl.Series("comp_ppm2", pc[:, 0]),
        pl.Series("comp_bas", pc[:, 1]),
        pl.Series("comp_haut", pc[:, 2]),
        pl.Series("comp_n", pc[:, 3]),
        *[pl.Series(f"naif_{i}", np.array(v, dtype=float)) for i, v in enumerate(naives.values())],
    )

    # --- Niveau 1 : GBM
    has_gbm = len(train) >= s.gbm.min_train and len(test) >= s.gbm.min_test
    if has_gbm:
        Xtr = construire(train, ref, s.gbm.k_voisins, exclure_soi=True)
        ytr = np.log(train["ppm2"].to_numpy())
        model = GBMQuantile(s.gbm).fit(Xtr, ytr)
        # le test ne voit que le passé (train), date du test = sa vraie date pour la variable temps
        Xte = construire(test, ref, s.gbm.k_voisins, exclure_soi=False)
        lo, mid, hi = model.predict(Xte)
        test = test.with_columns(
            pl.Series("gbm_ppm2", np.exp(mid)), pl.Series("gbm_bas", np.exp(lo)), pl.Series("gbm_haut", np.exp(hi))
        )

    test = test.filter(pl.col("comp_ppm2").is_not_nan())
    y = np.log(test["ppm2"].to_numpy())
    from estimateur_dvf.models.intervals import marge_conforme

    # Fourchettes : validation croisée en 2 plis (marge calculée sur un pli, appliquée à l'autre), plis
    # fixés par l'identifiant de mutation. Les erreurs (MdAPE…) portent sur TOUTES les ventes test :
    # avec une seule moitié, l'aléa du découpage (±1 pt) suffisait à faire basculer le choix de méthode.
    pli = (test["id_mutation"].hash(seed=0) % 2 == 0).to_numpy()

    def bornes_croisees(bas: str, haut: str) -> tuple[np.ndarray, np.ndarray, float]:
        lo, hi = np.log(test[bas].to_numpy()), np.log(test[haut].to_numpy())
        m = np.empty(len(test))
        for k in (True, False):
            m[pli != k] = marge_conforme(y[pli == k], lo[pli == k], hi[pli == k], s.alpha_intervalle)
        # marge finale (production) : calibrée sur tout le test
        return np.exp(lo - m), np.exp(hi + m), marge_conforme(y, lo, hi, s.alpha_intervalle)

    c_lo, c_hi, marge_comp = bornes_croisees("comp_bas", "comp_haut")
    test = test.with_columns(pl.Series("comp_bas_cv", c_lo), pl.Series("comp_haut_cv", c_hi))
    marge_gbm = 0.0
    if has_gbm:
        g_lo, g_hi, marge_gbm = bornes_croisees("gbm_bas", "gbm_haut")
        test = test.with_columns(pl.Series("gbm_bas_cv", g_lo), pl.Series("gbm_haut_cv", g_hi))

    rows = []
    for nom, seg in _segments(test):
        ev = seg
        if len(ev) < 10:
            continue
        yt = ev["prix"].to_numpy()
        sf = ev["surface"].to_numpy()
        mc = metriques(yt, ev["comp_ppm2"].to_numpy() * sf, ev["comp_bas_cv"].to_numpy() * sf, ev["comp_haut_cv"].to_numpy() * sf)
        rows.append({"segment": nom, "methode": "Comparables", **mc})
        if has_gbm:
            mg = metriques(yt, ev["gbm_ppm2"].to_numpy() * sf, ev["gbm_bas_cv"].to_numpy() * sf, ev["gbm_haut_cv"].to_numpy() * sf)
            rows.append({"segment": nom, "methode": "LightGBM", **mg})
        for i, nom_naif in enumerate(naives):
            ok = ev.filter(pl.col(f"naif_{i}").is_not_nan())
            if len(ok) >= 10:
                mn = metriques(ok["prix"].to_numpy(), ok[f"naif_{i}"].to_numpy() * ok["surface"].to_numpy())
                rows.append({"segment": nom, "methode": nom_naif, **mn})
    tab = pl.DataFrame(rows, infer_schema_length=None)

    retenir, motif = False, "Pas assez de ventes pour entraîner le modèle ML : comparables seuls."
    if has_gbm and len(tab):
        piv = {(r["segment"], r["methode"]): r for r in tab.iter_rows(named=True)}
        g = piv[("Ensemble", "Comparables")]["MdAPE"] - piv[("Ensemble", "LightGBM")]["MdAPE"]
        stable = all(
            piv[(seg, "Comparables")]["MdAPE"] - piv[(seg, "LightGBM")]["MdAPE"] > 0
            for seg in ("Maison", "Appartement")
            if (seg, "LightGBM") in piv and piv[(seg, "LightGBM")]["n"] >= 30
        )
        retenir = g >= 1.0 and stable
        motif = (
            f"Gain MdAPE {g:+.1f} pt, stable par segment : LightGBM retenu."
            if retenir
            else f"Gain MdAPE {g:+.1f} pt{'' if stable else ', instable par segment'} : comparables retenus (seuil : +1 pt et gain stable)."
        )
    return ResultatBacktest(cutoff, test, marge_comp, marge_gbm, tab, retenir, motif)
