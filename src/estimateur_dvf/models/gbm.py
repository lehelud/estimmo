"""Niveau 1 : LightGBM quantile sur log(prix/m²) (spécification §3.2)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

from estimateur_dvf.config import SETTINGS, GBMParams
from estimateur_dvf.features.build import CATEGORIELLES, FAMILLES, FEATURES

warnings.filterwarnings("ignore", message="X does not have valid feature names")


@dataclass
class GBMQuantile:
    p: GBMParams = field(default_factory=lambda: SETTINGS.gbm)
    modeles: dict[float, lgb.LGBMRegressor] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GBMQuantile:
        cat_idx = [FEATURES.index(c) for c in CATEGORIELLES]
        for q in self.p.quantiles:
            m = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=self.p.n_estimators,
                learning_rate=self.p.learning_rate,
                num_leaves=self.p.num_leaves,
                min_child_samples=self.p.min_child_samples,
                subsample=self.p.subsample,
                subsample_freq=1,
                colsample_bytree=self.p.colsample_bytree,
                verbose=-1,
                n_jobs=2,
                # résultats identiques d'une instance à l'autre (même données -> même modèle)
                random_state=0,
                deterministic=True,
                force_row_wise=True,
            )
            m.fit(X, y, feature_name=FEATURES, categorical_feature=cat_idx)
            self.modeles[q] = m
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(bas, médiane, haut) en log(prix/m²), ordonnés."""
        lo, mid, hi = (self.modeles[q].predict(X) for q in self.p.quantiles)
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
        return lo, mid, hi

    def contributions(self, X: np.ndarray) -> tuple[dict[str, float], dict[str, float], float]:
        """Valeurs SHAP (TreeSHAP natif LightGBM) du modèle médian pour une ligne.

        Retourne (par variable, par famille, valeur de base), en log.
        """
        m = self.modeles[self.p.quantiles[1]]
        c = m.predict(X[:1], pred_contrib=True)[0]
        par_var = dict(zip(FEATURES, c[:-1], strict=True))
        par_fam = {f: float(sum(par_var[v] for v in vs)) for f, vs in FAMILLES.items()}
        return par_var, par_fam, float(c[-1])
