"""Calibration conforme des fourchettes (CQR, sur échelle log)."""

from __future__ import annotations

import numpy as np


def poids_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    o = np.argsort(values)
    v, w = values[o], weights[o]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.quantile(values, q))
    return float(np.interp(q * cw[-1], cw - w / 2, v))


def marge_conforme(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.2) -> float:
    """Marge (log) à ajouter de part et d'autre pour une couverture 1-alpha (CQR).

    Négative si la fourchette brute est trop large.
    """
    e = np.maximum(lo - y, y - hi)
    n = len(e)
    if n == 0:
        return 0.0
    level = min(1.0, (1 - alpha) * (n + 1) / n)
    return float(np.quantile(e, level))
