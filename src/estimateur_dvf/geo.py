"""Outils géographiques : distances, voisinage, carroyage H3."""

from __future__ import annotations

import math

import numpy as np
from sklearn.neighbors import BallTree

R_TERRE_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1r, lon1r = math.radians(lat1), math.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + math.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * R_TERRE_M * np.arcsin(np.sqrt(a))


def balltree(lat: np.ndarray, lon: np.ndarray) -> BallTree:
    return BallTree(np.radians(np.column_stack([lat, lon])), metric="haversine")


def to_h3(lat: float, lon: float, res: int = 9) -> str:
    import h3

    return str(h3.latlng_to_cell(lat, lon, res))


def h3_center(cell: str) -> tuple[float, float]:
    import h3

    lat, lon = h3.cell_to_latlng(cell)
    return float(lat), float(lon)
