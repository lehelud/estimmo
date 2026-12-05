"""Proximité des stations de métro et de tramway.

Les stations sont lues dans un petit fichier parquet embarqué (`data/stations_tc.parquet`),
construit hors ligne par `scripts/construire_stations.py` à partir d'OpenStreetMap.
Aucun appel réseau à l'exécution : le fichier est chargé une fois par processus,
puis la recherche du plus proche voisin (BallTree) coûte quelques millisecondes.

Fuite temporelle : une vente datée d'avant l'ouverture d'une station ne « voit » pas
cette station (colonne `ouverture`, vide = station considérée ouverte depuis toujours).

Si le fichier est absent, la variable vaut NaN partout : LightGBM l'ignore et le
modèle se comporte exactement comme avant son ajout.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from estimateur_dvf.geo import R_TERRE_M, balltree

STATIONS_PATH = Path(__file__).parent / "data" / "stations_tc.parquet"

# Au-delà, l'effet d'une station est supposé nul : toutes les ventes lointaines
# reçoivent la même valeur (évite que le modèle apprenne du bruit sur les grandes distances).
DIST_MAX_M = 3_000.0
K_CANDIDATES = 16
SCHEMA = {"nom": pl.Utf8, "mode": pl.Utf8, "lat": pl.Float64, "lon": pl.Float64, "ouverture": pl.Date}


@dataclass(frozen=True, eq=False)
class Stations:
    lat: np.ndarray
    lon: np.ndarray
    ouverture: np.ndarray  # datetime64[D], NaT = ouverte depuis toujours

    @classmethod
    def from_frame(cls, df: pl.DataFrame) -> Stations:
        return cls(
            df["lat"].to_numpy().astype(float),
            df["lon"].to_numpy().astype(float),
            df["ouverture"].cast(pl.Date).to_numpy().astype("datetime64[D]"),
        )

    def __len__(self) -> int:
        return len(self.lat)


@lru_cache(maxsize=1)
def charger_stations(path: Path = STATIONS_PATH) -> Stations | None:
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    return Stations.from_frame(df) if len(df) else None


@lru_cache(maxsize=1)
def _arbre_defaut() -> object:
    st = charger_stations()
    return balltree(st.lat, st.lon) if st is not None else None


def distance_station(
    lat: np.ndarray,
    lon: np.ndarray,
    dates: np.ndarray,
    stations: Stations | None = None,
    dist_max_m: float = DIST_MAX_M,
) -> np.ndarray:
    """Distance (m, plafonnée) à la station métro/tram ouverte la plus proche à la date de chaque bien.

    Renvoie NaN partout si aucun fichier de stations n'est disponible.
    """
    st = stations if stations is not None else charger_stations()
    n = len(lat)
    if st is None or n == 0:
        return np.full(n, np.nan)
    tree = _arbre_defaut() if stations is None else balltree(st.lat, st.lon)
    k = min(K_CANDIDATES, len(st))
    dist, ind = tree.query(np.radians(np.column_stack([lat, lon])), k=k)  # type: ignore[attr-defined]
    dist_m = dist * R_TERRE_M
    dates = dates.astype("datetime64[D]")
    ouv = st.ouverture[ind]  # (n, k)
    ouverte = np.isnat(ouv) | (ouv <= dates[:, None])
    # première station ouverte dans l'ordre des distances croissantes ; sinon « loin »
    d = np.where(ouverte, dist_m, np.inf).min(axis=1)
    return np.minimum(d, dist_max_m)
