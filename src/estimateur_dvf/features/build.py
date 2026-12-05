"""Construction des variables du modèle ML (spécification §3.2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from estimateur_dvf.config import ENERGIES, ETIQUETTES, INSTALLATIONS, PERIODES
from estimateur_dvf.geo import R_TERRE_M, balltree
from estimateur_dvf.transport import distance_station

ANGLES = (15, 30, 45, 60)

FEATURES = [
    "lat",
    "lon",
    *[f"rot{a}" for a in ANGLES],
    "marche_local",
    "densite_voisins",
    "dist_transport",
    "is_maison",
    "log_surface",
    "pieces",
    "surface_par_piece",
    "log_terrain",
    "a_dependance",
    "etiquette_dpe",
    "energie_chauffage",
    "installation_chauffage",
    "periode_construction",
    "mois",
]
CATEGORIELLES = ["energie_chauffage", "installation_chauffage"]

FAMILLES = {
    "Localisation": ["lat", "lon", *[f"rot{a}" for a in ANGLES]],
    "Marché local": ["marche_local", "densite_voisins"],
    "Métro / tram": ["dist_transport"],
    "Surface et pièces": ["log_surface", "pieces", "surface_par_piece", "is_maison"],
    "Terrain / dépendance": ["log_terrain", "a_dependance"],
    "Classe DPE": ["etiquette_dpe"],
    "Chauffage": ["energie_chauffage", "installation_chauffage"],
    "Période de construction": ["periode_construction"],
    "Date de vente": ["mois"],
}

LIBELLES = {
    "marche_local": "Prix du quartier",
    "densite_voisins": "Densité de ventes",
    "dist_transport": "Proximité métro / tram",
    "log_surface": "Surface",
    "pieces": "Nombre de pièces",
    "surface_par_piece": "Surface par pièce",
    "is_maison": "Type de bien",
    "log_terrain": "Terrain",
    "a_dependance": "Dépendance",
    "etiquette_dpe": "Classe DPE",
    "energie_chauffage": "Énergie de chauffage",
    "installation_chauffage": "Chauffage indiv./collectif",
    "periode_construction": "Période de construction",
    "mois": "Date",
}


def _ordinal(values: list[str | None], levels: tuple[str, ...]) -> np.ndarray:
    m = {v: i for i, v in enumerate(levels)}
    return np.array([m.get(v, np.nan) if v is not None else np.nan for v in values], dtype=float)


def _mois(d: np.ndarray) -> np.ndarray:
    d = d.astype("datetime64[D]")
    return (d - np.datetime64("2014-01-01")).astype(float) / 30.44


@dataclass
class VoisinageRef:
    """Ventes de référence (passées) servant à calculer la variable « marché local »."""

    lat: np.ndarray
    lon: np.ndarray
    date: np.ndarray
    lp: np.ndarray  # log prix/m² actualisé
    is_maison: np.ndarray
    ids: np.ndarray

    @classmethod
    def from_ventes(cls, v: pl.DataFrame) -> VoisinageRef:
        return cls(
            v["lat"].to_numpy(),
            v["lon"].to_numpy(),
            v["date"].to_numpy().astype("datetime64[D]"),
            np.log(v["ppm2_idx"].to_numpy()),
            (v["type_local"] == "Maison").to_numpy(),
            v["id_mutation"].to_numpy(),
        )


def marche_local(
    ref: VoisinageRef,
    lat: np.ndarray,
    lon: np.ndarray,
    dates: np.ndarray,
    is_maison: np.ndarray,
    ids: np.ndarray | None,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Médiane du log prix/m² des k plus proches ventes ANTÉRIEURES du même type (hors bien lui-même)."""
    n = len(lat)
    med = np.full(n, np.nan)
    dens = np.full(n, np.nan)
    dates = dates.astype("datetime64[D]")
    for t in (True, False):
        rm = ref.is_maison == t
        qm = np.flatnonzero(is_maison == t)
        if rm.sum() == 0 or len(qm) == 0:
            continue
        tree = balltree(ref.lat[rm], ref.lon[rm])
        r_date, r_lp, r_ids = ref.date[rm], ref.lp[rm], ref.ids[rm]
        kq = int(min(rm.sum(), max(8 * k, 60)))
        dist, ind = tree.query(np.radians(np.column_stack([lat[qm], lon[qm]])), k=kq)
        for row, qi in enumerate(qm):
            cand = ind[row]
            ok = r_date[cand] < dates[qi]
            if ids is not None:
                ok &= r_ids[cand] != ids[qi]
            sel = cand[ok][:k]
            if len(sel) >= 3:
                med[qi] = np.median(r_lp[sel])
                dens[qi] = np.log1p(dist[row][ok][:k][-1] * R_TERRE_M)
    return med, dens


def construire(
    v: pl.DataFrame, ref: VoisinageRef, k: int, exclure_soi: bool = True, transport: bool = True
) -> np.ndarray:
    """Matrice de variables pour un ensemble de biens (ventes ou bien à estimer).

    `transport=False` met la distance métro/tram à NaN (variable neutralisée), pour comparer
    le modèle avec et sans elle à l'identique.
    """
    lat = v["lat"].to_numpy().astype(float)
    lon = v["lon"].to_numpy().astype(float)
    is_m = (v["type_local"] == "Maison").to_numpy()
    dates = v["date"].to_numpy().astype("datetime64[D]")
    ids = v["id_mutation"].to_numpy() if exclure_soi and "id_mutation" in v.columns else None
    ml, dens = marche_local(ref, lat, lon, dates, is_m, ids, k)
    x = lon * np.cos(np.radians(46.5))
    rots = [x * np.cos(np.radians(a)) + lat * np.sin(np.radians(a)) for a in ANGLES]
    surface = v["surface"].to_numpy().astype(float)
    pieces = v["pieces"].to_numpy().astype(float)
    pieces = np.where(pieces > 0, pieces, np.nan)
    terrain = v["terrain"].to_numpy().astype(float) if "terrain" in v.columns else np.full(len(v), np.nan)
    get = lambda c: v[c].to_list() if c in v.columns else [None] * len(v)  # noqa: E731
    cols = [
        lat,
        lon,
        *rots,
        ml,
        dens,
        distance_station(lat, lon, dates) if transport else np.full(len(v), np.nan),
        is_m.astype(float),
        np.log(surface),
        pieces,
        surface / pieces,
        np.where(is_m, np.log1p(np.nan_to_num(terrain, nan=0.0)), np.nan),
        v["a_dependance"].to_numpy().astype(float) if "a_dependance" in v.columns else np.zeros(len(v)),
        _ordinal(get("etiquette_dpe"), ETIQUETTES),
        _ordinal(get("energie_chauffage"), ENERGIES),
        _ordinal(get("type_installation_chauffage"), INSTALLATIONS),
        _ordinal(get("periode_construction"), PERIODES),
        _mois(dates),
    ]
    return np.column_stack(cols).astype(float)


def bien_frame(
    lat: float,
    lon: float,
    type_local: str,
    surface: float,
    pieces: int,
    date_ref: date,
    terrain: float | None = None,
    a_dependance: bool = False,
    etiquette_dpe: str | None = None,
    energie_chauffage: str | None = None,
    installation: str | None = None,
    periode: str | None = None,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "lat": [lat],
            "lon": [lon],
            "type_local": [type_local],
            "surface": [float(surface)],
            "pieces": [float(pieces)],
            "terrain": [float(terrain) if terrain is not None else None],
            "a_dependance": [a_dependance],
            "date": [date_ref],
            "etiquette_dpe": [etiquette_dpe],
            "energie_chauffage": [energie_chauffage],
            "type_installation_chauffage": [installation],
            "periode_construction": [periode],
        },
        schema_overrides={"terrain": pl.Float64},
    )
