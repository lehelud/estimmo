"""Paramètres centralisés (sources, seuils, hyperparamètres)."""

from __future__ import annotations

from dataclasses import dataclass, field

DVF_BASE_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv"
GEOCODE_URL = "https://data.geopf.fr/geocodage/search"
GEO_API_URL = "https://geo.api.gouv.fr"
DPE_DATASET_URL = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant/lines"

# Départements absents de DVF (Alsace-Moselle : livre foncier ; Mayotte)
DEPARTEMENTS_EXCLUS = {"57": "Moselle", "67": "Bas-Rhin", "68": "Haut-Rhin", "976": "Mayotte"}

HTTP_TIMEOUT = 30.0
USER_AGENT = "estimateur-dvf/0.1 (+open data DVF/DPE)"

TYPES_LOGEMENT = ("Maison", "Appartement")

# Énergies de chauffage regroupées (DPE ADEME -> catégorie modèle)
ENERGIES = ("Électricité", "Pompe à chaleur", "Gaz", "Fioul", "Bois", "Réseau de chaleur", "Autre")
INSTALLATIONS = ("individuel", "collectif")
ETIQUETTES = ("A", "B", "C", "D", "E", "F", "G")
PERIODES = (
    "avant 1948",
    "1948-1974",
    "1975-1977",
    "1978-1982",
    "1983-1988",
    "1989-2000",
    "2001-2005",
    "2006-2012",
    "2013-2021",
    "après 2021",
)


@dataclass(frozen=True)
class CleaningParams:
    prix_min: float = 10_000
    surface_min: float = 9
    surface_max: float = 1_000
    ppm2_min_global: float = 200
    ppm2_max_global: float = 30_000
    q_low: float = 0.01
    q_high: float = 0.99
    mad_k: float = 4.0
    min_group_for_local_filter: int = 20


@dataclass(frozen=True)
class ComparablesParams:
    rayons_m: tuple[float, ...] = (300, 500, 1_000, 2_000, 5_000)
    n_min: int = 10
    n_max: int = 30
    fenetre_mois: int = 24
    # échelles des pondérations
    echelle_surface_log: float = 0.35
    echelle_age_mois: float = 18.0


@dataclass(frozen=True)
class MatchingParams:
    # centroïde de parcelle DVF vs point adresse BAN : plus d'écart en maison
    rayon_m_appartement: float = 30.0
    rayon_m_maison: float = 50.0
    tolerance_surface: float = 0.10
    fenetre_mois_avant_vente: int = 18
    tolerance_mois_apres_vente: int = 1


@dataclass(frozen=True)
class GBMParams:
    n_estimators: int = 500
    learning_rate: float = 0.04
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9)
    k_voisins: int = 10
    min_train: int = 300
    min_test: int = 50
    # Choix de méthode progressif : comparables seuls sous +bascule_bas pt de gain MdAPE,
    # LightGBM seul au-delà de +bascule_haut pt, moyenne pondérée entre les deux (centre = ancien seuil de +1 pt)
    bascule_bas: float = 0.5
    bascule_haut: float = 1.5


@dataclass(frozen=True)
class Settings:
    cleaning: CleaningParams = field(default_factory=CleaningParams)
    comparables: ComparablesParams = field(default_factory=ComparablesParams)
    matching: MatchingParams = field(default_factory=MatchingParams)
    gbm: GBMParams = field(default_factory=GBMParams)
    rayon_communes_km: float = 15.0
    max_communes: int = 13
    ventes_cibles: int = 2_000  # on ajoute des communes voisines tant qu'on en a moins
    test_mois: int = 6
    alpha_intervalle: float = 0.2  # intervalle à 80 %


SETTINGS = Settings()
