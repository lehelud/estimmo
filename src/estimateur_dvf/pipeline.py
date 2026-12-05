"""Orchestration à la demande : zone autour d'une adresse -> estimation d'un bien.

1. `charger_zone` : télécharge DVF (commune + voisines) et DPE (autour du point),
   nettoie, rapproche, calcule l'indice, fait la validation temporelle et
   entraîne le modèle final. Coûteux, à mettre en cache par zone.
2. `estimer_bien` : rapide, utilise la zone pour estimer un bien donné.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import polars as pl

from estimateur_dvf.cleaning.dvf import nettoyer, statistiques
from estimateur_dvf.config import DEPARTEMENTS_EXCLUS, SETTINGS, Settings
from estimateur_dvf.evaluation.backtest import ResultatBacktest, backtest, poids_gbm
from estimateur_dvf.features.build import FEATURES, LIBELLES, VoisinageRef, bien_frame, construire
from estimateur_dvf.geo import haversine_m, to_h3
from estimateur_dvf.ingestion import dpe as dpe_api
from estimateur_dvf.ingestion import dvf as dvf_api
from estimateur_dvf.ingestion.geocodage import communes_voisines
from estimateur_dvf.matching.dvf_dpe import rapprocher, taux_rapprochement
from estimateur_dvf.models import comparables
from estimateur_dvf.models.gbm import GBMQuantile
from estimateur_dvf.models.price_index import PriceIndex

log = logging.getLogger("estimateur_dvf")

MAX_VENTES_ZONE = 25_000
NB_ANNEES = 5


class HorsCouverture(Exception):
    pass


@dataclass
class Zone:
    lat: float
    lon: float
    communes: list[str]
    ventes: pl.DataFrame  # nettoyées, DPE rapproché, ppm2_idx
    index: PriceIndex
    ref: VoisinageRef
    stats: dict[str, int]
    taux_dpe: pl.DataFrame
    couverture_dpe_m: float
    bt: ResultatBacktest | None
    gbm: GBMQuantile | None
    annees: list[int] = field(default_factory=list)
    dpe_ok: bool = True  # False si l'API ADEME n'a pas répondu (zone construite sans DPE)

    @property
    def date_ref(self) -> date:
        return self.ventes["date"].max()  # type: ignore[return-value]

    @property
    def poids_gbm(self) -> float:
        """Part du LightGBM dans l'estimation (0 = comparables seuls, 1 = LightGBM seul)."""
        if self.bt is None or self.gbm is None:
            return 0.0
        g = SETTINGS.gbm
        return poids_gbm(self.bt.gain_pt, self.bt.gain_stable, g.bascule_bas, g.bascule_haut)

    @property
    def methode(self) -> str:
        w = self.poids_gbm
        if w >= 1.0:
            return "LightGBM"
        if w <= 0.0:
            return "Comparables"
        return f"Mixte : {w:.0%} LightGBM, {1 - w:.0%} comparables"


def charger_zone(
    lat: float, lon: float, code_insee: str, code_departement: str, s: Settings = SETTINGS
) -> Zone:
    if code_departement in DEPARTEMENTS_EXCLUS:
        raise HorsCouverture(
            f"{DEPARTEMENTS_EXCLUS[code_departement]} : département absent de DVF (livre foncier / Mayotte)."
        )
    candidates = communes_voisines(lat, lon, code_departement, code_insee, s.rayon_communes_km, s.max_communes)
    annees = dvf_api.annees_disponibles()[-NB_ANNEES:]
    # Chargement progressif : commune du bien, puis les plus proches par paquets,
    # jusqu'à disposer d'assez de ventes (zones rurales) ou épuiser la liste.
    communes: list[str] = []
    raws: list[pl.DataFrame] = []
    n_ventes = 0
    for paquet in [candidates[:1], *[candidates[i : i + 3] for i in range(1, len(candidates), 3)]]:
        if not paquet or n_ventes >= s.ventes_cibles:
            break
        r = dvf_api.telecharger_communes(paquet, annees)
        raws.append(r)
        communes += paquet
        n_ventes += len(nettoyer(r, s.cleaning))
    raw = pl.concat(raws, how="vertical_relaxed") if raws else dvf_api.empty_frame()
    ventes = nettoyer(raw, s.cleaning)
    if ventes.is_empty():
        raise HorsCouverture("Aucune vente exploitable trouvée dans DVF autour de cette adresse.")
    stats = statistiques(raw, ventes)
    if len(ventes) > MAX_VENTES_ZONE:
        d = haversine_m(lat, lon, ventes["lat"].to_numpy(), ventes["lon"].to_numpy())
        ventes = ventes.with_columns(pl.Series("_d", d)).sort("_d").head(MAX_VENTES_ZONE).drop("_d").sort("date")

    dpe_ok = True
    try:
        dpe = dpe_api.dpe_autour(lat, lon, rayon_m=3_000)
    except Exception as e:  # l'API ADEME peut être indisponible : on continue sans DPE (signalé)
        log.warning("DPE indisponible : %s", e)
        dpe = pl.DataFrame(schema=dpe_api.SCHEMA)
        dpe_ok = False
    ventes = rapprocher(ventes, dpe, s.matching)
    # zone réellement couverte par les DPE chargés (l'API renvoie les plus proches d'abord)
    d_v = haversine_m(lat, lon, ventes["lat"].to_numpy(), ventes["lon"].to_numpy())
    couverture = 3_000.0
    if len(dpe) >= 10_000:
        couverture = float(np.nanmax(haversine_m(lat, lon, dpe["lat"].to_numpy(), dpe["lon"].to_numpy()))) * 0.9
    taux = taux_rapprochement(ventes, d_v <= couverture)

    bt = backtest(ventes, s)

    index = PriceIndex.fit(ventes)
    ventes = index.actualiser(ventes)
    ref = VoisinageRef.from_ventes(ventes)
    gbm = None
    if len(ventes) >= s.gbm.min_train:
        X = construire(ventes, ref, s.gbm.k_voisins, exclure_soi=True)
        gbm = GBMQuantile(s.gbm).fit(X, np.log(ventes["ppm2"].to_numpy()))
    return Zone(lat, lon, communes, ventes, index, ref, stats, taux, couverture, bt, gbm, annees, dpe_ok)


@dataclass
class Bien:
    lat: float
    lon: float
    type_local: str
    surface: float
    pieces: int
    terrain: float | None = None
    a_dependance: bool = False
    etiquette_dpe: str | None = None
    energie_chauffage: str | None = None
    installation: str | None = None
    periode: str | None = None


@dataclass
class Estimation:
    prix: float
    prix_bas: float
    prix_haut: float
    ppm2: float
    methode: str
    confiance: int
    confiance_label: str
    n_comparables: int
    rayon_m: float | None
    date_ref: date
    comparables: pl.DataFrame
    prix_comparables: float
    prix_gbm: float | None
    contributions: dict[str, float]
    effet_dpe: float | None
    alertes: list[str]
    ids_comparables: list[str] = field(default_factory=list)


def _arrondi(x: float, pas: float) -> float:
    return float(round(x / pas) * pas)


def anonymiser(comp: pl.DataFrame) -> pl.DataFrame:
    """Comparables affichables : carreau H3, mois, valeurs arrondies, sans adresse (§6)."""
    if comp.is_empty():
        return pl.DataFrame()
    return pl.DataFrame(
        {
            "carreau_h3": [to_h3(a, b, 9) for a, b in zip(comp["lat"], comp["lon"], strict=True)],
            "mois": [d.strftime("%Y-%m") for d in comp["date"]],
            "type": comp["type_local"],
            "surface_m2": [_arrondi(x, 5) for x in comp["surface"]],
            "pieces": comp["pieces"].cast(pl.Int64, strict=False),
            "prix_eur": [_arrondi(x, 5_000) for x in comp["prix"]],
            "prix_m2_actualise": [_arrondi(x, 10) for x in comp["ppm2_idx"]],
            "distance_m": [_arrondi(x, 50) for x in comp["distance_m"]],
            "poids_pct": (comp["poids"] * 100).round(1),
            "dpe": comp["etiquette_dpe"] if "etiquette_dpe" in comp.columns else None,
        }
    )


def _confiance(n: int, rayon: float | None, largeur: float) -> tuple[int, str]:
    f_n = min(1.0, n / 10)
    f_r = {300: 1.0, 500: 0.95, 1000: 0.85, 2000: 0.7, 5000: 0.55}.get(int(rayon), 0.4) if rayon else 0.4
    f_w = float(np.clip(1.2 - largeur, 0.2, 1.0))  # largeur = (haut - bas) / estimation
    score = int(round(100 * f_n * f_r * f_w))
    return score, "Élevée" if score >= 70 else ("Moyenne" if score >= 40 else "Faible")


def estimer_bien(zone: Zone, b: Bien, s: Settings = SETTINGS) -> Estimation:
    d_ref = zone.date_ref
    alertes: list[str] = []
    rc = comparables.estimer(zone.ventes, b.lat, b.lon, b.type_local, b.surface, d_ref, s.comparables)
    if not rc.ok:
        raise HorsCouverture(f"Aucune vente comparable de type {b.type_local} dans la zone chargée.")
    m_c = zone.bt.marge_comp if zone.bt else 0.0
    prix_c = rc.ppm2 * b.surface
    lo_c, hi_c = rc.ppm2_bas * b.surface * math.exp(-m_c), rc.ppm2_haut * b.surface * math.exp(m_c)

    contrib: dict[str, float] = {}
    effet_dpe = None
    prix_g = None
    prix, lo, hi = prix_c, lo_c, hi_c
    if zone.gbm is not None:
        # le bien est daté du lendemain de la dernière vente connue : toute la base est « passée »
        f = bien_frame(
            b.lat, b.lon, b.type_local, b.surface, b.pieces, d_ref + timedelta(days=1), b.terrain,
            b.a_dependance, b.etiquette_dpe, b.energie_chauffage, b.installation, b.periode,
        )
        X = construire(f, zone.ref, s.gbm.k_voisins, exclure_soi=False)
        glo, gmid, ghi = zone.gbm.predict(X)
        m_g = zone.bt.marge_gbm if zone.bt else 0.0
        prix_g = float(math.exp(gmid[0]) * b.surface)
        par_var, _, _ = zone.gbm.contributions(X)
        contrib = {LIBELLES.get(k, k): v for k, v in par_var.items() if k in LIBELLES}
        # Effet DPE / chauffage : prédiction avec les infos DPE vs sans (inconnues)
        if any([b.etiquette_dpe, b.energie_chauffage, b.installation, b.periode]):
            X0 = X.copy()
            for c in ("etiquette_dpe", "energie_chauffage", "installation_chauffage", "periode_construction"):
                X0[:, FEATURES.index(c)] = np.nan
            effet_dpe = float(math.exp(gmid[0] - zone.gbm.predict(X0)[1][0]) - 1)
        if effet_dpe is not None:
            # Côté comparables, le ML sert seulement à ajuster l'effet DPE/chauffage
            k = 1 + effet_dpe
            prix, lo, hi = prix_c * k, lo_c * k, hi_c * k
        w = zone.poids_gbm
        if w > 0.0:
            # moyenne géométrique pondérée : w = 1 -> LightGBM seul, 0 < w < 1 -> transition douce
            g_lo, g_hi = math.exp(glo[0] - m_g) * b.surface, math.exp(ghi[0] + m_g) * b.surface
            prix = math.exp(w * math.log(prix_g) + (1 - w) * math.log(prix))
            lo = math.exp(w * math.log(g_lo) + (1 - w) * math.log(lo))
            hi = math.exp(w * math.log(g_hi) + (1 - w) * math.log(hi))

    lo, hi = min(lo, prix), max(hi, prix)
    score, label = _confiance(rc.n, rc.rayon_m, (hi - lo) / prix)
    if b.surface > 250 or (b.terrain or 0) > 5_000:
        alertes.append("Bien atypique (très grande surface ou grand terrain) : peu de ventes vraiment comparables.")
    if rc.rayon_m is None or rc.rayon_m >= 2_000:
        alertes.append("Peu de ventes à proximité : les comparables ont été cherchés loin du bien.")
    if not zone.dpe_ok:
        alertes.append(
            "Les données DPE de l'ADEME n'ont pas pu être chargées : estimation faite sans l'effet "
            "du DPE. Relancez l'estimation dans quelques minutes pour un résultat complet."
        )
    if label == "Faible":
        alertes.append("Confiance faible : retenez surtout la fourchette, pas le chiffre central.")

    est = Estimation(
        prix=prix, prix_bas=lo, prix_haut=hi, ppm2=prix / b.surface, methode=zone.methode,
        confiance=score, confiance_label=label, n_comparables=rc.n, rayon_m=rc.rayon_m,
        date_ref=d_ref, comparables=anonymiser(rc.comparables), prix_comparables=prix_c,
        prix_gbm=prix_g, contributions=contrib, effet_dpe=effet_dpe, alertes=alertes,
        ids_comparables=rc.comparables["id_mutation"].to_list() if len(rc.comparables) else [],
    )
    # Suivi (§5) : journal sans donnée personnelle (pas d'adresse, position au carreau H3 large)
    log.info(json.dumps({
        "h3_r6": to_h3(b.lat, b.lon, 6), "type": b.type_local, "surface_tranche": int(b.surface // 20 * 20),
        "methode": est.methode, "confiance": score, "n_comp": rc.n, "largeur": round((hi - lo) / prix, 3),
    }))
    return est


def historique(zone: Zone, type_local: str, rayon_m: float = 1_500) -> pl.DataFrame:
    """Prix/m² médian trimestriel (non actualisé) autour du point, sur la période chargée."""
    v = zone.ventes.filter(pl.col("type_local") == type_local)
    d = haversine_m(zone.lat, zone.lon, v["lat"].to_numpy(), v["lon"].to_numpy())
    near = v.filter(pl.Series(d <= rayon_m))
    if len(near) < 40:
        near = v
    return (
        near.with_columns(pl.col("date").dt.truncate("1q").alias("trimestre"))
        .group_by("trimestre")
        .agg(pl.col("ppm2").median().alias("prix_m2_median"), pl.len().alias("ventes"))
        .sort("trimestre")
    )
