"""API FastAPI d'Estimmo (Service Python Vercel). Le site Next.js n'appelle que ces routes.

Routes :
  GET  /api/sante              état du service
  GET  /api/options            listes de valeurs (DPE, énergies, périodes…)
  GET  /api/geocode?q=         adresses candidates (Géoplateforme IGN)
  GET  /api/dpe?id_ban=        DPE enregistrés à une adresse (ADEME), pour pré-remplir
  POST /api/estimation         estimation + location + tendances + fiabilité (tout ce qu'affichent les onglets)
  POST /api/carte              ventes autour du bien (points ou carreaux H3) pour la carte
  GET  /api/methode            méthode détaillée (docs/METHODE.md)

Le secteur (ventes DVF, DPE, modèle) est mis en cache en mémoire par instance : la carte réutilise le
secteur chargé par l'estimation. Si la requête tombe sur une autre instance, le secteur est rechargé.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

import h3  # noqa: E402
import polars as pl  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from estimateur_dvf.analyse import tendances, transactions_autour, ventes_autour  # noqa: E402
from estimateur_dvf.config import ENERGIES, ETIQUETTES, INSTALLATIONS, PERIODES  # noqa: E402
from estimateur_dvf.ingestion import dpe as dpe_api  # noqa: E402
from estimateur_dvf.ingestion.geocodage import geocoder  # noqa: E402
from estimateur_dvf.loyers import LIBELLE as LIBELLE_LOYER  # noqa: E402
from estimateur_dvf.loyers import estimer_loyer, loyers_voisins, telecharger_tables  # noqa: E402
from estimateur_dvf.pipeline import Bien, Estimation, HorsCouverture, Zone, charger_zone, estimer_bien, historique  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("estimmo.api")

app = FastAPI(title="Estimmo", docs_url=None, redoc_url=None)


@app.middleware("http")
async def entetes(request: Request, call_next):  # type: ignore[no-untyped-def]
    reponse = await call_next(request)
    reponse.headers["X-Robots-Tag"] = "noindex, nofollow"  # CGU DVF : pas d'indexation
    reponse.headers["Cache-Control"] = "no-store"
    return reponse


# ---------------------------------------------------------------- caches mémoire (par instance)
_verrou = threading.Lock()
_zones: OrderedDict[tuple, Zone] = OrderedDict()
_verrous_zone: dict[tuple, threading.Lock] = {}
_loyers: dict[str, Any] = {}
_verrou_loyers = threading.Lock()
MAX_ZONES = 4


def _zone(code_insee: str, lat: float, lon: float, dep: str) -> Zone:
    cle = (code_insee, round(lat, 3), round(lon, 3), dep)
    with _verrou:
        if cle in _zones:
            _zones.move_to_end(cle)
            return _zones[cle]
        v = _verrous_zone.setdefault(cle, threading.Lock())
    with v:  # une seule construction par secteur, même si deux requêtes arrivent ensemble
        with _verrou:
            if cle in _zones:
                return _zones[cle]
        z = charger_zone(cle[1], cle[2], code_insee, dep)
        if not z.dpe_ok:  # zone dégradée (ADEME indisponible) : servie mais pas gardée, on retentera
            return z
        with _verrou:
            _zones[cle] = z
            while len(_zones) > MAX_ZONES:
                _zones.popitem(last=False)
        return z


def _tables_loyers() -> tuple[int, pl.DataFrame]:
    with _verrou_loyers:
        if "t" not in _loyers:
            _loyers["t"] = telecharger_tables()
        return _loyers["t"]


# ---------------------------------------------------------------- sérialisation
def _propre(x: Any) -> Any:
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, (date, datetime)):
        return x.isoformat()
    if isinstance(x, dict):
        return {k: _propre(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_propre(v) for v in x]
    return x


def _lignes(df: pl.DataFrame | None) -> list[dict]:
    if df is None or df.is_empty():
        return []
    return [_propre(r) for r in df.iter_rows(named=True)]


# ---------------------------------------------------------------- modèles d'entrée
class AdresseIn(BaseModel):
    label: str
    lat: float
    lon: float
    code_insee: str
    code_departement: str


class BienIn(BaseModel):
    type_local: str = Field(pattern="^(Maison|Appartement)$")
    surface: float = Field(ge=9, le=1000)
    pieces: int = Field(ge=1, le=30)
    terrain: float | None = Field(default=None, ge=0, le=100_000)
    a_dependance: bool = False
    etiquette_dpe: str | None = None
    energie_chauffage: str | None = None
    installation: str | None = None
    periode: str | None = None


class EstimationIn(BaseModel):
    adresse: AdresseIn
    bien: BienIn


class CarteIn(EstimationIn):
    mode: str = Field(default="points", pattern="^(points|carreaux)$")
    rayon_m: int = Field(default=500, ge=100, le=3000)
    mois: int = Field(default=24, ge=6, le=60)
    tous_types: bool = False


def _bien(a: AdresseIn, b: BienIn) -> Bien:
    return Bien(
        lat=a.lat, lon=a.lon, type_local=b.type_local, surface=b.surface, pieces=b.pieces,
        terrain=b.terrain if b.type_local == "Maison" and b.terrain else None, a_dependance=b.a_dependance,
        etiquette_dpe=b.etiquette_dpe if b.etiquette_dpe in ETIQUETTES else None,
        energie_chauffage=b.energie_chauffage if b.energie_chauffage in ENERGIES else None,
        installation=b.installation if b.installation in INSTALLATIONS else None,
        periode=b.periode if b.periode in PERIODES else None,
    )


def _calcul(corps: EstimationIn) -> tuple[Zone, Bien, Estimation]:
    a = corps.adresse
    try:
        z = _zone(a.code_insee, a.lat, a.lon, a.code_departement)
        b = _bien(a, corps.bien)
        return z, b, estimer_bien(z, b)
    except HorsCouverture as e:
        raise HTTPException(422, str(e)) from e
    except HTTPException:
        raise
    except Exception as e:  # sources externes indisponibles, etc.
        log.exception("estimation impossible")
        raise HTTPException(503, f"Estimation impossible pour le moment : {e}") from e


# ---------------------------------------------------------------- routes simples
@app.get("/api/sante")
def sante() -> dict:
    return {
        "ok": True,
        "zones_en_cache": len(_zones),
        "loyers_en_cache": "t" in _loyers,
        "cache_resultats": _cache_backend(),
    }


@app.get("/api/options")
def options() -> dict:
    return {"etiquettes": ETIQUETTES, "energies": ENERGIES, "installations": INSTALLATIONS, "periodes": PERIODES}


@app.get("/api/geocode")
def geocode(q: str) -> list[dict]:
    if len(q.strip()) < 3:
        return []
    try:
        res = geocoder(q, limit=6)
    except Exception as e:
        raise HTTPException(503, f"Géocodage indisponible : {e}") from e
    return [
        {"label": r.label, "lat": r.lat, "lon": r.lon, "code_insee": r.code_insee,
         "code_departement": r.code_departement, "id_ban": r.id_ban, "type": r.type}
        for r in res
    ]


@app.get("/api/dpe")
def dpe(id_ban: str) -> list[dict]:
    try:
        d = dpe_api.dpe_adresse(id_ban)
    except Exception:
        return []
    return _lignes(d.head(30))


@app.get("/api/methode")
def methode() -> dict:
    try:
        txt = (RACINE / "docs" / "METHODE.md").read_text(encoding="utf-8")
    except OSError:
        return {"markdown": "Documentation introuvable."}
    return {"markdown": txt.split("\n", 1)[1] if txt.startswith("# ") else txt}


# ---------------------------------------------------------------- estimation complète
def _bloc_loyer(corps: EstimationIn, z: Zone, est: Estimation) -> dict:
    try:
        millesime, tables = _tables_loyers()
    except Exception as e:
        return {"erreur": f"Carte des loyers indisponible pour le moment : {e}"}
    a, b = corps.adresse, corps.bien
    loc = estimer_loyer(tables, millesime, a.code_insee, b.type_local, b.surface, b.pieces)
    if loc is None:
        return {"absent": True}
    dep = tables.filter((pl.col("segment") == loc.segment) & (pl.col("DEP") == a.code_departement))
    rang = mediane = None
    if len(dep) > 5:
        rang = float((dep["loyer_m2"] < loc.loyer_m2_ref).mean())
        mediane = float(dep["loyer_m2"].median())  # type: ignore[arg-type]
    vois = loyers_voisins(tables, z.communes, loc.segment).with_columns(
        (pl.col("INSEE_C") == a.code_insee).alias("vous")
    )
    return _propre({
        "millesime": millesime,
        "segment": loc.segment,
        "libelle_segment": LIBELLE_LOYER[loc.segment],
        "loyer": loc.loyer,
        "loyer_bas": loc.loyer_bas,
        "loyer_haut": loc.loyer_haut,
        "loyer_m2": loc.loyer_m2,
        "loyer_m2_ref": loc.loyer_m2_ref,
        "surface_ref": loc.surface_ref,
        "elasticite": loc.elasticite,
        "elasticite_source": loc.elasticite_source,
        "rendement_brut": loc.rendement_brut(est.prix),
        "niveau": loc.niveau,
        "nb_obs_commune": loc.nb_obs_commune,
        "r2": loc.r2,
        "fiabilite": loc.fiabilite,
        "alertes": loc.alertes,
        "table_commune": _lignes(loc.table_commune),
        "rang_departement": rang,
        "mediane_departement": mediane,
        "voisins": _lignes(vois),
    })


# ---------------------------------------------------------------- cache des résultats (24 h)
# Même adresse, mêmes caractéristiques, même jour, même version déployée -> même résultat, quelle
# que soit l'instance qui répond. Runtime Cache Vercel si disponible, sinon mémoire de l'instance.
TTL_RESULTAT_S = 24 * 3600
TAILLE_MAX_RESULTAT = 1_500_000  # octets (limite Runtime Cache : 2 Mo par entrée)


def _cache_resultats() -> Any:
    try:
        from vercel.cache import RuntimeCache

        return RuntimeCache(namespace="estimmo-estimation")
    except Exception:  # paquet absent : pas de cache partagé
        return None


_resultats = _cache_resultats()


def _cache_backend() -> str:
    if _resultats is None:
        return "aucun"
    return "runtime" if os.getenv("RUNTIME_CACHE_ENDPOINT") and os.getenv("RUNTIME_CACHE_HEADERS") else "memoire"


def _cle_resultat(corps: EstimationIn) -> str:
    version = os.getenv("VERCEL_DEPLOYMENT_ID") or os.getenv("VERCEL_GIT_COMMIT_SHA") or "local"
    brut = f"{version}|{date.today().isoformat()}|{corps.model_dump_json()}"
    return hashlib.sha256(brut.encode()).hexdigest()


def _lire_resultat(cle: str) -> dict | None:
    if _resultats is None:
        return None
    try:
        r = _resultats.get(cle)
        return r if isinstance(r, dict) else None
    except Exception as e:
        log.warning("cache résultats illisible : %s", e)
        return None


def _ecrire_resultat(cle: str, res: dict) -> None:
    if _resultats is None:
        return
    try:
        if len(json.dumps(res, default=str)) <= TAILLE_MAX_RESULTAT:
            _resultats.set(cle, res, {"ttl": TTL_RESULTAT_S, "tags": ["estimation"], "name": "estimation"})
    except Exception as e:
        log.warning("cache résultats non écrit : %s", e)


@app.post("/api/estimation")
def estimation(corps: EstimationIn) -> dict:
    cle = _cle_resultat(corps)
    deja = _lire_resultat(cle)
    if deja is not None:
        return deja
    res, complet = _estimation(corps)
    if complet:
        _ecrire_resultat(cle, res)
    return res


def _estimation(corps: EstimationIn) -> tuple[dict, bool]:
    # La Carte des loyers (≈ 10 s au premier appel) se télécharge pendant le chargement du secteur.
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut_loyers = ex.submit(_tables_loyers)
        z, b, est = _calcul(corps)
        with contextlib.suppress(Exception):  # l'erreur est reportée dans le bloc « location »
            fut_loyers.result()
    a = corps.adresse

    tdc = tendances(z.ventes, a.lat, a.lon, z.index.table)
    h = historique(z, b.type_local)
    h = h.filter(pl.col("ventes") >= 5) if len(h) else h
    bt = z.bt
    res = _propre({
        "adresse": a.label,
        "estimation": {
            "prix": est.prix,
            "prix_bas": est.prix_bas,
            "prix_haut": est.prix_haut,
            "prix_m2": est.ppm2,
            "methode": est.methode,
            "confiance": est.confiance,
            "confiance_label": est.confiance_label,
            "n_comparables": est.n_comparables,
            "rayon_m": est.rayon_m,
            "date_ref": est.date_ref,
            "trimestre_ref": f"T{z.index.q_ref % 4 + 1} {z.index.q_ref // 4}",
            "prix_comparables": est.prix_comparables,
            "prix_gbm": est.prix_gbm,
            "effet_dpe": est.effet_dpe,
            "alertes": est.alertes,
            "contributions": [
                {"variable": k, "effet": math.exp(v) - 1}
                for k, v in est.contributions.items()
                if abs(math.exp(v) - 1) >= 0.002
            ],
        },
        "comparables": _lignes(est.comparables.drop("carreau_h3") if "carreau_h3" in est.comparables.columns else est.comparables),
        "location": _bloc_loyer(corps, z, est),
        "tendances": {
            "perimetre": tdc.perimetre,
            "date_ref": tdc.date_ref,
            "par_type": _lignes(tdc.par_type),
            "indice": _lignes(tdc.indice),
            "dpe": tdc.dpe,
            "volumes": _lignes(tdc.volumes),
            "historique": _lignes(h),
        },
        "fiabilite": {
            "cutoff": bt.cutoff if bt is not None else None,
            "motif": bt.motif if bt is not None else None,
            "tableau": _lignes(bt.tableau) if bt is not None else [],
            "taux_dpe": _lignes(z.taux_dpe),
        },
        "secteur": {
            "communes": z.communes,
            "annees": z.annees,
            "ventes_retenues": z.stats.get("ventes_retenues"),
            "mutations_vente": z.stats.get("mutations_vente"),
            "couverture_dpe_m": z.couverture_dpe_m,
        },
    })
    # résultat gardé seulement s'il est complet (DPE chargés, loyers disponibles)
    return res, z.dpe_ok and "erreur" not in res.get("location", {})


# ---------------------------------------------------------------- carte
def _couleur(t: float) -> str:
    """Bleu (bon marché) -> jaune -> rouge (cher), comme la version Streamlit."""
    t = min(max(t, 0.0), 1.0)
    r = int(40 + 215 * t)
    g = int(120 + 100 * (1 - abs(2 * t - 1)))
    b = int(220 * (1 - t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _bornes(valeurs: pl.Series) -> tuple[float, float]:
    return float(valeurs.quantile(0.05) or 0), float(valeurs.quantile(0.95) or 0)


@app.post("/api/carte")
def carte(corps: CarteIn) -> dict:
    z, b, est = _calcul(corps)
    a = corps.adresse
    type_carte = None if corps.tous_types else b.type_local

    if corps.mode == "points":
        tx = transactions_autour(z.ventes, a.lat, a.lon, corps.rayon_m, corps.mois, type_carte, est.ids_comparables)
        if tx.is_empty():
            return {"mode": "points", "ventes": [], "bornes": None, "prix_m2_estime": est.ppm2}
        lo, hi = _bornes(tx["prix_m2_actualise"])
        tx = tx.drop("id_mutation", strict=False).with_columns(
            pl.col("voie").fill_null("").str.to_titlecase(),
            pl.col("pieces").cast(pl.Int64, strict=False),
        )
        ventes = _lignes(tx)
        for v in ventes:
            v["couleur"] = _couleur(((v["prix_m2_actualise"] or lo) - lo) / max(hi - lo, 1.0))
        return {"mode": "points", "ventes": ventes, "bornes": [lo, hi], "prix_m2_estime": est.ppm2}

    agg = ventes_autour(z.ventes, a.lat, a.lon, corps.rayon_m, corps.mois, type_carte)
    if agg.is_empty():
        return {"mode": "carreaux", "geojson": {"type": "FeatureCollection", "features": []}, "bornes": None}
    lo, hi = _bornes(agg["prix_m2"])
    comp_cells = set(est.comparables["carreau_h3"].to_list()) if "carreau_h3" in est.comparables.columns else set()
    features = []
    for r in agg.iter_rows(named=True):
        anneau = [[lon, lat] for lat, lon in h3.cell_to_boundary(r["carreau_h3"])]
        anneau.append(anneau[0])
        props = _propre({k: v for k, v in r.items() if k != "carreau_h3"})
        props["couleur"] = _couleur((r["prix_m2"] - lo) / max(hi - lo, 1.0))
        props["comparable"] = r["carreau_h3"] in comp_cells
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [anneau]}, "properties": props})
    return {"mode": "carreaux", "geojson": {"type": "FeatureCollection", "features": features}, "bornes": [lo, hi]}
