from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from estimateur_dvf.cleaning.dvf import nettoyer, regrouper_mutations
from estimateur_dvf.config import MatchingParams
from estimateur_dvf.evaluation.backtest import backtest, metriques
from estimateur_dvf.features.build import FEATURES, VoisinageRef, construire
from estimateur_dvf.ingestion.dpe import categorie_energie
from estimateur_dvf.ingestion.dvf import COLONNES
from estimateur_dvf.matching.dvf_dpe import rapprocher
from estimateur_dvf.models import comparables
from estimateur_dvf.models.intervals import marge_conforme, poids_quantile
from estimateur_dvf.models.price_index import PriceIndex


def _raw(rows: list[dict]) -> pl.DataFrame:
    base = {k: None for k in COLONNES}
    return pl.DataFrame([{**base, **r} for r in rows], schema=COLONNES)


def test_regroupement_mutations() -> None:
    raw = _raw(
        [
            # 1 maison sur 2 parcelles + dépendance -> gardée, terrain sommé
            dict(id_mutation="A", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=300000,
                 id_parcelle="P1", type_local="Maison", surface_reelle_bati=100, nombre_pieces_principales=5,
                 code_nature_culture="S", surface_terrain=500, latitude=48.0, longitude=-1.0, code_commune="35238"),
            dict(id_mutation="A", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=300000,
                 id_parcelle="P2", code_nature_culture="J", surface_terrain=200, code_commune="35238"),
            dict(id_mutation="A", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=300000,
                 id_parcelle="P1", type_local="Dépendance", code_commune="35238"),
            # vente en bloc de 2 appartements -> exclue
            dict(id_mutation="B", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=400000,
                 id_parcelle="P3", type_local="Appartement", surface_reelle_bati=40, nombre_pieces_principales=2,
                 latitude=48.0, longitude=-1.0, code_commune="35238"),
            dict(id_mutation="B", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=400000,
                 id_parcelle="P3", type_local="Appartement", surface_reelle_bati=55, nombre_pieces_principales=3,
                 latitude=48.0, longitude=-1.0, code_commune="35238"),
            # pas une vente
            dict(id_mutation="C", date_mutation="2024-03-01", nature_mutation="Echange", valeur_fonciere=1,
                 type_local="Maison", surface_reelle_bati=90, latitude=48.0, longitude=-1.0, code_commune="35238"),
        ]
    )
    v = regrouper_mutations(raw)
    assert v["id_mutation"].to_list() == ["A"]
    r = v.row(0, named=True)
    assert r["terrain"] == 700 and r["a_dependance"] is True and r["ppm2"] == 3000


def synth(n: int = 2500, seed: int = 0) -> pl.DataFrame:
    """Marché synthétique : gradient spatial + tendance + effet DPE."""
    rng = np.random.default_rng(seed)
    lat = 48.11 + rng.normal(0, 0.01, n)
    lon = -1.68 + rng.normal(0, 0.015, n)
    t = rng.integers(0, 4 * 365, n)
    d = [date(2021, 1, 1) + timedelta(days=int(x)) for x in t]
    is_m = rng.random(n) < 0.3
    surf = np.where(is_m, rng.normal(110, 25, n), rng.normal(60, 20, n)).clip(15, 300)
    dpe = rng.choice(list("ABCDEFG"), n)
    eff = {"A": 0.08, "B": 0.05, "C": 0.03, "D": 0, "E": -0.03, "F": -0.07, "G": -0.1}
    lp = (
        np.log(3500) + 8 * (lat - 48.11) + 0.03 * t / 365 + np.array([eff[x] for x in dpe])
        - 0.1 * np.log(surf / 60) + rng.normal(0, 0.12, n)
    )
    ppm2 = np.exp(lp)
    return pl.DataFrame(
        {
            "id_mutation": [f"m{i}" for i in range(n)],
            "date": d,
            "prix": ppm2 * surf,
            "type_local": np.where(is_m, "Maison", "Appartement"),
            "surface": surf,
            "pieces": np.maximum(1, np.round(surf / 22)),
            "terrain": np.where(is_m, 400.0, np.nan),
            "a_dependance": rng.random(n) < 0.3,
            "code_commune": "35238",
            "nom_commune": "X",
            "voie": "V",
            "lat": lat,
            "lon": lon,
            "ppm2": ppm2,
            "etiquette_dpe": dpe,
            "energie_chauffage": rng.choice(["Gaz", "Électricité", None], n),
            "type_installation_chauffage": None,
            "periode_construction": None,
            "numero_dpe": [f"d{i}" for i in range(n)],
        }
    ).sort("date")


def test_indice_et_comparables() -> None:
    v = synth()
    idx = PriceIndex.fit(v)
    s = idx.serie()
    assert s["indice"].to_list()[-1] == pytest.approx(100)
    # la tendance (+3 %/an) se retrouve dans l'indice (début < fin)
    app = s.filter(pl.col("type_local") == "Appartement")["indice"].to_numpy()
    assert app[0] < 95
    va = idx.actualiser(v)
    r = comparables.estimer(va, 48.11, -1.68, "Appartement", 60, v["date"].max())
    assert r.ok and r.n >= 10 and r.rayon_m is not None
    assert 3000 < r.ppm2 < 4300 and r.ppm2_bas <= r.ppm2 <= r.ppm2_haut


def test_marche_local_sans_fuite() -> None:
    v = PriceIndex.fit(synth(400)).actualiser(synth(400))
    ref = VoisinageRef.from_ventes(v)
    X = construire(v, ref, k=10)
    j = FEATURES.index("marche_local")
    # la toute première vente n'a aucun passé -> NaN (pas de fuite du futur)
    assert np.isnan(X[0, j])
    assert np.isfinite(X[-1, j])


def test_backtest_et_decision() -> None:
    bt = backtest(synth(3000))
    assert bt is not None
    tab = {(r["segment"], r["methode"]): r for r in bt.tableau.iter_rows(named=True)}
    assert ("Ensemble", "LightGBM") in tab
    assert tab[("Ensemble", "Comparables")]["MdAPE"] < 25
    assert 60 < tab[("Ensemble", "LightGBM")]["couverture_80"] <= 100


def test_rapprochement() -> None:
    ventes = pl.DataFrame(
        {"lat": [48.0, 48.0], "lon": [-1.0, -1.0], "type_local": ["Appartement", "Appartement"],
         "surface": [50.0, 80.0], "date": [date(2023, 6, 1), date(2023, 6, 1)]}
    )
    dpe = pl.DataFrame(
        {"lat": [48.0001, 48.0001, 48.01], "lon": [-1.0, -1.0, -1.0],
         "type_batiment": ["appartement", "appartement", "appartement"], "surface_dpe": [52.0, 30.0, 80.0],
         "date_dpe": [date(2023, 1, 1), date(2023, 1, 1), date(2023, 1, 1)],
         "etiquette_dpe": ["C", "F", "A"], "energie_chauffage": ["Gaz"] * 3,
         "type_installation_chauffage": ["collectif"] * 3, "periode_construction": ["1948-1974"] * 3,
         "numero_dpe": ["x", "y", "z"]}
    )
    m = rapprocher(ventes, dpe, MatchingParams())
    # 50 m² -> DPE 52 m² à 11 m ; 80 m² -> seul candidat proche fait 30 m² : pas de match (le 80 m² est à 1 km)
    assert m["numero_dpe"].to_list() == ["x", None]


def test_intervalles_et_metriques() -> None:
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert poids_quantile(v, np.ones(4), 0.5) == pytest.approx(2.5)
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 5000)
    m = marge_conforme(y, np.full(5000, -0.5), np.full(5000, 0.5), alpha=0.2)
    assert np.mean((y >= -0.5 - m) & (y <= 0.5 + m)) == pytest.approx(0.8, abs=0.02)
    mt = metriques(np.array([100.0, 100.0]), np.array([105.0, 130.0]))
    assert mt["pct_10"] == 50 and mt["MdAPE"] == pytest.approx(17.5)


def test_categorie_energie() -> None:
    assert categorie_energie("Électricité", "PAC air/eau installée après 2015") == "Pompe à chaleur"
    assert categorie_energie("Électricité", "Convecteur électrique NFC") == "Électricité"
    assert categorie_energie("Gaz naturel", "Chaudière gaz à condensation") == "Gaz"
    assert categorie_energie("Fioul domestique", None) == "Fioul"
    assert categorie_energie("Réseau de Chauffage urbain", None) == "Réseau de chaleur"


def test_nettoyer_outliers() -> None:
    rows = []
    for i in range(40):
        rows.append(dict(id_mutation=f"m{i}", date_mutation="2024-01-01", nature_mutation="Vente",
                         valeur_fonciere=200000 + 1000 * i, type_local="Appartement", surface_reelle_bati=60,
                         nombre_pieces_principales=3, latitude=48.0, longitude=-1.0, code_commune="1"))
    rows.append(dict(id_mutation="x", date_mutation="2024-01-01", nature_mutation="Vente", valeur_fonciere=1_500_000,
                     type_local="Appartement", surface_reelle_bati=60, nombre_pieces_principales=3,
                     latitude=48.0, longitude=-1.0, code_commune="1"))
    v = nettoyer(_raw(rows))
    assert "x" not in v["id_mutation"].to_list() and len(v) >= 38


def test_ventes_autour_et_tendances() -> None:
    from estimateur_dvf.analyse import tendances, ventes_autour

    v = synth(3000)
    idx = PriceIndex.fit(v)
    va = idx.actualiser(v)
    a = ventes_autour(va, 48.11, -1.68, 1_000, 24)
    assert a["ventes"].sum() > 50 and {"carreau_h3", "prix_m2", "maisons"} <= set(a.columns)
    # aucune coordonnée individuelle n'est exposée
    assert "lat" not in a.columns and "lon" not in a.columns
    t = tendances(va, 48.11, -1.68, idx.table)
    ens = t.par_type.filter(pl.col("type") == "Ensemble").row(0, named=True)
    assert ens["ventes_12m"] > 0 and ens["evol_prix_m2"] is not None
    app = t.indice.filter(pl.col("type") == "Appartement").row(0, named=True)
    assert 0 < app["evol_3ans"] < 0.2  # tendance synthétique ≈ +3 %/an
    assert t.dpe is not None and 0.2 < t.dpe["part_fg"] < 0.35


def test_transactions_autour() -> None:
    from estimateur_dvf.analyse import transactions_autour

    v = PriceIndex.fit(synth(2000)).actualiser(synth(2000))
    tx = transactions_autour(v, 48.11, -1.68, 500, 24, "Appartement", ids_comparables=["m5"], max_n=200)
    assert 0 < len(tx) <= 200 and set(tx["type"].unique()) == {"Appartement"}
    assert tx["distance_m"].max() <= 500
    assert {"prix", "prix_m2_actualise", "comparable", "ventes_meme_lieu", "voie"} <= set(tx.columns)
    assert tx["date"].is_sorted(descending=True)


def test_estimer_loyer() -> None:
    from estimateur_dvf.loyers import estimer_loyer, lire_table

    csv = (
        '"id_zone";"INSEE_C";"LIBGEO";"EPCI";"DEP";"REG";"loypredm2";"lwr.IPm2";"upr.IPm2";"TYPPRED";"nbobs_com";"nbobs_mail";"R2_adj"\n'
        '"1";"35238";"Rennes";"1";"35";"53";15,0;12,0;19,0;"commune";5000;5000;0,8\n'
    ).encode("cp1252")
    base = lire_table(csv)
    assert base["loyer_m2"][0] == 15.0
    tables = pl.concat(
        [
            base.with_columns(pl.lit("app").alias("segment")),
            base.with_columns(pl.lit(17.0).alias("loyer_m2"), pl.lit("app12").alias("segment")),
            base.with_columns(pl.lit(14.0).alias("loyer_m2"), pl.lit("app3").alias("segment")),
            base.with_columns(pl.lit(11.0).alias("loyer_m2"), pl.lit("mai").alias("segment")),
        ]
    )
    e = estimer_loyer(tables, 2025, "35238", "Appartement", 72, 3)
    assert e is not None and e.segment == "app3"
    assert e.loyer == pytest.approx(14.0 * 72)  # surface = surface de référence : pas d'ajustement
    assert -0.6 <= e.elasticite < 0
    petit = estimer_loyer(tables, 2025, "35238", "Appartement", 25, 1)
    assert petit is not None and petit.segment == "app12" and petit.loyer_m2 > 17.0
    m = estimer_loyer(tables, 2025, "35238", "Maison", 92, 4)
    assert m is not None and m.loyer == pytest.approx(11.0 * 92) and m.fiabilite == "Bonne"
    assert m.rendement_brut(300_000) == pytest.approx(12 * 11.0 * 92 / 300_000)
    assert estimer_loyer(tables, 2025, "99999", "Maison", 92, 4) is None


def test_distance_station_respecte_ouverture() -> None:
    from estimateur_dvf.transport import DIST_MAX_M, Stations, distance_station

    st = Stations(
        lat=np.array([48.1100, 48.1300]),
        lon=np.array([-1.6800, -1.6800]),
        # la station proche n'ouvre qu'en 2022, la lointaine (~2,2 km) est ancienne
        ouverture=np.array(["2022-09-20", "NaT"], dtype="datetime64[D]"),
    )
    lat = np.array([48.1101, 48.1101, 48.2000])
    lon = np.array([-1.6800, -1.6800, -1.6800])
    dates = np.array(["2021-06-01", "2023-06-01", "2023-06-01"], dtype="datetime64[D]")
    d = distance_station(lat, lon, dates, stations=st)
    assert 2_100 < d[0] < 2_300  # avant ouverture : seule la station ancienne compte
    assert d[1] < 20  # après ouverture : la station voisine
    assert d[2] == DIST_MAX_M  # loin de tout : valeur plafonnée


def test_variable_transport_neutralisable() -> None:
    v = PriceIndex.fit(synth(200)).actualiser(synth(200))
    ref = VoisinageRef.from_ventes(v)
    X = construire(v, ref, k=10, transport=False)
    assert X.shape[1] == len(FEATURES)
    assert np.isnan(X[:, FEATURES.index("dist_transport")]).all()
