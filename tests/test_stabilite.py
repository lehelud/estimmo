"""Stabilité de l'estimation : choix de méthode progressif, relances DPE, cache des résultats."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import polars as pl
import pytest

from estimateur_dvf.evaluation.backtest import poids_gbm
from estimateur_dvf.ingestion import dpe as dpe_api


def test_poids_gbm_progressif_et_continu() -> None:
    assert poids_gbm(None, True, 0.5, 1.5) == 0.0
    assert poids_gbm(3.0, False, 0.5, 1.5) == 0.0  # gain instable : comparables
    assert poids_gbm(0.2, True, 0.5, 1.5) == 0.0
    assert poids_gbm(1.0, True, 0.5, 1.5) == pytest.approx(0.5)  # ancien seuil = moitié-moitié
    assert poids_gbm(2.0, True, 0.5, 1.5) == 1.0
    # plus de saut : un gain de 0,99 ou 1,01 pt donne presque le même poids
    assert abs(poids_gbm(1.01, True, 0.5, 1.5) - poids_gbm(0.99, True, 0.5, 1.5)) < 0.05


def test_dpe_relance_apres_erreur_passagere(monkeypatch: pytest.MonkeyPatch) -> None:
    appels = {"n": 0}

    def reponse(req: httpx.Request) -> httpx.Response:
        appels["n"] += 1
        if appels["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"results": [{"x": 1}]})

    vrai_client = httpx.Client
    monkeypatch.setattr(dpe_api.httpx, "Client", lambda **kw: vrai_client(transport=httpx.MockTransport(reponse), **kw))
    monkeypatch.setattr(dpe_api.time, "sleep", lambda s: None)
    assert dpe_api._get({}) == [{"x": 1}]
    assert appels["n"] == 3


def test_dpe_erreur_definitive_non_relancee(monkeypatch: pytest.MonkeyPatch) -> None:
    appels = {"n": 0}

    def reponse(req: httpx.Request) -> httpx.Response:
        appels["n"] += 1
        return httpx.Response(400)

    vrai_client = httpx.Client
    monkeypatch.setattr(dpe_api.httpx, "Client", lambda **kw: vrai_client(transport=httpx.MockTransport(reponse), **kw))
    with pytest.raises(httpx.HTTPStatusError):
        dpe_api._get({})
    assert appels["n"] == 1


def test_meme_demande_meme_resultat(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
    import index  # type: ignore[import-not-found]
    from fastapi.testclient import TestClient

    calculs = {"n": 0}

    def faux_calcul(corps: object) -> tuple[dict, bool]:
        calculs["n"] += 1
        return {"estimation": {"prix": 300_000 + calculs["n"]}}, True

    monkeypatch.setattr(index, "_estimation", faux_calcul)
    corps = {
        "adresse": {"label": "test", "lat": 48.09, "lon": -1.70, "code_insee": "35281", "code_departement": "35"},
        "bien": {"type_local": "Appartement", "surface": 92, "pieces": 4},
    }
    c = TestClient(index.app)
    r1 = c.post("/api/estimation", json=corps).json()
    r2 = c.post("/api/estimation", json=corps).json()
    assert r1 == r2 and calculs["n"] == 1
    corps["bien"]["surface"] = 93
    c.post("/api/estimation", json=corps)
    assert calculs["n"] == 2  # autre bien : nouveau calcul


def _zone_synthetique():  # type: ignore[no-untyped-def]
    import numpy as np

    from estimateur_dvf.config import SETTINGS
    from estimateur_dvf.evaluation.backtest import backtest
    from estimateur_dvf.features.build import VoisinageRef, construire
    from estimateur_dvf.models.gbm import GBMQuantile
    from estimateur_dvf.models.price_index import PriceIndex
    from estimateur_dvf.pipeline import Zone
    sys.path.insert(0, str(Path(__file__).parent))
    from test_core import synth  # type: ignore[import-not-found]

    v = synth(2500)
    bt = backtest(v)
    idx = PriceIndex.fit(v)
    v = idx.actualiser(v)
    ref = VoisinageRef.from_ventes(v)
    gbm = GBMQuantile(SETTINGS.gbm).fit(construire(v, ref, SETTINGS.gbm.k_voisins), np.log(v["ppm2"].to_numpy()))
    return Zone(48.11, -1.68, ["35238"], v, idx, ref, {}, pl.DataFrame(), 3000.0, bt, gbm, [2021])


def test_estimation_continue_autour_du_seuil() -> None:
    from dataclasses import replace

    from estimateur_dvf.pipeline import Bien, estimer_bien

    z = _zone_synthetique()
    b = Bien(lat=48.111, lon=-1.681, type_local="Appartement", surface=92, pieces=4, etiquette_dpe="C")
    prix = {}
    for g in (0.0, 0.99, 1.01, 3.0):
        z.bt = replace(z.bt, gain_pt=g, gain_stable=True)
        prix[g] = estimer_bien(z, b)
    assert prix[0.0].methode == "Comparables" and prix[3.0].methode == "LightGBM"
    assert prix[3.0].prix == pytest.approx(prix[3.0].prix_gbm)
    assert prix[0.99].methode.startswith("Mixte")
    # de part et d'autre de l'ancien seuil (+1 pt), l'écart est désormais négligeable
    assert abs(prix[1.01].prix / prix[0.99].prix - 1) < 0.01
    assert prix[0.99].prix_bas <= prix[0.99].prix <= prix[0.99].prix_haut


def test_alerte_si_dpe_absents() -> None:
    from estimateur_dvf.pipeline import Bien, estimer_bien

    z = _zone_synthetique()
    z.dpe_ok = False
    b = Bien(lat=48.111, lon=-1.681, type_local="Appartement", surface=92, pieces=4)
    assert any("DPE" in a for a in estimer_bien(z, b).alertes)
