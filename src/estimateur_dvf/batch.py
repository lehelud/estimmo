"""Pipeline batch (spécification §5, phases 0 à 3) sur un département.

    python -m estimateur_dvf.batch --dep 35 --out data

Télécharge DVF (parquet partitionné), nettoie, mesure la validation temporelle
comparables vs LightGBM (sans DPE : le rapprochement DPE à l'échelle d'un
département passe par l'export complet ADEME ou la BDNB) et écrit les métriques.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from estimateur_dvf.cleaning.dvf import nettoyer, statistiques
from estimateur_dvf.evaluation.backtest import backtest
from estimateur_dvf.ingestion import dvf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dep", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--annees", type=int, default=5)
    ap.add_argument("--max-test", type=int, default=3000)
    a = ap.parse_args()
    out = Path(a.out)
    annees = dvf.annees_disponibles()[-a.annees :]
    paths = dvf.telecharger_departement(a.dep, annees, out / "raw")
    raw = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
    ventes = nettoyer(raw)
    clean_path = out / "clean" / f"departement={a.dep}.parquet"
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    ventes.write_parquet(clean_path)
    bt = backtest(ventes, max_test=a.max_test)
    report = {"departement": a.dep, "annees": annees, "stats": statistiques(raw, ventes)}
    if bt is not None:
        report |= {"cutoff": str(bt.cutoff), "decision": bt.motif, "metriques": bt.tableau.to_dicts()}
    (out / f"rapport_{a.dep}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
