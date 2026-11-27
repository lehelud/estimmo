"""Indice de prix local : médiane trimestrielle du prix/m² par type, lissée.

Sert à ramener chaque vente passée à la date de référence (dernier trimestre connu).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl


def trimestre(d: pl.Expr) -> pl.Expr:
    return d.dt.year() * 4 + (d.dt.month() - 1) // 3


@dataclass
class PriceIndex:
    """Indice log(prix/m²) par (type, trimestre). `niveau` est en log, normalisé à 0 au dernier trimestre."""

    table: pl.DataFrame  # type_local, q, log_idx
    q_ref: int

    @classmethod
    def fit(cls, ventes: pl.DataFrame, min_par_trimestre: int = 12) -> PriceIndex:
        v = ventes.with_columns(trimestre(pl.col("date")).alias("q"), pl.col("ppm2").log().alias("lp"))
        q_min, q_max = int(v["q"].min()), int(v["q"].max())  # type: ignore[arg-type]
        all_q = np.arange(q_min, q_max + 1)
        global_med = (
            v.group_by("q").agg(pl.col("lp").median().alias("m"), pl.len().alias("n")).sort("q")
        )
        rows = []
        for t in ("Maison", "Appartement"):
            g = (
                v.filter(pl.col("type_local") == t)
                .group_by("q")
                .agg(pl.col("lp").median().alias("m"), pl.len().alias("n"))
            )
            src = g if g["n"].sum() >= min_par_trimestre * 4 else global_med
            s = dict(zip(src["q"].to_list(), zip(src["m"].to_list(), src["n"].to_list(), strict=True), strict=True))
            raw = np.array([s.get(q, (np.nan, 0))[0] if s.get(q, (0, 0))[1] >= min_par_trimestre // 2 else np.nan for q in all_q])
            if np.all(np.isnan(raw)):
                raw = np.zeros(len(all_q))
            ok = ~np.isnan(raw)
            raw = np.interp(all_q, all_q[ok], raw[ok])
            # lissage : moyenne mobile centrée sur 3 trimestres (bord : demi-fenêtre)
            sm = np.array([raw[max(0, i - 1) : i + 2].mean() for i in range(len(raw))])
            sm = sm - sm[-1]
            rows += [{"type_local": t, "q": int(q), "log_idx": float(x)} for q, x in zip(all_q, sm, strict=True)]
        return cls(pl.DataFrame(rows), q_max)

    def actualiser(self, ventes: pl.DataFrame) -> pl.DataFrame:
        """Ajoute `ppm2_idx` : prix/m² ramené au dernier trimestre de l'indice."""
        v = ventes.with_columns(trimestre(pl.col("date")).clip(upper_bound=self.q_ref).alias("q"))
        q0 = int(self.table["q"].min())  # type: ignore[arg-type]
        v = v.with_columns(pl.col("q").clip(lower_bound=q0))
        v = v.join(self.table, on=["type_local", "q"], how="left").with_columns(
            (pl.col("ppm2") * (-pl.col("log_idx").fill_null(0)).exp()).alias("ppm2_idx")
        )
        return v.drop("q", "log_idx")

    def serie(self) -> pl.DataFrame:
        """Série lisible (date de début de trimestre, indice base 100 au dernier trimestre)."""
        return self.table.with_columns(
            pl.struct("q")
            .map_elements(lambda s: date(s["q"] // 4, 3 * (s["q"] % 4) + 1, 1), return_dtype=pl.Date)
            .alias("trimestre"),
            (pl.col("log_idx").exp() * 100).alias("indice"),
        )

    @property
    def date_ref(self) -> date:
        return date(self.q_ref // 4, 3 * (self.q_ref % 4) + 1, 1)
