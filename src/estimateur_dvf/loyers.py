"""Estimation du loyer à partir de la « Carte des loyers » (ministère du Logement, data.gouv.fr).

Source : indicateurs de loyers d'annonce par commune (leboncoin + SeLoger), charges comprises,
logements NON meublés, pour un bien de référence mis en location au 3e trimestre du millésime.
Quatre tables : appartements (tous), appartements T1-T2, appartements T3 et plus, maisons.

L'indicateur est donné pour une surface de référence (52, 37, 72 ou 92 m²). Le loyer au m²
baisse quand la surface augmente : on ajuste à la surface du bien avec une élasticité déduite
localement de l'écart entre l'indicateur T1-T2 (37 m²) et l'indicateur T3+ (72 m²) de la commune.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import httpx
import numpy as np
import polars as pl

from estimateur_dvf.config import HTTP_TIMEOUT, USER_AGENT

DATASET_SEARCH = "https://www.data.gouv.fr/api/1/datasets/"
SLUG_PREFIX = "carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-"

# Repli si l'API data.gouv est indisponible (millésime 2025, publié en décembre 2025)
URLS_2025 = {
    "app": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2025/20251211-145010/pred-app-mef-dhup.csv",
    "app12": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2025/20251211-144934/pred-app12-mef-dhup.csv",
    "app3": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2025/20251211-144951/pred-app3-mef-dhup.csv",
    "mai": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2025/20251211-145039/pred-mai-mef-dhup.csv",
}

# Biens de référence de la Carte des loyers (guide d'utilisation)
SURFACE_REF = {"app": 52.0, "app12": 37.0, "app3": 72.0, "mai": 92.0}
LIBELLE = {
    "app": "Appartement (toutes tailles)",
    "app12": "Appartement T1-T2",
    "app3": "Appartement T3 et plus",
    "mai": "Maison",
}
ELASTICITE_DEFAUT = -0.25  # si la commune n'a pas les deux indicateurs T1-T2 / T3+
ELASTICITE_BORNES = (-0.6, 0.0)


def _client() -> httpx.Client:
    return httpx.Client(timeout=HTTP_TIMEOUT * 2, headers={"User-Agent": USER_AGENT}, follow_redirects=True)


def _cle(nom: str, url: str) -> str | None:
    s = (nom + " " + url).lower()
    if "app12" in s or "1 ou 2" in s:
        return "app12"
    if "app3" in s or "3 pi" in s:
        return "app3"
    if "pred-mai" in s or "maison" in s:
        return "mai"
    if "pred-app" in s or "appartement" in s:
        return "app"
    return None


def dernier_millesime() -> tuple[int, dict[str, str]]:
    """Cherche sur data.gouv le millésime le plus récent et l'URL de ses 4 tables CSV."""
    try:
        with _client() as c:
            r = c.get(DATASET_SEARCH, params={"q": "carte des loyers indicateurs de loyers d'annonce", "page_size": 20})
            r.raise_for_status()
            best: tuple[int, dict[str, str]] | None = None
            for d in r.json().get("data", []):
                m = re.fullmatch(SLUG_PREFIX + r"(\d{4})", d.get("slug", ""))
                if not m:
                    continue
                urls = {}
                for res in d.get("resources", []):
                    if (res.get("format") or "").lower() != "csv":
                        continue
                    k = _cle(res.get("title", ""), res.get("url", ""))
                    if k:
                        urls[k] = res["url"]
                annee = int(m.group(1))
                if len(urls) == 4 and (best is None or annee > best[0]):
                    best = (annee, urls)
            if best:
                return best
    except Exception:
        pass
    return 2025, dict(URLS_2025)


SCHEMA = {
    "INSEE_C": pl.Utf8,
    "LIBGEO": pl.Utf8,
    "DEP": pl.Utf8,
    "loypredm2": pl.Float64,
    "lwr.IPm2": pl.Float64,
    "upr.IPm2": pl.Float64,
    "TYPPRED": pl.Utf8,
    "nbobs_com": pl.Float64,
    "nbobs_mail": pl.Float64,
    "R2_adj": pl.Float64,
}


def lire_table(raw: bytes) -> pl.DataFrame:
    """Les CSV sont en Windows-1252, séparateur ';', décimale ','."""
    txt = raw.decode("cp1252", errors="replace")
    df = pl.read_csv(io.StringIO(txt), separator=";", infer_schema_length=0)
    out = df.select(
        [
            pl.col(c).str.replace(",", ".").cast(t, strict=False) if t == pl.Float64 else pl.col(c).cast(t)
            for c, t in SCHEMA.items()
            if c in df.columns
        ]
    )
    return out.rename({"lwr.IPm2": "bas_m2", "upr.IPm2": "haut_m2", "loypredm2": "loyer_m2"})


def telecharger_tables() -> tuple[int, pl.DataFrame]:
    """Les 4 tables empilées, avec une colonne `segment` (app, app12, app3, mai)."""
    annee, urls = dernier_millesime()
    frames = []
    with _client() as c:
        for k, u in urls.items():
            r = c.get(u)
            r.raise_for_status()
            frames.append(lire_table(r.content).with_columns(pl.lit(k).alias("segment")))
    return annee, pl.concat(frames, how="vertical_relaxed")


@dataclass
class EstimationLoyer:
    millesime: int
    segment: str
    loyer_m2_ref: float
    surface_ref: float
    elasticite: float
    elasticite_source: str
    loyer_m2: float
    loyer: float
    loyer_bas: float
    loyer_haut: float
    niveau: str  # commune / epci / maille
    nb_obs_commune: int
    r2: float
    fiabilite: str
    alertes: list[str]
    table_commune: pl.DataFrame

    def rendement_brut(self, prix: float) -> float:
        return 12 * self.loyer / prix


def _fiabilite(r2: float, nbobs: float, bas: float, haut: float, loyer: float) -> tuple[str, list[str]]:
    al = []
    if r2 < 0.5:
        al.append(f"Modèle peu ajusté dans ce secteur (R² = {r2:.2f} < 0,5).")
    if nbobs < 30:
        al.append(f"Peu d'annonces dans la commune ({int(nbobs)} < 30) : indicateur calculé sur un groupe de communes.")
    largeur = (haut - bas) / loyer
    if largeur > 1.0:
        al.append("Intervalle de prédiction très large.")
    niveau = "Faible" if len(al) >= 2 else ("Moyenne" if al else "Bonne")
    return niveau, al


def estimer_loyer(
    tables: pl.DataFrame,
    millesime: int,
    code_insee: str,
    type_local: str,
    surface: float,
    pieces: int,
) -> EstimationLoyer | None:
    t = tables.filter(pl.col("INSEE_C") == code_insee)
    if t.is_empty():
        return None
    rows = {r["segment"]: r for r in t.iter_rows(named=True) if r["loyer_m2"] is not None}
    if type_local == "Maison":
        seg = "mai"
    else:
        seg = "app12" if pieces <= 2 else "app3"
        if seg not in rows:
            seg = "app"
    if seg not in rows:
        return None
    r = rows[seg]

    # élasticité du loyer au m² à la surface, déduite de T1-T2 (37 m²) vs T3+ (72 m²) dans la commune
    if "app12" in rows and "app3" in rows and rows["app12"]["loyer_m2"] and rows["app3"]["loyer_m2"]:
        e = float(np.log(rows["app3"]["loyer_m2"] / rows["app12"]["loyer_m2"]) / np.log(72 / 37))
        src = "écart local entre loyers T1-T2 et T3+ de la commune"
    else:
        e, src = ELASTICITE_DEFAUT, "valeur par défaut (indicateurs T1-T2 / T3+ absents)"
    e = float(np.clip(e, *ELASTICITE_BORNES))

    s_ref = SURFACE_REF[seg]
    ratio = float(np.clip(surface / s_ref, 0.4, 2.5))  # pas d'extrapolation extrême
    k = ratio**e
    loyer_m2 = r["loyer_m2"] * k
    loyer = loyer_m2 * surface
    bas = r["bas_m2"] * k * surface
    haut = r["haut_m2"] * k * surface
    niveau_fiab, alertes = _fiabilite(r["R2_adj"] or 0, r["nbobs_com"] or 0, bas, haut, loyer)
    if surface / s_ref > 2.5 or surface / s_ref < 0.4:
        alertes.append(
            f"Surface très éloignée du bien de référence ({s_ref:.0f} m²) : l'ajustement est plafonné, "
            "l'estimation est moins fiable."
        )

    table = (
        t.with_columns(
            pl.col("segment").replace_strict(LIBELLE, default=None).alias("Type de bien"),
            pl.col("segment").replace_strict(SURFACE_REF, default=None).alias("Surface de référence (m²)"),
        )
        .select(
            "Type de bien", "Surface de référence (m²)", "loyer_m2", "bas_m2", "haut_m2", "TYPPRED", "nbobs_com", "R2_adj"
        )
        .sort("Surface de référence (m²)")
    )
    return EstimationLoyer(
        millesime=millesime,
        segment=seg,
        loyer_m2_ref=r["loyer_m2"],
        surface_ref=s_ref,
        elasticite=e,
        elasticite_source=src,
        loyer_m2=loyer_m2,
        loyer=loyer,
        loyer_bas=bas,
        loyer_haut=haut,
        niveau=r["TYPPRED"] or "?",
        nb_obs_commune=int(r["nbobs_com"] or 0),
        r2=float(r["R2_adj"] or 0),
        fiabilite=niveau_fiab,
        alertes=alertes,
        table_commune=table,
    )


def loyers_voisins(tables: pl.DataFrame, codes_insee: list[str], segment: str) -> pl.DataFrame:
    """Indicateur de loyer des communes du secteur chargé, pour comparaison."""
    return (
        tables.filter(pl.col("INSEE_C").is_in(codes_insee) & (pl.col("segment") == segment))
        .select("INSEE_C", "LIBGEO", "loyer_m2", "bas_m2", "haut_m2", "TYPPRED", "nbobs_com")
        .sort("loyer_m2", descending=True)
    )
