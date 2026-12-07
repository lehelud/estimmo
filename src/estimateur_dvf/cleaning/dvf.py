"""Nettoyage DVF (spécification §2.4).

Entrée : lignes DVF brutes (une mutation = plusieurs lignes).
Sortie : une ligne par vente d'un logement unique, avec prix/m².
"""

from __future__ import annotations

import polars as pl

from estimateur_dvf.config import SETTINGS, TYPES_LOGEMENT, CleaningParams

SCHEMA_VENTES = {
    "id_mutation": pl.Utf8,
    "date": pl.Date,
    "prix": pl.Float64,
    "type_local": pl.Utf8,
    "surface": pl.Float64,
    "pieces": pl.Float64,
    "terrain": pl.Float64,
    "a_dependance": pl.Boolean,
    "code_commune": pl.Utf8,
    "code_postal": pl.Utf8,
    "nom_commune": pl.Utf8,
    "voie": pl.Utf8,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "ppm2": pl.Float64,
}


def regrouper_mutations(raw: pl.DataFrame) -> pl.DataFrame:
    """Une ligne par mutation contenant exactement un logement (dépendances tolérées)."""
    if raw.is_empty():
        return pl.DataFrame(schema=SCHEMA_VENTES)
    df = raw.filter(pl.col("nature_mutation") == "Vente")
    is_log = pl.col("type_local").is_in(list(TYPES_LOGEMENT))

    # Un logement peut apparaître sur plusieurs lignes (plusieurs parcelles / dispositions) :
    # on dédoublonne sur ses caractéristiques.
    logements = (
        df.filter(is_log)
        .unique(subset=["id_mutation", "type_local", "surface_reelle_bati", "nombre_pieces_principales"])
        .with_columns(pl.len().over("id_mutation").alias("n_logements"))
        .filter(pl.col("n_logements") == 1)
    )
    autres = df.group_by("id_mutation").agg(
        (pl.col("type_local") == "Dépendance").any().alias("a_dependance"),
        pl.col("type_local").str.starts_with("Local").any().alias("a_local_pro"),
    )
    terrains = (
        df.filter(pl.col("surface_terrain").is_not_null())
        .unique(subset=["id_mutation", "id_parcelle", "code_nature_culture", "surface_terrain"])
        .group_by("id_mutation")
        .agg(pl.col("surface_terrain").sum().alias("terrain"))
    )
    out = (
        logements.join(autres, on="id_mutation", how="left")
        .join(terrains, on="id_mutation", how="left")
        .filter(~pl.col("a_local_pro").fill_null(False))
        .select(
            "id_mutation",
            pl.col("date_mutation").str.to_date(strict=False).alias("date"),
            pl.col("valeur_fonciere").alias("prix"),
            "type_local",
            pl.col("surface_reelle_bati").alias("surface"),
            pl.col("nombre_pieces_principales").alias("pieces"),
            pl.when(pl.col("type_local") == "Maison")
            .then(pl.col("terrain").fill_null(0))
            .otherwise(None)
            .alias("terrain"),
            pl.col("a_dependance").fill_null(False),
            "code_commune",
            "code_postal",
            "nom_commune",
            pl.col("adresse_nom_voie").alias("voie"),
            pl.col("latitude").alias("lat"),
            pl.col("longitude").alias("lon"),
        )
        .with_columns((pl.col("prix") / pl.col("surface")).alias("ppm2"))
    )
    return out.select(list(SCHEMA_VENTES))


def filtrer(ventes: pl.DataFrame, p: CleaningParams | None = None) -> pl.DataFrame:
    """Filtres de validité et outliers (P1/P99 et 4 MAD par commune × type)."""
    p = p or SETTINGS.cleaning
    df = ventes.filter(
        pl.col("date").is_not_null()
        & pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & (pl.col("prix") >= p.prix_min)
        & pl.col("surface").is_between(p.surface_min, p.surface_max)
        & pl.col("ppm2").is_between(p.ppm2_min_global, p.ppm2_max_global)
    )
    if df.is_empty():
        return df
    g = ["code_commune", "type_local"]
    lp = pl.col("ppm2").log()
    df = df.with_columns(
        pl.len().over(g).alias("_n"),
        pl.col("ppm2").quantile(p.q_low).over(g).alias("_q1"),
        pl.col("ppm2").quantile(p.q_high).over(g).alias("_q99"),
        lp.median().over(g).alias("_med"),
    ).with_columns((lp - pl.col("_med")).abs().median().over(g).alias("_mad"))
    local_ok = (
        pl.col("ppm2").is_between(pl.col("_q1"), pl.col("_q99"))
        & ((lp - pl.col("_med")).abs() <= p.mad_k * 1.4826 * pl.col("_mad").clip(lower_bound=0.05))
    )
    df = df.filter((pl.col("_n") < p.min_group_for_local_filter) | local_ok)
    # tri complet (date puis identifiant) : l'ordre ne dépend pas du multithreading de polars
    return df.drop("_n", "_q1", "_q99", "_med", "_mad").sort(["date", "id_mutation"])


def nettoyer(raw: pl.DataFrame, p: CleaningParams | None = None) -> pl.DataFrame:
    return filtrer(regrouper_mutations(raw), p)


def prix_dependances(raw: pl.DataFrame, mois: int = 36) -> dict[str, float]:
    """Prix des dépendances vendues seules (une seule dépendance, sans logement ni local).

    DVF ne distingue pas parking, box et cave : c'est un ordre de grandeur pour valoriser
    les annexes d'un avis de valeur, pas un prix de place de parking.
    """
    vide = {"n": 0.0}
    if raw.is_empty():
        return vide
    df = raw.filter(pl.col("nature_mutation") == "Vente").with_columns(
        pl.col("date_mutation").str.to_date(strict=False).alias("_date")
    )
    d_max = df["_date"].max()
    if d_max is None:
        return vide
    df = df.filter(pl.col("_date") > pl.lit(d_max) - pl.duration(days=int(mois * 30.44)))
    g = df.group_by("id_mutation").agg(
        (pl.col("type_local") == "Dépendance").sum().alias("n_dep"),
        pl.col("type_local").is_in([*TYPES_LOGEMENT]).sum().alias("n_log"),
        pl.col("type_local").str.starts_with("Local").sum().alias("n_loc"),
        pl.col("valeur_fonciere").first().alias("prix"),
    )
    p = g.filter((pl.col("n_dep") == 1) & (pl.col("n_log") == 0) & (pl.col("n_loc") == 0))["prix"].drop_nulls()
    p = p.filter((p >= 1_000) & (p <= 150_000))
    if len(p) < 5:
        return {"n": float(len(p))}
    return {
        "n": float(len(p)),
        "mediane": float(p.median()),  # type: ignore[arg-type]
        "p25": float(p.quantile(0.25)),  # type: ignore[arg-type]
        "p75": float(p.quantile(0.75)),  # type: ignore[arg-type]
    }


def statistiques(raw: pl.DataFrame, clean: pl.DataFrame) -> dict[str, int]:
    n_mut = raw.filter(pl.col("nature_mutation") == "Vente")["id_mutation"].n_unique() if len(raw) else 0
    return {
        "lignes_brutes": len(raw),
        "mutations_vente": int(n_mut),
        "ventes_retenues": len(clean),
        "maisons": int((clean["type_local"] == "Maison").sum()) if len(clean) else 0,
        "appartements": int((clean["type_local"] == "Appartement").sum()) if len(clean) else 0,
    }
