"""Estimmo : estimateur de prix immobilier (DVF + DPE), interface Streamlit."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import polars as pl
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from estimateur_dvf.analyse import tendances, ventes_autour  # noqa: E402
from estimateur_dvf.config import ENERGIES, ETIQUETTES, INSTALLATIONS, PERIODES  # noqa: E402
from estimateur_dvf.ingestion import dpe as dpe_api  # noqa: E402
from estimateur_dvf.ingestion.geocodage import Adresse, geocoder  # noqa: E402
from estimateur_dvf.pipeline import (  # noqa: E402
    Bien,
    HorsCouverture,
    Zone,
    charger_zone,
    estimer_bien,
    historique,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

st.set_page_config(page_title="Estimmo · estimation immobilière DVF", page_icon="🏠", layout="wide")
# CGU DVF : pas d'indexation par les moteurs de recherche
st.markdown('<meta name="robots" content="noindex, nofollow">', unsafe_allow_html=True)

INCONNU = "Je ne sais pas"
METHODE_MD = Path(__file__).resolve().parents[1] / "docs" / "METHODE.md"


@st.cache_data(show_spinner=False)
def methode_md() -> str:
    try:
        txt = METHODE_MD.read_text(encoding="utf-8")
    except OSError:
        return "Documentation introuvable."
    return txt.split("\n", 1)[1] if txt.startswith("# ") else txt


def pct(x: float | None, signe: bool = True) -> str:
    if x is None:
        return "n.d."
    return (f"{x:+.1%}" if signe else f"{x:.0%}").replace(".", ",")



def euros(x: float, pas: int = 1_000) -> str:
    return f"{round(x / pas) * pas:,.0f} €".replace(",", " ")


@st.cache_data(ttl=3600, show_spinner=False)
def geocoder_cache(q: str) -> list[Adresse]:
    return geocoder(q, limit=6)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def dpe_adresse_cache(id_ban: str) -> pl.DataFrame:
    try:
        return dpe_api.dpe_adresse(id_ban)
    except Exception:
        return pl.DataFrame(schema=dpe_api.SCHEMA)


@st.cache_resource(ttl=12 * 3600, max_entries=6, show_spinner=False)
def zone_cache(code_insee: str, lat_r: float, lon_r: float, dep: str) -> Zone:
    return charger_zone(lat_r, lon_r, code_insee, dep)


# ---------------------------------------------------------------- en-tête
st.title("🏠 Estimmo")
st.caption(
    "Estimation du prix de vente d'une maison ou d'un appartement ancien à partir des ventes réelles "
    "(DVF, DGFiP) et des diagnostics de performance énergétique (DPE, ADEME)."
)
st.warning(
    "**Ceci n'est pas une expertise.** L'outil ne voit ni la vue, ni l'état réel du logement, ni les "
    "nuisances, ni l'étage ou l'extérieur. Il donne un ordre de grandeur statistique et sa marge d'erreur.",
    icon="⚠️",
)
with st.expander("📘 Comment est calculée l'estimation ? (méthode détaillée)"):
    st.markdown(methode_md())

with st.sidebar:
    st.header("Méthode")
    st.markdown(
        """
1. **Comparables** : ventes du même type autour du bien (300 m → 5 km), 24 derniers mois,
   prix ramenés à aujourd'hui par un indice local, pondérés par distance, surface et ancienneté.
2. **LightGBM** (quantiles 10/50/90 %) sur log(prix/m²), avec le *prix du quartier*
   en variable et les infos DPE quand elles existent.
3. **Validation temporelle** sur les 6 derniers mois : le ML n'est retenu que s'il
   bat les comparables d'au moins 1 point de MdAPE, de façon stable par type de bien.
4. Fourchette à 80 % **calibrée** (prédiction conforme).
"""
    )
    st.caption("Détail complet : encadré « Comment est calculée l'estimation ? » ou onglet *Méthode*.")
    st.header("Sources")
    st.markdown(
        "- [DVF géolocalisées](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) (Etalab)\n"
        "- [DPE logements existants](https://data.ademe.fr/datasets/dpe03existant) (ADEME)\n"
        "- [Géocodage Géoplateforme](https://geoservices.ign.fr/documentation/services/services-geoplateforme/geocodage) (IGN)\n\n"
        "Hors couverture : Bas-Rhin, Haut-Rhin, Moselle, Mayotte."
    )
    st.caption(
        "Conformément aux CGU DVF, les ventes sont affichées sans adresse (carreau H3 d'environ 0,1 km²) "
        "et avec des valeurs arrondies. Aucune donnée personnelle n'est conservée."
    )

# ---------------------------------------------------------------- 1. adresse
st.subheader("1. Adresse du bien")
q = st.text_input("Adresse", placeholder="ex. 12 rue de la Monnaie, Rennes", label_visibility="collapsed")
adresse: Adresse | None = None
if q:
    try:
        res = geocoder_cache(q)
    except Exception as e:
        st.error(f"Géocodage indisponible : {e}")
        res = []
    if not res:
        st.info("Aucune adresse trouvée. Précisez la commune ou le code postal.")
    else:
        i = st.selectbox("Adresse trouvée", range(len(res)), format_func=lambda k: res[k].label)
        adresse = res[i]

if adresse is None:
    st.stop()

# ---------------------------------------------------------------- DPE existant à l'adresse
defaults: dict[str, object] = {}
if adresse.id_ban and adresse.type == "housenumber":
    dpes = dpe_adresse_cache(adresse.id_ban)
    if len(dpes):
        rows = dpes.head(30).to_dicts()

        def _lbl(k: int) -> str:
            if k < 0:
                return "Non / aucun de ceux-ci"
            r = rows[k]
            surf = f"{r['surface_dpe']:.0f} m²" if r["surface_dpe"] else "surface ?"
            return (
                f"{(r['type_batiment'] or '?').capitalize()} · {surf} · DPE {r['etiquette_dpe'] or '?'} · "
                f"{r['energie_chauffage'] or '?'} · {r['date_dpe']}"
            )

        with st.expander(f"🔎 {len(dpes)} DPE trouvé(s) à cette adresse : est-ce votre logement ?", expanded=True):
            k = st.selectbox("Pré-remplir avec", [-1, *range(len(rows))], format_func=_lbl)
            if k >= 0:
                r = rows[k]
                defaults = {
                    "type": "Maison" if r["type_batiment"] == "maison" else "Appartement",
                    "surface": r["surface_dpe"],
                    "etiquette": r["etiquette_dpe"],
                    "energie": r["energie_chauffage"],
                    "installation": r["type_installation_chauffage"],
                    "periode": r["periode_construction"],
                }


def _opt(levels: tuple[str, ...], v: object) -> int:
    return [INCONNU, *levels].index(v) if v in levels else 0


# ---------------------------------------------------------------- 2. caractéristiques
st.subheader("2. Caractéristiques")
with st.form("bien"):
    c1, c2, c3 = st.columns(3)
    type_local = c1.radio(
        "Type", ["Appartement", "Maison"], horizontal=True,
        index=1 if defaults.get("type") == "Maison" else 0,
    )
    surface = c2.number_input(
        "Surface habitable (m²)", 9.0, 1000.0,
        float(round(defaults["surface"])) if defaults.get("surface") else 65.0, step=1.0,
    )
    pieces = c3.number_input("Nombre de pièces principales", 1, 30, 3)
    c4, c5 = st.columns(2)
    terrain = c4.number_input(
        "Surface du terrain (m², maison)", 0.0, 100_000.0, 0.0, step=50.0,
        help="Ignoré pour un appartement.",
    )
    dependance = c5.checkbox("Cave, garage ou parking vendu avec")
    with st.expander("Optionnel : DPE et chauffage (améliore l'estimation si renseigné)", expanded=bool(defaults)):
        d1, d2 = st.columns(2)
        etiquette = d1.selectbox("Classe DPE", [INCONNU, *ETIQUETTES], index=_opt(ETIQUETTES, defaults.get("etiquette")))
        energie = d2.selectbox("Énergie de chauffage", [INCONNU, *ENERGIES], index=_opt(ENERGIES, defaults.get("energie")))
        d3, d4 = st.columns(2)
        installation = d3.selectbox(
            "Chauffage individuel / collectif", [INCONNU, *INSTALLATIONS],
            index=_opt(INSTALLATIONS, defaults.get("installation")),
        )
        periode = d4.selectbox(
            "Période de construction", [INCONNU, *PERIODES], index=_opt(PERIODES, defaults.get("periode"))
        )
    go = st.form_submit_button("Estimer", type="primary", use_container_width=True)

if not go and "derniere" not in st.session_state:
    st.stop()


def _v(x: str) -> str | None:
    return None if x == INCONNU else x


bien = Bien(
    lat=adresse.lat, lon=adresse.lon, type_local=type_local, surface=float(surface), pieces=int(pieces),
    terrain=float(terrain) if type_local == "Maison" else None, a_dependance=dependance,
    etiquette_dpe=_v(etiquette), energie_chauffage=_v(energie), installation=_v(installation), periode=_v(periode),
)
st.session_state["derniere"] = True

# ---------------------------------------------------------------- calcul
try:
    with st.spinner("Chargement des ventes DVF et des DPE du secteur, validation et entraînement du modèle… (≈ 20-40 s la première fois)"):
        zone = zone_cache(adresse.code_insee, round(adresse.lat, 3), round(adresse.lon, 3), adresse.code_departement)
    est = estimer_bien(zone, bien)
except HorsCouverture as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # sources externes indisponibles, etc.
    st.error(f"Estimation impossible pour le moment : {e}")
    st.stop()

# ---------------------------------------------------------------- 3. résultat
st.subheader("3. Estimation")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Prix estimé", euros(est.prix, 5_000))
m2.metric("Fourchette à 80 %", f"{euros(est.prix_bas, 5_000)} – {euros(est.prix_haut, 5_000)}")
m3.metric("Prix au m²", euros(est.ppm2, 10))
m4.metric("Confiance", f"{est.confiance_label} ({est.confiance}/100)")
st.caption(
    f"Méthode retenue pour ce secteur : **{est.methode}** · {est.n_comparables} ventes comparables"
    + (f" dans un rayon de {est.rayon_m:.0f} m" if est.rayon_m else " (zone élargie)")
    + f" · prix actualisés au T{zone.index.q_ref % 4 + 1} {zone.index.q_ref // 4} (dernières ventes DVF connues : {est.date_ref:%m/%Y})."
)
for a in est.alertes:
    st.info(a)
if est.effet_dpe is not None:
    st.markdown(
        f"Les informations DPE / chauffage saisies sont associées à un écart d'environ **{est.effet_dpe:+.1%}** "
        "par rapport à un logement comparable dont on ne connaît pas le DPE. *Estimation statistique "
        "(association, pas un effet causal) : ce n'est pas le gain d'une rénovation.*"
    )

t1, t2, t3, t4, t5 = st.tabs(
    ["🗺️ Ventes autour", "📊 Ce qui fait le prix", "📈 Tendances récentes", "🧪 Fiabilité", "📘 Méthode"]
)

with t1:
    f1, f2, f3 = st.columns(3)
    rayon_carte = f1.select_slider(
        "Rayon", [500, 1000, 2000, 3000], value=1000, format_func=lambda r: f"{r / 1000:g} km"
    )
    periode_carte = f2.select_slider(
        "Période", [12, 24, 36, 60], value=24, format_func=lambda m: f"{m} derniers mois"
    )
    filtre_type = f3.radio("Biens affichés", [f"{bien.type_local}s uniquement", "Tous les logements"])
    autour = ventes_autour(
        zone.ventes, adresse.lat, adresse.lon, rayon_carte, periode_carte,
        bien.type_local if filtre_type.endswith("uniquement") else None,
    )
    comp = est.comparables
    if autour.is_empty():
        st.info("Aucune vente dans ce rayon sur la période choisie : élargissez le rayon ou la période.")
    else:
        agg = autour.to_pandas()
        lo_c, hi_c = float(agg["prix_m2"].quantile(0.05)), float(agg["prix_m2"].quantile(0.95))
        t = ((agg["prix_m2"] - lo_c) / max(hi_c - lo_c, 1.0)).clip(0, 1)
        # bleu (bon marché) -> jaune -> rouge (cher)
        agg["r"] = (40 + 215 * t).astype(int)
        agg["g"] = (120 + 100 * (1 - (2 * t - 1).abs())).astype(int)
        agg["b"] = (220 * (1 - t)).astype(int)
        agg["prix_txt"] = agg["prix_m2"].map(lambda x: euros(x, 10))
        cells_comp = pd.DataFrame(
            {"carreau_h3": comp["carreau_h3"].unique().to_list() if not comp.is_empty() else []}
        )
        zoom = {500: 15, 1000: 14, 2000: 13, 3000: 12.5}[rayon_carte]
        layers = [
            pdk.Layer(
                "H3HexagonLayer", agg, get_hexagon="carreau_h3", get_fill_color="[r, g, b, 120]",
                get_line_color=[255, 255, 255, 160], line_width_min_pixels=1, pickable=True, extruded=False,
            ),
            pdk.Layer(
                "H3HexagonLayer", cells_comp, get_hexagon="carreau_h3", filled=False, stroked=True,
                get_line_color=[20, 20, 20, 255], line_width_min_pixels=3, pickable=False, extruded=False,
            ),
            pdk.Layer(
                "ScatterplotLayer", pd.DataFrame({"lat": [adresse.lat], "lon": [adresse.lon]}),
                get_position="[lon, lat]", get_fill_color=[0, 0, 0, 255], get_line_color=[255, 255, 255],
                stroked=True, line_width_min_pixels=2, get_radius=10, radius_min_pixels=7,
            ),
        ]
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=pdk.ViewState(latitude=adresse.lat, longitude=adresse.lon, zoom=zoom),
                tooltip={
                    "text": "{ventes} vente(s) : {appartements} appart., {maisons} maison(s)\n"
                    "Prix/m² médian actualisé : {prix_txt}\nSurface médiane : {surface_med} m²\n"
                    "Dernière vente : {derniere}"
                },
            ),
            height=520,
        )
        st.caption(
            f"{int(agg['ventes'].sum())} vente(s) dans un rayon de {rayon_carte / 1000:g} km sur {periode_carte} mois, "
            f"regroupées par carreau H3 (≈ 0,1 km²). Couleur : prix/m² médian actualisé, du bleu "
            f"({euros(lo_c, 10)}) au rouge ({euros(hi_c, 10)}). Contour noir : carreaux des ventes comparables "
            "retenues pour l'estimation. Point noir : votre bien. Survolez un carreau pour le détail. "
            "Les positions exactes ne sont pas affichées (CGU DVF : pas de ré-identification des vendeurs)."
        )
    with st.expander(f"Détail des {len(comp)} ventes comparables utilisées pour l'estimation"):
        if comp.is_empty():
            st.write("Aucun comparable.")
        else:
            st.dataframe(
                comp.drop("carreau_h3").to_pandas(),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "prix_eur": st.column_config.NumberColumn("Prix (arrondi)", format="%.0f €"),
                    "prix_m2_actualise": st.column_config.NumberColumn("Prix/m² actualisé", format="%.0f €"),
                    "surface_m2": st.column_config.NumberColumn("Surface (≈)", format="%.0f m²"),
                    "distance_m": st.column_config.NumberColumn("Distance (≈)", format="%.0f m"),
                    "poids_pct": st.column_config.NumberColumn("Poids", format="%.1f %%"),
                },
            )

with t2:
    if est.contributions:
        dfc = pd.DataFrame(
            {"variable": list(est.contributions), "effet": [math.exp(v) - 1 for v in est.contributions.values()]}
        )
        dfc = dfc[dfc["effet"].abs() >= 0.002].sort_values("effet")
        st.altair_chart(
            alt.Chart(dfc)
            .mark_bar()
            .encode(
                x=alt.X("effet:Q", axis=alt.Axis(format="+%"), title="Effet sur le prix/m² (vs moyenne du secteur)"),
                y=alt.Y("variable:N", sort=None, title=None),
                color=alt.condition("datum.effet > 0", alt.value("#2a9d8f"), alt.value("#e76f51")),
                tooltip=["variable", alt.Tooltip("effet:Q", format="+.1%")],
            )
            .properties(height=max(200, 28 * len(dfc))),
            use_container_width=True,
        )
        st.caption(
            "Contributions SHAP du modèle LightGBM (médiane), par rapport au prix/m² moyen des ventes du secteur. "
            "Ce sont des associations statistiques : le chauffage au fioul, par exemple, va souvent avec un bâti "
            "plus ancien, et le modèle peut lui attribuer une partie de cet effet."
        )
        if est.prix_gbm:
            st.write(
                f"Pour information : comparables seuls **{euros(est.prix_comparables, 5_000)}**, "
                f"LightGBM **{euros(est.prix_gbm, 5_000)}**."
            )
    else:
        st.info("Pas assez de ventes dans le secteur pour entraîner le modèle ML : estimation par comparables seule.")

with t3:
    tdc = tendances(zone.ventes, adresse.lat, adresse.lon, zone.index.table)
    st.markdown(
        f"Périmètre : **{tdc.perimetre}**. 12 derniers mois DVF connus (jusqu'au {tdc.date_ref:%d/%m/%Y}) "
        "comparés aux 12 mois précédents. Prix bruts (non actualisés)."
    )
    lig = {r["type"]: r for r in tdc.par_type.iter_rows(named=True)} if len(tdc.par_type) else {}
    ind = {r["type"]: r for r in tdc.indice.iter_rows(named=True)} if len(tdc.indice) else {}
    k1, k2, k3, k4 = st.columns(4)
    r = lig.get(bien.type_local)
    if r:
        k1.metric(
            f"Prix/m² médian ({bien.type_local.lower()}s, 12 mois)",
            euros(r["prix_m2_12m"], 10) if r["prix_m2_12m"] else "n.d.",
            pct(r["evol_prix_m2"]) + " sur 1 an" if r["evol_prix_m2"] is not None else None,
        )
        k2.metric(
            "Nombre de ventes (12 mois)",
            f"{r['ventes_12m']}",
            pct(r["evol_volume"]) + " sur 1 an" if r["evol_volume"] is not None else None,
        )
    ri = ind.get(bien.type_local)
    if ri:
        k3.metric(
            "Indice de prix lissé, 1 an", pct(ri["evol_1an"]),
            help="Évolution de l'indice de prix local lissé (tout le secteur chargé), utilisé pour actualiser les prix.",
        )
        k4.metric("Indice de prix lissé, 3 ans", pct(ri["evol_3ans"]))
    if tdc.dpe:
        txt = (
            f"**Passoires énergétiques** : {pct(tdc.dpe['part_fg'], signe=False)} des ventes rapprochées d'un DPE "
            f"sur 24 mois sont classées F ou G ({int(tdc.dpe['n'])} ventes avec DPE)."
        )
        if tdc.dpe["ecart_fg_vs_ad"] is not None:
            txt += (
                f" Leur prix/m² médian est {pct(tdc.dpe['ecart_fg_vs_ad'])} par rapport aux logements classés A à D "
                "(écart brut : il mélange l'effet du DPE avec l'âge, la taille et l'emplacement des biens)."
            )
        st.markdown(txt)

    if len(tdc.par_type):
        st.dataframe(
            tdc.par_type.to_pandas(),
            hide_index=True,
            use_container_width=True,
            column_config={
                "type": "Type",
                "ventes_12m": st.column_config.NumberColumn("Ventes 12 mois"),
                "ventes_12m_prec": st.column_config.NumberColumn("Ventes 12 mois préc."),
                "evol_volume": st.column_config.NumberColumn("Évol. volume", format="percent"),
                "prix_m2_12m": st.column_config.NumberColumn("Prix/m² médian", format="%.0f €"),
                "prix_m2_12m_prec": st.column_config.NumberColumn("Prix/m² préc.", format="%.0f €"),
                "evol_prix_m2": st.column_config.NumberColumn("Évol. prix/m²", format="percent"),
                "prix_median_12m": st.column_config.NumberColumn("Prix médian", format="%.0f €"),
                "surface_mediane_12m": st.column_config.NumberColumn("Surface médiane", format="%.0f m²"),
            },
        )

    g1, g2 = st.columns(2)
    h = historique(zone, bien.type_local).to_pandas()
    if len(h):
        h = h[h["ventes"] >= 5]
        g1.altair_chart(
            alt.Chart(h, title=f"Prix/m² médian trimestriel ({bien.type_local.lower()}s)")
            .mark_line(point=True)
            .encode(
                x=alt.X("trimestre:T", title=None),
                y=alt.Y("prix_m2_median:Q", title="€/m²", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("trimestre:T", format="%m/%Y"),
                    alt.Tooltip("prix_m2_median:Q", format=",.0f"),
                    "ventes",
                ],
            ),
            use_container_width=True,
        )
    vol = tdc.volumes.to_pandas()
    if len(vol):
        g2.altair_chart(
            alt.Chart(vol, title="Nombre de ventes par trimestre")
            .mark_bar()
            .encode(
                x=alt.X("trimestre:T", title=None),
                y=alt.Y("ventes:Q", title="ventes", stack=True),
                color=alt.Color("type_local:N", title=None, scale=alt.Scale(range=["#2a6f97", "#e9c46a"])),
                tooltip=[alt.Tooltip("trimestre:T", format="%m/%Y"), "type_local", "ventes"],
            ),
            use_container_width=True,
        )
    st.caption(
        f"Années DVF {zone.annees[0]}–{zone.annees[-1]}. Le dernier trimestre peut être incomplet : "
        "DVF est publiée avec plusieurs mois de retard."
    )

with t4:
    bt = zone.bt
    if bt is None or bt.tableau.is_empty():
        st.info("Pas assez de ventes récentes pour une validation temporelle dans ce secteur.")
    else:
        st.markdown(
            f"Validation temporelle : modèles calibrés sur les ventes jusqu'au **{bt.cutoff:%d/%m/%Y}**, "
            f"testés sur les ventes suivantes. {bt.motif}"
        )
        tab = bt.tableau.to_pandas().rename(
            columns={"segment": "Segment", "methode": "Méthode", "n": "Ventes test", "MdAPE": "Erreur médiane (%)",
                     "pct_10": "% à ±10 %", "pct_20": "% à ±20 %", "couverture_80": "Couverture fourchette 80 % (%)"}
        )
        st.dataframe(tab.round(1), hide_index=True, use_container_width=True)
    st.markdown("**Rapprochement DVF ↔ DPE** (ventes depuis juillet 2021, dans la zone couverte par les DPE chargés)")
    if len(zone.taux_dpe):
        st.dataframe(
            zone.taux_dpe.with_columns((pl.col("taux") * 100).round(1).alias("taux (%)")).drop("taux").to_pandas(),
            hide_index=True,
        )
    st.caption(
        f"Secteur chargé : {len(zone.communes)} commune(s) ({', '.join(zone.communes)}), "
        f"{zone.stats['ventes_retenues']:,} ventes retenues après nettoyage sur {zone.stats['mutations_vente']:,} "
        f"mutations. DPE chargés dans un rayon de {zone.couverture_dpe_m / 1000:.1f} km.".replace(",", " ")
    )

with t5:
    st.markdown(methode_md())
