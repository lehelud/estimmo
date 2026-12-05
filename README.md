# Estimmo — estimateur de prix immobilier (DVF + DPE)

Estimation du prix de vente d'une maison ou d'un appartement ancien à partir de son adresse et de
quelques caractéristiques, fondée sur les **ventes réelles DVF** enrichies du **DPE de l'ADEME**.
Spécification : [docs/SPEC_estimateur_immobilier_DVF.md](docs/SPEC_estimateur_immobilier_DVF.md).
**Méthode de calcul détaillée : [docs/METHODE.md](docs/METHODE.md)** (aussi affichée dans l'application).

> Ce n'est pas une expertise : l'outil ne voit ni la vue, ni l'état, ni les nuisances, ni l'étage.

## Ce que fait l'application

1. **Adresse** géocodée par la Géoplateforme IGN (lat/lon, code INSEE, identifiant BAN).
   Si des DPE existent à cette adresse, l'app propose « Est-ce votre logement ? » pour pré-remplir.
2. **Chargement du secteur à la demande** : DVF géolocalisées de la commune (puis des communes
   voisines jusqu'à ~2 000 ventes) sur les 5 dernières années publiées, DPE ADEME autour du point.
3. **Nettoyage** (§2.4) : ventes d'un seul logement (dépendances tolérées), filtres prix/surface,
   outliers P1/P99 et 4 MAD par commune × type, terrain sommé sur les parcelles.
4. **Rapprochement DVF ↔ DPE** (§2.3) : rayon 30 m (appartement) / 50 m (maison), même type,
   surface ±10 %, DPE dans les 18 mois avant la vente. Taux mesuré et affiché.
5. **Niveau 0 — comparables** (§3.1) : rayon croissant 300 m → 5 km, 24 mois, indice de prix
   local trimestriel lissé, médiane pondérée (distance, surface, ancienneté).
6. **Niveau 1 — LightGBM quantile** (§3.2) sur log(prix/m²) : coordonnées + rotations, « prix du
   quartier » (k plus proches ventes **antérieures**, hors bien lui-même), bien, DPE, date.
7. **Validation temporelle** (§3.3) sur les 6 derniers mois : MdAPE, % à ±10/20 %, couverture de la
   fourchette, par segment et sur les seules ventes avec DPE. Le ML n'est retenu que s'il gagne
   ≥ 1 pt de MdAPE de façon stable ; sinon les comparables restent la méthode, et le ML sert
   seulement à ajuster l'effet DPE/chauffage.
8. **Fourchette à 80 %** calibrée par prédiction conforme (CQR), **SHAP** (TreeSHAP natif LightGBM),
   indice de confiance, évolution du prix/m² local.
9. **Ventes autour du bien** sur une carte cliquable (une par une avec fiche détaillée, ou par carreau H3 ;
   rayon, période et type réglables)
10. **Loyer estimé** (onglet *Location*) à partir de la Carte des loyers du ministère du Logement,
   ajusté à la surface, avec fourchette et rendement locatif brut.
11. **Tendances récentes** : prix/m² et volume sur 12 mois vs 12 mois précédents, indice 1 an / 3 ans, part des DPE F-G.

Contraintes DVF (§6) : aucun nom, aucun numéro de rue (seulement la voie), ventes limitées au voisinage du bien ;
pas d'export ; `noindex` (meta dans l'app Streamlit, en-tête `X-Robots-Tag` + `robots.txt` sur l'API).
Le journal d'estimation ne contient ni adresse ni position précise (carreau H3 résolution 6).

## Proximité métro / tram

Variable `dist_transport` du LightGBM : distance à la station de métro ou de tram la plus proche,
ouverte à la date de la vente. Les stations viennent d'un fichier embarqué
(`src/estimateur_dvf/data/stations_tc.parquet`), construit hors ligne depuis OpenStreetMap :
aucun appel réseau pendant l'estimation (< 1 ms par bien). Sans ce fichier, la variable vaut NaN
et le modèle se comporte comme avant.

```bash
uv run python scripts/construire_stations.py --ouvertures scripts/ouvertures_stations.csv
uv run python scripts/ab_transport.py --dep 35 --dep 69 --dep 33 --secteurs 12   # avec vs sans
```

Pour la désactiver sans retirer le fichier : `GBMParams.transport = False` dans `config.py`.

## Lancer en local

```bash
uv sync --extra app          # ou : pip install -r app/requirements.txt
uv run streamlit run app/streamlit_app.py
uv run pytest                # tests hors réseau (données synthétiques)
```

API FastAPI (optionnelle) :

```bash
uv sync --extra api
uv run uvicorn estimateur_dvf.api.main:app --reload   # /geocode, /estimate, /comparables
```

Batch sur un département (phases 0-1 : parquet partitionné + validation temporelle) :

```bash
uv run python -m estimateur_dvf.batch --dep 35 --out data
```

## Déploiements

Deux versions en ligne, alimentées par le même code (`src/estimateur_dvf`) :

**Vercel** (https://estimmo-pearl.vercel.app), même architecture que CapVisite, en *Services* Vercel (bêta) :

- `web/` : site Next.js (formulaire, carte MapLibre cliquable, onglets) ;
- `api/index.py` : API FastAPI (`/api/geocode`, `/api/dpe`, `/api/estimation`, `/api/carte`, `/api/methode`),
  servie en **conteneur** (`api/Dockerfile.vercel`) car LightGBM a besoin de `libgomp`, absente du runtime Python standard ;
- `vercel.json` : `/api/*` vers l'API, le reste vers le site ; région `cdg1` (Paris).
  Chaque push sur `main` redéploie.

En local : `uv run uvicorn api.index:app --port 8000` puis `npm --prefix web run dev` (port 3000, relaie `/api`).
Le secteur chargé est gardé en mémoire par instance : la première estimation d'un secteur prend 20-40 s.

**Streamlit Community Cloud** (https://estimmo.streamlit.app) :

- Fichier principal : `app/streamlit_app.py`
- Dépendances : `app/requirements.txt` (Python 3.12 conseillé)

## Structure

```
src/estimateur_dvf/
├── ingestion/    # DVF (commune / département), DPE ADEME, géocodage IGN
├── cleaning/     # règles §2.4
├── matching/     # rapprochement DVF↔DPE §2.3
├── features/     # variables §3.2
├── models/       # comparables.py, gbm.py, intervals.py, price_index.py
├── evaluation/   # validation temporelle, métriques §3.3
├── api/          # FastAPI
├── pipeline.py   # orchestration à la demande (app / API)
└── batch.py      # pipeline départemental
app/streamlit_app.py  # interface Streamlit
api/index.py          # API FastAPI du site Vercel
web/                  # site Next.js (Vercel)
tests/
```

## Limites connues

- Les modèles sont entraînés **à la demande, par secteur** (pas de modèle national) : adapté à
  Streamlit Cloud, mais la première estimation d'un secteur prend 15-40 s.
- Le rapprochement DPE n'utilise que les DPE proches du bien (API ADEME, 10 000 au plus) ; à
  l'échelle nationale, passer par l'export complet ADEME ou la BDNB.
- DVF arrive avec plusieurs mois de retard : les prix sont actualisés au dernier trimestre connu,
  pas à la date du jour.
- L'effet du DPE/chauffage est une **association** statistique, pas l'effet d'une rénovation.

Sources : DVF (DGFiP / Etalab), DPE (ADEME, licence Etalab), Carte des loyers (ministère du Logement), Géoplateforme (IGN), geo.api.gouv.fr.
