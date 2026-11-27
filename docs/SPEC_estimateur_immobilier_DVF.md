# Estimateur de prix immobilier — spécification

Application qui donne une estimation du prix de vente d'un logement (maison ou appartement) à partir de son adresse et de quelques caractéristiques (surface, pièces, terrain, type de chauffage, classe DPE…), en s'appuyant sur les transactions réelles de la base DVF.

---

## 1. Objectif et périmètre

| Élément | Choix |
|---|---|
| Biens couverts | Maisons et appartements anciens (vente classique). VEFA, terrains nus, locaux commerciaux exclus en V1 |
| Territoire | France entière couverte par DVF, soit **hors Bas-Rhin, Haut-Rhin, Moselle et Mayotte** (absents de DVF) |
| Sortie | Prix estimé + fourchette (intervalle à 80 %) + prix/m² + ventes comparables + indice de confiance |
| Utilisateur | Particulier ou analyste, saisie en moins d'une minute |

Ce que l'app n'est **pas** : une expertise. Elle ne voit ni la vue, ni l'état réel, ni les nuisances. Ça doit être écrit clairement dans l'interface.

---

## 2. Données

### 2.1 Point clé : DVF ne contient pas le chauffage

DVF fournit pour chaque vente : date, prix, adresse, parcelle, type de local, surface réelle bâtie, nombre de pièces principales, surface du terrain, surfaces Carrez des lots, coordonnées (version géolocalisée).

Il **ne contient pas** : type de chauffage, classe DPE, année de construction, étage, ascenseur, état, parking, extérieur.

Pour utiliser le chauffage ou le DPE, il faut donc enrichir DVF avec une autre source → la base DPE de l'ADEME.

### 2.2 Sources

| Source | Contenu utile | Accès | Mise à jour |
|---|---|---|---|
| DVF géolocalisées (Etalab) | Transactions, surfaces, lat/lon | data.gouv.fr, CSV par département/commune ; parquet communautaires | 2 fois par an (avril, octobre) |
| DPE logements existants (ADEME, depuis juillet 2021) | Étiquette énergie/GES, énergie et type de chauffage, ECS, année ou période de construction, surface habitable, identifiant BAN, coordonnées | data.ademe.fr (API + export) | Hebdomadaire |
| BDNB (CSTB), à évaluer | Base bâtiment qui relie déjà DVF, DPE, fichiers fonciers au bâtiment | Open data CSTB | Annuelle |
| BAN / géocodage Géoplateforme (IGN) | Adresse → lat/lon, identifiant BAN, code INSEE | `https://data.geopf.fr/geocodage/search` (remplace `api-adresse.data.gouv.fr`) | Continue |
| Optionnel : IRIS / INSEE (revenus, densité), BPE (équipements), gares | Contexte de quartier | INSEE, data.gouv.fr | Annuelle |

### 2.3 Rapprochement DVF ↔ DPE

Le DPE est obligatoire à la vente, donc un bien vendu après juillet 2021 a souvent un DPE récent. Méthode proposée :

1. Géocoder les adresses DVF via la BAN pour obtenir l'identifiant BAN (ou utiliser la parcelle).
2. Joindre au DPE sur l'identifiant BAN ; à défaut sur coordonnées (rayon ~20 m) + code commune.
3. Désambiguïser : même type de bien, surface DPE ≈ surface DVF (±10 %), date du DPE dans les 18 mois précédant la vente.
4. En immeuble collectif (plusieurs DPE à une même adresse), garder le DPE dont la surface est la plus proche ; si l'écart est trop grand, laisser le DPE vide.

> Analogie : c'est comme associer des tickets de caisse (DVF) à des fiches produit (DPE) alors qu'on n'a que l'adresse du magasin et le prix. En maison individuelle, une adresse = un bien, ça se passe bien. En immeuble, il y a 40 fiches pour une même adresse, et c'est la surface qui sert de code-barres.

**Taux de rapprochement : à mesurer, pas à supposer.** Il sera vraisemblablement bon sur les maisons et plus faible en collectif. Si la BDNB fait déjà ce travail proprement, la réutiliser plutôt que tout refaire.

### 2.4 Nettoyage DVF

- Garder `nature_mutation = "Vente"` et `type_local ∈ {Maison, Appartement}`.
- Les mutations multi-lignes (une vente = plusieurs lignes : appartement + cave + parking) : regrouper par `id_mutation`. Garder les mutations contenant **un seul logement** (les dépendances sont tolérées et deviennent une variable `a_dependance`). Exclure les ventes en bloc de plusieurs logements, car le prix est global et non attribuable.
- Exclure surface bâtie nulle ou absente, prix < 10 k€.
- Outliers : filtrer sur le prix/m² par rapport à la médiane locale (commune × type), par exemple hors [P1 ; P99] ou au-delà de 4 écarts absolus médians.
- Maisons : conserver la surface du terrain (somme des parcelles de la mutation).
- Format cible : parquet partitionné par département, traité en Polars (lazy/streaming) ou DuckDB.

---

## 3. Modélisation : progressive, le ML seulement s'il apporte

Le principe : une **méthode de référence simple** d'abord, un modèle ML ensuite, et on garde le ML **uniquement s'il bat la référence** sur un jeu de test honnête.

### 3.1 Niveau 0 — Méthode des comparables (référence)

C'est ce que fait un agent immobilier :

1. Chercher les ventes du même type dans un rayon croissant (300 m → 500 m → 1 km → commune) jusqu'à avoir au moins N = 10 ventes, sur les 24 derniers mois.
2. Ramener chaque prix à la date du jour avec un indice de prix local (médiane trimestrielle du prix/m² par département × type, lissée).
3. Pondérer par proximité (distance, écart de surface, écart de date).
4. Estimation = médiane pondérée du prix/m² × surface.

Avantages : explicable (« voici les 10 ventes qui fondent le prix »), robuste, sans entraînement. Limite : ne sait pas intégrer le chauffage ou le DPE, sauf par un coefficient ad hoc.

### 3.2 Niveau 1 — Modèle ML (gradient boosting)

**Cible** : `log(prix / m²)`. Le log stabilise la variance, une erreur de 10 % pèse pareil à Paris et dans la Creuse.

**Modèle** : LightGBM (ou CatBoost, pratique pour les catégorielles).

**Variables** :

| Famille | Variables |
|---|---|
| Localisation | lat, lon, rotations de coordonnées (aident les arbres à découper en diagonale), code département |
| Marché local | prix/m² médian des ventes voisines (k plus proches, hors bien lui-même), nombre de ventes voisines, tendance locale |
| Bien (DVF) | type, surface, nb pièces, surface/pièce, terrain, dépendance |
| Bien (DPE) | étiquette énergie, énergie de chauffage (électricité, gaz, fioul, bois, PAC, réseau), type d'installation (individuel/collectif), période de construction |
| Temps | date de vente (en mois continus) |

Les variables DPE sont **optionnelles** : LightGBM gère les valeurs manquantes. L'utilisateur qui ne connaît pas son DPE obtient quand même une estimation.

> Analogie pour la variable « marché local » : au lieu de demander au modèle d'apprendre seul que le 6e arrondissement est cher (il faudrait des milliers d'exemples), on lui donne directement le « prix du quartier » comme une variable. C'est comme fournir à un élève la moyenne de la classe pour l'aider à estimer la note d'un camarade : il ne lui reste qu'à apprendre l'écart à cette moyenne.
>
> Le piège : si le bien à prédire est inclus dans le calcul de la moyenne, le modèle « triche ». Il faut toujours exclure le bien lui-même (et, idéalement, les ventes postérieures à sa date).

**Fourchette de prix** : régression quantile (quantiles 10 %, 50 %, 90 %) ou conformal prediction pour une couverture garantie.

> Analogie : au lieu de répondre « 250 000 € », le modèle répond comme une météo : « 80 % de chances entre 225 et 280 k€ ». Une fourchette large est une information utile (peu de ventes comparables, bien atypique).

### 3.3 Critère de décision ML vs comparables

**Validation temporelle obligatoire** : entraîner sur les ventes jusqu'à T, tester sur les 6 mois suivants. Une validation aléatoire surestime la performance, car le modèle verrait des ventes voisines « du futur ».

| Métrique | Définition | Seuil indicatif |
|---|---|---|
| MdAPE | Erreur absolue médiane en % | Comparer niveau 0 vs niveau 1 |
| % à ±10 % | Part des ventes estimées à ±10 % | ≥ 40-50 % serait bon sur l'ancien |
| % à ±20 % | idem à ±20 % | ≥ 70 % |
| Couverture de l'intervalle 80 % | Part des prix réels dans la fourchette | 78-82 % |

Règle : on retient le ML si le MdAPE baisse d'au moins 1-2 points **et** que le gain est stable par segment (urbain/rural, maison/appartement). Sinon les comparables restent la méthode principale et le ML sert seulement à ajuster l'effet du DPE/chauffage.

Comparer aussi les deux méthodes **sur les seules ventes avec DPE rapproché** : c'est là qu'on mesure ce qu'apporte vraiment l'information chauffage/DPE.

### 3.4 Lecture de l'effet du chauffage : prudence

Le modèle mesure une **association**, pas un effet causal. Un logement chauffé au fioul est souvent aussi plus ancien, en zone rurale, moins rénové. Le modèle peut attribuer au chauffage ce qui revient à l'âge du bâti.

> Analogie : constater que les gens qui portent des parapluies sont mouillés ne veut pas dire que le parapluie mouille.

Conséquences :
- Afficher la contribution du chauffage/DPE avec SHAP (« le DPE F retire environ X % par rapport à un D comparable »), en précisant que c'est une estimation statistique.
- Ne pas présenter ça comme le gain d'une rénovation.

---

## 4. Parcours utilisateur

1. **Adresse** : champ avec autocomplétion (API géocodage Géoplateforme). On récupère lat/lon, code INSEE, identifiant BAN.
2. **Caractéristiques obligatoires** : type (maison/appartement), surface habitable, nombre de pièces.
3. **Caractéristiques optionnelles** : surface du terrain (maison), classe DPE, énergie de chauffage, chauffage individuel/collectif, période de construction, dépendance (cave/parking).
   - Option : si un DPE existe à cette adresse dans la base ADEME, proposer « Est-ce votre logement ? » pour pré-remplir.
4. **Résultat** :
   - Prix estimé + fourchette + prix/m²
   - Indice de confiance (nombre de comparables, largeur de la fourchette)
   - Carte des ventes comparables (sans adresse précise, voir §6)
   - Contribution des principales variables (SHAP)
   - Évolution du prix/m² local sur 5 ans

---

## 5. Architecture technique

```
                 ┌───────────────────────────┐
  Batch (2x/an)  │ Ingestion DVF + DPE       │  Polars / DuckDB
                 │ Nettoyage, rapprochement  │  → parquet partitionné
                 │ Entraînement + validation │  → modèle LightGBM + métriques
                 └─────────────┬─────────────┘
                               │ artefacts (parquet, modèle, index spatial)
                 ┌─────────────▼─────────────┐
  Temps réel     │ API FastAPI               │
                 │  /geocode  /estimate      │  DuckDB (ventes voisines)
                 │  /comparables             │  LightGBM (prédiction)
                 └─────────────┬─────────────┘
                 ┌─────────────▼─────────────┐
                 │ Front                     │  V1 : Streamlit
                 │                           │  V2 : Next.js + MapLibre
                 └───────────────────────────┘
```

- **Recherche de voisins** : index spatial (H3 résolution 8-9, ou BallTree scikit-learn par département, ou extension spatiale de DuckDB).
- **Ré-entraînement** : à chaque publication DVF (avril, octobre). Comparer les métriques avec la version précédente avant de déployer.
- **Suivi** : journaliser chaque estimation (sans données personnelles) pour repérer les zones de faible confiance.

### 5.1 Structure du projet

```
estimateur-dvf/
├── pyproject.toml
├── uv.lock
├── src/estimateur_dvf/
│   ├── ingestion/      # téléchargement DVF, DPE
│   ├── cleaning/       # règles §2.4
│   ├── matching/       # rapprochement DVF↔DPE §2.3
│   ├── features/       # variables §3.2
│   ├── models/         # comparables.py, gbm.py, intervals.py
│   ├── evaluation/     # validation temporelle, métriques §3.3
│   └── api/            # FastAPI
├── app/                # Streamlit
├── notebooks/          # exploration
└── tests/
```

### 5.2 pyproject.toml (géré avec uv)

```toml
[project]
name = "estimateur-dvf"
version = "0.1.0"
description = "Estimation de prix immobilier à partir de DVF enrichie DPE"
requires-python = ">=3.11"
dependencies = [
    "polars>=1.0",
    "duckdb>=1.0",
    "pyarrow>=15",
    "lightgbm>=4.3",
    "scikit-learn>=1.4",
    "shap>=0.45",
    "h3>=4.0",
    "httpx>=0.27",
    "fastapi>=0.110",
    "uvicorn[standard]>=0.29",
    "streamlit>=1.35",
    "pydantic>=2.6",
]

[dependency-groups]
dev = ["ruff>=0.5", "mypy>=1.10", "pytest>=8", "ipykernel"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM", "PL"]

[tool.mypy]
python_version = "3.11"
strict = true
ignore_missing_imports = true
```

Commandes :

```bash
uv init estimateur-dvf && cd estimateur-dvf
uv add polars duckdb pyarrow lightgbm scikit-learn shap h3 httpx fastapi "uvicorn[standard]" streamlit pydantic
uv add --dev ruff mypy pytest ipykernel
uv run pytest
# Export si un environnement exige un requirements.txt
uv export --no-hashes --format requirements-txt > requirements.txt
```

Variante sans uv (RHODS / JupyterLab, index PyPI interne) :

```bash
pip install --index-url https://<index-pypi-interne>/simple -e ".[dev]"
# ou à partir de l'export
pip install --index-url https://<index-pypi-interne>/simple -r requirements.txt
```

(Pour `-e ".[dev]"` avec pip, dupliquer le groupe `dev` dans `[project.optional-dependencies]`.)

---

## 6. Contraintes juridiques DVF

Les CGU de la DGFiP imposent :
- **pas de ré-identification** des personnes, même indirecte ;
- **pas d'indexation** des données par les moteurs de recherche externes.

Conséquences pour l'app :
- pages de résultats en `noindex` (`<meta name="robots" content="noindex">` + `robots.txt`), aucune URL publique listant des ventes ;
- comparables affichés **sans numéro de rue précis** : au carreau H3 ou à la rue, avec prix arrondi ;
- pas d'export massif des transactions ;
- les données DPE sont sous licence Etalab, mais elles décrivent un logement : même prudence d'affichage.

---

## 7. Feuille de route

| Phase | Contenu | Livrable |
|---|---|---|
| 0. Exploration | Charger DVF sur 1-2 départements test, nettoyage, stats descriptives | Notebook + règles de nettoyage figées |
| 1. Référence | Méthode des comparables + validation temporelle | MdAPE de référence par segment |
| 2. Enrichissement | Rapprochement DVF↔DPE (ou BDNB), mesure du taux de match | Table enrichie + taux de match maison/appart |
| 3. ML | LightGBM avec et sans DPE, quantiles, SHAP | Comparaison chiffrée vs référence → décision |
| 4. App V1 | FastAPI + Streamlit, géocodage, affichage résultat | Prototype utilisable |
| 5. Passage national | Tous départements, ré-entraînement semestriel automatisé | Pipeline planifié |
| 6. V2 | Front web, carte, variables quartier (IRIS, équipements) | App publique |

---

## 8. Risques et points d'attention

- **Délai de DVF** : les ventes arrivent avec plusieurs mois de retard. Il faut un indice temporel pour actualiser les prix, sinon les estimations sont « en retard » sur le marché.
- **Biens atypiques** (château, loft, très grande surface, zone avec peu de ventes) : fourchette large et message explicite plutôt qu'un chiffre faussement précis.
- **Surface DVF vs habitable** : la surface réelle bâtie DVF n'est pas toujours la surface Carrez/habitable saisie par l'utilisateur. À contrôler en comparant avec la surface DPE quand elle est disponible.
- **Biais de sélection DPE** : les DPE post-2021 couvrent surtout les logements vendus ou loués depuis. Pour l'estimation à la vente, ce biais va plutôt dans le bon sens.
- **Effets de mode du modèle** : vérifier les résidus par département et par tranche de prix (les modèles ont tendance à sous-estimer le haut de gamme et surestimer le bas).

---

## 9. Questions ouvertes

1. Usage visé : outil personnel, interne (équipe, partenaires), ou public ? Ça change le niveau d'exigence sur la §6 et l'hébergement.
2. Couverture : France entière dès le départ ou une zone pilote (Bretagne, par exemple) ?
3. Quelles caractéristiques sont indispensables côté saisie ? Étage, ascenseur, extérieur, parking ne sont dans aucune base ouverte : si on les demande, elles ne peuvent pas entrer dans le modèle, sauf via un coefficient expert.
4. Hébergement : VPS personnel, Vercel (front) + API séparée, ou environnement interne ?
