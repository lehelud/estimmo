# Méthode de calcul

Cette page décrit exactement ce que fait l'application, de l'adresse saisie jusqu'au prix affiché.
Les valeurs numériques sont celles du code (`src/estimateur_dvf/config.py`).

## 1. Données utilisées

| Source | Ce qu'on en tire |
|---|---|
| **DVF géolocalisées** (DGFiP / Etalab) | Ventes réelles : date, prix, type, surface bâtie, pièces, terrain, position de la parcelle |
| **DPE logements existants** (ADEME, depuis juillet 2021) | Classe énergie, énergie et type de chauffage, période de construction, surface habitable |
| **Carte des loyers** (ministère du Logement, data.gouv.fr) | Loyer d'annonce au m² par commune, charges comprises, non meublé |
| **Géoplateforme IGN** | Adresse → coordonnées, code commune, identifiant BAN |

DVF ne contient ni le chauffage, ni le DPE, ni l'étage, ni l'état du logement. Le DPE est rattaché
aux ventes par rapprochement (§4). Les départements 57, 67, 68 et 976 sont absents de DVF.

## 2. Secteur chargé

Pour chaque adresse, l'application télécharge les **5 dernières années DVF publiées** :

1. de la commune du bien ;
2. puis des communes voisines les plus proches (centre à moins de 15 km, par paquets de 3,
   13 communes au plus), **jusqu'à disposer d'environ 2 000 ventes exploitables**.

En ville, la commune suffit. À la campagne, le secteur s'étend aux communes voisines.
Au-delà de 25 000 ventes, on garde les 25 000 plus proches du bien.

## 3. Nettoyage des ventes

- seules les mutations de type **« Vente »** sont gardées ;
- une mutation doit contenir **un seul logement** (maison ou appartement). Les caves, garages et
  parkings vendus avec sont tolérés (variable « dépendance »). Les ventes en bloc de plusieurs
  logements et les ventes incluant un local professionnel sont exclues, car leur prix n'est pas
  attribuable à un logement ;
- le terrain d'une maison est la somme des surfaces des parcelles de la mutation ;
- sont exclus : prix < 10 000 €, surface < 9 m² ou > 1 000 m², prix/m² < 200 € ou > 30 000 € ;
- **valeurs aberrantes** : par commune et type (si au moins 20 ventes), on retire les prix/m² hors
  de l'intervalle [P1 ; P99] ou à plus de 4 écarts absolus médians (sur le log) de la médiane.

## 4. Rapprochement DVF ↔ DPE

DVF n'a pas d'identifiant d'adresse. Une vente reçoit le DPE qui remplit **toutes** ces conditions :

- DPE situé à moins de **30 m** (appartement) ou **50 m** (maison) du point DVF. DVF place la vente
  au centre de la parcelle, le DPE à l'adresse : l'écart est plus grand pour une maison ;
- même type de bien ;
- surface DPE à **±10 %** de la surface DVF ;
- DPE établi dans les **18 mois avant la vente** (tolérance d'un mois après).

S'il reste plusieurs candidats (immeuble), on garde celui dont la surface est la plus proche :
la surface joue le rôle de « code-barres ». Sinon la vente reste sans DPE. Le taux de
rapprochement obtenu est affiché dans l'onglet *Fiabilité*.

## 5. Indice de prix local

Les ventes ont jusqu'à 5 ans : il faut les **actualiser**. Pour chaque type de bien :

1. médiane trimestrielle de $\ln(\text{prix/m}^2)$ (trimestres d'au moins 6 ventes ; si le type
   compte moins de 48 ventes, on utilise maisons et appartements ensemble) ;
2. trimestres manquants interpolés, puis **moyenne mobile centrée sur 3 trimestres** ;
3. indice ramené à 0 au **dernier trimestre DVF connu**.

Prix/m² actualisé d'une vente du trimestre $q$ :
$\;p^{act} = p \times e^{\,I_{ref} - I_q}$.

DVF est publiée avec plusieurs mois de retard : les prix sont donc actualisés au dernier
trimestre connu, **pas à la date du jour**.

## 6. Niveau 0 : méthode des comparables

C'est la méthode d'un agent immobilier.

1. On cherche les ventes **du même type**, des **24 derniers mois**, dans un rayon croissant
   **300 m → 500 m → 1 km → 2 km → 5 km**, jusqu'à en avoir au moins **10**. À défaut : tout le
   secteur, puis 48 mois.
2. Chaque vente $i$ reçoit un poids :

$$
w_i = \underbrace{e^{-(d_i / R)^2}}_{\text{distance}} \times
\underbrace{e^{-|\ln(s_i / s)| / 0{,}35}}_{\text{écart de surface}} \times
\underbrace{e^{-a_i / 18}}_{\text{ancienneté (mois)}}
$$

   avec $d_i$ la distance, $R$ le rayon retenu, $s_i$ et $s$ les surfaces de la vente et du bien,
   $a_i$ l'âge de la vente en mois. On garde les **30 ventes les plus pondérées**.
3. **Prix/m² estimé** = médiane pondérée des prix/m² actualisés.
   **Prix** = prix/m² × surface du bien.
4. Fourchette brute : quantiles pondérés 10 % et 90 % des prix/m² actualisés, élargie ou resserrée
   par la calibration du §9.

## 7. Niveau 1 : modèle LightGBM

Un modèle de *gradient boosting* apprend $\ln(\text{prix/m}^2)$ à partir des ventes du secteur.

| Famille | Variables |
|---|---|
| Localisation | latitude, longitude, 4 rotations des coordonnées (15°, 30°, 45°, 60°) |
| Marché local | médiane du log prix/m² actualisé des **10 ventes antérieures les plus proches** du même type (le bien lui-même et les ventes postérieures sont exclus, pour ne pas « tricher ») ; distance à la 10e |
| Bien | type, log surface, pièces, surface par pièce, log terrain (maison), dépendance |
| DPE | classe énergie, énergie de chauffage, chauffage individuel/collectif, période de construction (vides si inconnues : le modèle les gère) |
| Temps | date de vente en mois |

Trois modèles sont entraînés (quantiles **10 %, 50 % et 90 %**, 500 arbres, 31 feuilles, taux
d'apprentissage 0,04). La médiane donne le prix, les deux autres la fourchette.

**Contributions (onglet « Ce qui fait le prix »)** : valeurs SHAP du modèle médian, converties en %
($e^{\phi}-1$). Elles mesurent une **association**, pas un effet causal : un logement chauffé au
fioul est souvent aussi plus ancien et plus rural.

**Effet DPE / chauffage** : écart entre la prédiction avec les informations DPE saisies et la même
prédiction avec ces informations inconnues.

## 8. Choix de la méthode : validation temporelle

Pour chaque secteur, on simule le passé :

1. on se place **6 mois avant la dernière vente connue** ;
2. comparables et modèle ne voient **que les ventes antérieures** (indice et « prix du quartier »
   compris) ;
3. on estime les ventes des 6 mois suivants (800 au plus) et on compare au prix réel.

| Métrique | Définition |
|---|---|
| MdAPE | erreur absolue médiane, en % du prix réel |
| % à ±10 % / ±20 % | part des ventes estimées à moins de 10 % / 20 % près |
| Couverture 80 % | part des prix réels tombant dans la fourchette (cible : 80 %) |

**Règle de décision** : LightGBM est retenu s'il réduit le MdAPE d'**au moins 1 point** et s'il fait
mieux sur les maisons **et** sur les appartements (segments d'au moins 30 ventes). Sinon, les
comparables restent la méthode, et le modèle sert seulement à corriger l'effet DPE/chauffage :
$\text{prix} = \text{prix}_{\text{comparables}} \times (1 + \text{effet DPE})$.

## 9. Fourchette à 80 % (prédiction conforme)

Les quantiles bruts ne couvrent pas forcément 80 % des cas. Sur la moitié des ventes de test, on
calcule l'erreur $E = \max(\ln \text{bas} - \ln y,\; \ln y - \ln \text{haut})$ et on prend son
quantile à 80 % : c'est la marge $m$. La fourchette affichée est
$[\text{bas} \times e^{-m} ;\; \text{haut} \times e^{m}]$. La couverture est ensuite mesurée sur
l'autre moitié, qui n'a pas servi à la calibration.

## 10. Indice de confiance

$$
\text{score} = 100 \times \min\!\left(1, \tfrac{n}{10}\right) \times f(R) \times
\operatorname{clip}\!\left(1{,}2 - \tfrac{\text{haut} - \text{bas}}{\text{prix}},\; 0{,}2,\; 1\right)
$$

avec $n$ le nombre de comparables et $f(R)$ = 1 ; 0,95 ; 0,85 ; 0,7 ; 0,55 pour un rayon de
300 m ; 500 m ; 1 km ; 2 km ; 5 km (0,4 au-delà). **Élevée** ≥ 70, **Moyenne** ≥ 40, sinon
**Faible**. Un bien de plus de 250 m² ou avec plus de 5 000 m² de terrain est signalé atypique.

## 11. Tendances récentes

Calculées sur les ventes à moins de 1,5 km du bien (tout le secteur s'il y en a trop peu) :

- **prix/m² médian** des 12 derniers mois comparé aux 12 mois précédents (prix bruts, non actualisés) ;
- **nombre de ventes** sur les mêmes périodes ;
- **évolution de l'indice lissé** sur 1 an et 3 ans (tout le secteur) ;
- **part des passoires énergétiques** (DPE F ou G) parmi les ventes rapprochées d'un DPE, et écart de
  prix/m² médian avec les logements classés A à D (association brute, non corrigée de l'âge
  ou de la localisation).

## 12. Carte des ventes et confidentialité (CGU DVF)

L'onglet *Ventes autour* propose deux affichages :

- **Ventes une par une** : chaque vente DVF est un point placé au **centre de sa parcelle**
  (position publiée par Etalab). Un clic ouvre sa fiche : date, type, surface, pièces, terrain,
  prix, prix/m² brut et actualisé, DPE rapproché, nom de la voie, distance au bien, et la liste des
  autres ventes au même emplacement (immeuble). Les ventes retenues comme comparables sont cerclées
  de noir ;
- **Prix moyen par carreau** : ventes regroupées par carreau H3 de résolution 9 (≈ 0,1 km²).

Ce qui est fait pour respecter les CGU DVF (pas de ré-identification, pas d'indexation) :

- DVF ne contient aucun nom d'acheteur ou de vendeur, et l'application n'en ajoute aucun ;
- le **numéro de rue n'est jamais affiché**, seulement le nom de la voie ;
- la liste se limite aux ventes proches du bien consulté (3 km et 3 000 ventes au plus) ;
  pas d'export de masse, pas de page publique listant des ventes ;
- page marquée `noindex` ;
- le journal d'utilisation ne garde ni adresse ni position précise.

## 13. Loyer estimé (onglet *Location*)

Source : la **Carte des loyers** du ministère chargé du Logement (dernier millésime publié sur
data.gouv.fr, cherché automatiquement). Elle donne, pour chaque commune, un **indicateur de loyer
d'annonce en €/m², charges comprises, pour un logement non meublé** mis en location au 3e trimestre,
calculé par un modèle hédonique sur les annonces leboncoin et SeLoger. Quatre biens de référence :

| Indicateur | Surface de référence |
|---|---|
| Appartement T1-T2 | 37 m² |
| Appartement (toutes tailles) | 52 m² |
| Appartement T3 et plus | 72 m² |
| Maison | 92 m² |

Calcul :

1. **Indicateur retenu** : maison → indicateur maison ; appartement de 1 ou 2 pièces → T1-T2 ;
   3 pièces et plus → T3+ (à défaut : tous appartements).
2. **Ajustement à la surface** : le loyer au m² baisse quand la surface augmente. Avec
   $L_{ref}$ l'indicateur et $S_{ref}$ sa surface de référence :

$$
\text{loyer/m}^2 = L_{ref} \times \left(\frac{S}{S_{ref}}\right)^{\varepsilon}
$$

   L'exposant $\varepsilon$ est déduit **dans la commune** de l'écart entre les indicateurs T1-T2
   (37 m²) et T3+ (72 m²) : $\varepsilon = \ln(L_{T3+}/L_{T1-T2}) / \ln(72/37)$, borné à
   $[-0{,}6 ; 0]$ (−0,25 par défaut si l'un des deux manque). Le rapport $S/S_{ref}$ est plafonné à
   $[0{,}4 ; 2{,}5]$ pour éviter les extrapolations extrêmes.
3. **Loyer mensuel** = loyer/m² × surface. La fourchette applique le même calcul aux bornes de
   l'intervalle de prédiction à 95 % publié par la source.
4. **Rendement locatif brut** = 12 × loyer ÷ prix estimé (avant charges, taxe foncière, vacance,
   travaux, fiscalité ; légèrement surestimé car le loyer est charges comprises).

**Fiabilité** (règles de la source) : prudence si le R² du modèle est inférieur à 0,5, si la commune
compte moins de 30 annonces, ou si l'intervalle est très large. Les millésimes ne sont pas comparables
entre eux (le découpage en mailles change chaque année). La source ignore l'étage, l'état, le DPE et le
meublé, et les loyers d'annonce sont en général un peu supérieurs aux loyers des baux en cours.

## 14. Prix par méthode (onglet *Prix par méthode*)

Pour le même bien, l'application montre ce que donne chaque méthode :

| Méthode | Calcul | Fourchette |
|---|---|---|
| Comparables pondérés | §6 | 80 %, calibrée |
| Comparables ajustés DPE / chauffage | comparables × effet DPE estimé par LightGBM (si comparables retenus et DPE saisi) | 80 %, calibrée |
| LightGBM | §7 | 80 %, calibrée |
| Médiane 500 m | prix/m² médian actualisé des ventes du même type à moins de 500 m sur 24 mois × surface | écart interquartile |
| Médiane commune / code postal | idem sur la commune ou le code postal de la vente la plus proche | écart interquartile |

Les trois médianes sont ce que font beaucoup d'estimations en ligne. Elles sont évaluées dans la même
validation temporelle que les comparables et LightGBM (§8) : leur **erreur médiane** figure dans le
tableau, et dans l'onglet *Fiabilité*. Elles ne sont jamais retenues comme méthode principale.

## 15. Avis de valeur (onglet *Avis de valeur*)

L'avis part de l'estimation statistique et la complète par ce que les données ouvertes ne voient pas.

1. **Valeur socle** = surface Carrez (ou habitable) × prix/m² de la méthode choisie (par défaut la
   méthode retenue).
2. **Annexes** :
   - terrasse, balcon / loggia, jardin privatif d'appartement, potentiel d'extension :
     surface × pondération (par défaut 40 %, 25 %, 10 %, 30 %) × prix/m² du socle ;
   - stationnement : nombre × valeur d'une place × coefficient de type (sous-sol 1 ; box 1,15 ;
     aérien 0,6) × 0,8 si les places sont en enfilade. Valeur d'une place par défaut : prix médian
     des **dépendances vendues seules** dans le secteur sur 3 ans (DVF ne distingue pas parking, box
     et cave), sinon 12 000 € ;
   - cave : forfait (4 000 € par défaut).
3. **Ajustements qualitatifs** (dernier étage, vue, état, vis-à-vis, travaux…) : pourcentages
   appliqués au socle seulement, total borné à ±25 %. Ce sont des **repères usuels**, pas des effets
   mesurés : ces caractéristiques ne figurent dans aucune base ouverte.
4. **Scénarios** : prix cible = socle + ajustements + annexes ; bas et haut = cible ∓ 4 % (réglable).
   FAI = net vendeur × (1 + honoraires) ; acte en main = FAI + frais de notaire (7,5 % du net vendeur
   par défaut, ancien). Comparaison possible avec un programme neuf (frais réduits à 2,5 %).
5. **Micro-secteur vs commune** : prix/m² médian brut des 12 derniers mois et évolution sur un an,
   à 500 m, dans la commune et dans le code postal.
6. **Carte des comparables** : ventes DVF des 24 derniers mois (rayon, surface ± %, typologie
   réglables) et offres en cours saisies par l'utilisateur, avec le prix/m² médian de chacune.
   L'écart offres / ventes sert d'indicateur approché de la marge de négociation.
7. **Environnement** : points d'intérêt OpenStreetMap à moins de 1 km (API Overpass), distances à vol
   d'oiseau, temps à pied avec 30 % de détour à 4,8 km/h.

L'avis se télécharge en PDF (A4, généré dans le navigateur : chaque section est capturée en image, un
tableau trop long est coupé entre deux lignes, les liens restent cliquables) ou s'imprime. La saisie et
les offres sont enregistrées automatiquement dans le navigateur (localStorage), une par bien
(adresse, type, surface, pièces) : on reprend l'avis en relançant la même estimation. Rien n'est
envoyé au serveur ; un bouton efface la saisie. Comme sur la carte des ventes, le numéro
de rue des ventes DVF n'est pas affiché (CGU DVF).

## 16. Limites

- l'outil ne connaît ni l'état, ni l'étage, ni la vue, ni l'extérieur, ni les nuisances ;
- la surface DVF (surface réelle bâtie) n'est pas toujours la surface habitable saisie ;
- les biens atypiques ont peu de vrais comparables : la fourchette compte plus que le chiffre central ;
- le DPE ne couvre que les ventes depuis mi-2021, et seulement près du bien (10 000 DPE au plus).
