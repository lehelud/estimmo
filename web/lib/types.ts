// Formes des réponses de l'API FastAPI (api/index.py).

export interface Adresse {
  label: string;
  lat: number;
  lon: number;
  code_insee: string;
  code_departement: string;
  id_ban: string | null;
  type: string;
}

export interface Options {
  etiquettes: string[];
  energies: string[];
  installations: string[];
  periodes: string[];
}

export interface Dpe {
  numero_dpe: string;
  date_dpe: string | null;
  etiquette_dpe: string | null;
  type_batiment: string | null;
  periode_construction: string | null;
  energie_chauffage: string | null;
  type_installation_chauffage: string | null;
  surface_dpe: number | null;
}

export interface BienSaisi {
  type_local: "Appartement" | "Maison";
  surface: number;
  pieces: number;
  terrain: number | null;
  a_dependance: boolean;
  etiquette_dpe: string | null;
  energie_chauffage: string | null;
  installation: string | null;
  periode: string | null;
}

export type Ligne = Record<string, string | number | boolean | null>;

export interface Location {
  erreur?: string;
  absent?: boolean;
  millesime: number;
  segment: string;
  libelle_segment: string;
  loyer: number;
  loyer_bas: number;
  loyer_haut: number;
  loyer_m2: number;
  loyer_m2_ref: number;
  surface_ref: number;
  elasticite: number;
  elasticite_source: string;
  rendement_brut: number;
  niveau: string;
  nb_obs_commune: number;
  r2: number;
  fiabilite: string;
  alertes: string[];
  table_commune: Ligne[];
  rang_departement: number | null;
  mediane_departement: number | null;
  voisins: { INSEE_C: string; LIBGEO: string; loyer_m2: number; TYPPRED: string; nbobs_com: number; vous: boolean }[];
}

export interface Resultat {
  adresse: string;
  estimation: {
    prix: number;
    prix_bas: number;
    prix_haut: number;
    prix_m2: number;
    methode: string;
    confiance: number;
    confiance_label: string;
    n_comparables: number;
    rayon_m: number | null;
    date_ref: string;
    trimestre_ref: string;
    prix_comparables: number;
    prix_gbm: number | null;
    effet_dpe: number | null;
    alertes: string[];
    contributions: { variable: string; effet: number }[];
  };
  methodes: Methode[];
  marche_local: MarcheLigne[];
  dependances: { n: number; mediane?: number; p25?: number; p75?: number };
  comparables: Ligne[];
  location: Location;
  tendances: {
    perimetre: string;
    date_ref: string;
    par_type: Ligne[];
    indice: { type: string; evol_1an: number | null; evol_3ans: number | null }[];
    dpe: { part_fg: number; n: number; ecart_fg_vs_ad: number | null } | null;
    volumes: { trimestre: string; type_local: string; ventes: number }[];
    historique: { trimestre: string; prix_m2_median: number; ventes: number }[];
  };
  fiabilite: { cutoff: string | null; motif: string | null; tableau: Ligne[]; taux_dpe: Ligne[] };
  secteur: {
    communes: string[];
    annees: number[];
    ventes_retenues: number;
    mutations_vente: number;
    couverture_dpe_m: number;
  };
}

export interface Vente {
  date: string;
  type: string;
  surface: number;
  pieces: number | null;
  terrain: number | null;
  prix: number;
  prix_m2: number;
  prix_m2_actualise: number;
  voie: string;
  commune: string;
  dpe: string | null;
  distance_m: number;
  lat: number;
  lon: number;
  ventes_meme_lieu: number;
  comparable: boolean;
  couleur: string;
}

export interface CarteParams {
  mode: "points" | "carreaux";
  rayon_m: number;
  mois: number;
  tous_types: boolean;
}

export type ReponseCarte =
  | { mode: "points"; ventes: Vente[]; bornes: [number, number] | null; prix_m2_estime: number }
  | { mode: "carreaux"; geojson: { type: "FeatureCollection"; features: { type: "Feature"; geometry: unknown; properties: Record<string, unknown> }[] }; bornes: [number, number] | null };

export interface Methode {
  code: string;
  nom: string;
  description: string;
  prix: number | null;
  bas: number | null;
  haut: number | null;
  prix_m2: number | null;
  n: number;
  fourchette: string;
  mdape: number | null;
  retenue: boolean;
  ecart_retenue: number | null;
}

export interface MarcheLigne {
  perimetre: string;
  prix_m2_12m: number | null;
  ventes_12m: number;
  prix_m2_12m_prec: number | null;
  evol_12m: number | null;
}

export interface Poi {
  categorie: string;
  libelle: string;
  n_500m: number;
  n_1km: number;
  plus_proche: string | null;
  distance_m: number | null;
  minutes_pied: number | null;
}
