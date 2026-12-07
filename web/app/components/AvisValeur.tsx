"use client";

// Avis de valeur : complète l'estimation statistique par les annexes, les ajustements qualitatifs,
// la lecture micro-secteur / commune, les offres concurrentes et la restitution Net vendeur / FAI / acte en main.
// Tous les calculs de l'avis se font ici, en direct : seule la carte et les points d'intérêt appellent l'API.

import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { MapRef } from "react-map-gl/maplibre";
import { api } from "@/lib/api";
import { exporterPdf } from "@/lib/pdf";
import { dateFr, euros, moisAnnee, nombre, pct } from "@/lib/format";
import type { Adresse, BienSaisi, Methode, Poi, Resultat, Vente } from "@/lib/types";
import type { OffrePlacee } from "./CarteAvis";
import { TableMethodes } from "./Methodes";
import { Metrique } from "./Ui";

const CarteAvis = dynamic(() => import("./CarteAvis"), { ssr: false, loading: () => <p className="note">Chargement de la carte…</p> });

// ---------------------------------------------------------------- outils
const num = (s: string | number | null | undefined): number => {
  const v = Number(String(s ?? "").replace(/\s/g, "").replace(",", "."));
  return Number.isFinite(v) ? v : 0;
};
const mediane = (xs: number[]): number | null => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const arrondi = (x: number, pas = 1000) => Math.round(x / pas) * pas;
function distance(lat1: number, lon1: number, lat2: number, lon2: number) {
  const r = Math.PI / 180;
  const a = Math.sin(((lat2 - lat1) * r) / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(((lon2 - lon1) * r) / 2) ** 2;
  return 2 * 6_371_000 * Math.asin(Math.sqrt(a));
}

// ---------------------------------------------------------------- saisie
interface Ajustement {
  id: string;
  libelle: string;
  pct: string;
  actif: boolean;
  appartement?: boolean; // seulement pour les appartements
}

const AJUSTEMENTS: Ajustement[] = [
  { id: "dernier", libelle: "Dernier étage", pct: "3", actif: false, appartement: true },
  { id: "vue", libelle: "Vue dégagée", pct: "3", actif: false },
  { id: "etat", libelle: "État neuf / rénové récemment", pct: "5", actif: false },
  { id: "volume", libelle: "Double hauteur / volume atypique", pct: "3", actif: false },
  { id: "rdc", libelle: "Rez-de-chaussée", pct: "-5", actif: false, appartement: true },
  { id: "sans_asc", libelle: "Étage élevé sans ascenseur", pct: "-5", actif: false, appartement: true },
  { id: "vis_a_vis", libelle: "Vis-à-vis", pct: "-3", actif: false },
  { id: "travaux", libelle: "Travaux à prévoir", pct: "-8", actif: false },
  { id: "nuisances", libelle: "Nuisances (bruit, environnement bureaux…)", pct: "-4", actif: false },
];

interface Offre {
  id: string;
  titre: string;
  url: string;
  prix: string;
  surface: string;
  pieces: string;
  points: string;
  adresse: string;
  lat: number | null;
  lon: number | null;
}

interface Saisie {
  carrez: string;
  etage: string;
  nbEtages: string;
  ascenseur: string;
  annee: string;
  occupation: string;
  terrasse: string;
  pondTerrasse: string;
  balcon: string;
  pondBalcon: string;
  jardin: string;
  pondJardin: string;
  parkings: string;
  typeParking: "sous-sol" | "box" | "exterieur";
  enfilade: boolean;
  valeurPlace: string;
  cave: boolean;
  valeurCave: string;
  extension: string;
  pondExtension: string;
  taxeFonciere: string;
  charges: string;
  pointsForts: string;
  vigilance: string;
  ajustements: Ajustement[];
  socle: string;
  honoraires: string;
  notaire: string;
  ecart: string;
  neufM2: string;
  offres: Offre[];
}

const COEF_PARKING = { "sous-sol": 1, box: 1.15, exterieur: 0.6 } as const;
const DECOTE_ENFILADE = 0.8;
const BORNE_AJUSTEMENT = 0.25;

function saisieInitiale(r: Resultat, bien: BienSaisi): Saisie {
  const dep = r.dependances;
  const place = dep.mediane && dep.n >= 10 ? arrondi(dep.mediane, 500) : 12_000;
  return {
    carrez: String(bien.surface),
    etage: "",
    nbEtages: "",
    ascenseur: "",
    annee: "",
    occupation: "libre",
    terrasse: "",
    pondTerrasse: "40",
    balcon: "",
    pondBalcon: "25",
    jardin: "",
    pondJardin: "10",
    parkings: "0",
    typeParking: "sous-sol",
    enfilade: false,
    valeurPlace: String(place),
    cave: false,
    valeurCave: "4000",
    extension: "",
    pondExtension: "30",
    taxeFonciere: "",
    charges: "",
    pointsForts: "",
    vigilance: "",
    ajustements: AJUSTEMENTS.filter((a) => !a.appartement || bien.type_local === "Appartement").map((a) => ({ ...a })),
    socle: r.methodes.find((m) => m.retenue)?.code ?? r.methodes[0]?.code ?? "",
    honoraires: "4.5",
    notaire: "7.5",
    ecart: "4",
    neufM2: "",
    offres: [],
  };
}

// ---------------------------------------------------------------- sauvegarde dans le navigateur
// Une saisie par bien (adresse + type + surface + pièces), gardée dans le localStorage de ce navigateur
// uniquement : rien n'est envoyé au serveur. Le stockage peut être indisponible (navigation privée) : on ignore.
const PREFIXE = "estimmo:avis:";
const VERSION = 1;

function cleAvis(adresse: Adresse, bien: BienSaisi) {
  return `${PREFIXE}${adresse.label}|${bien.type_local}|${bien.surface}|${bien.pieces}`;
}

function lireSauvegarde(cle: string, defaut: Saisie): { saisie: Saisie; date: string } | null {
  try {
    const brut = window.localStorage.getItem(cle);
    if (!brut) return null;
    const d = JSON.parse(brut) as { v: number; date: string; saisie: Partial<Saisie> };
    if (d.v !== VERSION || !d.saisie) return null;
    // fusion avec les valeurs par défaut : un champ ajouté depuis la sauvegarde garde sa valeur par défaut
    const ajustements = defaut.ajustements.map((a) => {
      const x = d.saisie.ajustements?.find((y) => y.id === a.id);
      return x ? { ...a, pct: x.pct, actif: x.actif } : a;
    });
    return { saisie: { ...defaut, ...d.saisie, ajustements, offres: d.saisie.offres ?? [] }, date: d.date };
  } catch {
    return null;
  }
}

function ecrireSauvegarde(cle: string, saisie: Saisie) {
  try {
    window.localStorage.setItem(cle, JSON.stringify({ v: VERSION, date: new Date().toISOString(), saisie }));
  } catch {
    /* stockage plein ou interdit : l'avis fonctionne sans sauvegarde */
  }
}

function effacerSauvegarde(cle: string) {
  try {
    window.localStorage.removeItem(cle);
  } catch {
    /* rien à faire */
  }
}

// ---------------------------------------------------------------- calcul de l'avis
export interface CalculAvis {
  methode: Methode | undefined;
  surfaceRef: number;
  ppm2Socle: number;
  socle: number;
  annexes: { libelle: string; detail: string; valeur: number }[];
  totalAnnexes: number;
  ajustementBrut: number;
  ajustement: number;
  valeurAjustement: number;
  scenarios: { cle: string; libelle: string; nv: number; fai: number; acteEnMain: number; ppm2: number }[];
  honoraires: number;
  notaire: number;
}

function calculer(s: Saisie, r: Resultat, bien: BienSaisi): CalculAvis {
  const methode = r.methodes.find((m) => m.code === s.socle && m.prix != null) ?? r.methodes.find((m) => m.retenue);
  const surfaceRef = num(s.carrez) > 0 ? num(s.carrez) : bien.surface;
  const ppm2Socle = methode?.prix_m2 ?? r.estimation.prix_m2;
  const socle = ppm2Socle * surfaceRef;

  const annexes: CalculAvis["annexes"] = [];
  const surfPond = (libelle: string, m2: string, pond: string) => {
    if (num(m2) > 0)
      annexes.push({
        libelle,
        detail: `${nombre(num(m2))} m² × ${nombre(num(pond))} % × ${euros(ppm2Socle, 10)}/m²`,
        valeur: (num(m2) * num(pond) * ppm2Socle) / 100,
      });
  };
  surfPond("Terrasse", s.terrasse, s.pondTerrasse);
  surfPond("Balcon / loggia", s.balcon, s.pondBalcon);
  if (bien.type_local === "Appartement") surfPond("Jardin privatif", s.jardin, s.pondJardin);
  const n = Math.max(0, Math.round(num(s.parkings)));
  if (n > 0) {
    const coef = COEF_PARKING[s.typeParking] * (s.enfilade && n >= 2 ? DECOTE_ENFILADE : 1);
    annexes.push({
      libelle: `Stationnement (${n} place${n > 1 ? "s" : ""}, ${s.typeParking === "exterieur" ? "aérien" : s.typeParking}${
        n >= 2 ? (s.enfilade ? ", en enfilade" : ", indépendantes") : ""
      })`,
      detail: `${n} × ${euros(num(s.valeurPlace), 100)} × ${nombre(coef, 2)}`,
      valeur: n * num(s.valeurPlace) * coef,
    });
  }
  if (s.cave) annexes.push({ libelle: "Cave / cellier", detail: "forfait", valeur: num(s.valeurCave) });
  surfPond("Potentiel d'extension", s.extension, s.pondExtension);
  const totalAnnexes = annexes.reduce((t, a) => t + a.valeur, 0);

  const ajustementBrut = s.ajustements.filter((a) => a.actif).reduce((t, a) => t + num(a.pct) / 100, 0);
  const ajustement = Math.max(-BORNE_AJUSTEMENT, Math.min(BORNE_AJUSTEMENT, ajustementBrut));
  const valeurAjustement = socle * ajustement;

  const cible = arrondi(socle + valeurAjustement + totalAnnexes);
  const e = num(s.ecart) / 100;
  const honoraires = num(s.honoraires) / 100;
  const notaire = num(s.notaire) / 100;
  const scen = (cle: string, libelle: string, nv: number) => {
    const fai = arrondi(nv * (1 + honoraires));
    return { cle, libelle, nv, fai, acteEnMain: fai + nv * notaire, ppm2: nv / surfaceRef };
  };
  return {
    methode,
    surfaceRef,
    ppm2Socle,
    socle,
    annexes,
    totalAnnexes,
    ajustementBrut,
    ajustement,
    valeurAjustement,
    honoraires,
    notaire,
    scenarios: [
      scen("bas", "Fourchette basse · vente rapide", arrondi(cible * (1 - e))),
      scen("cible", "Prix cible recommandé · marché", cible),
      scen("haut", "Fourchette haute · test marché, sans urgence", arrondi(cible * (1 + e))),
    ],
  };
}

// ---------------------------------------------------------------- composant principal
interface Props {
  r: Resultat;
  adresse: Adresse;
  bien: BienSaisi;
  visible: boolean;
}

export default function AvisValeur({ r, adresse, bien, visible }: Props) {
  const cle = cleAvis(adresse, bien);
  const [s, setS] = useState<Saisie>(() => saisieInitiale(r, bien));
  const [reprise, setReprise] = useState<string | null>(null);
  const [pret, setPret] = useState(false);
  // reprise d'un avis enregistré (après le premier rendu : localStorage n'existe que dans le navigateur)
  useEffect(() => {
    const sv = lireSauvegarde(cle, saisieInitiale(r, bien));
    if (sv) {
      setS(sv.saisie);
      setReprise(sv.date);
    }
    setPret(true);
  }, [cle, r, bien]);
  useEffect(() => {
    if (pret) ecrireSauvegarde(cle, s);
  }, [cle, s, pret]);
  function reinitialiser() {
    if (!window.confirm("Effacer la saisie de cet avis (annexes, ajustements, offres) et repartir des valeurs par défaut ?")) return;
    effacerSauvegarde(cle);
    setS(saisieInitiale(r, bien));
    setReprise(null);
  }
  const maj = <K extends keyof Saisie>(k: K, v: Saisie[K]) => setS((x) => ({ ...x, [k]: v }));

  // filtres de la carte des comparables
  const [rayon, setRayon] = useState(500);
  const [ecartSurface, setEcartSurface] = useState(20);
  const [typologie, setTypologie] = useState<"toutes" | "meme" | "plusmoins1">("toutes");
  const [ventes, setVentes] = useState<Vente[]>([]);
  const [chargeVentes, setChargeVentes] = useState(false);
  const [erreurVentes, setErreurVentes] = useState<string | null>(null);

  useEffect(() => {
    let annule = false;
    setChargeVentes(true);
    setErreurVentes(null);
    api
      .carte(adresse, bien, { mode: "points", rayon_m: rayon, mois: 24, tous_types: false })
      .then((d) => !annule && setVentes(d.mode === "points" ? d.ventes : []))
      .catch((e) => !annule && setErreurVentes(e.message))
      .finally(() => !annule && setChargeVentes(false));
    return () => {
      annule = true;
    };
  }, [adresse, bien, rayon]);

  const [poi, setPoi] = useState<Poi[] | null>(null);
  const [erreurPoi, setErreurPoi] = useState<string | null>(null);
  useEffect(() => {
    api
      .poi(adresse.lat, adresse.lon)
      .then((p) => setPoi(p.categories))
      .catch((e) => setErreurPoi(e.message));
  }, [adresse]);

  const ventesVisibles = useMemo(
    () =>
      ventes.filter((v) => {
        if (Math.abs(v.surface / bien.surface - 1) > ecartSurface / 100) return false;
        if (typologie === "meme") return v.pieces === bien.pieces;
        if (typologie === "plusmoins1") return v.pieces != null && Math.abs(v.pieces - bien.pieces) <= 1;
        return true;
      }),
    [ventes, bien, ecartSurface, typologie],
  );

  const offresPlacees: OffrePlacee[] = s.offres
    .filter((o) => o.lat != null && o.lon != null && num(o.prix) > 0 && num(o.surface) > 0)
    .map((o) => ({
      id: o.id,
      titre: o.titre,
      url: o.url,
      prix: num(o.prix),
      surface: num(o.surface),
      pieces: num(o.pieces) || null,
      points: o.points,
      lat: o.lat!,
      lon: o.lon!,
    }));
  const offresValides = s.offres.filter((o) => num(o.prix) > 0 && num(o.surface) > 0);

  const synthese = {
    nDvf: ventesVisibles.length,
    medDvf: mediane(ventesVisibles.map((v) => v.prix_m2)),
    medDvfActu: mediane(ventesVisibles.map((v) => v.prix_m2_actualise)),
    nOffres: offresValides.length,
    medOffres: mediane(offresValides.map((o) => num(o.prix) / num(o.surface))),
  };

  const calc = useMemo(() => calculer(s, r, bien), [s, r, bien]);

  // ------------------------------------------------ export PDF : capture de la carte + impression
  const carteRef = useRef<MapRef | null>(null);
  const [imageCarte, setImageCarte] = useState<string | null>(null);
  const [impression, setImpression] = useState(false);
  function imprimer() {
    try {
      setImageCarte(carteRef.current?.getCanvas().toDataURL("image/png") ?? null);
    } catch {
      setImageCarte(null);
    }
    setImpression(true);
  }
  useEffect(() => {
    if (!impression) return;
    document.body.classList.add("impression-avis");
    const fin = () => {
      document.body.classList.remove("impression-avis");
      setImpression(false);
    };
    window.addEventListener("afterprint", fin, { once: true });
    const t = setTimeout(() => window.print(), 300); // laisse le temps au portail et à l'image de s'afficher
    return () => clearTimeout(t);
  }, [impression]);

  // ------------------------------------------------ export PDF : fichier téléchargé directement
  const ecranRef = useRef<HTMLDivElement>(null);
  const [pdfEnCours, setPdfEnCours] = useState(false);
  const [erreurPdf, setErreurPdf] = useState<string | null>(null);
  async function telechargerPdf() {
    const el = ecranRef.current?.querySelector<HTMLElement>(".avis-document");
    if (!el) return;
    setPdfEnCours(true);
    setErreurPdf(null);
    try {
      const jour = new Date().toISOString().slice(0, 10);
      const nom = adresse.label
        .normalize("NFD")
        .replace(/[\u0300-\u036f]/g, "")
        .replace(/[^A-Za-z0-9]+/g, "-")
        .replace(/^-|-$/g, "")
        .toLowerCase()
        .slice(0, 60);
      await exporterPdf(el, `avis-de-valeur-${nom}-${jour}.pdf`, `Estimmo · avis de valeur · ${adresse.label} · ${dateFr(jour)}`);
    } catch (e) {
      setErreurPdf(`Export PDF impossible : ${e instanceof Error ? e.message : String(e)}. Essayez « Imprimer ».`);
    } finally {
      setPdfEnCours(false);
    }
  }

  const doc = (carte: ReactNode) => (
    <DocumentAvis
      r={r}
      adresse={adresse}
      bien={bien}
      s={s}
      calc={calc}
      ventes={ventesVisibles}
      offres={s.offres}
      synthese={synthese}
      filtres={{ rayon, ecartSurface, typologie }}
      poi={poi}
      erreurPoi={erreurPoi}
      carte={carte}
    />
  );

  return (
    <div className="avis">
      <div className="avis-barre">
        <p className="note" style={{ margin: 0 }}>
          Complétez les informations ci-dessous : l&apos;avis se met à jour en direct. Les valeurs par défaut des annexes et des
          ajustements sont des repères à adapter. Saisie enregistrée automatiquement dans ce navigateur
          {reprise ? ` (avis repris, dernière modification le ${dateFr(reprise)})` : ""}.
        </p>
        <div className="avis-actions">
          <button className="bouton bouton-secondaire" type="button" onClick={reinitialiser}>
            Réinitialiser
          </button>
          <button className="bouton bouton-secondaire" type="button" onClick={imprimer}>
            🖨️ Imprimer
          </button>
          <button className="bouton" type="button" onClick={telechargerPdf} disabled={pdfEnCours} style={{ width: "auto", marginTop: 0 }}>
            {pdfEnCours ? "Génération du PDF…" : "📄 Télécharger le PDF"}
          </button>
        </div>
      </div>
      {erreurPdf && <div className="erreur">{erreurPdf}</div>}

      <Panneau s={s} maj={maj} setS={setS} r={r} bien={bien} poi={poi} />

      <div className="filtres avis-filtres">
        <label className="champ">
          Rayon de recherche
          <select value={rayon} onChange={(e) => setRayon(Number(e.target.value))}>
            {[300, 500, 1000, 2000].map((x) => (
              <option key={x} value={x}>
                {x < 1000 ? `${x} m` : `${x / 1000} km`}
              </option>
            ))}
          </select>
        </label>
        <label className="champ">
          Surface comparée
          <select value={ecartSurface} onChange={(e) => setEcartSurface(Number(e.target.value))}>
            {[10, 20, 30, 50, 1000].map((x) => (
              <option key={x} value={x}>
                {x === 1000 ? "Toutes surfaces" : `± ${x} % (${nombre(bien.surface * (1 - x / 100))}–${nombre(bien.surface * (1 + x / 100))} m²)`}
              </option>
            ))}
          </select>
        </label>
        <label className="champ">
          Typologie
          <select value={typologie} onChange={(e) => setTypologie(e.target.value as typeof typologie)}>
            <option value="toutes">Toutes</option>
            <option value="meme">Même nombre de pièces (T{bien.pieces})</option>
            <option value="plusmoins1">
              T{Math.max(1, bien.pieces - 1)} à T{bien.pieces + 1}
            </option>
          </select>
        </label>
      </div>
      {erreurVentes && <div className="erreur">{erreurVentes}</div>}
      {chargeVentes && <p className="note">Chargement des ventes…</p>}

      <div className="avis-ecran" ref={ecranRef}>
        {doc(
          <CarteAvis
            lat={adresse.lat}
            lon={adresse.lon}
            rayon={rayon}
            ventes={ventesVisibles}
            offres={offresPlacees}
            carteRef={carteRef}
            visible={visible}
          />,
        )}
      </div>

      {impression &&
        createPortal(
          <div className="avis-impression">
            {doc(imageCarte ? <img src={imageCarte} alt="Carte des biens comparables" className="carte-image" /> : null)}
          </div>,
          document.body,
        )}
    </div>
  );
}

// ---------------------------------------------------------------- panneau de saisie
function Panneau({
  s,
  maj,
  setS,
  r,
  bien,
  poi,
}: {
  s: Saisie;
  maj: <K extends keyof Saisie>(k: K, v: Saisie[K]) => void;
  setS: React.Dispatch<React.SetStateAction<Saisie>>;
  r: Resultat;
  bien: BienSaisi;
  poi: Poi[] | null;
}) {
  const champ = (k: keyof Saisie, libelle: string, props: React.InputHTMLAttributes<HTMLInputElement> = {}) => (
    <label className="champ">
      {libelle}
      <input value={String(s[k])} onChange={(e) => maj(k, e.target.value as never)} inputMode="decimal" {...props} />
    </label>
  );
  const dep = r.dependances;
  const appart = bien.type_local === "Appartement";

  // suggestions de points forts / de vigilance tirées des données
  const forts: string[] = [];
  const vigil: string[] = [];
  if (bien.etiquette_dpe && "AB".includes(bien.etiquette_dpe)) forts.push(`DPE ${bien.etiquette_dpe} : logement économe en énergie`);
  if (bien.etiquette_dpe && "FG".includes(bien.etiquette_dpe))
    vigil.push(`DPE ${bien.etiquette_dpe} : travaux énergétiques à prévoir, location progressivement interdite (loi Climat et résilience)`);
  const metro = poi?.find((p) => p.categorie === "metro_tram");
  if (metro?.distance_m != null && metro.distance_m <= 600)
    forts.push(`Métro / tram à ${metro.minutes_pied} min à pied${metro.plus_proche ? ` (${metro.plus_proche})` : ""}`);
  const gare = poi?.find((p) => p.categorie === "train");
  if (gare?.distance_m != null && gare.distance_m <= 1000) forts.push(`Gare à ${gare.minutes_pied} min à pied`);
  const comm = poi?.find((p) => p.categorie === "commerce");
  if (comm && comm.n_500m >= 3) forts.push("Commerces de proximité à moins de 500 m");
  if (comm && comm.n_1km === 0) vigil.push("Aucun commerce alimentaire à moins de 1 km");
  const parc = poi?.find((p) => p.categorie === "parc");
  if (parc?.distance_m != null && parc.distance_m <= 400) forts.push("Espace vert à moins de 5 min à pied");
  if (num(s.parkings) >= 2 && s.enfilade) vigil.push("Places de stationnement en enfilade");
  if (num(s.parkings) >= 1 && !s.enfilade) forts.push(`Stationnement (${num(s.parkings)} place${num(s.parkings) > 1 ? "s" : ""})`);
  if (num(s.terrasse) > 0) forts.push(`Terrasse de ${nombre(num(s.terrasse))} m²`);
  if (appart && num(s.etage) > 0 && num(s.etage) === num(s.nbEtages)) forts.push("Dernier étage");
  if (appart && num(s.etage) >= 3 && s.ascenseur === "non") vigil.push(`${num(s.etage)}e étage sans ascenseur`);
  if (s.occupation === "loué") vigil.push("Vendu loué : acquéreurs investisseurs uniquement, décote habituelle");
  const ajouter = (k: "pointsForts" | "vigilance", t: string) =>
    setS((x) => (x[k].split("\n").includes(t) ? x : { ...x, [k]: x[k] ? `${x[k]}\n${t}` : t }));

  const [nouvelle, setNouvelle] = useState<Omit<Offre, "id" | "lat" | "lon">>({
    titre: "",
    url: "",
    prix: "",
    surface: "",
    pieces: "",
    points: "",
    adresse: "",
  });
  const [ajout, setAjout] = useState(false);
  const [erreurOffre, setErreurOffre] = useState<string | null>(null);
  async function ajouterOffre() {
    if (!(num(nouvelle.prix) > 0 && num(nouvelle.surface) > 0)) return setErreurOffre("Indiquez au moins le prix FAI et la surface.");
    setAjout(true);
    setErreurOffre(null);
    let lat: number | null = null;
    let lon: number | null = null;
    if (nouvelle.adresse.trim().length >= 3) {
      try {
        const g = await api.geocode(nouvelle.adresse);
        if (g[0]) ({ lat, lon } = g[0]);
        else setErreurOffre("Adresse de l'annonce introuvable : l'offre est ajoutée sans position sur la carte.");
      } catch {
        setErreurOffre("Géocodage indisponible : l'offre est ajoutée sans position sur la carte.");
      }
    }
    setS((x) => ({ ...x, offres: [...x.offres, { ...nouvelle, id: `${Date.now()}`, lat, lon }] }));
    setNouvelle({ titre: "", url: "", prix: "", surface: "", pieces: "", points: "", adresse: "" });
    setAjout(false);
  }

  return (
    <div className="avis-panneau">
      <details className="plie" open>
        <summary>Fiche du bien</summary>
        <div className="grille">
          {champ("carrez", appart ? "Surface Carrez (m²)" : "Surface habitable (m²)")}
          {appart && champ("etage", "Étage")}
          {appart && champ("nbEtages", "Nombre d'étages de l'immeuble")}
          {appart && (
            <label className="champ">
              Ascenseur
              <select value={s.ascenseur} onChange={(e) => maj("ascenseur", e.target.value)}>
                <option value="">Non renseigné</option>
                <option value="oui">Oui</option>
                <option value="non">Non</option>
              </select>
            </label>
          )}
          {champ("annee", "Année de construction", { inputMode: "numeric" })}
          <label className="champ">
            Statut d&apos;occupation
            <select value={s.occupation} onChange={(e) => maj("occupation", e.target.value)}>
              <option value="libre">Libre</option>
              <option value="loué">Loué</option>
            </select>
          </label>
          {champ("taxeFonciere", "Taxe foncière annuelle (€)")}
          {appart && champ("charges", "Charges de copropriété annuelles (€)")}
        </div>
      </details>

      <details className="plie" open>
        <summary>Annexes valorisées</summary>
        {bien.a_dependance && (num(s.parkings) > 0 || s.cave) && (
          <div className="attention">
            Vous avez coché « cave, garage ou parking vendu avec » dans le formulaire : le modèle en tient déjà compte en
            partie. Pour ne pas compter deux fois ces annexes, relancez l&apos;estimation sans cette case.
          </div>
        )}
        <div className="grille">
          {champ("terrasse", "Terrasse (m²)")}
          {champ("pondTerrasse", "Pondération terrasse (%)")}
          {champ("balcon", "Balcon / loggia (m²)")}
          {champ("pondBalcon", "Pondération balcon (%)")}
          {appart && champ("jardin", "Jardin privatif (m²)")}
          {appart && champ("pondJardin", "Pondération jardin (%)")}
          {champ("parkings", "Places de stationnement", { inputMode: "numeric" })}
          <label className="champ">
            Type de stationnement
            <select value={s.typeParking} onChange={(e) => maj("typeParking", e.target.value as Saisie["typeParking"])}>
              <option value="sous-sol">Sous-sol (×1)</option>
              <option value="box">Box fermé (×1,15)</option>
              <option value="exterieur">Aérien / extérieur (×0,6)</option>
            </select>
          </label>
          {champ("valeurPlace", "Valeur d'une place (€)")}
          <label className="case" style={{ alignSelf: "end", paddingBottom: 8 }}>
            <input type="checkbox" checked={s.enfilade} onChange={(e) => maj("enfilade", e.target.checked)} />
            Places en enfilade (×0,8)
          </label>
          <label className="case" style={{ alignSelf: "end", paddingBottom: 8 }}>
            <input type="checkbox" checked={s.cave} onChange={(e) => maj("cave", e.target.checked)} />
            Cave / cellier
          </label>
          {s.cave && champ("valeurCave", "Valeur de la cave (€)")}
          {champ("extension", "Potentiel d'extension (m²)")}
          {champ("pondExtension", "Pondération extension (%)")}
        </div>
        <p className="note">
          Valeur d&apos;une place par défaut :{" "}
          {dep.mediane && dep.n >= 10
            ? `prix médian des ${nombre(dep.n)} dépendances vendues seules dans le secteur sur 3 ans (${euros(dep.p25 ?? 0, 500)} – ${euros(dep.p75 ?? 0, 500)}, DVF ne distingue pas parking, box et cave).`
            : "forfait de 12 000 € (trop peu de dépendances vendues seules dans le secteur pour un prix local)."}{" "}
          Extérieurs et extension : surface × pondération × prix/m² du socle.{" "}
          {!appart && "Le terrain de la maison est déjà pris en compte par l'estimation statistique."}
        </p>
      </details>

      <details className="plie" open>
        <summary>Ajustements qualitatifs</summary>
        <div className="ajustements">
          {s.ajustements.map((a, i) => (
            <div key={a.id} className="ajustement">
              <label className="case">
                <input
                  type="checkbox"
                  checked={a.actif}
                  onChange={(e) =>
                    setS((x) => ({ ...x, ajustements: x.ajustements.map((y, j) => (j === i ? { ...y, actif: e.target.checked } : y)) }))
                  }
                />
                {a.libelle}
              </label>
              <input
                className="petit"
                value={a.pct}
                inputMode="decimal"
                aria-label={`Pourcentage ${a.libelle}`}
                onChange={(e) =>
                  setS((x) => ({ ...x, ajustements: x.ajustements.map((y, j) => (j === i ? { ...y, pct: e.target.value } : y)) }))
                }
              />
              <span className="note">%</span>
            </div>
          ))}
        </div>
        <p className="note">
          Appliqués à la valeur socle (pas aux annexes), total borné à ±25 %. Repères usuels, pas des effets mesurés : l&apos;étage,
          la vue et l&apos;état ne figurent dans aucune base ouverte. Ne pas réappliquer le DPE, déjà pris en compte par le modèle
          s&apos;il est renseigné.
        </p>
      </details>

      <details className="plie" open>
        <summary>Points forts et points de vigilance</summary>
        <div className="deux-colonnes">
          <label className="champ">
            Points forts (+), un par ligne
            <textarea rows={4} value={s.pointsForts} onChange={(e) => maj("pointsForts", e.target.value)} />
          </label>
          <label className="champ">
            Points de vigilance (−), un par ligne
            <textarea rows={4} value={s.vigilance} onChange={(e) => maj("vigilance", e.target.value)} />
          </label>
        </div>
        {(forts.length > 0 || vigil.length > 0) && (
          <div className="puces-suggestion">
            <span className="note">Suggestions tirées des données :</span>
            {forts.map((t) => (
              <button key={t} type="button" className="puce plus" onClick={() => ajouter("pointsForts", t)}>
                + {t}
              </button>
            ))}
            {vigil.map((t) => (
              <button key={t} type="button" className="puce moins" onClick={() => ajouter("vigilance", t)}>
                − {t}
              </button>
            ))}
          </div>
        )}
      </details>

      <details className="plie">
        <summary>Offres en cours (concurrence directe) · {s.offres.length} saisie(s)</summary>
        <p className="note">
          Ajoutez les annonces repérées (Leboncoin, SeLoger, Ouest-France Immo…). Indiquez l&apos;adresse ou la rue pour les placer
          sur la carte. Elles sont gardées dans ce navigateur avec le reste de l&apos;avis, jamais envoyées au serveur.
        </p>
        <div className="grille">
          <label className="champ">
            Titre
            <input value={nouvelle.titre} onChange={(e) => setNouvelle({ ...nouvelle, titre: e.target.value })} placeholder="T3 avec balcon" />
          </label>
          <label className="champ">
            Lien de l&apos;annonce
            <input value={nouvelle.url} onChange={(e) => setNouvelle({ ...nouvelle, url: e.target.value })} placeholder="https://…" />
          </label>
          <label className="champ">
            Prix FAI (€)
            <input value={nouvelle.prix} inputMode="decimal" onChange={(e) => setNouvelle({ ...nouvelle, prix: e.target.value })} />
          </label>
          <label className="champ">
            Surface (m²)
            <input value={nouvelle.surface} inputMode="decimal" onChange={(e) => setNouvelle({ ...nouvelle, surface: e.target.value })} />
          </label>
          <label className="champ">
            Pièces
            <input value={nouvelle.pieces} inputMode="numeric" onChange={(e) => setNouvelle({ ...nouvelle, pieces: e.target.value })} />
          </label>
          <label className="champ">
            Adresse ou rue
            <input value={nouvelle.adresse} onChange={(e) => setNouvelle({ ...nouvelle, adresse: e.target.value })} placeholder="rue, commune" />
          </label>
          <label className="champ">
            Points clés
            <input value={nouvelle.points} onChange={(e) => setNouvelle({ ...nouvelle, points: e.target.value })} placeholder="dernier étage, parking" />
          </label>
        </div>
        <button className="bouton bouton-secondaire" type="button" onClick={ajouterOffre} disabled={ajout}>
          {ajout ? "Ajout…" : "Ajouter l'offre"}
        </button>
        {erreurOffre && <div className="attention">{erreurOffre}</div>}
        {s.offres.length > 0 && (
          <ul className="liste-offres">
            {s.offres.map((o) => (
              <li key={o.id}>
                {o.titre || "Annonce"} · {euros(num(o.prix), 1)} · {nombre(num(o.surface))} m²
                {o.lat == null && " · non placée"}
                <button type="button" onClick={() => setS((x) => ({ ...x, offres: x.offres.filter((y) => y.id !== o.id) }))}>
                  Retirer
                </button>
              </li>
            ))}
          </ul>
        )}
      </details>

      <details className="plie" open>
        <summary>Calcul et restitution</summary>
        <div className="grille">
          <label className="champ">
            Méthode servant de valeur socle
            <select value={s.socle} onChange={(e) => maj("socle", e.target.value)}>
              {r.methodes
                .filter((m) => m.prix != null)
                .map((m) => (
                  <option key={m.code} value={m.code}>
                    {m.nom} : {euros(m.prix_m2, 10)}/m²{m.retenue ? " (retenue)" : ""}
                  </option>
                ))}
            </select>
          </label>
          {champ("honoraires", "Honoraires d'agence (% du net vendeur)")}
          {champ("notaire", "Frais de notaire, ancien (%)")}
          {champ("ecart", "Écart des scénarios bas / haut (± %)")}
          {champ("neufM2", "Prix/m² d'un programme neuf concurrent (FAI, optionnel)")}
        </div>
        <p className="note">
          Frais de notaire de l&apos;ancien : environ 7 à 8 % selon le département (droits de mutation), environ 2 à 3 % dans le neuf.
          Calculés ici sur le net vendeur, quand les honoraires sont à la charge de l&apos;acquéreur.
        </p>
      </details>
    </div>
  );
}

// ---------------------------------------------------------------- document (écran et impression)
interface DocProps {
  r: Resultat;
  adresse: Adresse;
  bien: BienSaisi;
  s: Saisie;
  calc: CalculAvis;
  ventes: Vente[];
  offres: Offre[];
  synthese: { nDvf: number; medDvf: number | null; medDvfActu: number | null; nOffres: number; medOffres: number | null };
  filtres: { rayon: number; ecartSurface: number; typologie: string };
  poi: Poi[] | null;
  erreurPoi: string | null;
  carte: ReactNode;
}

function DocumentAvis({ r, adresse, bien, s, calc, ventes, offres, synthese, filtres, poi, erreurPoi, carte }: DocProps) {
  const e = r.estimation;
  const appart = bien.type_local === "Appartement";
  const lignes = (t: string) => t.split("\n").map((x) => x.trim()).filter(Boolean);
  const cible = calc.scenarios[1];
  // les ventes DVF comparées incluent rarement terrasse et parkings : on compare le prix/m² hors annexes
  const ppm2HorsAnnexes = (cible.nv - calc.totalAnnexes) / calc.surfaceRef;
  const horsAnnexes = cible.nv - calc.totalAnnexes;
  const horsFourchette = horsAnnexes < e.prix_bas || horsAnnexes > e.prix_haut;
  const neuf = num(s.neufM2) > 0 ? num(s.neufM2) * calc.surfaceRef : null;
  const ecartOffres = synthese.medOffres && synthese.medDvf ? synthese.medOffres / synthese.medDvf - 1 : null;
  const aujourdhui = new Date().toISOString().slice(0, 10);
  const caract: [string, string][] = [
    ["Type", `${bien.type_local}, T${bien.pieces}`],
    [appart ? "Surface Carrez" : "Surface habitable", `${nombre(calc.surfaceRef)} m²`],
    ...(appart && s.etage
      ? [["Étage", `${s.etage}${s.nbEtages ? ` / ${s.nbEtages}` : ""}${s.ascenseur ? `, ascenseur : ${s.ascenseur}` : ""}`] as [string, string]]
      : []),
    ...(!appart && bien.terrain ? [["Terrain", `${nombre(bien.terrain)} m²`] as [string, string]] : []),
    ["Construction", s.annee || bien.periode || "n.r."],
    ["DPE", bien.etiquette_dpe ? `${bien.etiquette_dpe}${bien.energie_chauffage ? ` · chauffage ${bien.energie_chauffage}` : ""}` : "n.r."],
    ["Occupation", s.occupation === "loué" ? "Loué" : "Libre"],
    ...(num(s.taxeFonciere) > 0 ? [["Taxe foncière", `${euros(num(s.taxeFonciere), 1)} / an`] as [string, string]] : []),
    ...(num(s.charges) > 0 ? [["Charges de copropriété", `${euros(num(s.charges), 1)} / an`] as [string, string]] : []),
  ];

  return (
    <article className="avis-document">
      <header className="avis-entete">
        <div>
          <div className="avis-surtitre">Avis de valeur · Estimmo</div>
          <h2>{adresse.label}</h2>
          <div className="note">
            Établi le {dateFr(aujourdhui)} · ventes DVF connues jusqu&apos;au {moisAnnee(e.date_ref)} · prix actualisés au{" "}
            {e.trimestre_ref}
          </div>
        </div>
        <div className="avis-prix-cle">
          <div className="note">Prix cible recommandé (net vendeur)</div>
          <div className="avis-prix">{euros(cible.nv, 1000)}</div>
          <div className="note">
            {euros(cible.fai, 1000)} FAI · {euros(cible.ppm2, 10)}/m²
          </div>
        </div>
      </header>

      {/* ---------------------------------------------------- 1. fiche */}
      <section className="avis-section">
        <h3>1. Le bien</h3>
        <div className="deux-colonnes">
          <dl className="fiche-liste">
            {caract.map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <div>
            <h4>Annexes</h4>
            {calc.annexes.length ? (
              <ul className="sans-puce">
                {calc.annexes.map((a) => (
                  <li key={a.libelle}>
                    {a.libelle} : <strong>{euros(a.valeur, 500)}</strong> <span className="note">({a.detail})</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="note">Aucune annexe renseignée.</p>
            )}
          </div>
        </div>
        {(lignes(s.pointsForts).length > 0 || lignes(s.vigilance).length > 0) && (
          <div className="deux-colonnes">
            <div>
              <h4>Points forts</h4>
              <ul className="liste-plus">
                {lignes(s.pointsForts).map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4>Points de vigilance</h4>
              <ul className="liste-moins">
                {lignes(s.vigilance).map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>

      {/* ---------------------------------------------------- 2. carte */}
      <section className="avis-section">
        <h3>2. Positionnement sur le micro-marché</h3>
        <div className="synthese-carte">
          <div>
            <span className="note">Prix/m² médian des ventes DVF visibles</span>
            <strong>{synthese.medDvf != null ? euros(synthese.medDvf, 10) : "n.d."}</strong>
            <span className="note">
              {synthese.nDvf} vente(s) · actualisé {synthese.medDvfActu != null ? euros(synthese.medDvfActu, 10) : "n.d."}
            </span>
          </div>
          <div>
            <span className="note">Prix/m² médian des offres en cours (FAI)</span>
            <strong>{synthese.medOffres != null ? euros(synthese.medOffres, 10) : "–"}</strong>
            <span className="note">{synthese.nOffres} offre(s) saisie(s)</span>
          </div>
          <div>
            <span className="note">Prix/m² du bien, hors annexes (net vendeur)</span>
            <strong>{euros(ppm2HorsAnnexes, 10)}</strong>
            <span className="note">{synthese.medDvf ? `${pct(ppm2HorsAnnexes / synthese.medDvf - 1)} vs ventes visibles` : ""}</span>
          </div>
        </div>
        {carte}
        <p className="note">
          Ventes DVF des 24 derniers mois, {bien.type_local.toLowerCase()}s à moins de{" "}
          {filtres.rayon < 1000 ? `${filtres.rayon} m` : `${filtres.rayon / 1000} km`}
          {filtres.ecartSurface < 1000 ? `, surface à ± ${filtres.ecartSurface} %` : ""}
          {filtres.typologie === "meme" ? `, T${bien.pieces}` : filtres.typologie === "plusmoins1" ? `, T${bien.pieces - 1} à T${bien.pieces + 1}` : ""}.
          Position : centre de la parcelle cadastrale. Conformément aux conditions d&apos;utilisation de DVF, le numéro de rue
          n&apos;est pas affiché.
        </p>
        {ventes.length > 0 && (
          <div className="tableau-conteneur avis-tableau">
            <table className="tableau">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Voie</th>
                  <th className="nombre">Surface</th>
                  <th className="nombre">Pièces</th>
                  <th className="nombre">Prix vendu</th>
                  <th className="nombre">Prix/m²</th>
                  <th>DPE</th>
                  <th className="nombre">Distance</th>
                </tr>
              </thead>
              <tbody>
                {[...ventes]
                  .sort((a, b) => a.distance_m - b.distance_m)
                  .slice(0, 25)
                  .map((v, i) => (
                    <tr key={i}>
                      <td>{dateFr(v.date)}</td>
                      <td>
                        {v.voie}
                        {v.commune ? `, ${v.commune}` : ""}
                      </td>
                      <td className="nombre">{nombre(v.surface)} m²</td>
                      <td className="nombre">{v.pieces ?? ""}</td>
                      <td className="nombre">{euros(v.prix, 1)}</td>
                      <td className="nombre">{euros(v.prix_m2, 10)}</td>
                      <td>{v.dpe ?? ""}</td>
                      <td className="nombre">{nombre(v.distance_m)} m</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
        {ventes.length > 25 && <p className="note">Les 25 ventes les plus proches sur {ventes.length}.</p>}
        {offres.length > 0 && (
          <>
            <h4>Offres en cours</h4>
            <div className="tableau-conteneur avis-tableau">
              <table className="tableau">
                <thead>
                  <tr>
                    <th>Annonce</th>
                    <th className="nombre">Surface</th>
                    <th className="nombre">Pièces</th>
                    <th className="nombre">Prix FAI</th>
                    <th className="nombre">Prix/m² FAI</th>
                    <th className="nombre">Distance</th>
                    <th>Points clés</th>
                  </tr>
                </thead>
                <tbody>
                  {offres.map((o) => (
                    <tr key={o.id}>
                      <td>{o.url ? <a href={o.url} target="_blank" rel="noopener noreferrer">{o.titre || "Annonce"} ↗</a> : o.titre || "Annonce"}</td>
                      <td className="nombre">{nombre(num(o.surface))} m²</td>
                      <td className="nombre">{o.pieces}</td>
                      <td className="nombre">{euros(num(o.prix), 1)}</td>
                      <td className="nombre">{num(o.surface) > 0 ? euros(num(o.prix) / num(o.surface), 10) : ""}</td>
                      <td className="nombre">
                        {o.lat != null && o.lon != null ? `${nombre(distance(adresse.lat, adresse.lon, o.lat, o.lon))} m` : ""}
                      </td>
                      <td style={{ whiteSpace: "normal" }}>{o.points}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      {/* ---------------------------------------------------- 3. environnement */}
      <section className="avis-section">
        <h3>3. Environnement et proximité</h3>
        {poi ? (
          <div className="tableau-conteneur avis-tableau">
            <table className="tableau">
              <thead>
                <tr>
                  <th>Catégorie</th>
                  <th>Le plus proche</th>
                  <th className="nombre">Distance</th>
                  <th className="nombre">À pied</th>
                  <th className="nombre">À 500 m</th>
                  <th className="nombre">À 1 km</th>
                </tr>
              </thead>
              <tbody>
                {poi.map((p) => (
                  <tr key={p.categorie}>
                    <td>{p.libelle}</td>
                    <td>{p.distance_m != null ? p.plus_proche || "(sans nom)" : "aucun à moins de 1 km"}</td>
                    <td className="nombre">{p.distance_m != null ? `${nombre(p.distance_m)} m` : ""}</td>
                    <td className="nombre">{p.minutes_pied != null ? `${p.minutes_pied} min` : ""}</td>
                    <td className="nombre">{p.n_500m}</td>
                    <td className="nombre">{p.n_1km}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="note">{erreurPoi ?? "Chargement des points d'intérêt…"}</p>
        )}
        <p className="note">
          Source : OpenStreetMap. Distances à vol d&apos;oiseau, temps à pied estimé (détour de 30 %, 4,8 km/h). Urbanisme (PLU,
          permis de construire) et connectivité : à consulter sur le{" "}
          <a href="https://www.geoportail-urbanisme.gouv.fr/" target="_blank" rel="noopener noreferrer">
            Géoportail de l&apos;urbanisme
          </a>{" "}
          et{" "}
          <a href="https://maconnexioninternet.arcep.fr/" target="_blank" rel="noopener noreferrer">
            Ma connexion internet (Arcep)
          </a>
          .
        </p>
      </section>

      {/* ---------------------------------------------------- 4. marché */}
      <section className="avis-section">
        <h3>4. Marché local</h3>
        <div className="tableau-conteneur avis-tableau">
          <table className="tableau">
            <thead>
              <tr>
                <th>Périmètre ({bien.type_local.toLowerCase()}s)</th>
                <th className="nombre">Prix/m² médian 12 mois</th>
                <th className="nombre">Ventes 12 mois</th>
                <th className="nombre">12 mois précédents</th>
                <th className="nombre">Évolution</th>
              </tr>
            </thead>
            <tbody>
              {r.marche_local.map((l) => (
                <tr key={l.perimetre}>
                  <td>{l.perimetre}</td>
                  <td className="nombre">{l.prix_m2_12m != null ? euros(l.prix_m2_12m, 10) : "trop peu de ventes"}</td>
                  <td className="nombre">{nombre(l.ventes_12m)}</td>
                  <td className="nombre">{l.prix_m2_12m_prec != null ? euros(l.prix_m2_12m_prec, 10) : ""}</td>
                  <td className="nombre">{pct(l.evol_12m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <MarcheCommentaire r={r} />
        <ul className="sans-puce">
          {ecartOffres != null && (
            <li>
              Écart offres en cours / ventes actées : <strong>{pct(ecartOffres)}</strong> sur le prix/m² médian. Indicateur
              approché de la marge de négociation (les offres sont FAI, les ventes DVF hors frais d&apos;agence en général, et
              les biens ne sont pas les mêmes).
            </li>
          )}
          <li className="note">
            Taux de négociation réel et rapport ventes / mises en vente : non disponibles en données ouvertes.
          </li>
        </ul>
      </section>

      {/* ---------------------------------------------------- 5. calcul */}
      <section className="avis-section">
        <h3>5. Calcul détaillé</h3>
        <h4>Ce que donne chaque méthode statistique</h4>
        <TableMethodes methodes={r.methodes} compact />
        <h4>Décomposition de l&apos;avis</h4>
        <table className="tableau decomposition">
          <tbody>
            <tr>
              <td>
                Valeur socle : {nombre(calc.surfaceRef)} m² × {euros(calc.ppm2Socle, 10)}/m²
                <div className="note">{calc.methode?.nom ?? "méthode retenue"}</div>
              </td>
              <td className="nombre">{euros(calc.socle, 500)}</td>
            </tr>
            {calc.annexes.map((a) => (
              <tr key={a.libelle}>
                <td>
                  + {a.libelle}
                  <div className="note">{a.detail}</div>
                </td>
                <td className="nombre">{euros(a.valeur, 500)}</td>
              </tr>
            ))}
            {s.ajustements
              .filter((a) => a.actif)
              .map((a) => (
                <tr key={a.id}>
                  <td>
                    {num(a.pct) >= 0 ? "+" : "−"} {a.libelle} ({pct(num(a.pct) / 100)} du socle)
                  </td>
                  <td className="nombre">{euros(calc.socle * (num(a.pct) / 100), 500)}</td>
                </tr>
              ))}
            {calc.ajustement !== calc.ajustementBrut && (
              <tr>
                <td colSpan={2} className="note">
                  Ajustements bornés à {pct(calc.ajustement)} (total saisi {pct(calc.ajustementBrut)}).
                </td>
              </tr>
            )}
            <tr className="total">
              <td>Prix cible net vendeur</td>
              <td className="nombre">{euros(cible.nv, 1000)}</td>
            </tr>
          </tbody>
        </table>
        {horsFourchette && (
          <div className="attention">
            Hors annexes, le prix cible ({euros(horsAnnexes, 1000)}) sort de la fourchette statistique à 80 % (
            {euros(e.prix_bas, 5000)} – {euros(e.prix_haut, 5000)}) : les ajustements qualitatifs doivent pouvoir se justifier
            auprès d&apos;un acquéreur.
          </div>
        )}

        <div className="scenarios">
          {calc.scenarios.map((sc) => (
            <div key={sc.cle} className={`scenario ${sc.cle}`}>
              <div className="note">{sc.libelle}</div>
              <div className="scenario-prix">{euros(sc.nv, 1000)}</div>
              <div className="note">net vendeur · {euros(sc.ppm2, 10)}/m²</div>
              <div>
                <strong>{euros(sc.fai, 1000)}</strong> FAI
              </div>
              <div className="note">Acte en main : {euros(sc.acteEnMain, 1000)}</div>
            </div>
          ))}
        </div>
        <p className="note">
          FAI = net vendeur + {pct(calc.honoraires, false)} d&apos;honoraires. Acte en main = FAI + frais de notaire estimés (
          {pct(calc.notaire, false)} du net vendeur). Scénarios bas et haut : ±{nombre(num(s.ecart))} % autour du prix cible.
        </p>
        {neuf != null && (
          <div className="info">
            Coût acquéreur, comparaison avec le neuf (même surface) : ancien au prix cible{" "}
            <strong>{euros(cible.acteEnMain, 1000)}</strong> acte en main, neuf <strong>{euros(neuf * 1.025, 1000)}</strong> (
            {euros(num(s.neufM2), 10)}/m² FAI + 2,5 % de frais réduits), soit un écart de {pct(cible.acteEnMain / (neuf * 1.025) - 1)}.
          </div>
        )}
      </section>

      {/* ---------------------------------------------------- 6. stratégie */}
      <section className="avis-section">
        <h3>6. Stratégie de mise en vente</h3>
        <p>
          Les premières semaines de diffusion concentrent l&apos;attention des acquéreurs déjà en recherche, qui comparent
          immédiatement l&apos;annonce aux biens en concurrence. Un prix affiché nettement au-dessus du marché réduit le nombre
          de visites pendant cette période, et le bien perd ensuite de son attrait à mesure que l&apos;annonce vieillit.
        </p>
        <h4>Plan d&apos;action à J+30</h4>
        <ul>
          <li>
            Visites nombreuses et offre(s) proche(s) du prix affiché : prix juste, maintenir.
          </li>
          <li>Visites nombreuses sans offre : un défaut est rédhibitoire ou le prix est au-dessus du marché ; recueillir les retours, envisager le prix cible.</li>
          <li>Peu de visites : l&apos;annonce ou le prix ne convainc pas face aux offres concurrentes ; revoir photos et prix vers le scénario bas.</li>
          <li>Comparer l&apos;annonce aux nouvelles offres et aux ventes DVF publiées entre-temps (mises à jour en avril et en octobre).</li>
        </ul>
      </section>

      <footer className="avis-pied note">
        Avis de valeur indicatif, établi à partir des ventes réelles (DVF, DGFiP), des DPE (ADEME), d&apos;OpenStreetMap et des
        informations saisies. Ce n&apos;est pas une expertise : l&apos;état réel, la vue et les nuisances ne sont pris en compte
        qu&apos;à travers les ajustements déclarés. Estimation statistique : {euros(e.prix, 5000)} (fourchette à 80 % :{" "}
        {euros(e.prix_bas, 5000)} – {euros(e.prix_haut, 5000)}, méthode {e.methode}, confiance {e.confiance_label.toLowerCase()}).
      </footer>
    </article>
  );
}

function MarcheCommentaire({ r }: { r: Resultat }) {
  const [micro, commune] = r.marche_local;
  if (!micro?.prix_m2_12m || !commune?.prix_m2_12m) return null;
  const e = micro.prix_m2_12m / commune.prix_m2_12m - 1;
  return (
    <p>
      Le micro-secteur se vend <strong>{pct(e)}</strong> par rapport à la commune
      {Math.abs(e) >= 0.08
        ? " : une estimation au prix moyen de la commune serait trompeuse ici, d'où la valeur socle calculée au plus près du bien."
        : " : écart modéré, les deux lectures concordent."}
      {micro.ventes_12m < 10 && " Attention, peu de ventes sur 12 mois dans le micro-secteur."}
    </p>
  );
}
