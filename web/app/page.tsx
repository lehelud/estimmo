"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { euros, moisAnnee, pct } from "@/lib/format";
import type { Adresse, BienSaisi, Options, Resultat } from "@/lib/types";
import AvisValeur from "./components/AvisValeur";
import Formulaire from "./components/Formulaire";
import { OngletMethodes } from "./components/Methodes";
import { Methode, OngletFiabilite, OngletLocation, OngletPrix, OngletTendances } from "./components/Onglets";
import { Metrique, Plie } from "./components/Ui";

// MapLibre a besoin du navigateur (window) : pas de rendu serveur pour la carte.
const CarteVentes = dynamic(() => import("./components/CarteVentes"), {
  ssr: false,
  loading: () => <p className="note">Chargement de la carte…</p>,
});

const ONGLETS = [
  ["carte", "🗺️ Ventes autour"],
  ["methodes", "🧮 Prix par méthode"],
  ["avis", "📄 Avis de valeur"],
  ["location", "🔑 Location"],
  ["prix", "📊 Ce qui fait le prix"],
  ["tendances", "📈 Tendances récentes"],
  ["fiabilite", "🧪 Fiabilité"],
  ["methode", "📘 Méthode"],
] as const;
type Onglet = (typeof ONGLETS)[number][0];

export default function Accueil() {
  const [options, setOptions] = useState<Options | null>(null);
  const [enCours, setEnCours] = useState(false);
  const [erreur, setErreur] = useState<string | null>(null);
  const [res, setRes] = useState<{ adresse: Adresse; bien: BienSaisi; r: Resultat } | null>(null);
  const [onglet, setOnglet] = useState<Onglet>("carte");
  const resultatRef = useRef<HTMLElement>(null);

  useEffect(() => {
    api.options().then(setOptions).catch(() => setOptions(null));
  }, []);

  async function estimer(adresse: Adresse, bien: BienSaisi) {
    setEnCours(true);
    setErreur(null);
    try {
      const r = await api.estimation(adresse, bien);
      setRes({ adresse, bien, r });
      setTimeout(() => resultatRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    } catch (e) {
      setErreur(e instanceof Error ? e.message : String(e));
    } finally {
      setEnCours(false);
    }
  }

  const e = res?.r.estimation;

  return (
    <main className="page">
      <header className="entete">
        <h1>
          🏠 <span>Estimmo</span>
        </h1>
        <p>
          Prix de vente et loyer d&apos;une maison ou d&apos;un appartement ancien, à partir des ventes réelles (DVF, DGFiP), des
          DPE (ADEME) et de la Carte des loyers (ministère du Logement).
        </p>
      </header>
      <div className="avertissement">
        ⚠️ <strong>Ceci n&apos;est pas une expertise.</strong> L&apos;outil ne voit ni la vue, ni l&apos;état réel du logement, ni
        les nuisances, ni l&apos;étage ou l&apos;extérieur. Il donne un ordre de grandeur statistique et sa marge d&apos;erreur.
      </div>

      <Formulaire options={options} enCours={enCours} surEstimer={estimer} />
      {erreur && <div className="erreur">{erreur}</div>}

      {res && e && (
        <section className="carte-bloc" ref={resultatRef}>
          <h2>3. Estimation</h2>
          <div className="metriques">
            <Metrique libelle="Prix estimé" valeur={euros(e.prix, 5000)} />
            <Metrique libelle="Fourchette à 80 %" valeur={`${euros(e.prix_bas, 5000)} – ${euros(e.prix_haut, 5000)}`} />
            <Metrique libelle="Prix au m²" valeur={euros(e.prix_m2, 10)} />
            <Metrique libelle="Confiance" valeur={`${e.confiance_label} (${e.confiance}/100)`} />
          </div>
          <p className="note">
            Méthode retenue pour ce secteur : <strong>{e.methode}</strong> · {e.n_comparables} ventes comparables
            {e.rayon_m ? ` dans un rayon de ${Math.round(e.rayon_m)} m` : " (zone élargie)"} · prix actualisés au{" "}
            {e.trimestre_ref} (dernières ventes DVF connues : {moisAnnee(e.date_ref)}).
          </p>
          {e.alertes.map((a) => (
            <div key={a} className="info">
              {a}
            </div>
          ))}
          {e.effet_dpe != null && (
            <p>
              Les informations DPE / chauffage saisies sont associées à un écart d&apos;environ <strong>{pct(e.effet_dpe)}</strong>{" "}
              par rapport à un logement comparable dont on ne connaît pas le DPE.{" "}
              <em>Estimation statistique (association, pas un effet causal) : ce n&apos;est pas le gain d&apos;une rénovation.</em>
            </p>
          )}

          <nav className="onglets" role="tablist">
            {ONGLETS.map(([id, titre]) => (
              <button key={id} role="tab" aria-selected={onglet === id} className={onglet === id ? "actif" : ""} onClick={() => setOnglet(id)}>
                {titre}
              </button>
            ))}
          </nav>
          <div role="tabpanel">
            {onglet === "carte" && (
              <CarteVentes adresse={res.adresse} bien={res.bien} prixM2Estime={e.prix_m2} comparables={res.r.comparables} />
            )}
            {onglet === "methodes" && <OngletMethodes r={res.r} />}
            {/* l'avis reste monté quand on change d'onglet : la saisie n'est pas perdue */}
            <div style={{ display: onglet === "avis" ? "block" : "none" }}>
              <AvisValeur
                key={`${res.adresse.label}-${JSON.stringify(res.bien)}-${res.r.estimation.prix}`}
                r={res.r}
                adresse={res.adresse}
                bien={res.bien}
                visible={onglet === "avis"}
              />
            </div>
            {onglet === "location" && <OngletLocation r={res.r} bien={res.bien} />}
            {onglet === "prix" && <OngletPrix r={res.r} />}
            {onglet === "tendances" && <OngletTendances r={res.r} bien={res.bien} />}
            {onglet === "fiabilite" && <OngletFiabilite r={res.r} />}
            {onglet === "methode" && <Methode />}
          </div>
        </section>
      )}

      {!res && (
        <Plie titre="📘 Comment est calculée l'estimation ? (méthode détaillée)">
          <Methode />
        </Plie>
      )}

      <footer className="pied">
        Sources :{" "}
        <a href="https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/">DVF géolocalisées</a> (Etalab) ·{" "}
        <a href="https://data.ademe.fr/datasets/dpe03existant">DPE logements existants</a> (ADEME) ·{" "}
        <a href="https://www.data.gouv.fr/fr/datasets/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2025/">
          Carte des loyers
        </a>{" "}
        (ministère du Logement) ·{" "}
        <a href="https://geoservices.ign.fr/documentation/services/services-geoplateforme/geocodage">Géocodage Géoplateforme</a> (IGN)
        · fond de carte © OpenStreetMap / OpenFreeMap. Hors couverture : Bas-Rhin, Haut-Rhin, Moselle, Mayotte. Conformément aux
        CGU DVF, aucun numéro de rue n&apos;est affiché, le site n&apos;est pas indexé et aucune donnée personnelle n&apos;est
        conservée.
      </footer>
    </main>
  );
}
