"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { dateFr } from "@/lib/format";
import type { Adresse, BienSaisi, Dpe, Options } from "@/lib/types";

const INCONNU = "";

interface Props {
  options: Options | null;
  enCours: boolean;
  surEstimer: (adresse: Adresse, bien: BienSaisi) => void;
}

export default function Formulaire({ options, enCours, surEstimer }: Props) {
  // ---------------------------------------------------------------- adresse
  const [q, setQ] = useState("");
  const [suggestions, setSuggestions] = useState<Adresse[]>([]);
  const [adresse, setAdresse] = useState<Adresse | null>(null);
  const [erreurGeo, setErreurGeo] = useState<string | null>(null);
  const minuteur = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (adresse || q.trim().length < 3) {
      setSuggestions([]);
      return;
    }
    const ctrl = new AbortController();
    if (minuteur.current) clearTimeout(minuteur.current);
    minuteur.current = setTimeout(() => {
      api
        .geocode(q, ctrl.signal)
        .then((r) => {
          setSuggestions(r);
          setErreurGeo(r.length ? null : "Aucune adresse trouvée. Précisez la commune ou le code postal.");
        })
        .catch((e) => {
          if (e?.name !== "AbortError") setErreurGeo(e.message);
        });
    }, 300);
    return () => ctrl.abort();
  }, [q, adresse]);

  // ---------------------------------------------------------------- DPE à l'adresse
  const [dpes, setDpes] = useState<Dpe[]>([]);
  const [dpeChoisi, setDpeChoisi] = useState(-1);
  useEffect(() => {
    setDpes([]);
    setDpeChoisi(-1);
    if (adresse?.id_ban && adresse.type === "housenumber") api.dpe(adresse.id_ban).then(setDpes).catch(() => setDpes([]));
  }, [adresse]);

  // ---------------------------------------------------------------- caractéristiques
  const [type, setType] = useState<"Appartement" | "Maison">("Appartement");
  // Valeurs gardées en texte pendant la saisie : on peut vider le champ sans qu'un 0 réapparaisse.
  const [surface, setSurface] = useState("65");
  const [pieces, setPieces] = useState("3");
  const [terrain, setTerrain] = useState("");
  const [dependance, setDependance] = useState(false);
  const [etiquette, setEtiquette] = useState(INCONNU);
  const [energie, setEnergie] = useState(INCONNU);
  const [installation, setInstallation] = useState(INCONNU);
  const [periode, setPeriode] = useState(INCONNU);
  const [detailsOuverts, setDetailsOuverts] = useState(false);

  function preRemplir(k: number) {
    setDpeChoisi(k);
    if (k < 0) return;
    const d = dpes[k];
    setType(d.type_batiment === "maison" ? "Maison" : "Appartement");
    if (d.surface_dpe) setSurface(String(Math.round(d.surface_dpe)));
    const dans = (liste: string[] | undefined, v: string | null) => (v && liste?.includes(v) ? v : INCONNU);
    setEtiquette(dans(options?.etiquettes, d.etiquette_dpe));
    setEnergie(dans(options?.energies, d.energie_chauffage));
    setInstallation(dans(options?.installations, d.type_installation_chauffage));
    setPeriode(dans(options?.periodes, d.periode_construction));
    setDetailsOuverts(true);
  }

  function libelleDpe(d: Dpe) {
    const surf = d.surface_dpe ? `${Math.round(d.surface_dpe)} m²` : "surface ?";
    const t = d.type_batiment ? d.type_batiment[0].toUpperCase() + d.type_batiment.slice(1) : "?";
    return `${t} · ${surf} · DPE ${d.etiquette_dpe ?? "?"} · ${d.energie_chauffage ?? "?"} · ${dateFr(d.date_dpe)}`;
  }

  function soumettre(e: React.FormEvent) {
    e.preventDefault();
    if (!adresse) return;
    const v = (x: string) => (x === INCONNU ? null : x);
    surEstimer(adresse, {
      type_local: type,
      surface: Number(surface),
      pieces: Number(pieces),
      terrain: type === "Maison" && Number(terrain) > 0 ? Number(terrain) : null,
      a_dependance: dependance,
      etiquette_dpe: v(etiquette),
      energie_chauffage: v(energie),
      installation: v(installation),
      periode: v(periode),
    });
  }

  const choix = (liste: string[] | undefined, val: string, set: (s: string) => void, libelle: string) => (
    <label className="champ">
      {libelle}
      <select value={val} onChange={(e) => set(e.target.value)}>
        <option value={INCONNU}>Je ne sais pas</option>
        {(liste ?? []).map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <form onSubmit={soumettre}>
      <section className="carte-bloc">
        <h2>1. Adresse du bien</h2>
        {!adresse ? (
          <div className="recherche">
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="ex. 12 rue de la Monnaie, Rennes"
              aria-label="Adresse"
              autoComplete="off"
            />
            {suggestions.length > 0 && (
              <ul className="suggestions">
                {suggestions.map((s) => (
                  <li key={`${s.label}-${s.lat}`}>
                    <button
                      type="button"
                      onClick={() => {
                        setAdresse(s);
                        setQ(s.label);
                        setSuggestions([]);
                      }}
                    >
                      {s.label}
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {erreurGeo && q.trim().length >= 3 && <p className="note">{erreurGeo}</p>}
          </div>
        ) : (
          <div className="adresse-choisie">
            📍 <strong>{adresse.label}</strong>
            <button type="button" onClick={() => setAdresse(null)}>
              Modifier
            </button>
          </div>
        )}

        {dpes.length > 0 && (
          <details className="plie" open>
            <summary>🔎 {dpes.length} DPE trouvé(s) à cette adresse : est-ce votre logement ?</summary>
            <label className="champ">
              Pré-remplir avec
              <select value={dpeChoisi} onChange={(e) => preRemplir(Number(e.target.value))}>
                <option value={-1}>Non / aucun de ceux-ci</option>
                {dpes.map((d, k) => (
                  <option key={d.numero_dpe ?? k} value={k}>
                    {libelleDpe(d)}
                  </option>
                ))}
              </select>
            </label>
          </details>
        )}
      </section>

      <section className="carte-bloc">
        <h2>2. Caractéristiques</h2>
        <div className="grille">
          <div className="champ">
            Type
            <div className="segment" role="radiogroup" aria-label="Type de bien">
              {(["Appartement", "Maison"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  role="radio"
                  aria-checked={type === t}
                  className={type === t ? "actif" : ""}
                  onClick={() => setType(t)}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
          <label className="champ">
            Surface habitable (m²)
            <input type="number" min={9} max={1000} step={1} value={surface} onChange={(e) => setSurface(e.target.value)} required />
          </label>
          <label className="champ">
            Nombre de pièces principales
            <input type="number" min={1} max={30} step={1} value={pieces} onChange={(e) => setPieces(e.target.value)} required />
          </label>
          {type === "Maison" && (
            <label className="champ">
              Surface du terrain (m²)
              <input type="number" min={0} max={100000} step={50} value={terrain} placeholder="0" onChange={(e) => setTerrain(e.target.value)} />
            </label>
          )}
          <label className="case" style={{ alignSelf: "end", paddingBottom: 8 }}>
            <input type="checkbox" checked={dependance} onChange={(e) => setDependance(e.target.checked)} />
            Cave, garage ou parking vendu avec
          </label>
        </div>

        <details className="plie" open={detailsOuverts} onToggle={(e) => setDetailsOuverts((e.target as HTMLDetailsElement).open)}>
          <summary>Optionnel : DPE et chauffage (améliore l&apos;estimation si renseigné)</summary>
          <div className="grille">
            {choix(options?.etiquettes, etiquette, setEtiquette, "Classe DPE")}
            {choix(options?.energies, energie, setEnergie, "Énergie de chauffage")}
            {choix(options?.installations, installation, setInstallation, "Chauffage individuel / collectif")}
            {choix(options?.periodes, periode, setPeriode, "Période de construction")}
          </div>
        </details>

        <button className="bouton" type="submit" disabled={!adresse || enCours}>
          {enCours ? "Estimation en cours…" : "Estimer"}
        </button>
        {!adresse && <p className="note">Choisissez d&apos;abord une adresse dans la liste.</p>}
        {enCours && (
          <div className="attente">
            <span className="rond" />
            Chargement des ventes DVF et des DPE du secteur, validation et entraînement du modèle… (≈ 20-40 s la première fois)
          </div>
        )}
      </section>
    </form>
  );
}
