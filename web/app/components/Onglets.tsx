"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { api } from "@/lib/api";
import { dateFr, euros, moisAnnee, nombre, pct } from "@/lib/format";
import type { BienSaisi, Ligne, Resultat } from "@/lib/types";
import { Metrique, Plie, Tableau } from "./Ui";

const BLEU = "#2a6f97";
const ORANGE = "#e76f51";
const VERT = "#2a9d8f";
const JAUNE = "#e9c46a";

// ---------------------------------------------------------------- Location
export function OngletLocation({ r, bien }: { r: Resultat; bien: BienSaisi }) {
  const loc = r.location;
  if (loc.erreur) return <div className="erreur">{loc.erreur}</div>;
  if (loc.absent) return <div className="info">Pas d&apos;indicateur de loyer publié pour cette commune (Mayotte non couverte).</div>;
  const est = r.estimation;
  const vois = loc.voisins;
  return (
    <div>
      <p>
        Loyer estimé pour une <strong>location vide (non meublée), charges comprises</strong>, à partir de la{" "}
        <strong>Carte des loyers {loc.millesime}</strong> du ministère du Logement : annonces leboncoin et SeLoger, bien mis
        en location au 3e trimestre {loc.millesime}.
      </p>
      <div className="metriques">
        <Metrique libelle="Loyer mensuel estimé (charges comprises)" valeur={euros(loc.loyer, 10)} />
        <Metrique libelle="Fourchette (intervalle à 95 % de la source)" valeur={`${euros(loc.loyer_bas, 10)} – ${euros(loc.loyer_haut, 10)}`} />
        <Metrique libelle="Loyer au m²" valeur={`${nombre(loc.loyer_m2, 2)} €`} />
        <Metrique
          libelle="Rendement locatif brut"
          valeur={pct(loc.rendement_brut, false)}
          aide="12 × loyer mensuel ÷ prix estimé. Brut : avant charges non récupérables, taxe foncière, vacance, travaux et fiscalité. Le loyer étant charges comprises, ce rendement est légèrement surestimé."
        />
      </div>
      <p className="note">
        Soit environ <strong>{nombre(est.prix / (12 * loc.loyer))} années de loyer</strong> pour le prix estimé du bien (
        {euros(est.prix, 5000)}). Fiabilité de l&apos;indicateur : <strong>{loc.fiabilite}</strong> (niveau de calcul :{" "}
        {loc.niveau}, {nombre(loc.nb_obs_commune)} annonces dans la commune, R² = {nombre(loc.r2, 2)}).
      </p>
      {loc.alertes.map((a) => (
        <div key={a} className="attention">
          {a}
        </div>
      ))}

      <Plie titre="Comment ce loyer est calculé">
        <div className="markdown">
          <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
            {`1. Indicateur retenu : **${loc.libelle_segment}**, soit **${nombre(loc.loyer_m2_ref, 2)} €/m²** charges comprises pour un bien de référence de **${nombre(loc.surface_ref)} m²**.
2. Le loyer au m² baisse quand la surface augmente. On ajuste à votre surface (${nombre(bien.surface)} m²) :
   $\\text{loyer/m}^2 = ${loc.loyer_m2_ref.toFixed(2)} \\times (${bien.surface.toFixed(0)} / ${loc.surface_ref.toFixed(0)})^{${loc.elasticite.toFixed(2)}} = ${loc.loyer_m2.toFixed(2)}$ €/m².
   L'exposant (${nombre(loc.elasticite, 2)}) vient de l'${loc.elasticite_source}.
3. Loyer mensuel = loyer/m² × surface = **${euros(loc.loyer, 10)}**. La fourchette applique le même calcul aux bornes de l'intervalle de prédiction à 95 % publié par la source.

La source ne tient compte ni de l'étage, ni de l'état, ni du DPE, ni du meublé. Les loyers d'annonce sont souvent un peu plus élevés que les loyers des baux en cours.`}
          </ReactMarkdown>
        </div>
      </Plie>

      <h4>Indicateurs publiés pour la commune</h4>
      <Tableau
        lignes={loc.table_commune}
        colonnes={[
          { cle: "Type de bien", titre: "Type de bien" },
          { cle: "Surface de référence (m²)", titre: "Surface de réf.", nombre: true, format: (v) => `${nombre(Number(v))} m²` },
          { cle: "loyer_m2", titre: "Loyer €/m² (CC)", nombre: true, format: (v) => nombre(Number(v), 2) },
          { cle: "bas_m2", titre: "Bas (95 %)", nombre: true, format: (v) => nombre(Number(v), 2) },
          { cle: "haut_m2", titre: "Haut (95 %)", nombre: true, format: (v) => nombre(Number(v), 2) },
          { cle: "TYPPRED", titre: "Niveau de calcul" },
          { cle: "nbobs_com", titre: "Annonces commune", nombre: true, format: (v) => nombre(Number(v)) },
          { cle: "R2_adj", titre: "R²", nombre: true, format: (v) => nombre(Number(v), 2) },
        ]}
      />
      {loc.rang_departement != null && (
        <p>
          Dans le département, le loyer de référence de la commune est plus élevé que celui de{" "}
          <strong>{nombre(loc.rang_departement * 100)} %</strong> des communes (médiane départementale :{" "}
          {nombre(loc.mediane_departement, 2)} €/m²).
        </p>
      )}
      {vois.length > 1 && (
        <div className="graphique">
          <h4>Loyer de référence des communes du secteur ({loc.libelle_segment})</h4>
          <ResponsiveContainer width="100%" height={Math.max(180, 30 * vois.length + 40)}>
            <BarChart data={vois} layout="vertical" margin={{ left: 10, right: 30 }}>
              <CartesianGrid horizontal={false} strokeDasharray="3 3" />
              <XAxis type="number" unit=" €" />
              <YAxis type="category" dataKey="LIBGEO" width={160} tick={{ fontSize: 12 }} />
              <Tooltip formatter={(v) => [`${nombre(Number(v), 2)} €/m²`, "Loyer CC"]} />
              <Bar dataKey="loyer_m2">
                {vois.map((v) => (
                  <Cell key={v.INSEE_C} fill={v.vous ? ORANGE : BLEU} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      <p className="note">
        Source : « Carte des loyers », indicateurs de loyers d&apos;annonce par commune, ministère chargé du Logement (DHUP),
        millésime {loc.millesime}, data.gouv.fr, Licence Ouverte. La source ne permet pas de comparer les millésimes entre eux.
        Dans les villes soumises à l&apos;encadrement des loyers (Paris, Lille, Lyon, Bordeaux, Montpellier…), vérifiez aussi le
        loyer de référence majoré applicable.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- Ce qui fait le prix
export function OngletPrix({ r }: { r: Resultat }) {
  const e = r.estimation;
  if (!e.contributions.length)
    return <div className="info">Pas assez de ventes dans le secteur pour entraîner le modèle ML : estimation par comparables seule.</div>;
  const data = [...e.contributions].sort((a, b) => a.effet - b.effet);
  return (
    <div>
      <div className="graphique">
        <ResponsiveContainer width="100%" height={Math.max(220, 30 * data.length + 50)}>
          <BarChart data={data} layout="vertical" margin={{ left: 10, right: 30 }}>
            <CartesianGrid horizontal={false} strokeDasharray="3 3" />
            <XAxis type="number" tickFormatter={(v) => pct(Number(v), true, 0)} />
            <YAxis type="category" dataKey="variable" width={200} tick={{ fontSize: 12 }} />
            <Tooltip formatter={(v) => [pct(Number(v)), "Effet sur le prix/m²"]} />
            <Bar dataKey="effet">
              {data.map((d) => (
                <Cell key={d.variable} fill={d.effet > 0 ? VERT : ORANGE} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="note">
        Effet sur le prix/m² par rapport au prix/m² moyen des ventes du secteur : contributions SHAP du modèle LightGBM
        (médiane). Ce sont des associations statistiques : le chauffage au fioul, par exemple, va souvent avec un bâti plus
        ancien, et le modèle peut lui attribuer une partie de cet effet.
      </p>
      {e.prix_gbm != null && (
        <p>
          Pour information : comparables seuls <strong>{euros(e.prix_comparables, 5000)}</strong>, LightGBM{" "}
          <strong>{euros(e.prix_gbm, 5000)}</strong>.
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- Tendances
function delta(x: number | null | undefined, suffixe = " sur 1 an") {
  return x == null ? null : { texte: pct(x) + suffixe, signe: Math.sign(x) };
}

export function OngletTendances({ r, bien }: { r: Resultat; bien: BienSaisi }) {
  const t = r.tendances;
  const lig = t.par_type.find((l) => l.type === bien.type_local);
  const ind = t.indice.find((l) => l.type === bien.type_local);

  const parTrimestre: Record<string, Record<string, number | string>> = {};
  for (const v of t.volumes) {
    const k = v.trimestre.slice(0, 10);
    parTrimestre[k] ??= { trimestre: k };
    parTrimestre[k][v.type_local] = v.ventes;
  }
  const volumes = Object.values(parTrimestre).sort((a, b) => String(a.trimestre).localeCompare(String(b.trimestre)));

  return (
    <div>
      <p>
        Périmètre : <strong>{t.perimetre}</strong>. 12 derniers mois DVF connus (jusqu&apos;au {dateFr(t.date_ref)}) comparés aux
        12 mois précédents. Prix bruts (non actualisés).
      </p>
      <div className="metriques">
        {lig && (
          <>
            <Metrique
              libelle={`Prix/m² médian (${bien.type_local.toLowerCase()}s, 12 mois)`}
              valeur={lig.prix_m2_12m ? euros(Number(lig.prix_m2_12m), 10) : "n.d."}
              delta={delta(lig.evol_prix_m2 as number | null)}
            />
            <Metrique libelle="Nombre de ventes (12 mois)" valeur={nombre(Number(lig.ventes_12m))} delta={delta(lig.evol_volume as number | null)} />
          </>
        )}
        {ind && (
          <>
            <Metrique
              libelle="Indice de prix lissé, 1 an"
              valeur={pct(ind.evol_1an)}
              aide="Évolution de l'indice de prix local lissé (tout le secteur chargé), utilisé pour actualiser les prix."
            />
            <Metrique libelle="Indice de prix lissé, 3 ans" valeur={pct(ind.evol_3ans)} />
          </>
        )}
      </div>
      {t.dpe && (
        <p>
          <strong>Passoires énergétiques</strong> : {pct(t.dpe.part_fg, false, 0)} des ventes rapprochées d&apos;un DPE sur 24
          mois sont classées F ou G ({nombre(t.dpe.n)} ventes avec DPE).
          {t.dpe.ecart_fg_vs_ad != null &&
            ` Leur prix/m² médian est ${pct(t.dpe.ecart_fg_vs_ad)} par rapport aux logements classés A à D (écart brut : il mélange l'effet du DPE avec l'âge, la taille et l'emplacement des biens).`}
        </p>
      )}
      <Tableau
        lignes={t.par_type}
        colonnes={[
          { cle: "type", titre: "Type" },
          { cle: "ventes_12m", titre: "Ventes 12 mois", nombre: true },
          { cle: "ventes_12m_prec", titre: "Ventes 12 mois préc.", nombre: true },
          { cle: "evol_volume", titre: "Évol. volume", nombre: true, format: (v) => pct(v as number | null) },
          { cle: "prix_m2_12m", titre: "Prix/m² médian", nombre: true, format: (v) => euros(v as number | null, 1) },
          { cle: "prix_m2_12m_prec", titre: "Prix/m² préc.", nombre: true, format: (v) => euros(v as number | null, 1) },
          { cle: "evol_prix_m2", titre: "Évol. prix/m²", nombre: true, format: (v) => pct(v as number | null) },
          { cle: "prix_median_12m", titre: "Prix médian", nombre: true, format: (v) => euros(v as number | null, 1) },
          { cle: "surface_mediane_12m", titre: "Surface médiane", nombre: true, format: (v) => `${nombre(v as number | null)} m²` },
        ]}
      />
      <div className="deux-colonnes">
        {t.historique.length > 0 && (
          <div className="graphique">
            <h4>Prix/m² médian trimestriel ({bien.type_local.toLowerCase()}s)</h4>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={t.historique} margin={{ right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="trimestre" tickFormatter={(v) => moisAnnee(String(v))} tick={{ fontSize: 11 }} />
                <YAxis domain={["auto", "auto"]} tickFormatter={(v) => nombre(Number(v))} width={60} />
                <Tooltip
                  labelFormatter={(v) => moisAnnee(String(v))}
                  formatter={(v, nom) => (nom === "prix_m2_median" ? [`${nombre(Number(v))} €/m²`, "Prix/m² médian"] : [v, nom])}
                />
                <Line type="monotone" dataKey="prix_m2_median" stroke={BLEU} strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
        {volumes.length > 0 && (
          <div className="graphique">
            <h4>Nombre de ventes par trimestre</h4>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={volumes} margin={{ right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="trimestre" tickFormatter={(v) => moisAnnee(String(v))} tick={{ fontSize: 11 }} />
                <YAxis width={50} />
                <Tooltip labelFormatter={(v) => moisAnnee(String(v))} />
                <Legend />
                <Bar dataKey="Appartement" stackId="v" fill={BLEU} />
                <Bar dataKey="Maison" stackId="v" fill={JAUNE} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
      <p className="note">
        Années DVF {r.secteur.annees[0]}–{r.secteur.annees[r.secteur.annees.length - 1]}. Le dernier trimestre peut être
        incomplet : DVF est publiée avec plusieurs mois de retard.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- Fiabilité
export function OngletFiabilite({ r }: { r: Resultat }) {
  const f = r.fiabilite;
  const s = r.secteur;
  const un = (v: Ligne[string]) => (typeof v === "number" ? nombre(v, 1) : String(v ?? ""));
  return (
    <div>
      {!f.tableau.length ? (
        <div className="info">Pas assez de ventes récentes pour une validation temporelle dans ce secteur.</div>
      ) : (
        <>
          <p>
            Validation temporelle : modèles calibrés sur les ventes jusqu&apos;au <strong>{dateFr(f.cutoff)}</strong>, testés sur
            les ventes suivantes. {f.motif}
          </p>
          <Tableau
            lignes={f.tableau}
            colonnes={[
              { cle: "segment", titre: "Segment" },
              { cle: "methode", titre: "Méthode" },
              { cle: "n", titre: "Ventes test", nombre: true },
              { cle: "MdAPE", titre: "Erreur médiane (%)", nombre: true, format: un },
              { cle: "pct_10", titre: "% à ±10 %", nombre: true, format: un },
              { cle: "pct_20", titre: "% à ±20 %", nombre: true, format: un },
              { cle: "couverture_80", titre: "Couverture fourchette 80 % (%)", nombre: true, format: un },
            ]}
          />
        </>
      )}
      <h4>Rapprochement DVF ↔ DPE (ventes depuis juillet 2021, dans la zone couverte par les DPE chargés)</h4>
      <Tableau
        lignes={f.taux_dpe.map((l) => ({ ...l, taux: typeof l.taux === "number" ? `${nombre(l.taux * 100, 1)} %` : l.taux }))}
      />
      <p className="note">
        Secteur chargé : {s.communes.length} commune(s) ({s.communes.join(", ")}), {nombre(s.ventes_retenues)} ventes retenues
        après nettoyage sur {nombre(s.mutations_vente)} mutations. DPE chargés dans un rayon de{" "}
        {nombre(s.couverture_dpe_m / 1000, 1)} km.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- Méthode
export function Methode() {
  const [md, setMd] = useState<string | null>(null);
  useEffect(() => {
    api
      .methode()
      .then((m) => setMd(m.markdown))
      .catch(() => setMd("Documentation indisponible pour le moment."));
  }, []);
  if (md == null) return <p className="note">Chargement…</p>;
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
        {md}
      </ReactMarkdown>
    </div>
  );
}
