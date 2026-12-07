// Prix calculé par chaque méthode, côte à côte (onglet « Par méthode » et avis de valeur).

import { euros, nombre, pct } from "@/lib/format";
import type { Methode, Resultat } from "@/lib/types";

export function TableMethodes({ methodes, compact }: { methodes: Methode[]; compact?: boolean }) {
  const ok = methodes.filter((m) => m.prix != null);
  if (!ok.length) return <p className="note">Aucune méthode calculable.</p>;
  // échelle commune des barres de fourchette
  const min = Math.min(...ok.map((m) => m.bas ?? m.prix!)) * 0.97;
  const max = Math.max(...ok.map((m) => m.haut ?? m.prix!)) * 1.03;
  const x = (v: number) => `${((v - min) / (max - min)) * 100}%`;
  const retenue = ok.find((m) => m.retenue);
  return (
    <div className="tableau-conteneur" style={{ maxHeight: "none" }}>
      <table className="tableau methodes">
        <thead>
          <tr>
            <th>Méthode</th>
            <th className="nombre">Prix</th>
            <th className="nombre">Prix/m²</th>
            <th className="nombre">Écart vs retenue</th>
            {!compact && <th style={{ minWidth: 220 }}>Fourchette</th>}
            <th className="nombre">Ventes</th>
            <th className="nombre" title="Erreur médiane mesurée en validation temporelle sur les ventes récentes du secteur">
              Erreur médiane
            </th>
          </tr>
        </thead>
        <tbody>
          {methodes.map((m) => (
            <tr key={m.code} className={m.retenue ? "retenue" : undefined}>
              <td style={{ whiteSpace: "normal", minWidth: 200 }}>
                <strong>
                  {m.retenue ? "✅ " : ""}
                  {m.nom}
                </strong>
                {!compact && <div className="note">{m.description}</div>}
              </td>
              <td className="nombre">{m.prix != null ? euros(m.prix, 1000) : "n.d."}</td>
              <td className="nombre">{m.prix_m2 != null ? euros(m.prix_m2, 10) : ""}</td>
              <td className="nombre">{m.retenue ? "réf." : pct(m.ecart_retenue)}</td>
              {!compact && (
                <td>
                  {m.prix != null && m.bas != null && m.haut != null && (
                    <div className="plage" title={`${euros(m.bas, 1000)} – ${euros(m.haut, 1000)} (${m.fourchette})`}>
                      <span className="plage-barre" style={{ left: x(m.bas), width: `calc(${x(m.haut)} - ${x(m.bas)})` }} />
                      <span className="plage-point" style={{ left: x(m.prix) }} />
                      {retenue?.prix != null && <span className="plage-ref" style={{ left: x(retenue.prix) }} />}
                    </div>
                  )}
                  <div className="note">
                    {m.bas != null && m.haut != null ? `${euros(m.bas, 1000)} – ${euros(m.haut, 1000)} · ${m.fourchette}` : ""}
                  </div>
                </td>
              )}
              <td className="nombre">{nombre(m.n)}</td>
              <td className="nombre">{m.mdape != null ? `${nombre(m.mdape, 1)} %` : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function OngletMethodes({ r }: { r: Resultat }) {
  const ok = r.methodes.filter((m) => m.prix != null);
  const prix = ok.map((m) => m.prix!);
  const ecart = prix.length > 1 ? Math.max(...prix) / Math.min(...prix) - 1 : 0;
  return (
    <div>
      <p>
        Ce que donnerait chaque méthode pour le même bien. La méthode retenue (✅) est celle qui a fait la plus petite erreur
        en validation temporelle sur les ventes récentes du secteur (onglet Fiabilité). Entre la méthode la plus basse et la
        plus haute : <strong>{pct(ecart, false)}</strong>
        {ecart > 0.1
          ? " d'écart, ce qui est beaucoup : la position exacte, la taille ou le DPE du bien pèsent ici sur le prix."
          : ", les méthodes concordent."}
      </p>
      <TableMethodes methodes={r.methodes} />
      <p className="note">
        Barre : fourchette de la méthode ; point : son prix ; trait noir : prix retenu. Les médianes (500 m, commune, code
        postal) multiplient simplement un prix/m² médian par la surface : c&apos;est ce que font beaucoup d&apos;estimations en
        ligne. Leur fourchette est l&apos;écart interquartile des ventes (50 % des ventes au milieu), pas un intervalle de
        prédiction. Erreur médiane : écart médian entre prix estimé et prix de vente réel sur les ventes des 6 derniers mois
        (pour le type de bien, sinon tous types), calculée avec les seules ventes antérieures.
      </p>
    </div>
  );
}
