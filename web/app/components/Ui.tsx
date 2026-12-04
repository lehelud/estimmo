import type { ReactNode } from "react";
import type { Ligne } from "@/lib/types";

export function Metrique({
  libelle,
  valeur,
  delta,
  aide,
}: {
  libelle: string;
  valeur: ReactNode;
  delta?: { texte: string; signe: number } | null;
  aide?: string;
}) {
  return (
    <div className="metrique">
      <div className="libelle">
        {libelle}
        {aide && (
          <span className="aide" title={aide} aria-label={aide}>
            ?
          </span>
        )}
      </div>
      <div className="valeur">{valeur}</div>
      {delta && <div className={`delta ${delta.signe > 0 ? "plus" : delta.signe < 0 ? "moins" : ""}`}>{delta.texte}</div>}
    </div>
  );
}

export interface Colonne {
  cle: string;
  titre: string;
  format?: (v: Ligne[string], ligne: Ligne) => ReactNode;
  nombre?: boolean;
}

export function Tableau({ lignes, colonnes }: { lignes: Ligne[]; colonnes?: Colonne[] }) {
  if (!lignes.length) return <p className="note">Aucune donnée.</p>;
  const cols: Colonne[] = colonnes ?? Object.keys(lignes[0]).map((cle) => ({ cle, titre: cle }));
  return (
    <div className="tableau-conteneur">
      <table className="tableau">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c.cle} className={c.nombre ? "nombre" : undefined}>
                {c.titre}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {lignes.map((l, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c.cle} className={c.nombre ? "nombre" : undefined}>
                  {c.format ? c.format(l[c.cle], l) : l[c.cle] == null ? "" : String(l[c.cle])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Plie({ titre, ouvert, children }: { titre: string; ouvert?: boolean; children: ReactNode }) {
  return (
    <details className="plie" open={ouvert}>
      <summary>{titre}</summary>
      {children}
    </details>
  );
}
