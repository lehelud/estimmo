// Client de l'API Estimmo. Le navigateur n'appelle que nos routes /api/* (même origine).

import type { Adresse, BienSaisi, CarteParams, Dpe, Options, Poi, ReponseCarte, Resultat } from "./types";

export class ErreurApi extends Error {
  constructor(public statut: number, message: string) {
    super(message);
  }
}

async function json<T>(chemin: string, init?: RequestInit): Promise<T> {
  const r = await fetch(chemin, { cache: "no-store", ...init });
  if (!r.ok) {
    let detail = `Erreur ${r.status}`;
    try {
      const corps = await r.json();
      if (typeof corps?.detail === "string") detail = corps.detail;
      else if (Array.isArray(corps?.detail)) detail = "Valeurs saisies invalides.";
    } catch {
      if (r.status === 504) detail = "Le calcul a pris trop de temps. Réessayez : le secteur est peut-être déjà en cache.";
    }
    throw new ErreurApi(r.status, detail);
  }
  return (await r.json()) as T;
}

const post = (corps: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(corps),
});

export const api = {
  options: () => json<Options>("/api/options"),
  geocode: (q: string, signal?: AbortSignal) => json<Adresse[]>(`/api/geocode?q=${encodeURIComponent(q)}`, { signal }),
  dpe: (id_ban: string) => json<Dpe[]>(`/api/dpe?id_ban=${encodeURIComponent(id_ban)}`),
  methode: () => json<{ markdown: string }>("/api/methode"),
  poi: (lat: number, lon: number) =>
    json<{ source: string; rayon_m: number; categories: Poi[] }>(`/api/poi?lat=${lat}&lon=${lon}`),
  estimation: (adresse: Adresse, bien: BienSaisi) => json<Resultat>("/api/estimation", post({ adresse, bien })),
  carte: (adresse: Adresse, bien: BienSaisi, p: CarteParams) =>
    json<ReponseCarte>("/api/carte", post({ adresse, bien, ...p })),
};
