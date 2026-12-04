// Formats français (espace fine insécable pour les milliers, virgule décimale).

const nf = (dec = 0) => new Intl.NumberFormat("fr-FR", { minimumFractionDigits: dec, maximumFractionDigits: dec });

export function euros(x: number | null | undefined, pas = 1000): string {
  if (x == null || Number.isNaN(x)) return "n.d.";
  return `${nf().format(Math.round(x / pas) * pas)} €`;
}

export function nombre(x: number | null | undefined, dec = 0): string {
  if (x == null || Number.isNaN(x)) return "n.d.";
  return nf(dec).format(x);
}

export function pct(x: number | null | undefined, signe = true, dec = 1): string {
  if (x == null || Number.isNaN(x)) return "n.d.";
  const v = Number((x * 100).toFixed(dec)) || 0; // évite « -0,0 % »
  return `${signe && v > 0 ? "+" : ""}${nf(dec).format(v)} %`;
}

export function dateFr(iso: string | null | undefined): string {
  if (!iso) return "n.d.";
  const [a, m, j] = iso.slice(0, 10).split("-");
  return `${j}/${m}/${a}`;
}

export function moisAnnee(iso: string): string {
  const [a, m] = iso.slice(0, 10).split("-");
  return `${m}/${a}`;
}

export function km(m: number): string {
  return `${nf(m < 1000 ? 1 : 0).format(m / 1000)} km`;
}
