import type { Metadata, Viewport } from "next";
import "maplibre-gl/dist/maplibre-gl.css";
import "katex/dist/katex.min.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Estimmo · estimation immobilière DVF",
  description:
    "Estimation du prix de vente et du loyer d'un logement ancien à partir des ventes réelles (DVF), des DPE (ADEME) et de la Carte des loyers.",
  // CGU DVF : pas d'indexation par les moteurs de recherche
  robots: { index: false, follow: false, nocache: true },
};

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="fr">
      <body>{children}</body>
    </html>
  );
}
