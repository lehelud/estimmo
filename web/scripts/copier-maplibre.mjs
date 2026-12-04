// Copie le worker de MapLibre dans public/ : Turbopack (Next 16) ne sert pas le worker que MapLibre 6 référence
// via `new URL(..., import.meta.url)`. Le composant Carte appelle setWorkerUrl("/maplibre/maplibre-gl-worker.mjs").
// Exécuté par `postinstall`, donc aussi lors du build Vercel.
import { copyFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ici = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const dist = dirname(require.resolve("maplibre-gl/dist/maplibre-gl.css"));
const cible = join(ici, "..", "public", "maplibre");
mkdirSync(cible, { recursive: true });
for (const f of ["maplibre-gl-worker.mjs"]) {
  copyFileSync(join(dist, f), join(cible, f));
  console.log(`maplibre : ${f} copié dans public/maplibre/`);
}
