// Export PDF de l'avis de valeur, entièrement dans le navigateur (aucun envoi au serveur).
//
// Chaque bloc du document (en-tête, sections, pied) est capturé en image puis placé sur des pages A4.
// Un bloc ne commence pas en bas de page s'il tient sur la page suivante ; un bloc plus haut qu'une page
// est découpé entre deux lignes de tableau ou deux paragraphes, jamais au milieu d'une ligne.
// Les liens (annonces, sources) sont rendus cliquables dans le PDF à leur position.

const LARGEUR_MM = 210;
const HAUTEUR_MM = 297;
const MARGE_MM = 12;
const PIED_MM = 8;
const ECHELLE = 2; // netteté de la capture
// éléments entre lesquels on peut couper un bloc trop haut
const COUPURES = "tr, p, li, h3, h4, .zone-carte, .synthese-carte, .scenarios, .metriques, .deux-colonnes, .fiche-liste > div";

interface Lien {
  url: string;
  x: number;
  y: number;
  l: number;
  h: number; // en px CSS, relatifs au bloc
}

function liensDe(bloc: HTMLElement): Lien[] {
  const o = bloc.getBoundingClientRect();
  return [...bloc.querySelectorAll<HTMLAnchorElement>("a[href^='http']")].map((a) => {
    const r = a.getBoundingClientRect();
    return { url: a.href, x: r.left - o.left, y: r.top - o.top, l: r.width, h: r.height };
  });
}

function pointsDeCoupe(bloc: HTMLElement): number[] {
  const haut = bloc.getBoundingClientRect().top;
  const ys = [...bloc.querySelectorAll<HTMLElement>(COUPURES)].map((e) => e.getBoundingClientRect().bottom - haut);
  return [...new Set(ys.map((y) => Math.round(y)))].sort((a, b) => a - b);
}

export async function exporterPdf(doc: HTMLElement, nomFichier: string, titrePied: string): Promise<void> {
  const [{ jsPDF }, { default: html2canvas }] = await Promise.all([import("jspdf"), import("html2canvas-pro")]);
  const pdf = new jsPDF({ unit: "mm", format: "a4", orientation: "portrait", compress: true });
  const largeurUtile = LARGEUR_MM - 2 * MARGE_MM;
  const basUtile = HAUTEUR_MM - MARGE_MM - PIED_MM;
  const hauteurUtile = basUtile - MARGE_MM;
  let y = MARGE_MM;

  // La carte WebGL ne suit pas un changement de largeur pendant la capture : on la remplace
  // par une image d'elle-même (même proportions) avant de passer le document en largeur « page A4 ».
  const remplacees: [HTMLElement, HTMLImageElement, HTMLElement | undefined][] = [];
  for (const zone of doc.querySelectorAll<HTMLElement>(".zone-carte")) {
    const c = zone.querySelector<HTMLCanvasElement>("canvas.maplibregl-canvas");
    if (!c) continue;
    try {
      const img = document.createElement("img");
      img.src = c.toDataURL("image/png");
      img.className = "carte-image";
      img.style.aspectRatio = `${zone.offsetWidth} / ${zone.offsetHeight}`;
      await img.decode();
      zone.after(img);
      // la légende est superposée à la carte (HTML) : on la recopie sous l'image
      const legende = zone.querySelector<HTMLElement>(".legende")?.cloneNode(true) as HTMLElement | undefined;
      if (legende) {
        legende.classList.add("legende-statique");
        img.after(legende);
      }
      zone.style.display = "none";
      remplacees.push([zone, img, legende]);
    } catch {
      /* carte non capturable : on la laisse telle quelle */
    }
  }
  doc.classList.add("export-pdf");
  try {
    const blocs = [...doc.children].filter((e): e is HTMLElement => e instanceof HTMLElement && e.offsetHeight > 0);
    for (const bloc of blocs) {
      const canvas = await html2canvas(bloc, {
        scale: ECHELLE,
        backgroundColor: "#ffffff",
        useCORS: true,
        logging: false,
        ignoreElements: (e) => e.classList?.contains("maplibregl-control-container") ?? false,
      });
      const pxCss = bloc.offsetWidth; // largeur du bloc en px CSS
      const mmParPx = largeurUtile / pxCss;
      const hauteurBlocMm = bloc.offsetHeight * mmParPx;
      const liens = liensDe(bloc);

      // tranches [début, fin] en px CSS
      const tranches: [number, number][] = [];
      if (hauteurBlocMm <= hauteurUtile) {
        tranches.push([0, bloc.offsetHeight]);
      } else {
        const coupes = pointsDeCoupe(bloc);
        let debut = 0;
        // la première tranche peut profiter du reste de la page courante
        let dispo = (basUtile - y) / mmParPx;
        while (debut < bloc.offsetHeight - 1) {
          const max = debut + dispo;
          let fin = bloc.offsetHeight <= max ? bloc.offsetHeight : Math.max(...coupes.filter((c) => c > debut + 40 && c <= max), -1);
          if (fin < 0) fin = Math.min(max, bloc.offsetHeight); // aucune coupe propre : on coupe à la hauteur de page
          tranches.push([debut, fin]);
          debut = fin;
          dispo = hauteurUtile / mmParPx;
        }
      }

      for (const [k, [debut, fin]] of tranches.entries()) {
        const hMm = (fin - debut) * mmParPx;
        if (y + hMm > basUtile + 0.1 && y > MARGE_MM + 0.1) {
          pdf.addPage();
          y = MARGE_MM;
        }
        const morceau = document.createElement("canvas");
        morceau.width = canvas.width;
        morceau.height = Math.max(1, Math.round((fin - debut) * ECHELLE));
        morceau.getContext("2d")!.drawImage(canvas, 0, -Math.round(debut * ECHELLE));
        pdf.addImage(morceau.toDataURL("image/jpeg", 0.92), "JPEG", MARGE_MM, y, largeurUtile, hMm);
        for (const l of liens) {
          if (l.y >= debut && l.y + l.h <= fin) {
            pdf.link(MARGE_MM + l.x * mmParPx, y + (l.y - debut) * mmParPx, l.l * mmParPx, l.h * mmParPx, { url: l.url });
          }
        }
        y += hMm + (k === tranches.length - 1 ? 3 : 0);
      }
    }
  } finally {
    doc.classList.remove("export-pdf");
    for (const [zone, img, legende] of remplacees) {
      img.remove();
      legende?.remove();
      zone.style.display = "";
    }
  }

  const n = pdf.getNumberOfPages();
  for (let i = 1; i <= n; i++) {
    pdf.setPage(i);
    pdf.setFontSize(8);
    pdf.setTextColor(120);
    pdf.text(titrePied, MARGE_MM, HAUTEUR_MM - MARGE_MM + 2);
    pdf.text(`${i} / ${n}`, LARGEUR_MM - MARGE_MM, HAUTEUR_MM - MARGE_MM + 2, { align: "right" });
  }
  pdf.save(nomFichier);
}
