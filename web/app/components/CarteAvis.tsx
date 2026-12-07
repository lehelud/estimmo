"use client";

// Carte de l'avis de valeur : bien estimé, rayon, ventes DVF (vert) et offres en cours (orange).
// Tout est dessiné en couches WebGL (pas de marqueurs HTML) pour que la capture PDF contienne tout.

import { setWorkerUrl } from "maplibre-gl";
import { useEffect, useMemo, useState, type RefObject } from "react";
import Map, { Layer, NavigationControl, Popup, Source, type MapLayerMouseEvent, type MapRef } from "react-map-gl/maplibre";
import { dateFr, euros, nombre } from "@/lib/format";
import type { Vente } from "@/lib/types";

const STYLE = "https://tiles.openfreemap.org/styles/liberty";
setWorkerUrl("/maplibre/maplibre-gl-worker.mjs");

export const VERT_DVF = "#2a9d8f";
export const ORANGE_OFFRE = "#e76f51";
const ZOOM: Record<number, number> = { 300: 16, 500: 15.3, 1000: 14.3, 2000: 13.3 };

export interface OffrePlacee {
  id: string;
  titre: string;
  url: string;
  prix: number;
  surface: number;
  pieces: number | null;
  points: string;
  lat: number;
  lon: number;
}

function cercle(lat: number, lon: number, r: number) {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 64; i++) {
    const a = (i / 64) * 2 * Math.PI;
    const dLat = (r / 111_320) * Math.cos(a);
    const dLon = (r / (111_320 * Math.cos((lat * Math.PI) / 180))) * Math.sin(a);
    pts.push([lon + dLon, lat + dLat]);
  }
  return { type: "Feature" as const, geometry: { type: "LineString" as const, coordinates: pts }, properties: {} };
}

interface Props {
  lat: number;
  lon: number;
  rayon: number;
  ventes: Vente[];
  offres: OffrePlacee[];
  carteRef: RefObject<MapRef | null>;
  visible: boolean;
}

export default function CarteAvis({ lat, lon, rayon, ventes, offres, carteRef, visible }: Props) {
  const [vue, setVue] = useState({ longitude: lon, latitude: lat, zoom: ZOOM[rayon] ?? 15 });
  const [choix, setChoix] = useState<{ type: "vente"; v: Vente } | { type: "offre"; o: OffrePlacee } | null>(null);

  useEffect(() => setVue({ longitude: lon, latitude: lat, zoom: ZOOM[rayon] ?? 15 }), [lat, lon, rayon]);
  // la carte est montée dans un onglet masqué : il faut la redimensionner quand il s'affiche
  useEffect(() => {
    if (visible) setTimeout(() => carteRef.current?.resize(), 50);
  }, [visible, carteRef]);

  const donnees = useMemo(
    () => ({
      type: "FeatureCollection" as const,
      features: [
        ...ventes.map((v, i) => ({
          type: "Feature" as const,
          geometry: { type: "Point" as const, coordinates: [v.lon, v.lat] },
          properties: { genre: "vente", i },
        })),
        ...offres.map((o, i) => ({
          type: "Feature" as const,
          geometry: { type: "Point" as const, coordinates: [o.lon, o.lat] },
          properties: { genre: "offre", i },
        })),
        { type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [lon, lat] }, properties: { genre: "bien", i: 0 } },
      ],
    }),
    [ventes, offres, lat, lon],
  );
  const contour = useMemo(() => cercle(lat, lon, rayon), [lat, lon, rayon]);

  function clic(e: MapLayerMouseEvent) {
    const f = e.features?.[0];
    if (!f) return setChoix(null);
    const i = Number(f.properties?.i);
    if (f.properties?.genre === "vente" && ventes[i]) setChoix({ type: "vente", v: ventes[i] });
    else if (f.properties?.genre === "offre" && offres[i]) setChoix({ type: "offre", o: offres[i] });
    else setChoix(null);
  }

  return (
    <div className="zone-carte avis-carte">
      <Map
        ref={carteRef}
        {...vue}
        onMove={(e) => setVue(e.viewState)}
        mapStyle={STYLE}
        canvasContextAttributes={{ preserveDrawingBuffer: true }}
        interactiveLayerIds={["points"]}
        onClick={clic}
        cursor="pointer"
        style={{ width: "100%", height: "100%" }}
      >
        <NavigationControl position="top-right" />
        <Source id="avis-rayon" type="geojson" data={contour}>
          <Layer id="rayon" type="line" paint={{ "line-color": "#0f5c8c", "line-width": 2, "line-dasharray": [2, 2] }} />
        </Source>
        <Source id="avis-points" type="geojson" data={donnees}>
          <Layer
            id="points"
            type="circle"
            paint={{
              "circle-radius": ["match", ["get", "genre"], "bien", 9, "offre", 8, 6],
              "circle-color": ["match", ["get", "genre"], "bien", "#111111", "offre", ORANGE_OFFRE, VERT_DVF],
              "circle-stroke-color": "#ffffff",
              "circle-stroke-width": ["match", ["get", "genre"], "bien", 3, 1.5],
              "circle-opacity": 0.92,
            }}
          />
        </Source>
        {choix?.type === "vente" && (
          <Popup longitude={choix.v.lon} latitude={choix.v.lat} onClose={() => setChoix(null)} offset={10} closeOnClick={false}>
            <strong>Vente DVF · {dateFr(choix.v.date)}</strong>
            <br />
            {choix.v.voie}, {choix.v.commune}
            <br />
            {nombre(choix.v.surface)} m² · {choix.v.pieces ?? "?"} p. · DPE {choix.v.dpe ?? "?"}
            <br />
            Prix vendu <strong>{euros(choix.v.prix, 1)}</strong> · {euros(choix.v.prix_m2, 10)}/m²
          </Popup>
        )}
        {choix?.type === "offre" && (
          <Popup longitude={choix.o.lon} latitude={choix.o.lat} onClose={() => setChoix(null)} offset={10} closeOnClick={false}>
            <strong>Offre en cours · {choix.o.titre || "annonce"}</strong>
            <br />
            {nombre(choix.o.surface)} m²{choix.o.pieces ? ` · ${choix.o.pieces} p.` : ""}
            <br />
            Prix FAI <strong>{euros(choix.o.prix, 1)}</strong> · {euros(choix.o.prix / choix.o.surface, 10)}/m²
            {choix.o.points && (
              <>
                <br />
                {choix.o.points}
              </>
            )}
            {choix.o.url && (
              <>
                <br />
                <a href={choix.o.url} target="_blank" rel="noopener noreferrer">
                  Voir l&apos;annonce ↗
                </a>
              </>
            )}
          </Popup>
        )}
      </Map>
      <div className="legende">
        <span>⚫ bien estimé · ┄ rayon {rayon} m</span>
        <span>
          <span className="pastille" style={{ background: VERT_DVF }} /> ventes actées DVF
        </span>
        <span>
          <span className="pastille" style={{ background: ORANGE_OFFRE }} /> offres en cours
        </span>
      </div>
    </div>
  );
}
