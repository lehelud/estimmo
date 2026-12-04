"use client";

import { setWorkerUrl } from "maplibre-gl";
import { useEffect, useMemo, useState } from "react";
import Map, { Layer, Marker, NavigationControl, Popup, Source, type MapLayerMouseEvent } from "react-map-gl/maplibre";
import { api } from "@/lib/api";
import { dateFr, euros, km, nombre, pct } from "@/lib/format";
import type { Adresse, BienSaisi, CarteParams, Ligne, ReponseCarte, Vente } from "@/lib/types";
import { Metrique, Plie, Tableau } from "./Ui";

// Fond vectoriel libre (OpenFreeMap, données OpenStreetMap) : attribution affichée par la carte.
const STYLE = "https://tiles.openfreemap.org/styles/liberty";
setWorkerUrl("/maplibre/maplibre-gl-worker.mjs");

const RAYONS = [300, 500, 1000, 2000, 3000];
const ZOOM: Record<number, number> = { 300: 16, 500: 15.3, 1000: 14.3, 2000: 13.3, 3000: 12.8 };
const PERIODES = [12, 24, 36, 60];

interface Props {
  adresse: Adresse;
  bien: BienSaisi;
  prixM2Estime: number;
  comparables: Ligne[];
}

export default function CarteVentes({ adresse, bien, prixM2Estime, comparables }: Props) {
  const [p, setP] = useState<CarteParams>({ mode: "points", rayon_m: 500, mois: 24, tous_types: false });
  const [donnees, setDonnees] = useState<ReponseCarte | null>(null);
  const [charge, setCharge] = useState(false);
  const [erreur, setErreur] = useState<string | null>(null);
  const [selection, setSelection] = useState<Vente | null>(null);
  const [survol, setSurvol] = useState<{ lon: number; lat: number; props: Record<string, unknown> } | null>(null);
  const [vue, setVue] = useState({ longitude: adresse.lon, latitude: adresse.lat, zoom: ZOOM[500] });

  useEffect(() => {
    let annule = false;
    setCharge(true);
    setErreur(null);
    setSelection(null);
    api
      .carte(adresse, bien, p)
      .then((d) => !annule && setDonnees(d))
      .catch((e) => !annule && setErreur(e.message))
      .finally(() => !annule && setCharge(false));
    return () => {
      annule = true;
    };
  }, [adresse, bien, p]);

  useEffect(() => {
    setVue((v) => ({ ...v, longitude: adresse.lon, latitude: adresse.lat, zoom: ZOOM[p.rayon_m] }));
  }, [p.rayon_m, adresse]);

  const ventes = donnees?.mode === "points" ? donnees.ventes : [];
  const geojsonPoints = useMemo(
    () => ({
      type: "FeatureCollection" as const,
      features: ventes.map((v, i) => ({
        type: "Feature" as const,
        geometry: { type: "Point" as const, coordinates: [v.lon, v.lat] },
        properties: { i, couleur: v.couleur, comparable: v.comparable ? 1 : 0 },
      })),
    }),
    [ventes],
  );

  const memeLieu = useMemo(
    () =>
      selection
        ? ventes.filter((v) => v.lat.toFixed(5) === selection.lat.toFixed(5) && v.lon.toFixed(5) === selection.lon.toFixed(5))
        : [],
    [selection, ventes],
  );

  function clic(e: MapLayerMouseEvent) {
    const f = e.features?.[0];
    if (f && f.layer.id === "ventes") setSelection(ventes[Number(f.properties?.i)] ?? null);
  }

  function bouge(e: MapLayerMouseEvent) {
    const f = e.features?.[0];
    if (!f) return setSurvol(null);
    if (f.layer.id === "ventes") {
      const v = ventes[Number(f.properties?.i)];
      if (v) setSurvol({ lon: v.lon, lat: v.lat, props: { vente: v } });
    } else {
      setSurvol({ lon: e.lngLat.lng, lat: e.lngLat.lat, props: f.properties ?? {} });
    }
  }

  const bornes = donnees?.bornes;
  const n = donnees?.mode === "points" ? ventes.length : donnees?.mode === "carreaux" ? donnees.geojson.features.length : 0;
  const nbVentesCarreaux =
    donnees?.mode === "carreaux" ? donnees.geojson.features.reduce((s, f) => s + Number(f.properties?.ventes ?? 0), 0) : 0;

  return (
    <div>
      <div className="filtres">
        <label className="champ">
          Affichage
          <select value={p.mode} onChange={(e) => setP({ ...p, mode: e.target.value as CarteParams["mode"] })}>
            <option value="points">Ventes une par une</option>
            <option value="carreaux">Prix moyen par carreau</option>
          </select>
        </label>
        <label className="champ">
          Rayon
          <select value={p.rayon_m} onChange={(e) => setP({ ...p, rayon_m: Number(e.target.value) })}>
            {RAYONS.map((r) => (
              <option key={r} value={r}>
                {km(r)}
              </option>
            ))}
          </select>
        </label>
        <label className="champ">
          Période
          <select value={p.mois} onChange={(e) => setP({ ...p, mois: Number(e.target.value) })}>
            {PERIODES.map((m) => (
              <option key={m} value={m}>
                {m} derniers mois
              </option>
            ))}
          </select>
        </label>
        <label className="champ">
          Biens affichés
          <select value={p.tous_types ? "tous" : "type"} onChange={(e) => setP({ ...p, tous_types: e.target.value === "tous" })}>
            <option value="type">{bien.type_local}s uniquement</option>
            <option value="tous">Tous les logements</option>
          </select>
        </label>
      </div>

      <div className="zone-carte">
        <Map
          {...vue}
          onMove={(e) => setVue(e.viewState)}
          mapStyle={STYLE}
          interactiveLayerIds={donnees?.mode === "points" ? ["ventes"] : ["carreaux"]}
          onClick={clic}
          onMouseMove={bouge}
          onMouseLeave={() => setSurvol(null)}
          cursor={survol ? "pointer" : ""}
          style={{ width: "100%", height: "100%" }}
        >
          <NavigationControl position="top-right" />
          {donnees?.mode === "points" && (
            <Source id="src-ventes" type="geojson" data={geojsonPoints}>
              <Layer
                id="ventes"
                type="circle"
                paint={{
                  "circle-radius": ["interpolate", ["linear"], ["zoom"], 12, 4, 16, 7],
                  "circle-color": ["get", "couleur"],
                  "circle-opacity": 0.85,
                  "circle-stroke-color": "#ffffff",
                  "circle-stroke-width": 1,
                }}
              />
              <Layer
                id="comparables"
                type="circle"
                filter={["==", ["get", "comparable"], 1]}
                paint={{
                  "circle-radius": ["interpolate", ["linear"], ["zoom"], 12, 7, 16, 10],
                  "circle-color": "rgba(0,0,0,0)",
                  "circle-stroke-color": "#000",
                  "circle-stroke-width": 2,
                }}
              />
            </Source>
          )}
          {donnees?.mode === "carreaux" && (
            <Source id="src-carreaux" type="geojson" data={donnees.geojson}>
              <Layer id="carreaux" type="fill" paint={{ "fill-color": ["get", "couleur"], "fill-opacity": 0.5 }} />
              <Layer id="carreaux-bord" type="line" paint={{ "line-color": "#ffffff", "line-width": 1 }} />
              <Layer
                id="carreaux-comparables"
                type="line"
                filter={["==", ["get", "comparable"], true]}
                paint={{ "line-color": "#141414", "line-width": 3 }}
              />
            </Source>
          )}
          <Marker longitude={adresse.lon} latitude={adresse.lat}>
            <div className="bien-marqueur" title="Votre bien" />
          </Marker>
          {survol && (
            <Popup longitude={survol.lon} latitude={survol.lat} closeButton={false} closeOnClick={false} offset={10}>
              {"vente" in survol.props ? (
                <InfoVente v={survol.props.vente as Vente} />
              ) : (
                <div>
                  <strong>{String(survol.props.ventes)} vente(s)</strong> : {String(survol.props.appartements)} appart.,{" "}
                  {String(survol.props.maisons)} maison(s)
                  <br />
                  Prix/m² médian actualisé : {euros(Number(survol.props.prix_m2), 10)}
                  <br />
                  Surface médiane : {String(survol.props.surface_med)} m² · dernière vente : {String(survol.props.derniere)}
                </div>
              )}
            </Popup>
          )}
        </Map>
        {charge && <div className="chargement-carte">Chargement des ventes…</div>}
        {bornes && (
          <div className="legende">
            <span>Prix/m² actualisé</span>
            <div className="degrade" />
            <span style={{ display: "flex", justifyContent: "space-between" }}>
              <span>{euros(bornes[0], 10)}</span>
              <span>{euros(bornes[1], 10)}</span>
            </span>
            <span>⚫ votre bien · ◯ comparable</span>
          </div>
        )}
      </div>

      {erreur && <div className="erreur">{erreur}</div>}
      {donnees && n === 0 && !charge && (
        <div className="info">Aucune vente dans ce rayon sur la période choisie : élargissez le rayon ou la période.</div>
      )}
      {donnees?.mode === "points" && n > 0 && (
        <p className="note">
          <strong>{n} vente(s)</strong> dans un rayon de {km(p.rayon_m)} sur {p.mois} mois. Couleur : prix/m² actualisé.
          Cercle noir : vente retenue comme comparable. Point noir : votre bien. <strong>Cliquez sur une vente</strong> pour
          afficher sa fiche.
        </p>
      )}
      {donnees?.mode === "carreaux" && n > 0 && (
        <p className="note">
          {nbVentesCarreaux} vente(s) dans un rayon de {km(p.rayon_m)} sur {p.mois} mois, regroupées par carreau H3
          (≈ 0,1 km²). Contour noir : carreaux des ventes comparables. Survolez un carreau pour le détail.
        </p>
      )}

      {donnees?.mode === "points" &&
        (selection ? (
          <div className="fiche">
            <h3>
              📍 {selection.type} vendu le {dateFr(selection.date)}
            </h3>
            <div className="metriques">
              <Metrique libelle="Prix de vente" valeur={euros(selection.prix, 1)} />
              <Metrique libelle="Prix/m²" valeur={euros(selection.prix_m2, 10)} />
              <Metrique
                libelle="Prix/m² actualisé"
                valeur={euros(selection.prix_m2_actualise, 10)}
                aide="Ramené au dernier trimestre DVF connu avec l'indice de prix local."
              />
              <Metrique libelle="Distance de votre bien" valeur={`${nombre(selection.distance_m)} m`} />
            </div>
            <p>
              <strong>{nombre(selection.surface)} m²</strong>, {selection.pieces ?? "?"} pièce(s)
              {selection.type === "Maison" && selection.terrain ? ` · terrain ${nombre(selection.terrain)} m²` : ""} ·{" "}
              {selection.dpe ? (
                <>
                  DPE <strong>{selection.dpe}</strong> (rapproché de la base ADEME)
                </>
              ) : (
                "DPE non retrouvé"
              )}{" "}
              · {selection.voie}, {selection.commune}
              {selection.comparable && " · ✅ retenue comme comparable pour votre estimation"}
            </p>
            <p className="note">
              Son prix/m² actualisé est {pct(selection.prix_m2_actualise / prixM2Estime - 1)} par rapport au prix/m² estimé pour
              votre bien ({euros(prixM2Estime, 10)}).
            </p>
            {memeLieu.length > 1 && (
              <>
                <p>
                  <strong>{memeLieu.length} ventes au même emplacement</strong> (même parcelle ou immeuble) :
                </p>
                <TableVentes ventes={memeLieu} court />
              </>
            )}
          </div>
        ) : (
          n > 0 && <div className="info">🖱️ Cliquez sur un point de la carte pour voir le détail de la vente.</div>
        ))}

      {donnees?.mode === "points" && n > 0 && (
        <Plie titre={`Liste des ${n} ventes (triées par date)`}>
          <TableVentes ventes={ventes} />
        </Plie>
      )}

      <Plie titre={`Détail des ${comparables.length} ventes comparables utilisées pour l'estimation`}>
        <Tableau
          lignes={comparables}
          colonnes={[
            { cle: "mois", titre: "Mois" },
            { cle: "type", titre: "Type" },
            { cle: "surface_m2", titre: "Surface (≈)", nombre: true, format: (v) => `${nombre(Number(v))} m²` },
            { cle: "pieces", titre: "Pièces", nombre: true },
            { cle: "prix_eur", titre: "Prix (arrondi)", nombre: true, format: (v) => euros(Number(v), 1) },
            { cle: "prix_m2_actualise", titre: "Prix/m² actualisé", nombre: true, format: (v) => euros(Number(v), 1) },
            { cle: "distance_m", titre: "Distance (≈)", nombre: true, format: (v) => `${nombre(Number(v))} m` },
            { cle: "poids_pct", titre: "Poids", nombre: true, format: (v) => `${nombre(Number(v), 1)} %` },
            { cle: "dpe", titre: "DPE" },
          ]}
        />
      </Plie>
    </div>
  );
}

function InfoVente({ v }: { v: Vente }) {
  return (
    <div>
      <strong>
        {v.type} · {nombre(v.surface)} m² · {v.pieces ?? "?"} p.
      </strong>
      <br />
      {euros(v.prix, 1)} ({euros(v.prix_m2, 10)}/m²)
      <br />
      Vendu le {dateFr(v.date)} · DPE {v.dpe ?? "?"}
      <br />
      {v.voie}
      <br />
      <em>(cliquer pour la fiche)</em>
    </div>
  );
}

function TableVentes({ ventes, court }: { ventes: Vente[]; court?: boolean }) {
  const cols = [
    { cle: "date", titre: "Date", format: (v: Ligne[string]) => dateFr(String(v)) },
    { cle: "type", titre: "Type" },
    { cle: "surface", titre: "Surface", nombre: true, format: (v: Ligne[string]) => `${nombre(Number(v))} m²` },
    { cle: "pieces", titre: "Pièces", nombre: true },
    ...(court ? [] : [{ cle: "terrain", titre: "Terrain", nombre: true, format: (v: Ligne[string]) => (v ? `${nombre(Number(v))} m²` : "") }]),
    { cle: "prix", titre: "Prix", nombre: true, format: (v: Ligne[string]) => euros(Number(v), 1) },
    { cle: "prix_m2", titre: "Prix/m²", nombre: true, format: (v: Ligne[string]) => euros(Number(v), 1) },
    ...(court
      ? []
      : [
          { cle: "prix_m2_actualise", titre: "Prix/m² actualisé", nombre: true, format: (v: Ligne[string]) => euros(Number(v), 1) },
        ]),
    { cle: "dpe", titre: "DPE" },
    ...(court
      ? []
      : [
          { cle: "voie", titre: "Voie" },
          { cle: "commune", titre: "Commune" },
          { cle: "distance_m", titre: "Distance", nombre: true, format: (v: Ligne[string]) => `${nombre(Number(v))} m` },
          { cle: "comparable", titre: "Comparable", format: (v: Ligne[string]) => (v ? "✅" : "") },
        ]),
  ];
  return <Tableau lignes={ventes as unknown as Ligne[]} colonnes={cols} />;
}
