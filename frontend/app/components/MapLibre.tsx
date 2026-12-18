"use client";

import { useEffect, useRef } from "react";
import {
	AttributionControl,
	FullscreenControl,
	GeoJSONSource,
	LngLatBounds,
	Map,
	Marker,
	NavigationControl,
	Popup,
} from "maplibre-gl";
import type { Feature, LineString } from "geojson";
import "maplibre-gl/dist/maplibre-gl.css";

export type AISVessel = {
	mmsi: string;
	latitude: number;
	longitude: number;
	name?: string;
	type?: string;
	navigationalStatus?: string;
	sog?: number;
	cog?: number;
	heading?: number;
	imo?: string;
	callSign?: string;
	destination?: string;
	width?: number;
	length?: number;
	attributes?: Record<string, string | number>;
	[key: string]: string | number | Record<string, string | number> | undefined;
};

export type AISRoutePoint = [longitude: number, latitude: number];

type MapLibreProps = {
	vessels?: AISVessel[];
	route?: AISRoutePoint[];
};

const denmarkCenter: [number, number] = [9.5, 56.1];

const denmarkMapStyle = {
	version: 8 as const,
	sources: {
		openstreetmap: {
			type: "raster" as const,
			tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
			tileSize: 256,
			attribution: "© OpenStreetMap contributors",
		},
	},
	layers: [
		{
			id: "openstreetmap",
			type: "raster" as const,
			source: "openstreetmap",
		},
	],
};

const routeSourceId = "ais-route";
const CLUSTER_RADIUS_PX = 40; // ships closer than this on screen merge into one bubble
const TEAL = "#55d6be";
const DARK = "#10272d";

function routeGeoJSON(route: AISRoutePoint[]): Feature<LineString> {
	return {
		type: "Feature",
		geometry: { type: "LineString", coordinates: route },
		properties: {},
	};
}

type AISAttributeDefinition = {
	label: string;
	aliases: readonly string[];
	description: string;
	unit?: string;
};

const aisAttributeDefinitions: readonly AISAttributeDefinition[] = [
	{
		label: "Timestamp",
		aliases: ["timestamp", "Timestamp"],
		description: "Date and time this AIS message was recorded.",
	},
	{
		label: "Type of mobile",
		aliases: ["type", "typeOfMobile", "Type of mobile"],
		description: "AIS category identifying the type of mobile station.",
	},
	{
		label: "MMSI",
		aliases: ["mmsi", "MMSI"],
		description: "Maritime Mobile Service Identity: the vessel's unique radio identifier.",
	},
	{
		label: "Latitude",
		aliases: ["latitude", "Latitude", "lat"],
		description: "North-south position.",
		unit: "°",
	},
	{
		label: "Longitude",
		aliases: ["longitude", "Longitude", "lon", "lng"],
		description: "East-west position.",
		unit: "°",
	},
	{
		label: "Navigational status",
		aliases: ["navigationalStatus", "Navigational status"],
		description: "Vessel status reported by AIS, such as underway or at anchor.",
	},
	{
		label: "ROT",
		aliases: ["rot", "ROT"],
		description: "Rate of turn: how quickly the vessel is turning.",
		unit: "°/min",
	},
	{
		label: "SOG",
		aliases: ["sog", "SOG"],
		description: "Speed over ground: the vessel's speed relative to the seabed.",
		unit: "kn",
	},
	{
		label: "COG",
		aliases: ["cog", "COG"],
		description: "Course over ground: the vessel's direction of travel.",
		unit: "°",
	},
	{
		label: "Heading",
		aliases: ["heading", "Heading"],
		description: "Direction the vessel's bow is pointing.",
		unit: "°",
	},
	{
		label: "IMO",
		aliases: ["imo", "IMO"],
		description: "International Maritime Organization number: a permanent ship identifier.",
	},
	{
		label: "Callsign",
		aliases: ["callSign", "callsign", "Callsign"],
		description: "Radio callsign used to identify the vessel.",
	},
	{
		label: "Name",
		aliases: ["name", "Name"],
		description: "Vessel name reported by AIS.",
	},
	{
		label: "Ship type",
		aliases: ["shipType", "Ship type"],
		description: "Vessel's type or purpose.",
	},
	{
		label: "Cargo type",
		aliases: ["cargoType", "Cargo type", "Cargo"],
		description: "Type of cargo reported by AIS.",
	},
	{
		label: "Width",
		aliases: ["width", "Width"],
		description: "Vessel width.",
		unit: "m",
	},
	{
		label: "Length",
		aliases: ["length", "Length"],
		description: "Vessel length.",
		unit: "m",
	},
	{
		label: "Type of position fixing device",
		aliases: ["positionFixingDevice", "Type of position fixing device"],
		description: "Equipment used to determine the vessel's position.",
	},
	{
		label: "Draught",
		aliases: ["draught", "Draught"],
		description: "Distance from the waterline to the bottom of the vessel.",
		unit: "m",
	},
	{
		label: "Destination",
		aliases: ["destination", "Destination"],
		description: "Destination entered in the vessel's AIS.",
	},
	{
		label: "ETA",
		aliases: ["eta", "ETA"],
		description: "Estimated time of arrival entered in the vessel's AIS.",
	},
	{
		label: "Data source type",
		aliases: ["dataSourceType", "Data source type"],
		description: "Type of source that supplied this AIS data.",
	},
	{
		label: "Size A",
		aliases: ["sizeA", "Size A"],
		description: "Distance from the GPS antenna to the bow.",
		unit: "m",
	},
	{
		label: "Size B",
		aliases: ["sizeB", "Size B"],
		description: "Distance from the GPS antenna to the stern.",
		unit: "m",
	},
	{
		label: "Size C",
		aliases: ["sizeC", "Size C"],
		description: "Distance from the GPS antenna to the port side.",
		unit: "m",
	},
	{
		label: "Size D",
		aliases: ["sizeD", "Size D"],
		description: "Distance from the GPS antenna to the starboard side.",
		unit: "m",
	},
];

function formatAISValue(value: string | number, unit?: string) {
	if (!unit) return String(value);
	const numericValue = typeof value === "number" ? value : Number(value);
	return Number.isFinite(numericValue) ? `${value} ${unit}` : String(value);
}

function escapeHTML(value: string) {
	return value.replace(/[&<>'"]/g, (character) => ({
		"&": "&amp;",
		"<": "&lt;",
		">": "&gt;",
		"'": "&#39;",
		'"': "&quot;",
	}[character] ?? character));
}

function vesselPopup(vessel: AISVessel): string {
	const attributes = vessel.attributes ?? vessel;
	const usedKeys = new Set<string>();
	const rows: string[] = [];

	for (const { label, aliases, description, unit } of aisAttributeDefinitions) {
		const key = aliases.find((alias) => Object.prototype.hasOwnProperty.call(attributes, alias));
		if (!key) continue;
		const value = attributes[key];
		if ((typeof value !== "string" && typeof value !== "number") || value === "") continue;

		usedKeys.add(key);
		rows.push(
			`<dt>${escapeHTML(label)}<small style="display:block;color:#6b7280;font-size:11px;font-weight:400;">${escapeHTML(description)}</small></dt><dd>${escapeHTML(formatAISValue(value, unit))}</dd>`,
		);
	}

	for (const [key, value] of Object.entries(attributes)) {
		if (usedKeys.has(key) || value === "" || value === undefined || value === null) continue;
		rows.push(`<dt>${escapeHTML(key)}</dt><dd>${escapeHTML(String(value))}</dd>`);
	}

	const title = attributes.Name ?? attributes.name ?? vessel.name ?? "Returned vessel position";
	return `<div style="color: #111827; font-family: sans-serif; font-size: 13px; line-height: 1.5; max-height: 280px; overflow-y: auto;"><strong>${escapeHTML(String(title))}</strong><dl style="display: grid; grid-template-columns: max-content 1fr; gap: 3px 10px; margin: 8px 0 0;">${rows.join("")}</dl></div>`;
}

/* ---------- One-popup-at-a-time handling ---------- */

// groupKey is the group (dot or bubble) the box belongs to. When that group
// changes after a zoom or pan, the box is closed.
type ActivePopup = { popup: Popup; groupKey: string; kind: "list" | "detail" };
type ActiveRef = { current: ActivePopup | null };

// Identify returned rows, not vessels: a row may omit MMSI, and one vessel may
// have several reports. Weak keys remain stable across map redraws without
// retaining rows after their query result is no longer used.
const positionIds = new WeakMap<AISVessel, number>();
let nextPositionId = 0;

function positionId(vessel: AISVessel) {
	let id = positionIds.get(vessel);
	if (id === undefined) {
		id = nextPositionId++;
		positionIds.set(vessel, id);
	}
	return id;
}

/** Identifies a group of returned positions, independent of order. */
function groupKey(members: AISVessel[]) {
	return members.map(positionId).sort((a, b) => a - b).join("|");
}

function positionLabel(vessel: AISVessel) {
	const identity = vessel.name ?? (vessel.mmsi !== "Unknown" ? `MMSI ${vessel.mmsi}` : "Returned position");
	return `${identity} at ${vessel.latitude}°, ${vessel.longitude}°`;
}

function closeActive(active: ActiveRef) {
	active.current?.popup.remove();
	active.current = null;
}

/** Closes any open popup, then registers the new one as the only open popup. */
function openExclusive(
	active: ActiveRef,
	popup: Popup,
	key: string,
	kind: "list" | "detail",
) {
	closeActive(active);
	active.current = { popup, groupKey: key, kind };
	// Also clear the reference when the user closes it with the X button
	popup.on("close", () => {
		if (active.current?.popup === popup) active.current = null;
	});
}

/** Ship details. `key` is the dot or bubble the box was opened from. */
function showVesselPopup(map: Map, vessel: AISVessel, active: ActiveRef, key: string) {
	const popup = new Popup({ closeButton: true, closeOnClick: true, maxWidth: "320px" })
		.setLngLat([vessel.longitude, vessel.latitude])
		.setHTML(vesselPopup(vessel));

	openExclusive(active, popup, key, "detail");
	popup.addTo(map);
}

/** List of the ships inside a bubble. */
function showVesselPicker(
	map: Map,
	center: [number, number],
	members: AISVessel[],
	active: ActiveRef,
) {
	const key = groupKey(members);
	// This bubble's list is already open: leave it alone
	if (active.current?.groupKey === key && active.current.kind === "list") return;

	const popup = new Popup({ closeButton: true, closeOnClick: true, maxWidth: "280px" });

	const root = document.createElement("div");
	root.style.cssText = "max-height:240px;overflow-y:auto;color:#111827;font:13px sans-serif";

	const title = document.createElement("div");
	title.textContent = `${members.length} returned positions here`;
	title.style.cssText = "font-weight:600;margin-bottom:6px";
	root.appendChild(title);

	for (const vessel of members) {
		const button = document.createElement("button");
		button.textContent = positionLabel(vessel);
		button.style.cssText =
			"display:block;width:100%;text-align:left;padding:6px 8px;margin:2px 0;border:0;border-radius:6px;background:#eef6f5;cursor:pointer";
		// Opening a ship's details replaces this list; it stays tied to this bubble
		button.onclick = () => showVesselPopup(map, vessel, active, key);
		root.appendChild(button);
	}

	popup.setLngLat(center).setDOMContent(root);
	openExclusive(active, popup, key, "list");
	popup.addTo(map);
}

/* ---------- Clustering and markers ---------- */

/** Groups ships whose screen positions are within CLUSTER_RADIUS_PX of each other. */
function clusterVessels(map: Map, vessels: AISVessel[]): AISVessel[][] {
	const points = vessels.map((v) => map.project([v.longitude, v.latitude]));
	const used = new Array<boolean>(vessels.length).fill(false);
	const groups: AISVessel[][] = [];

	for (let i = 0; i < vessels.length; i++) {
		if (used[i]) continue;
		used[i] = true;
		const group = [vessels[i]];

		for (let j = i + 1; j < vessels.length; j++) {
			if (used[j]) continue;
			const dx = points[i].x - points[j].x;
			const dy = points[i].y - points[j].y;
			if (Math.hypot(dx, dy) <= CLUSTER_RADIUS_PX) {
				used[j] = true;
				group.push(vessels[j]);
			}
		}
		groups.push(group);
	}
	return groups;
}

function singleMarkerElement() {
	const el = document.createElement("button");
	el.type = "button";
	el.setAttribute("aria-label", "Inspect returned vessel position");
	el.style.cssText = `width:20px;height:20px;border-radius:50%;background:${TEAL};border:3px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4);cursor:pointer`;
	return el;
}

function clusterMarkerElement(count: number) {
	const size = count < 5 ? 30 : count < 20 ? 38 : 46;
	const el = document.createElement("button");
	el.type = "button";
	el.setAttribute("aria-label", `Inspect ${count} returned vessel positions`);
	el.title = `Show ${count} returned positions`;
	el.textContent = String(count);
	el.style.cssText = `width:${size}px;height:${size}px;border-radius:50%;background:${TEAL};border:3px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4);color:${DARK};font:600 14px sans-serif;display:flex;align-items:center;justify-content:center;cursor:pointer`;
	return el;
}

/** Draws ships as HTML markers: one dot per ship, or one numbered bubble per group. */
function drawVessels(
	map: Map,
	vessels: AISVessel[],
	markers: Marker[],
	active: ActiveRef,
): Marker[] {
	markers.forEach((marker) => marker.remove());

	const groups = clusterVessels(map, vessels);

	// If the open box belongs to a dot or bubble that no longer exists exactly
	// as it was (it split, merged with another ship, or a dot became a bubble),
	// close it
	const openKey = active.current?.groupKey;
	if (openKey && !groups.some((g) => groupKey(g) === openKey)) {
		closeActive(active);
	}

	return groups.map((group) => {
		const key = groupKey(group);

		if (group.length === 1) {
			const vessel = group[0];
			const el = singleMarkerElement();
			el.setAttribute("aria-label", `Inspect ${positionLabel(vessel)}`);
			el.title = positionLabel(vessel);
			el.onclick = (event) => {
				event.stopPropagation();
				// This ship's box is already open: leave it alone
				if (active.current?.groupKey === key && active.current.kind === "detail") return;
				showVesselPopup(map, vessel, active, key);
			};
			return new Marker({ element: el })
				.setLngLat([vessel.longitude, vessel.latitude])
				.addTo(map);
		}

		// Center the bubble on the average position of its ships
		const lng = group.reduce((sum, v) => sum + v.longitude, 0) / group.length;
		const lat = group.reduce((sum, v) => sum + v.latitude, 0) / group.length;
		const el = clusterMarkerElement(group.length);
		el.onclick = (event) => {
			event.stopPropagation();
			showVesselPicker(map, [lng, lat], group, active);
		};
		return new Marker({ element: el }).setLngLat([lng, lat]).addTo(map);
	});
}

function displayRoute(map: Map, route: AISRoutePoint[]) {
	const routeSource = map.getSource(routeSourceId) as GeoJSONSource | undefined;
	if (route.length > 1) {
		if (routeSource) {
			routeSource.setData(routeGeoJSON(route));
		} else {
			map.addSource(routeSourceId, { type: "geojson", data: routeGeoJSON(route) });
			map.addLayer({
				id: "ais-route-line",
				type: "line",
				source: routeSourceId,
				layout: { "line-cap": "round", "line-join": "round" },
				paint: { "line-color": "#f5b971", "line-width": 5, "line-opacity": 0.95 },
			});
		}
	} else if (routeSource) {
		routeSource.setData(routeGeoJSON([]));
	}
}

/* ---------- Component ---------- */

export default function MapLibre({ vessels = [], route = [] }: MapLibreProps) {
	const mapContainer = useRef<HTMLDivElement>(null);
	const mapRef = useRef<Map | null>(null);
	const markersRef = useRef<Marker[]>([]);
	const mapReadyRef = useRef(false);
	const vesselsRef = useRef(vessels);
	const routeRef = useRef(route);
	const redrawRef = useRef<() => void>(() => {});
	const activePopupRef = useRef<ActivePopup | null>(null);
	const fitResultsRef = useRef<() => void>(() => {});

	useEffect(() => {
		vesselsRef.current = vessels;
		routeRef.current = route;
	}, [route, vessels]);

	useEffect(() => {
		if (!mapContainer.current || mapRef.current) return;

		const map = new Map({
			container: mapContainer.current,
			style: denmarkMapStyle,
			center: denmarkCenter,
			zoom: 5.7,
			attributionControl: false,
		});

		mapRef.current = map;
		// Opening history animates this container without resizing the window.
		const resizeObserver = new ResizeObserver(() => map.resize());
		resizeObserver.observe(mapContainer.current);
		map.addControl(new NavigationControl(), "top-right");
		map.addControl(new FullscreenControl(), "top-right");
		map.addControl(
			new AttributionControl({
				compact: true,
				customAttribution: "© OpenStreetMap contributors",
			}),
			"bottom-right",
		);

		const redraw = () => {
			markersRef.current = drawVessels(
				map,
				vesselsRef.current,
				markersRef.current,
				activePopupRef,
			);
			displayRoute(map, routeRef.current);
		};
		redrawRef.current = redraw;
		const fitResults = () => {
			const bounds = new LngLatBounds();
			for (const vessel of vesselsRef.current) bounds.extend([vessel.longitude, vessel.latitude]);
			for (const point of routeRef.current) bounds.extend(point);
			if (!bounds.isEmpty()) map.fitBounds(bounds, { padding: 60, maxZoom: 6.5, duration: 0 });
		};
		fitResultsRef.current = fitResults;

		map.on("load", () => {
			mapReadyRef.current = true;
			redraw();
			fitResults();
		});
		// Regroup the bubbles whenever the user zooms or pans
		map.on("moveend", () => {
			if (mapReadyRef.current) redraw();
		});

		return () => {
			resizeObserver.disconnect();
			mapReadyRef.current = false;
			closeActive(activePopupRef);
			markersRef.current.forEach((marker) => marker.remove());
			markersRef.current = [];
			map.remove();
			mapRef.current = null;
		};
	}, []);

	// New query result: clear any old popup, then redraw
	useEffect(() => {
		if (!mapReadyRef.current) return;
		closeActive(activePopupRef);
		redrawRef.current();
		fitResultsRef.current();
	}, [route, vessels]);

	return <div ref={mapContainer} className="h-full min-h-[360px] w-full" />;
}
