"use client";

import { useEffect, useRef } from "react";
import {
	AttributionControl,
	FullscreenControl,
	GeoJSONSource,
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

const aisAttributeDefinitions = [
	["Timestamp", ["timestamp", "Timestamp"]],
	["Type of mobile", ["type", "typeOfMobile", "Type of mobile"]],
	["MMSI", ["mmsi", "MMSI"]],
	["Latitude", ["latitude", "Latitude", "lat"]],
	["Longitude", ["longitude", "Longitude", "lon", "lng"]],
	["Navigational status", ["navigationalStatus", "Navigational status"]],
	["ROT", ["rot", "ROT"]],
	["SOG", ["sog", "SOG"]],
	["COG", ["cog", "COG"]],
	["Heading", ["heading", "Heading"]],
	["IMO", ["imo", "IMO"]],
	["Callsign", ["callSign", "callsign", "Callsign"]],
	["Name", ["name", "Name"]],
	["Ship type", ["shipType", "Ship type"]],
	["Cargo type", ["cargoType", "Cargo type", "Cargo"]],
	["Width", ["width", "Width"]],
	["Length", ["length", "Length"]],
	["Type of position fixing device", ["positionFixingDevice", "Type of position fixing device"]],
	["Draught", ["draught", "Draught"]],
	["Destination", ["destination", "Destination"]],
	["ETA", ["eta", "ETA"]],
	["Data source type", ["dataSourceType", "Data source type"]],
	["Size A", ["sizeA", "Size A"]],
	["Size B", ["sizeB", "Size B"]],
	["Size C", ["sizeC", "Size C"]],
	["Size D", ["sizeD", "Size D"]],
] as const;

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

	for (const [label, aliases] of aisAttributeDefinitions) {
		const key = aliases.find((alias) => Object.prototype.hasOwnProperty.call(attributes, alias));
		if (!key || attributes[key] === "" || attributes[key] === undefined || attributes[key] === null) continue;

		usedKeys.add(key);
		rows.push(`<dt>${label}</dt><dd>${escapeHTML(String(attributes[key]))}</dd>`);
	}

	for (const [key, value] of Object.entries(attributes)) {
		if (usedKeys.has(key) || value === "" || value === undefined || value === null) continue;
		rows.push(`<dt>${escapeHTML(key)}</dt><dd>${escapeHTML(String(value))}</dd>`);
	}

	const title = attributes.Name ?? attributes.name ?? vessel.name ?? "Unnamed vessel";
	return `<div style="color: #111827; font-family: sans-serif; font-size: 13px; line-height: 1.5; max-height: 280px; overflow-y: auto;"><strong>${escapeHTML(String(title))}</strong><dl style="display: grid; grid-template-columns: max-content 1fr; gap: 3px 10px; margin: 8px 0 0;">${rows.join("")}</dl></div>`;
}

/* ---------- One-popup-at-a-time handling ---------- */

// groupKey is the group (dot or bubble) the box belongs to. When that group
// changes after a zoom or pan, the box is closed.
type ActivePopup = { popup: Popup; groupKey: string; kind: "list" | "detail" };
type ActiveRef = { current: ActivePopup | null };

/** Identifies a group of ships, independent of order. A lone ship is its own group. */
function groupKey(members: AISVessel[]) {
	return members.map((v) => v.mmsi).sort().join("|");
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
	title.textContent = `${members.length} vessels here`;
	title.style.cssText = "font-weight:600;margin-bottom:6px";
	root.appendChild(title);

	for (const vessel of members) {
		const button = document.createElement("button");
		button.textContent = `${vessel.name ?? "Unnamed vessel"} (${vessel.mmsi})`;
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
	const el = document.createElement("div");
	el.style.cssText = `width:20px;height:20px;border-radius:50%;background:${TEAL};border:3px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4);cursor:pointer`;
	return el;
}

function clusterMarkerElement(count: number) {
	const size = count < 5 ? 30 : count < 20 ? 38 : 46;
	const el = document.createElement("div");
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

		map.on("load", () => {
			mapReadyRef.current = true;
			redraw();
		});
		// Regroup the bubbles whenever the user zooms or pans
		map.on("moveend", () => {
			if (mapReadyRef.current) redraw();
		});

		return () => {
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
	}, [route, vessels]);

	return <div ref={mapContainer} className="h-full min-h-[360px] w-full" />;
}