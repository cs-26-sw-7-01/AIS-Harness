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
import type { Feature, FeatureCollection, LineString } from "geojson";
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

const vesselsSourceId = "ais-vessels";
const routeSourceId = "ais-route";

function vesselsGeoJSON(vessels: AISVessel[]): FeatureCollection {
	return {
		type: "FeatureCollection",
		features: vessels.map((vessel) => ({
			type: "Feature",
			geometry: {
				type: "Point",
				coordinates: [vessel.longitude, vessel.latitude],
			},
			properties: vessel,
		})),
	};
}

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

function displayAISMarkers(map: Map, vessels: AISVessel[]) {
	return vessels.map((vessel) =>
		new Marker({ color: "#55d6be" })
			.setLngLat([vessel.longitude, vessel.latitude])
			.setPopup(new Popup().setHTML(vesselPopup(vessel)))
			.addTo(map),
	);
}

/** Render the current AIS query result as clickable vessels and, when supplied, a route. */
export function displayAISData(
	map: Map,
	vessels: AISVessel[],
	route: AISRoutePoint[] = [],
) {
	const vesselData = vesselsGeoJSON(vessels);
	const vesselSource = map.getSource(vesselsSourceId) as GeoJSONSource | undefined;
	if (vesselSource) {
		vesselSource.setData(vesselData);
	} else {
		map.addSource(vesselsSourceId, { type: "geojson", data: vesselData });
		map.addLayer({
			id: "ais-vessel-points",
			type: "circle",
			source: vesselsSourceId,
			paint: {
				"circle-color": "#55d6be",
				"circle-radius": 10,
				"circle-stroke-color": "#ffffff",
				"circle-stroke-width": 3,
			},
		});
	}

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

export default function MapLibre({ vessels = [], route = [] }: MapLibreProps) {
	const mapContainer = useRef<HTMLDivElement>(null);
	const mapRef = useRef<Map | null>(null);
	const markersRef = useRef<Marker[]>([]);
	const mapReadyRef = useRef(false);
	const vesselsRef = useRef(vessels);
	const routeRef = useRef(route);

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

		let hasRenderedAISData = false;
		const renderAISData = () => {
			if (hasRenderedAISData || !map.isStyleLoaded()) return;
			hasRenderedAISData = true;
			mapReadyRef.current = true;
			markersRef.current = displayAISMarkers(map, vesselsRef.current);
			displayAISData(map, vesselsRef.current, routeRef.current);
			map.on("click", "ais-vessel-points", (event) => {
				const feature = event.features?.[0];
				if (!feature?.properties) return;

				new Popup({ closeButton: true, closeOnClick: true })
					.setLngLat(event.lngLat)
					.setHTML(vesselPopup(feature.properties as AISVessel))
					.addTo(map);
			});
			map.on("mouseenter", "ais-vessel-points", () => {
				map.getCanvas().style.cursor = "pointer";
			});
			map.on("mouseleave", "ais-vessel-points", () => {
				map.getCanvas().style.cursor = "";
			});
		};

		if (map.loaded()) {
			renderAISData();
		} else {
			map.once("load", renderAISData);
		}
		map.once("idle", renderAISData);

		return () => {
			mapReadyRef.current = false;
			markersRef.current.forEach((marker) => marker.remove());
			markersRef.current = [];
			map.remove();
			mapRef.current = null;
		};
	}, []);

	useEffect(() => {
		const map = mapRef.current;
		if (!map || !mapReadyRef.current) return;

		markersRef.current.forEach((marker) => marker.remove());
		markersRef.current = displayAISMarkers(map, vessels);
		displayAISData(map, vessels, route);
	}, [route, vessels]);

	return <div ref={mapContainer} className="h-full min-h-[360px] w-full" />;
}
