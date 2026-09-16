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
	[key: string]: string | number | undefined;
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

function vesselPopup(vessel: AISVessel): string {
	const rows = [
		["MMSI", vessel.mmsi],
		["Status", vessel.navigationalStatus],
		["Speed", vessel.sog === undefined ? undefined : `${vessel.sog} kn`],
		["Course", vessel.cog === undefined ? undefined : `${vessel.cog}°`],
		["Destination", vessel.destination],
	].filter(([, value]) => value !== undefined && value !== "");

	return `<div style="color: #111827; font-family: sans-serif; font-size: 13px; line-height: 1.5;"><strong>${vessel.name || "Unnamed vessel"}</strong>${rows
		.map(([label, value]) => `<br><small>${label}: ${value}</small>`)
		.join("")}</div>`;
}

function displayAISMarkers(map: Map, vessels: AISVessel[]) {
	for (const vessel of vessels) {
		new Marker({ color: "#55d6be" })
			.setLngLat([vessel.longitude, vessel.latitude])
			.setPopup(new Popup().setHTML(vesselPopup(vessel)))
			.addTo(map);
	}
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
		displayAISMarkers(map, vessels);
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
			displayAISData(map, vessels, route);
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
			map.remove();
			mapRef.current = null;
		};
	}, [route, vessels]);

	return <div ref={mapContainer} className="h-full min-h-[360px] w-full" />;
}
