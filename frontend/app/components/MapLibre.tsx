"use client";

import { useEffect, useRef } from "react";
import {
	AttributionControl,
	FullscreenControl,
	Map,
	NavigationControl,
} from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";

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

export default function MapLibre() {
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
		map.addControl(new NavigationControl(), "top-right");
		map.addControl(new FullscreenControl(), "top-right");
		map.addControl(
			new AttributionControl({
				compact: true,
				customAttribution: "© OpenStreetMap contributors",
			}),
			"bottom-right",
		);

		return () => {
			map.remove();
			mapRef.current = null;
		};
	}, []);

	return <div ref={mapContainer} className="h-full min-h-[360px] w-full" />;
}
