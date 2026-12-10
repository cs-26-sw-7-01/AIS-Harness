import { useSyncExternalStore } from "react";
import type { AISRoutePoint, AISVessel } from "../app/components/MapLibre";

export type QueryEntry = {
  id: string;
  question: string;
  createdAt: string;
  status: "loading" | "answered" | "unanswerable" | "error" | "cancelled";
  answer: string;
  origin: "cached" | "generated" | "unanswerable" | null;
  mapData: { vessels: AISVessel[]; route: AISRoutePoint[] };
};

const KEY = "ais-query-history-v1";
const EMPTY: { entries: QueryEntry[]; warning: string } = { entries: [], warning: "" };
let snapshot = EMPTY;
let initialized = false;
const listeners = new Set<() => void>();

function getSnapshot() {
  if (!initialized && typeof window !== "undefined") {
    initialized = true;
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
      if (!Array.isArray(saved)) throw new Error("Invalid history");
      const entries = saved.slice(0, 50).filter((entry): entry is QueryEntry =>
        entry && typeof entry.id === "string" && typeof entry.question === "string" &&
        typeof entry.createdAt === "string" && typeof entry.answer === "string" &&
        ["loading", "answered", "unanswerable", "error", "cancelled"].includes(entry.status) &&
        [null, "cached", "generated", "unanswerable"].includes(entry.origin) &&
        Array.isArray(entry.mapData?.vessels) && Array.isArray(entry.mapData?.route) &&
        entry.mapData.vessels.every((v: AISVessel) => v && Number.isFinite(v.latitude) && Number.isFinite(v.longitude)) &&
        entry.mapData.route.every((p: AISRoutePoint) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)),
      ).map((entry) => entry.status === "loading" ? {
        ...entry, status: "cancelled" as const, answer: "This request was interrupted. You can retry it.",
        mapData: { vessels: [], route: [] },
      } : entry);
      snapshot = { entries, warning: "" };
    } catch {
      snapshot = { entries: [], warning: "Saved history could not be loaded. New questions will still work." };
    }
  }
  return snapshot;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function updateHistory(update: (entries: QueryEntry[]) => QueryEntry[]) {
  const entries = update(getSnapshot().entries).slice(0, 50);
  let warning = "";
  try {
    localStorage.setItem(KEY, JSON.stringify(entries));
  } catch {
    warning = "History is available for this visit only because browser storage is unavailable or full.";
  }
  snapshot = { entries, warning };
  listeners.forEach((listener) => listener());
}

export function useQueryHistory() {
  return useSyncExternalStore(subscribe, getSnapshot, () => EMPTY);
}
