"use client";

import { useRef, useState } from "react";
import MapLibre, { AISRoutePoint, AISVessel } from "./components/MapLibre";
import { sendQuery } from "../lib/sendQuery";

type MapData = {
  vessels: AISVessel[];
  route: AISRoutePoint[];
};

type AnswerOrigin = "cached" | "generated";

type UnknownRecord = Record<string, unknown>;

function asRecord(value: unknown): UnknownRecord | null {
  return typeof value === "object" && value !== null ? (value as UnknownRecord) : null;
}

function numberValue(record: UnknownRecord, ...keys: string[]) {
  for (const key of keys) {
    const value = record[key];
    const number = typeof value === "number" ? value : Number(value);
    if (Number.isFinite(number)) return number;
  }
  return undefined;
}

function stringValue(record: UnknownRecord, ...keys: string[]) {
  for (const key of keys) {
    const value = record[key];
    if (value !== undefined && value !== null && value !== "") return String(value);
  }
  return undefined;
}

function normalizeVessel(value: unknown): AISVessel | null {
  const record = asRecord(value);
  if (!record) return null;

  const latitude = numberValue(record, "latitude", "Latitude", "lat");
  const longitude = numberValue(record, "longitude", "Longitude", "lon", "lng");
  if (latitude === undefined || longitude === undefined) return null;

  const attributes = Object.fromEntries(
    Object.entries(record).filter(
      ([, attribute]) =>
        (typeof attribute === "string" && attribute.trim() !== "") ||
        (typeof attribute === "number" && Number.isFinite(attribute)),
    ),
  ) as Record<string, string | number>;

  return {
    mmsi: stringValue(record, "mmsi", "MMSI") ?? "Unknown",
    latitude,
    longitude,
    name: stringValue(record, "name", "Name"),
    type: stringValue(record, "type", "Type of mobile", "Ship type"),
    navigationalStatus: stringValue(record, "navigationalStatus", "Navigational status"),
    sog: numberValue(record, "sog", "SOG"),
    cog: numberValue(record, "cog", "COG"),
    heading: numberValue(record, "heading", "Heading"),
    imo: stringValue(record, "imo", "IMO"),
    callSign: stringValue(record, "callSign", "Callsign"),
    destination: stringValue(record, "destination", "Destination"),
    attributes,
  };
}

function normalizeRoute(value: unknown): AISRoutePoint[] {
  if (!Array.isArray(value)) return [];

  return value.flatMap((point): AISRoutePoint[] => {
    if (Array.isArray(point) && point.length >= 2) {
      const longitude = Number(point[0]);
      const latitude = Number(point[1]);
      return Number.isFinite(longitude) && Number.isFinite(latitude)
        ? [[longitude, latitude]]
        : [];
    }

    const record = asRecord(point);
    const latitude = record ? numberValue(record, "latitude", "Latitude", "lat") : undefined;
    const longitude = record
      ? numberValue(record, "longitude", "Longitude", "lon", "lng")
      : undefined;
    return latitude !== undefined && longitude !== undefined ? [[longitude, latitude]] : [];
  });
}

function normalizeMapData(value: unknown): MapData {
  const record = asRecord(value);
  const nestedData = asRecord(record?.data);
  const source = nestedData ?? record;
  const vesselValue = Array.isArray(value)
    ? value
    : source?.vessels ?? source?.ships ?? source?.results ?? [];
  const routeValue = source?.route ?? source?.trajectory ?? [];
  const vessels = Array.isArray(vesselValue)
    ? vesselValue.flatMap((vessel) => {
        const normalized = normalizeVessel(vessel);
        return normalized ? [normalized] : [];
      })
    : [];

  return { vessels, route: normalizeRoute(routeValue) };
}

function normalizeAnswer(value: unknown): string {
  const record = asRecord(value);
  const nestedData = asRecord(record?.data);
  const answer = (nestedData ?? record)?.answer;
  return typeof answer === "string" ? answer : "";
}

function normalizeAnswerOrigin(value: unknown): AnswerOrigin | null {
  const record = asRecord(value);
  const nestedData = asRecord(record?.data);
  const origin = (nestedData ?? record)?.origin;
  return origin === "cached" || origin === "generated" ? origin : null;
}

export default function Home() {
  const [answer, setAnswer] = useState("");
  const [answerOrigin, setAnswerOrigin] = useState<AnswerOrigin | null>(null);
  const [loading, setLoading] = useState(false);
  const [value, setValue] = useState("");
  const [mapData, setMapData] = useState<MapData>({
    vessels: [],
    route: [],
  });
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  function handleChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setValue(e.target.value);

    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
    }
  }

async function handleSubmit() {
  if (!value.trim() || loading) return;
  const prompt = value;
  setValue("");
  setAnswer("");
  setAnswerOrigin(null);
  setLoading(true);
  if (textareaRef.current) textareaRef.current.style.height = "auto";

  try {
    const result = await sendQuery(prompt);
    setMapData(normalizeMapData(result));
    setAnswer(normalizeAnswer(result));
    setAnswerOrigin(normalizeAnswerOrigin(result));
    console.log("Query result:", result);
  } catch (error) {
    console.error("Error submitting query:", error);
    setAnswer("Something went wrong while running your query.");
    setAnswerOrigin(null);
  } finally {
    setLoading(false);
  }
}

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  }

  return (
    <div className="grid flex-1 gap-6 px-4 py-6 lg:grid-cols-2 lg:px-6">
      <section className="flex flex-col justify-center px-1 lg:px-4">
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.22em] text-[#7aa7a2]">
          Trajectory assistant
        </p>
        <h2 className="mb-7 text-3xl font-medium tracking-tight text-neutral-100">
          What can I help with?
        </h2>

        <div className="w-full">
          <div className="flex items-end gap-2 rounded-2xl border border-white/10 bg-neutral-900 px-4 py-3 shadow-lg transition-colors focus-within:border-[#55d6be]/60">
            <textarea
              ref={textareaRef}
              value={value}
              onChange={handleChange}
              onKeyDown={handleKeyDown}
              rows={1}
              placeholder="Show vessels that anchored outside Aalborg..."
              className="max-h-[200px] flex-1 resize-none bg-transparent text-sm text-neutral-100 placeholder-neutral-500 outline-none"
            />

            <button
              onClick={handleSubmit}
              disabled={!value.trim()}
              aria-label="Send message"
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#55d6be] text-[#10272d] transition-opacity disabled:opacity-30"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-4 w-4"
              >
                <path d="M12 19V5" />
                <path d="M5 12l7-7 7 7" />
              </svg>
            </button>
          </div>

          <p className="mt-3 text-xs text-neutral-600">
            Ask about routes, anchoring, loitering, or vessel activity.
          </p>
          {(loading || answer) && (
            <div className="mt-5 rounded-2xl border border-white/10 bg-neutral-900/60 px-4 py-3 text-sm leading-relaxed text-neutral-200">
              {loading ? (
                <span className="animate-pulse text-neutral-500">Thinking...</span>
              ) : (
                <div className="space-y-2">
                  {answerOrigin && (
                    <div className="flex justify-end">
                      <span className="rounded-full border border-[#55d6be]/25 bg-[#55d6be]/10 px-2 py-0.5 text-[10px] font-medium tracking-wide text-[#7aa7a2]">
                        {answerOrigin === "cached" ? "Cached answer" : "Generated new answer"}
                      </span>
                    </div>
                  )}
                  <p>{answer}</p>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      <section className="relative min-h-[360px] overflow-hidden rounded-2xl border border-white/10 bg-[#10272d] shadow-2xl shadow-black/20">
        <MapLibre vessels={mapData.vessels} route={mapData.route} />
      </section>
    </div>
  );
}