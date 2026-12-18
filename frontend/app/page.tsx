"use client";

import { useEffect, useRef, useState } from "react";
import MapLibre, { AISRoutePoint, AISVessel } from "./components/MapLibre";
import { sendQuery } from "../lib/sendQuery";
import Header from "./nav/Header";
import { QueryEntry, updateHistory, useQueryHistory } from "../lib/queryHistory";

type MapData = {
  vessels: AISVessel[];
  route: AISRoutePoint[];
};

type AnswerOrigin = QueryEntry["origin"];

type UnknownRecord = Record<string, unknown>;

function asRecord(value: unknown): UnknownRecord | null {
  return typeof value === "object" && value !== null ? (value as UnknownRecord) : null;
}

function numberValue(record: UnknownRecord, ...keys: string[]) {
  for (const key of keys) {
    const value = record[key];
    if (value === null || value === undefined || value === "" || typeof value === "boolean") continue;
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
  if (latitude === undefined || longitude === undefined || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return null;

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
  return origin === "cached" || origin === "generated" || origin === "unanswerable" ? origin : null;
}

const EMPTY_MAP: MapData = { vessels: [], route: [] };

const HISTORY_STATUS: Record<QueryEntry["status"], string> = {
  loading: "Running",
  answered: "Answered",
  unanswerable: "Not answered",
  error: "Failed",
  cancelled: "Cancelled",
};

function historySummary(entry: QueryEntry) {
  const status = HISTORY_STATUS[entry.status];
  if (entry.status !== "answered") return status;
  const count = entry.mapData.vessels.length;
  return `${status} · ${count === 0 ? "No location data" : `${count} mapped position${count === 1 ? "" : "s"}`}`;
}

export default function Home() {
  const { entries, warning } = useQueryHistory();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [value, setValue] = useState("");
  const [pendingId, setPendingId] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const historyButtonRef = useRef<HTMLButtonElement>(null);
  const pendingRef = useRef<{ id: string; controller: AbortController } | null>(null);
  const selected = entries.find((entry) => entry.id === selectedId) ?? (selectedId === null ? entries[0] : undefined);
  const mapData = selected?.mapData ?? EMPTY_MAP;

  useEffect(() => () => { pendingRef.current?.controller.abort(); }, []);

  function closeHistory() {
    setHistoryOpen(false);
    historyButtonRef.current?.focus();
  }

  function updateEntry(id: string, changes: Partial<QueryEntry>) {
    updateHistory((history) => history.map((entry) => entry.id === id ? { ...entry, ...changes } : entry));
  }

  async function handleSubmit(question = value) {
    if (!question.trim() || pendingRef.current) return;
    const id = crypto.randomUUID();
    const controller = new AbortController();
    pendingRef.current = { id, controller };
    setPendingId(id);
    const entry: QueryEntry = {
      id, question: question.trim(), createdAt: new Date().toISOString(), status: "loading",
      answer: "", origin: null, mapData: EMPTY_MAP,
    };
    updateHistory((history) => [entry, ...history]);
    setSelectedId(id);
    setValue("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
    try {
      const result = await sendQuery(entry.question, controller.signal);
      if (pendingRef.current?.id !== id) return;
      const origin = normalizeAnswerOrigin(result);
      updateEntry(id, {
        status: origin === "unanswerable" ? "unanswerable" : "answered",
        answer: normalizeAnswer(result) || "The service returned no answer. Try rephrasing the question.",
        origin, mapData: origin === "unanswerable" ? EMPTY_MAP : normalizeMapData(result),
      });
    } catch (error) {
      if (pendingRef.current?.id !== id) return;
      console.error("Error submitting query:", error);
      updateEntry(id, { status: "error", answer: "Could not reach the service or complete this request. Your question is saved; retry it or edit it below.", mapData: EMPTY_MAP });
    } finally {
      if (pendingRef.current?.id === id) {
        pendingRef.current = null;
        setPendingId(null);
      }
    }
  }

  function cancelRequest() {
    const pending = pendingRef.current;
    if (!pending) return;
    pendingRef.current = null;
    pending.controller.abort();
    setPendingId(null);
    updateEntry(pending.id, { status: "cancelled", answer: "Stopped waiting for this answer. The server may still finish processing it. You can retry the question.", mapData: EMPTY_MAP });
  }

  function editQuestion(question: string) {
    setValue(question);
    requestAnimationFrame(() => textareaRef.current?.focus());
  }

  return (
    <>
      <Header historyOpen={historyOpen} onHistoryToggle={() => setHistoryOpen(!historyOpen)}
        historyButtonRef={historyButtonRef} />
      <div className={`history-layout ${historyOpen ? "history-layout-open" : ""}`}>
      <div className="history-rail" inert={!historyOpen} aria-hidden={!historyOpen}>
      <aside id="history-panel" aria-labelledby="history-title"
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            closeHistory();
          }
        }}
        className="history-panel border-r border-white/15 bg-neutral-950 p-5 text-neutral-100">
        <div className="mb-4 flex items-center justify-between gap-3">
          <h2 id="history-title" className="text-xl font-medium">Question history</h2>
          <button type="button" onClick={closeHistory} aria-label="Close history"
            className="rounded-lg border border-white/20 px-3 py-2">Close</button>
        </div>
        <p className="mb-4 text-sm text-neutral-300">Latest 50 questions, saved in this browser. Select one to restore its answer and map without running it again.</p>
        {entries.length === 0 ? <p className="text-sm text-neutral-400">No questions yet.</p> : (
          <ul aria-label="Previous questions" className="space-y-2">
            {entries.map((entry) => (
              <li key={entry.id}>
                <button type="button" onClick={() => setSelectedId(entry.id)}
                  aria-pressed={selected?.id === entry.id}
                  className={`w-full rounded-xl border p-3 text-left ${selected?.id === entry.id ? "border-[#55d6be] bg-[#55d6be]/10" : "border-white/10 bg-neutral-900 hover:border-white/30"}`}>
                  <span className="block break-words text-sm">{entry.question}</span>
                  <span className="mt-2 block text-sm leading-5 text-neutral-300">
                    <time dateTime={entry.createdAt}>Asked at {new Date(entry.createdAt).toLocaleString()}</time>
                    <span className="mt-1 block">{historySummary(entry)}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </aside>
      </div>
      <div className="grid min-w-0 items-start gap-8 px-6 py-10 lg:grid-cols-2 lg:px-8">
        <section className="min-w-0 px-1 lg:px-4">
          <p className="mb-3 text-xs font-semibold uppercase tracking-[0.22em] text-[#7aa7a2]">Historical AIS data</p>
          <h1 className="mb-6 text-3xl font-medium tracking-tight">Ask about vessels</h1>
          {warning && <p role="status" className="mb-3 text-sm text-amber-200">{warning}</p>}
          {pendingId && (
            <div role="status" className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-[#55d6be]/30 p-3 text-sm">
              <span>A question is running. New answers may take longer.</span>
              <button type="button" onClick={cancelRequest} className="shrink-0 rounded-lg border border-white/20 px-3 py-2">Cancel request</button>
            </div>
          )}
          <div>
            <p id="query-help" className="mb-8 text-sm leading-relaxed text-neutral-300">Look up vessel identities, dimensions, historical positions, or traffic counts.</p>
            <label htmlFor="question" className="mb-3 block text-sm font-medium">Your question</label>
            <div className="flex flex-col gap-4 rounded-2xl border border-white/15 bg-neutral-900 p-5 focus-within:border-[#55d6be]">
              <textarea id="question" ref={textareaRef} value={value} aria-describedby="query-help" rows={4}
                onChange={(event) => {
                  setValue(event.target.value);
                  event.target.style.height = "auto";
                  event.target.style.height = `${Math.min(event.target.scrollHeight, 320)}px`;
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    void handleSubmit();
                  }
                }}
                placeholder="Type your question…"
                className="min-h-36 max-h-80 w-full min-w-0 resize-none bg-transparent text-base leading-7 outline-none placeholder:text-neutral-400" />
              <button type="button" onClick={() => void handleSubmit()} disabled={!value.trim() || pendingId !== null}
                className="self-end rounded-lg bg-[#55d6be] px-4 py-3 text-sm font-medium text-[#10272d] disabled:opacity-40">Send question</button>
            </div>
            <p className="mt-3 text-sm text-neutral-300">Enter to send · Shift+Enter for a new line</p>
          </div>
          {selected && (
            <article aria-label="Selected question and answer" className="mt-8 space-y-5 rounded-2xl border border-white/15 bg-neutral-900/60 p-6 text-sm">
              <div>
                <div className="mb-2 flex items-center justify-between gap-3">
                  <h2 className="font-semibold text-[#55d6be]">Question</h2>
                  {selected.origin && (
                    <span className="shrink-0 rounded-full border border-[#55d6be]/40 bg-[#55d6be]/15 px-2.5 py-1 text-xs font-semibold tracking-wide text-[#9aeee0]"
                      title={selected.origin === "cached" ? "A stored query template was selected; data was queried for this request." : undefined}>
                      {selected.origin === "cached" ? "Reused query" : selected.origin === "generated" ? "New query" : "Unanswerable"}
                    </span>
                  )}
                </div>
                <p className="whitespace-pre-wrap break-words">{selected.question}</p>
                <time dateTime={selected.createdAt} className="mt-2 block text-sm text-neutral-300">Asked at {new Date(selected.createdAt).toLocaleString()}</time>
              </div>
              <div role="status" aria-live="polite" aria-atomic="true" className="space-y-2">
                <h2 className="font-semibold">{selected.status === "error" ? "Request failed" : selected.status === "cancelled" ? "Request cancelled" : "Answer"}</h2>
                <p className="whitespace-pre-wrap break-words">{selected.status === "loading" ? "Finding an answer…" : selected.answer}</p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => editQuestion(selected.question)} className="rounded-lg border border-white/20 px-3 py-2">Edit question</button>
                <button type="button" onClick={() => void handleSubmit(selected.question)} disabled={pendingId !== null} className="rounded-lg border border-white/20 px-3 py-2 disabled:opacity-40">{selected.status === "error" ? "Retry" : "Run again"}</button>
              </div>
            </article>
          )}
        </section>
        <section aria-label="Map for selected question" className="min-w-0 overflow-hidden rounded-2xl border border-white/15 bg-[#10272d] shadow-xl lg:sticky lg:top-6">
          <div className="space-y-1 border-b border-white/15 p-4 text-sm">
            <h2 className="font-semibold">{selected ? "Map for selected question" : "Vessel map"}</h2>
            {selected && <p className="break-words text-neutral-200">{selected.question}</p>}
            <p role="status" className="text-sm text-neutral-300">
              {!selected ? "Ask a position question to show vessels here." : selected.status === "loading" ? "Waiting for this question’s results. Previous markers have been cleared." : selected.status === "error" || selected.status === "cancelled" ? "No map results for this request." : mapData.vessels.length === 0 ? "No positions returned for this answer. Identity, dimension and count answers may not include coordinates." : `${mapData.vessels.length} returned position${mapData.vessels.length === 1 ? "" : "s"}.`}
            </p>
          </div>
          <div className="relative h-[420px] lg:h-[560px]">
            <MapLibre vessels={mapData.vessels} route={mapData.route} />
          </div>
        </section>
      </div>
      </div>
    </>
  );
}
