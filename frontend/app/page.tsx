"use client";

import { useRef, useState } from "react";
import MapLibre, { AISRoutePoint, AISVessel } from "./components/MapLibre";

const exampleVessels: AISVessel[] = [
  {
    mmsi: "219000123",
    latitude: 57.0,
    longitude: 10.2,
    name: "Ship A540",
    type: "Cargo",
    navigationalStatus: "Under way using engine",
    sog: 8.4,
    cog: 124.6,
    destination: "Aalborg",
  },
];

const exampleRoute: AISRoutePoint[] = [
  [9.72, 57.18],
  [9.84, 57.11],
  [10.2, 57.0],
];

export default function Home() {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  function handleChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setValue(e.target.value);

    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
    }
  }

  function handleSubmit() {
    if (!value.trim()) return;
    console.log("Submitted:", value);
    setValue("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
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
        </div>
      </section>

      <section className="relative min-h-[360px] overflow-hidden rounded-2xl border border-white/10 bg-[#10272d] shadow-2xl shadow-black/20">
        <MapLibre vessels={exampleVessels} route={exampleRoute} />
      </section>
    </div>
  );
}