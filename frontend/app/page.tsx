"use client";

import { useRef, useState } from "react";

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
    <div className="flex flex-1 flex-col items-center justify-center px-4">
      <h1 className="mb-8 text-2xl font-medium text-neutral-100">
        What can I help with?
      </h1>

      <div className="w-full max-w-2xl">
        <div className="flex items-end gap-2 rounded-2xl border border-white/10 bg-neutral-900 px-4 py-3 shadow-lg transition-colors focus-within:border-white/25">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
            rows={1}
            placeholder="Message the assistant..."
            className="max-h-[200px] flex-1 resize-none bg-transparent text-sm text-neutral-100 placeholder-neutral-500 outline-none"
          />

          <button
            onClick={handleSubmit}
            disabled={!value.trim()}
            aria-label="Send message"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-neutral-100 text-neutral-900 transition-opacity disabled:opacity-30"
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

        <p className="mt-3 text-center text-xs text-neutral-600">
          Press Enter to send, Shift + Enter for a new line.
        </p>
      </div>
    </div>
  );
}