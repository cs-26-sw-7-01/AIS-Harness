import type { RefObject } from "react";

type HeaderProps = {
  historyOpen: boolean;
  onHistoryToggle: () => void;
  historyButtonRef: RefObject<HTMLButtonElement | null>;
};

export default function Header({ historyOpen, onHistoryToggle, historyButtonRef }: HeaderProps) {
  return (
    <header className="flex items-center gap-5 border-b border-white/10 px-6 py-4">
      <nav aria-label="Main navigation" className="flex gap-2 text-sm">
        <button ref={historyButtonRef} type="button" aria-expanded={historyOpen} aria-controls="history-panel"
          onClick={onHistoryToggle}
          className={`inline-flex items-center gap-2 rounded-lg border px-4 py-2 font-medium shadow-sm transition-colors ${historyOpen ? "border-[#55d6be] bg-[#55d6be] text-[#10272d] hover:bg-[#7ae2ce]" : "border-[#55d6be]/50 bg-[#55d6be]/10 text-[#79e3ce] hover:border-[#55d6be] hover:bg-[#55d6be]/20"}`}>
          <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-4 w-4">
            <path strokeLinecap="round" strokeLinejoin="round" d="M3 11a9 9 0 1 1 2.64 7.36M3 4v7h7m2-4v5l3 2" />
          </svg>
          History
        </button>
      </nav>
      <span className="text-sm font-medium tracking-tight text-neutral-200">
        AIS Query Assistant
      </span>
    </header>
  );
}
