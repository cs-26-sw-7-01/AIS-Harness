export default function Header() {
  return (
    <header className="flex items-center justify-between border-b border-white/10 px-6 py-4">
      <span className="text-sm font-medium tracking-tight text-neutral-200">
        Naval Tracker 3000
      </span>

      <nav className="flex items-center gap-6 text-sm text-neutral-400">
        <a href="#" className="transition-colors hover:text-neutral-100">
          History
        </a>
        <a href="#" className="transition-colors hover:text-neutral-100">
          Settings
        </a>
      </nav>
    </header>
  );
}