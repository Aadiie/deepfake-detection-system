import { Shield } from "lucide-react";

export const Header = () => {
  return (
    <header className="border-b border-zinc-200 bg-white/80 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 flex items-center justify-between py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-lg bg-zinc-900 grid place-items-center shadow-sm">
            <Shield className="h-4 w-4 text-white" strokeWidth={2.25} />
          </div>
          <div className="flex items-baseline gap-2">
            <h1 className="text-[15px] font-semibold tracking-tight text-zinc-900">
              DeepGuard
            </h1>
            <span className="hidden sm:inline text-xs text-zinc-500">
              Media Authenticity Analysis
            </span>
          </div>
        </div>
        <div className="flex items-center gap-4 text-xs text-zinc-500">
          <div className="hidden md:flex items-center gap-1.5 px-2 py-1 rounded-full bg-emerald-50 border border-emerald-100">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            <span className="text-emerald-700 font-medium">Operational</span>
          </div>
          <span className="hidden sm:inline font-mono-tech text-zinc-400">v2.1</span>
        </div>
      </div>
    </header>
  );
};
