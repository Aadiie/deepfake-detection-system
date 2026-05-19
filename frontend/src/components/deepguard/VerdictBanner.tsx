import { AlertTriangle, ShieldCheck } from "lucide-react";
import { cn } from "@/lib/utils";

interface VerdictBannerProps {
  verdict: "FAKE" | "REAL" | string;
  confidence: number;
  message?: string;
}

export const VerdictBanner = ({ verdict, confidence, message }: VerdictBannerProps) => {
  const isFake = verdict?.toUpperCase() === "FAKE";

  return (
    <div className="rounded-xl border border-zinc-200 bg-white overflow-hidden">
      <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-zinc-200">
        {/* Verdict */}
        <div className="p-5 md:col-span-2 flex items-start gap-4">
          <div
            className={cn(
              "h-10 w-10 rounded-lg grid place-items-center shrink-0 border",
              isFake
                ? "bg-red-50 border-red-200 text-red-600"
                : "bg-emerald-50 border-emerald-200 text-emerald-600"
            )}
          >
            {isFake ? (
              <AlertTriangle className="h-5 w-5" strokeWidth={2} />
            ) : (
              <ShieldCheck className="h-5 w-5" strokeWidth={2} />
            )}
          </div>
          <div className="min-w-0 flex-1">
            <p className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">
              Verdict
            </p>
            <div className="flex items-center gap-2 mt-1">
              <span
                className={cn(
                  "inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold border",
                  isFake
                    ? "bg-red-50 text-red-700 border-red-200"
                    : "bg-emerald-50 text-emerald-700 border-emerald-200"
                )}
              >
                {verdict?.toUpperCase()}
              </span>
            </div>
            {message && (
              <p className="text-sm text-zinc-500 mt-2">{message}</p>
            )}
          </div>
        </div>

        {/* Confidence */}
        <div className="p-5">
          <p className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">
            Confidence
          </p>
          <p className="text-2xl font-semibold tracking-tight font-mono-tech mt-1 text-zinc-900">
            {confidence.toFixed(2)}
            <span className="text-base text-zinc-400">%</span>
          </p>
          <div className="mt-3 h-1.5 w-full rounded-full bg-zinc-100 overflow-hidden">
            <div
              className={cn(
                "h-full rounded-full transition-all duration-500",
                isFake ? "bg-red-500" : "bg-emerald-500"
              )}
              style={{ width: `${Math.min(100, Math.max(0, confidence))}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
