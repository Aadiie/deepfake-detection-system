import { Film } from "lucide-react";
import { cn } from "@/lib/utils";
import type { AnalysisResult } from "@/lib/deepguard-api";

interface ResultsDashboardProps {
  result: AnalysisResult;
  originalUrl: string;
  isVideo: boolean;
}

export const ResultsDashboard = ({ result, originalUrl, isVideo }: ResultsDashboardProps) => {
  const isFake = result.verdict?.toUpperCase() === "FAKE";

  return (
    <div className="space-y-6">
      {/* Verdict + confidence row */}
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-2.5">
          <span
            className={cn(
              "px-3 py-1 text-xs font-semibold rounded-full ring-1 ring-inset",
              isFake
                ? "bg-red-100 text-red-700 ring-red-600/10"
                : "bg-emerald-100 text-emerald-700 ring-emerald-600/10"
            )}
          >
            {result.verdict?.toUpperCase()}
          </span>
          {result.message && (
            <span className="text-sm text-zinc-500">{result.message}</span>
          )}
        </div>
        <div className="text-sm text-zinc-500">
          Confidence{" "}
          <span className="text-zinc-900 font-mono-tech font-medium">
            {result.confidence.toFixed(2)}%
          </span>
        </div>
      </div>

      {/* Image grid */}
      <div className="grid grid-cols-2 gap-6">
        <Panel label="Original">
          <div className="rounded-lg overflow-hidden border border-zinc-200 bg-zinc-50 aspect-square">
            {isVideo ? (
              <video src={originalUrl} className="w-full h-full object-cover" controls />
            ) : (
              <img src={originalUrl} alt="Original" className="w-full h-full object-cover" />
            )}
          </div>
        </Panel>

        <Panel label="Grad-CAM attention">
          <div className="rounded-lg overflow-hidden border border-zinc-200 bg-zinc-50 aspect-square">
            {result.heatmap ? (
              <img
                src={result.heatmap}
                alt="Grad-CAM attention map"
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full grid place-items-center text-center text-zinc-500 p-6">
                <div>
                  <Film className="h-7 w-7 mx-auto mb-2 opacity-60" />
                  <p className="text-xs">Heatmap not generated for video aggregate.</p>
                </div>
              </div>
            )}
          </div>
          {/* New caption specifically for videos */}
          {isVideo && result.heatmap && (
            <p className="text-[10px] text-zinc-500 mt-1.5 leading-tight">
              *Showing the most anomalous frame detected in the video sequence.
            </p>
          )}
        </Panel>
      </div>

      {/* Metadata table */}
      <div className="rounded-lg border border-zinc-200 overflow-hidden">
        <dl className="divide-y divide-zinc-100">
          {typeof result.frames_analyzed === "number" && (
            <Row label="Frames analyzed" value={String(result.frames_analyzed)} />
          )}
          <Row label="Media type" value={isVideo ? "Video" : "Image"} />
          <Row label="Verdict" value={result.verdict.toUpperCase()} />
          <Row label="Confidence" value={`${result.confidence.toFixed(2)}%`} />
        </dl>
      </div>
    </div>
  );
};

const Panel = ({ label, children }: { label: string; children: React.ReactNode }) => (
  <div className="space-y-2">
    <p className="text-xs font-medium text-zinc-500 uppercase tracking-wide">{label}</p>
    {children}
  </div>
);

const Row = ({ label, value }: { label: string; value: string }) => (
  <div className="px-4 py-2.5 grid grid-cols-2 gap-4 text-sm">
    <dt className="text-zinc-500">{label}</dt>
    <dd className="text-zinc-900 font-mono-tech">{value}</dd>
  </div>
);
