import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Header } from "@/components/deepguard/Header";
import { UploadZone } from "@/components/deepguard/UploadZone";
import { ResultsDashboard } from "@/components/deepguard/ResultsDashboard";
import { analyzeFile, type AnalysisResult } from "@/lib/deepguard-api";

const Index = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleReset = () => {
    setFile(null);
    setResult(null);
    setIsAnalyzing(false);
  };

  const handleFileSelected = (f: File) => {
    setResult(null);
    setFile(f);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setIsAnalyzing(true);
    setResult(null);
    try {
      const res = await analyzeFile(file);
      setResult(res);
      toast.success("Analysis complete", {
        description: `Verdict: ${res.verdict} · ${res.confidence.toFixed(2)}%`,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unexpected error";
      toast.error("Analysis failed", { description: message });
      handleReset();
    } finally {
      setIsAnalyzing(false);
    }
  };

  const isVideo = !!file?.type.startsWith("video/");

  return (
    <div className="min-h-screen flex flex-col bg-[#FAFAFA]">
      <Header />

      <main className="flex-1 w-full flex items-center justify-center px-4 py-10">
        <div className="max-w-3xl w-full mx-auto space-y-5">
          {/* Main control card */}
          <section className="bg-white border border-zinc-200/80 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] p-8">
            <header className="mb-6">
              <h1 className="text-lg font-semibold tracking-tight text-zinc-900">
                Media upload
              </h1>
              <p className="text-sm text-zinc-500 mt-1">
                Upload an image or video to analyze for synthetic or manipulated content.
              </p>
            </header>

            <UploadZone
              file={file}
              previewUrl={previewUrl}
              isAnalyzing={isAnalyzing}
              onFileSelected={handleFileSelected}
              onClear={handleReset}
              onAnalyze={handleAnalyze}
            />
          </section>

          {/* Results card */}
          {result && previewUrl && (
            <section className="bg-white border border-zinc-200/80 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] p-8">
              <header className="mb-6">
                <h2 className="text-lg font-semibold tracking-tight text-zinc-900">
                  Analysis report
                </h2>
                <p className="text-sm text-zinc-500 mt-1">
                  Model verdict, confidence score, and explainability output.
                </p>
              </header>
              <ResultsDashboard result={result} originalUrl={previewUrl} isVideo={isVideo} />
            </section>
          )}

          <p className="text-center text-xs text-zinc-400 font-mono-tech pt-2">
            api · 127.0.0.1:8000
          </p>
        </div>
      </main>
    </div>
  );
};

export default Index;
