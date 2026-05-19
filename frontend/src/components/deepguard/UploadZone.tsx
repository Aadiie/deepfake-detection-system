import { useCallback, useMemo } from "react";
import { useDropzone } from "react-dropzone";
import { FileVideo, Image as ImageIcon, UploadCloud, X, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface UploadZoneProps {
  file: File | null;
  previewUrl: string | null;
  isAnalyzing: boolean;
  onFileSelected: (file: File) => void;
  onClear: () => void;
  onAnalyze: () => void;
}

const ACCEPT = {
  "image/jpeg": [".jpg", ".jpeg"],
  "image/png": [".png"],
  "video/mp4": [".mp4"],
};

export const UploadZone = ({
  file,
  previewUrl,
  isAnalyzing,
  onFileSelected,
  onClear,
  onAnalyze,
}: UploadZoneProps) => {
  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted[0]) onFileSelected(accepted[0]);
    },
    [onFileSelected]
  );

  const { getRootProps, getInputProps, isDragActive, isDragReject } = useDropzone({
    onDrop,
    accept: ACCEPT,
    multiple: false,
    disabled: isAnalyzing || !!file,
  });

  const isVideo = useMemo(() => file?.type.startsWith("video/"), [file]);

  if (file && previewUrl) {
    return (
      <div className="space-y-4">
        <div className="flex items-center justify-between gap-3 px-3 py-2.5 rounded-lg border border-zinc-200 bg-zinc-50/50">
          <div className="flex items-center gap-3 min-w-0">
            <div className="h-8 w-8 rounded-md bg-white border border-zinc-200 grid place-items-center shrink-0">
              {isVideo ? (
                <FileVideo className="h-4 w-4 text-zinc-600" />
              ) : (
                <ImageIcon className="h-4 w-4 text-zinc-600" />
              )}
            </div>
            <div className="min-w-0">
              <p className="text-sm font-medium text-zinc-900 truncate leading-tight">{file.name}</p>
              <p className="text-xs text-zinc-500 font-mono-tech mt-0.5">
                {(file.size / 1024 / 1024).toFixed(2)} MB · {isVideo ? "video/mp4" : file.type}
              </p>
            </div>
          </div>
          {!isAnalyzing && (
            <button
              onClick={onClear}
              className="h-8 w-8 rounded-md grid place-items-center text-zinc-500 hover:bg-white hover:text-zinc-900 transition-colors"
              aria-label="Remove file"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* --- FIXED PREVIEW CONTAINER --- */}
        <div className="relative w-full bg-zinc-50 border border-zinc-200 rounded-xl min-h-[20rem] flex items-center justify-center p-4 overflow-hidden">
          {isVideo ? (
            <video
              src={previewUrl}
              className="max-w-full max-h-[18rem] object-contain rounded-md"
              controls={!isAnalyzing}
            />
          ) : (
            <img
              src={previewUrl}
              alt="Upload preview"
              className="max-w-full max-h-[18rem] object-contain rounded-md"
            />
          )}

          {isAnalyzing && (
            <div className="absolute inset-0 bg-white/80 backdrop-blur-sm grid place-items-center">
              <div className="flex items-center gap-2 px-3 py-2 rounded-lg border border-zinc-200 bg-white shadow-sm text-sm text-zinc-900">
                <Loader2 className="h-4 w-4 animate-spin text-zinc-700" />
                Extracting features &amp; running model…
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-3 pt-1">
          <p className="text-xs text-zinc-500">
            Ready for analysis. Results return in a few seconds.
          </p>
          <Button
            onClick={onAnalyze}
            disabled={isAnalyzing}
            className="bg-zinc-900 hover:bg-zinc-800 text-white rounded-lg shadow-sm h-9 px-4 text-sm font-medium transition-all"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="h-3.5 w-3.5 mr-2 animate-spin" />
                Analyzing
              </>
            ) : (
              "Run analysis"
            )}
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div
      {...getRootProps()}
      className={cn(
        "h-48 bg-zinc-50/50 border-2 border-dashed border-zinc-300 rounded-xl",
        "hover:border-zinc-400 hover:bg-zinc-50 transition-all duration-200 cursor-pointer",
        "flex flex-col items-center justify-center gap-2",
        isDragActive && "border-zinc-500 bg-zinc-100/60",
        isDragReject && "border-red-400 bg-red-50/50"
      )}
    >
      <input {...getInputProps()} />
      <UploadCloud className="w-8 h-8 text-zinc-400" strokeWidth={1.75} />
      <p className="text-sm font-medium text-zinc-700">
        {isDragActive ? "Drop file to upload" : "Drag and drop a file, or click to browse"}
      </p>
      <p className="text-xs text-zinc-500">JPG, PNG, MP4 · Max 1 file</p>
    </div>
  );
};