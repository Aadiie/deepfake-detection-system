import axios from "axios";

export const API_BASE_URL = "http://127.0.0.1:8000";

export interface AnalysisResult {
  verdict: "FAKE" | "REAL" | string;
  confidence: number;
  heatmap?: string;
  frames_analyzed?: number;
  message?: string;
}

export const analyzeFile = async (file: File): Promise<AnalysisResult> => {
  const isVideo = file.type.startsWith("video/");
  const endpoint = isVideo ? "/predict/video" : "/predict/image";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const { data } = await axios.post<AnalysisResult>(
      `${API_BASE_URL}${endpoint}`,
      formData,
      {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 120000,
      }
    );
    return data;
  } catch (err) {
    if (axios.isAxiosError(err)) {
      const detail =
        (err.response?.data as { detail?: string; message?: string })?.detail ||
        (err.response?.data as { message?: string })?.message ||
        err.message;
      throw new Error(detail || "Analysis failed");
    }
    throw err;
  }
};
