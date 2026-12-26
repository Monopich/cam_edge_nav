// Keep model loading, image decoding and WASM inference off Safari's UI thread.
const CANDIDATE_MODELS = [
  { id: "onnx-community/dfine_n_coco-ONNX", label: "D-FINE Nano ONNX", opts: { dtype: "q8" } },
  { id: "onnx-community/dfine_n_coco-ONNX", label: "D-FINE Nano ONNX", opts: {} },
  { id: "Xenova/yolos-tiny", label: "YOLOS-Tiny ONNX", opts: { dtype: "q8" } },
];

const MOBILE_SESSION_OPTIONS = {
  enableCpuMemArena: false,
  enableMemPattern: false,
};

let detectorPromise;
let activeModelLabel = "D-FINE Nano ONNX";

async function getDetector(mobile = false) {
  if (!detectorPromise) detectorPromise = (async () => {
    const { pipeline, env } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
    env.allowLocalModels = false;
    // Static hosting has no cross-origin isolation; reserve CPU for the camera/UI.
    env.backends.onnx.wasm.numThreads = 1;

    let lastErr;
    const hasWebGPU = !mobile && typeof navigator !== "undefined" && "gpu" in navigator;
    // On phones, disable ORT CPU arena retention and never fall back to larger unquantized models.
    for (const cand of mobile ? CANDIDATE_MODELS.slice(0, 1) : CANDIDATE_MODELS) {
      const deviceAttempts = hasWebGPU ? ["webgpu", "wasm"] : ["wasm"];
      for (const dev of deviceAttempts) {
        try {
          const opts = {
            ...cand.opts,
            ...(dev === "webgpu" ? { device: "webgpu" } : {}),
            ...(mobile ? { session_options: MOBILE_SESSION_OPTIONS } : {}),
            progress_callback: (info) => {
              if (info && typeof info.progress === "number") {
                self.postMessage({
                  type: "progress",
                  worker: "detector",
                  status: info.status || "loading",
                  progress: Math.round(info.progress),
                  file: info.file || "",
                });
              }
            },
          };
          const det = await pipeline("object-detection", cand.id, opts);
          activeModelLabel = dev === "webgpu" ? `${cand.label} (WebGPU)` : cand.label;
          return det;
        } catch (err) {
          lastErr = err;
        }
      }
    }
    detectorPromise = null;
    throw lastErr || new Error("Unable to load browser object detector");
  })();
  return detectorPromise;
}

self.onmessage = async ({ data: { id, blob, threshold, mobile } }) => {
  let url;
  try {
    const detector = await getDetector(Boolean(mobile));
    url = URL.createObjectURL(blob);
    const th = typeof threshold === "number" && threshold >= 0.12 && threshold <= 0.9 ? threshold : 0.24;
    const predictions = await detector(url, { threshold: th, percentage: true });
    self.postMessage({ id, predictions, model: activeModelLabel });
  } catch (error) {
    self.postMessage({ id, error: error.message || String(error) });
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
};
