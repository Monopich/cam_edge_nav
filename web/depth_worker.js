// Asynchronous low-priority monocular depth worker for class-agnostic pillar, wall & waist-high obstacle detection.
// Runs independently of detector_worker.js so live object detection never blocks waiting for depth.
const DEPTH_CANDIDATES = [
  { id: "onnx-community/depth-anything-v2-small", opts: { dtype: "q8" } },
  { id: "Xenova/depth-anything-small-hf", opts: { dtype: "q8" } },
];

const GRID_W = 64;
const GRID_H = 48;

let depthPromise;

async function getDepthEstimator() {
  if (!depthPromise) depthPromise = (async () => {
    const { pipeline, env } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
    env.allowLocalModels = false;
    env.backends.onnx.wasm.numThreads = 1;

    let lastErr;
    for (const cand of DEPTH_CANDIDATES) {
      try {
        const est = await pipeline("depth-estimation", cand.id, {
          ...cand.opts,
          progress_callback: (info) => {
            if (info && typeof info.progress === "number") {
              self.postMessage({
                type: "progress",
                worker: "depth",
                status: info.status || "loading",
                progress: Math.round(info.progress),
                file: info.file || "",
              });
            }
          },
        });
        return est;
      } catch (err) {
        lastErr = err;
      }
    }
    depthPromise = null;
    throw lastErr || new Error("Unable to load browser depth model");
  })();
  return depthPromise;
}

function downsampleDisparity(out) {
  let src = null;
  let sh = 0;
  let sw = 0;
  if (out?.predicted_depth?.data && out?.predicted_depth?.dims?.length >= 2) {
    const dims = out.predicted_depth.dims;
    sh = dims[dims.length - 2];
    sw = dims[dims.length - 1];
    src = out.predicted_depth.data;
  } else if (out?.depth?.data && out?.depth?.width && out?.depth?.height) {
    sw = out.depth.width;
    sh = out.depth.height;
    src = out.depth.data;
  }
  if (!src || sw < 4 || sh < 4) return null;

  const grid = new Float32Array(GRID_H * GRID_W);
  for (let gy = 0; gy < GRID_H; gy++) {
    const y0 = Math.floor((gy * sh) / GRID_H);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * sh) / GRID_H));
    const ym = (y0 + y1) >> 1;
    const rowOff = ym * sw;
    for (let gx = 0; gx < GRID_W; gx++) {
      const x0 = Math.floor((gx * sw) / GRID_W);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * sw) / GRID_W));
      const xm = (x0 + x1) >> 1;
      grid[gy * GRID_W + gx] = Number(src[rowOff + xm]) || 0;
    }
  }
  return grid;
}

self.onmessage = async ({ data: { id, blob } }) => {
  let url;
  const t0 = performance.now();
  try {
    const estimator = await getDepthEstimator();
    url = URL.createObjectURL(blob);
    const out = await estimator(url);
    const grid = downsampleDisparity(out);
    const depthMs = Number((performance.now() - t0).toFixed(1));
    if (grid) {
      self.postMessage({ id, grid, gw: GRID_W, gh: GRID_H, depthMs }, [grid.buffer]);
    } else {
      self.postMessage({ id, error: "Empty depth output" });
    }
  } catch (error) {
    self.postMessage({ id, error: error.message || String(error) });
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
};
