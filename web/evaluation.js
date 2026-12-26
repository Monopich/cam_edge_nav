"use strict";
// Session measurements stay in this browser until the user downloads them.
(() => {
  const started = Date.now();
  const frames = [];
  const events = [];
  let frameCount = 0;
  let droppedSamples = 0;
  let lastStatusUpdate = 0;
  const limit = 10000;
  const percentile = (values, p) => {
    if (!values.length) return null;
    const ordered = [...values].sort((a, b) => a - b);
    return Math.round(ordered[Math.ceil(ordered.length * p) - 1] * 10) / 10;
  };
  window.recordPrototypeFrame = (latencyMs, data) => {
    if (!Number.isFinite(latencyMs) || latencyMs < 0) return;
    frameCount++;
    if (frames.length >= limit) { frames.shift(); droppedSamples++; }
    frames.push({ elapsed_ms: Date.now() - started, capture_to_result_ms: latencyMs,
      inference_ms: data.infer_ms, depth_ms: data.depth_ms,
      action: data.step?.action, spoken_alert: Boolean(data.cue?.tts),
      rerouted: Boolean(data.auto_reroute?.rerouted_nav) });
    const status = document.getElementById("evaluationStatus");
    if (status && Date.now() - lastStatusUpdate >= 1000) {
      lastStatusUpdate = Date.now();
      status.textContent = `${frameCount} frames · capture → result p95: ${percentile(frames.map(f => f.capture_to_result_ms), 0.95)} ms`;
    }
  };
  window.recordPrototypeEvent = (type, details = {}) => {
    if (events.length >= limit) events.shift();
    events.push({ elapsed_ms: Date.now() - started, type, ...details });
  };
  window.getPrototypeReport = () => ({
    schema_version: 1, started_at: new Date(started).toISOString(),
    duration_ms: Date.now() - started,
    runtime: window.IS_STATIC_CLOUD ? "browser" : "python_backend",
    user_agent: navigator.userAgent,
    frame_count: frameCount, retained_frame_count: frames.length, dropped_samples: droppedSamples,
    capture_to_result_ms: {
      p50: percentile(frames.map(f => f.capture_to_result_ms), 0.5),
      p95: percentile(frames.map(f => f.capture_to_result_ms), 0.95),
    },
    measurement_notes: "Capture-to-result includes JPEG encoding, request, inference and JSON parsing; excludes speech playback. No ground-truth accuracy is inferred. No images, destinations or GPS coordinates are stored.",
    frames: frames.map(f => ({ ...f })), events: events.map(e => ({ ...e })),
  });
  document.getElementById("btnExportEvaluation")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(window.getPrototypeReport(), null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `edge-nav-session-${new Date(started).toISOString().replace(/[:.]/g, "-")}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
})();
