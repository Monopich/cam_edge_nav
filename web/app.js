"use strict";

const SESSION = "web-" + Math.random().toString(36).slice(2, 9);
const $ = (id) => document.getElementById(id);

const video = $("video");
const overlay = $("overlay");
const ctx = overlay.getContext("2d");
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let running = false;
let perceptionReady = false;
let busyInFlight = false;
let frameTimer = null;
let mediaGeneration = 0;
let frameRequest = null;
let videoFileUrl = null;
let activeStream = null;
let cameraOpeningGeneration = null;
let pendingReroute = false;
let obstacleAiEnabled = window.EdgeRuntimeProfile?.aiEnabled !== false;
window.getObstacleAiEnabled = () => obstacleAiEnabled;
function setObstacleAiEnabled(enabled, reason = "") {
  obstacleAiEnabled = Boolean(enabled);
  if (window.EdgeRuntimeProfile) window.EdgeRuntimeProfile.aiEnabled = obstacleAiEnabled;
  if ($("obstacleAiOn")) $("obstacleAiOn").checked = obstacleAiEnabled;
  try {
    sessionStorage.setItem("edge-nav-ai-enabled", String(obstacleAiEnabled));
    if (!obstacleAiEnabled) sessionStorage.removeItem("edge-nav-ai-active");
  } catch {}
  window.MapNavigation?.setAiState(obstacleAiEnabled, reason);
  if (!obstacleAiEnabled) {
    clearTimeout(frameTimer); frameTimer = null;
    frameRequest?.abort();
    window.releaseBrowserPerception?.();
    currentTap = { ear: "none", rate_hz: 0, freq_hz: 0 };
    window.ARView?.setPerception(null);
    window.MapNavigation?.obstacle(null);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (running) window.updateCameraAccessibility?.("camera-only");
  } else if (running && !busyInFlight) {
    perceptionReady = false;
    window.updateCameraAccessibility?.(window.IS_STATIC_CLOUD ? "loading" : "running");
    scheduleFrame();
  }
}
window.setObstacleAiEnabled = setObstacleAiEnabled;
if ($("obstacleAiOn")) $("obstacleAiOn").checked = obstacleAiEnabled;
function syncMobileDepthControl() {
  if (window.IS_STATIC_CLOUD && window.EdgeRuntimeProfile?.mobile && $("depthPillars")) {
    $("depthPillars").checked = false;
    $("depthPillars").disabled = true;
    $("depthPillars").title = "Browser WASM Depth AI is disabled on phones in static cloud mode to prevent tab reloads.";
  }
}
syncMobileDepthControl();
let preferredFacing = "environment"; // Default to rear street camera on mobile

// --- Spatial Stereo Ear-Taps (Web Audio API) ---
let audioCtx = null;
let currentTap = { ear: "none", rate_hz: 0, freq_hz: 0 };
let nextTapTime = 0;
let lastTapEar = "none";

function ensureAudio() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume();
  }
}
window.getSharedAudioCtx = () => {
  ensureAudio();
  return audioCtx;
};

function playEarTap(ear, freqHz = 1400, dur = 0.045) {
  if (!$("tapsOn").checked || ear === "none") return;
  ensureAudio();
  const t = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  const merger = audioCtx.createChannelMerger(2);

  osc.type = freqHz < 400 ? "triangle" : "sine";
  osc.frequency.value = freqHz;
  gain.gain.setValueAtTime(freqHz < 400 ? 0.55 : 0.36, t);
  gain.gain.exponentialRampToValueAtTime(0.001, t + dur);

  osc.connect(gain);
  if (ear === "left") {
    gain.connect(merger, 0, 0);
  } else if (ear === "right") {
    gain.connect(merger, 0, 1);
  } else {
    gain.connect(merger, 0, 0);
    gain.connect(merger, 0, 1);
  }
  merger.connect(audioCtx.destination);
  osc.start(t);
  osc.stop(t + dur + 0.015);
}

function playAlignedChime() {
  if (!$("tapsOn").checked) return;
  ensureAudio();
  const t = audioCtx.currentTime;
  [660, 880].forEach((freq, idx) => {
    const start = t + idx * 0.075;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.24, start);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.065);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(start);
    osc.stop(start + 0.075);
  });
}
window.playAlignedChime = playAlignedChime;

let tapRafId = null;

function activeEarTap() {
  const obstacleTap = running && currentTap.ear !== "none" && currentTap.rate_hz > 0 ? currentTap : null;
  const navTap = window.navTap && window.navTap.ear !== "none" && window.navTap.rate_hz > 0 ? window.navTap : null;
  return obstacleTap || navTap;
}

function wakeEarTaps() {
  if (tapRafId != null || !activeEarTap()) return;
  tapRafId = requestAnimationFrame(tapLoop);
}
window.wakeEarTaps = wakeEarTaps;

function tapLoop() {
  tapRafId = null;
  const tap = activeEarTap();
  if (!tap) {
    lastTapEar = "none";
    return;
  }
  const now = performance.now() / 1000;
  const period = 1.0 / Math.max(0.4, tap.rate_hz);
  // Fire promptly when entering from silence, switching ears, or escalating urgency
  if (lastTapEar === "none" || tap.ear !== lastTapEar) {
    nextTapTime = Math.min(nextTapTime, now + 0.04);
  } else if (nextTapTime > now + period) {
    nextTapTime = now + period;
  }
  lastTapEar = tap.ear;
  if (now >= nextTapTime) {
    playEarTap(tap.ear, tap.freq_hz || 1200);
    nextTapTime = now + period;
  }
  tapRafId = requestAnimationFrame(tapLoop);
}

// --- Khmer Neural TTS Audio Player (with client-side Blob URL cache for instant urgent alerts) ---
let activeVoiceAudio = null;
let voicePlaying = false;
let pendingSpeech = null;   // one queued non-urgent line (navigation) played after the current one
let voiceGeneration = 0;
const ttsAudioCache = new Map(); // cacheKey -> objectURL (LRU up to 36 entries)

function getCachedTtsUrl(cacheKey, fetchUrl) {
  if (ttsAudioCache.has(cacheKey)) {
    const val = ttsAudioCache.get(cacheKey);
    ttsAudioCache.delete(cacheKey);
    ttsAudioCache.set(cacheKey, val);
    return val;
  }
  // Background warm-cache for next repeat without blocking current playback
  if (typeof fetch === "function" && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
    fetch(fetchUrl).then((r) => (r.ok ? r.blob() : null)).then((blob) => {
      if (!blob || blob.size < 100) return;
      if (ttsAudioCache.size >= 36) {
        const oldestKey = ttsAudioCache.keys().next().value;
        try { URL.revokeObjectURL(ttsAudioCache.get(oldestKey)); } catch {}
        ttsAudioCache.delete(oldestKey);
      }
      ttsAudioCache.set(cacheKey, URL.createObjectURL(blob));
    }).catch(() => {});
  }
  return fetchUrl;
}

function hushVoice() {
  voiceGeneration++;
  pendingSpeech = null;
  if (activeVoiceAudio) {
    try { activeVoiceAudio.pause(); } catch {}
    activeVoiceAudio = null;
  }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  voicePlaying = false;
}

function onVoiceDone() {
  voicePlaying = false;
  if (pendingSpeech) {
    const next = pendingSpeech;
    pendingSpeech = null;
    speakAlert(next, false, { noLog: true });
  }
}

function getLangAndVoice() {
  const raw = $("voiceSelect").value || "km|km-KH-SreymomNeural";
  const [lang, voice] = raw.split("|");
  return { lang, voice };
}

async function speakAlert(text, urgent = false, opts = {}) {
  if (!text) return;
  if (!opts.noLog) addLogLine(text);
  if (!$("voiceOn").checked) return;

  if (voicePlaying && !urgent) {
    if (opts.queue) pendingSpeech = text;
    return;
  }
  const generation = ++voiceGeneration;
  if (activeVoiceAudio) {
    try {
      activeVoiceAudio.pause();
      activeVoiceAudio.currentTime = 0;
    } catch {}
    activeVoiceAudio = null;
  }
  if ("speechSynthesis" in window) speechSynthesis.cancel();

  const { lang, voice } = getLangAndVoice();
  const rawUrl = `/api/tts?voice=${encodeURIComponent(voice)}&text=${encodeURIComponent(text)}`;
  const url = getCachedTtsUrl(`${voice}|${text}`, rawUrl);

  try {
    voicePlaying = true;
    const audio = new Audio(url);
    activeVoiceAudio = audio;
    audio.onended = () => { if (generation === voiceGeneration) onVoiceDone(); };
    audio.onerror = () => {
      if (generation !== voiceGeneration) return;
      voicePlaying = false;
      fallbackBrowserSpeech(text, lang);
    };
    await audio.play();
  } catch {
    if (generation !== voiceGeneration) return;
    voicePlaying = false;
    fallbackBrowserSpeech(text, lang);
  }
}

function fallbackBrowserSpeech(text, lang) {
  if (!("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "km" ? "km-KH" : "en-US";
  u.rate = 1.05;
  voicePlaying = true;
  u.onend = onVoiceDone;
  u.onerror = onVoiceDone;
  speechSynthesis.speak(u);
}

function triggerHaptic(haptic) {
  const pill = $("hapticCue");
  pill.textContent = `📳 Haptic: ${haptic.intensity}`;
  if (haptic.intensity !== "none") {
    pill.classList.add("pulse");
    setTimeout(() => pill.classList.remove("pulse"), 260);
    if (navigator.vibrate && haptic.pattern_ms?.length) {
      navigator.vibrate(haptic.pattern_ms);
    }
  }
}

function addLogLine(text) {
  const ul = $("alertLog");
  const li = document.createElement("li");
  const ts = new Date().toLocaleTimeString("en-GB");
  li.textContent = `${ts} — ${text}`;
  ul.prepend(li);
  while (ul.children.length > 25) ul.removeChild(ul.lastChild);
}

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    $("srvDot").classList.add("online");
    syncMobileDepthControl();
    $("srvInfo").textContent = window.IS_STATIC_CLOUD
      ? `${d.model} · On-device browser inference`
      : `YOLO: ${d.model} + Depth-Anything-V2-Small · Device: ${d.gpu_name}`;
  } catch {
    $("srvDot").classList.remove("online");
    $("srvInfo").textContent = "Backend unreachable — make sure scripts/run_web_app.py is running";
  }
}

async function listCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter((d) => d.kind === "videoinput");
  const sel = $("cameraSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  cams.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = c.deviceId;
    opt.textContent = c.label || `Camera ${idx + 1}`;
    sel.appendChild(opt);
  });
  if (prev) sel.value = prev;
}

function syncMirrorClass() {
  video.classList.toggle("mirrored", $("mirrorCam").checked);
}

function isRearFacingStream(stream) {
  const track = stream?.getVideoTracks?.()[0];
  if (!track) return false;
  const settings = track.getSettings ? track.getSettings() : {};
  const facing = (settings.facingMode || "").toLowerCase();
  if (facing === "environment" || facing === "left" || facing === "right") return true;
  if (facing === "user") return false;

  const label = (track.label || "").toLowerCase();
  if (/back|rear|environment|world|outward|glasses|external|usb/.test(label)) return true;
  if (/front|user|selfie|facetime|integrated/.test(label)) return false;

  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "");
  return isMobile && preferredFacing === "environment";
}

async function startWebcam(opts = {}) {
  if (cameraOpeningGeneration !== null) return;
  ensureAudio();
  stopMedia();
  const generation = mediaGeneration;
  cameraOpeningGeneration = generation;
  $("btnStart").disabled = true;
  window.updateCameraAccessibility?.("starting");

  const devId = opts.ignoreSelect ? "" : $("cameraSelect").value;
  const constraints = {
    video: devId
      ? { deviceId: { exact: devId }, width: { ideal: window.EdgeRuntimeProfile?.cameraWidth || 960 }, height: { ideal: window.EdgeRuntimeProfile?.cameraHeight || 540 }, frameRate: { ideal: 15, max: 24 } }
      : { facingMode: { ideal: preferredFacing }, width: { ideal: window.EdgeRuntimeProfile?.cameraWidth || 960 }, height: { ideal: window.EdgeRuntimeProfile?.cameraHeight || 540 }, frameRate: { ideal: 15, max: 24 } },
    audio: false,
  };
  try {
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    if (generation !== mediaGeneration) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    activeStream = stream;
    // Rear street cameras MUST NOT be mirrored (otherwise left & right are reversed in real life!).
    // Front/laptop selfie webcams mirror naturally so screen left/right matches user's body left/right.
    const rear = isRearFacingStream(activeStream);
    $("mirrorCam").checked = !rear;
    syncMirrorClass();

    video.srcObject = activeStream;
    video.loop = false;
    await video.play();
    await listCameras();
    if (generation !== mediaGeneration) return;
    const activeId = activeStream.getVideoTracks()[0]?.getSettings?.().deviceId;
    if (activeId && [...$("cameraSelect").options].some((o) => o.value === activeId)) {
      $("cameraSelect").value = activeId;
    }
    beginLoop();
  } catch (err) {
    if (generation !== mediaGeneration) return;
    window.updateCameraAccessibility?.("error");
    addLogLine("Could not access camera: " + err.message);
  } finally {
    if (cameraOpeningGeneration === generation) {
      cameraOpeningGeneration = null;
      if (!running) $("btnStart").disabled = false;
    }
  }
}

async function flipCamera() {
  preferredFacing = preferredFacing === "environment" ? "user" : "environment";
  $("cameraSelect").value = "";
  if (running) {
    await startWebcam({ ignoreSelect: true });
  } else {
    $("mirrorCam").checked = preferredFacing === "user";
    syncMirrorClass();
  }
}

function startVideoFile(file) {
  if (!file) return;
  ensureAudio();
  stopMedia();
  $("mirrorCam").checked = false;
  syncMirrorClass();

  video.srcObject = null;
  videoFileUrl = URL.createObjectURL(file);
  video.src = videoFileUrl;
  video.loop = true;
  video.play().then(beginLoop);
}

function beginLoop() {
  clearTimeout(frameTimer);
  running = true;
  perceptionReady = false;
  window.updateCameraAccessibility?.(!obstacleAiEnabled ? "camera-only" : window.IS_STATIC_CLOUD ? "loading" : "running");
  $("emptyHint").style.display = "none";
  $("btnStart").disabled = true;
  $("btnStop").disabled = false;
  if (obstacleAiEnabled && window.IS_STATIC_CLOUD && window.EdgeRuntimeProfile?.mobile) {
    // Let camera stream, layout transition and any route fetch settle before spawning WASM.
    frameTimer = setTimeout(scheduleFrame, 450);
  } else {
    scheduleFrame();
  }
}

function stopMedia() {
  running = false;
  cameraOpeningGeneration = null;
  window.updateCameraAccessibility?.("stopped");
  mediaGeneration += 1;
  clearTimeout(frameTimer);
  frameTimer = null;
  frameRequest?.abort();
  window.releaseBrowserPerception?.();
  try { sessionStorage.removeItem("edge-nav-ai-active"); } catch {}
  if (videoFileUrl) {
    URL.revokeObjectURL(videoFileUrl);
    videoFileUrl = null;
  }
  currentTap = { ear: "none", rate_hz: 0, freq_hz: 0 };
  if (window.ARView) window.ARView.setPerception(null);
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  video.pause();
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  $("btnStart").disabled = false;
  $("btnStop").disabled = true;
}

function scheduleFrame() {
  frameTimer = null;
  if (!running || !obstacleAiEnabled) return;
  if (window.IS_STATIC_CLOUD && window.EdgeRuntimeProfile?.mobile && window.isRouteLoading?.()) {
    frameTimer = setTimeout(scheduleFrame, 300);
    return;
  }
  if (!document.hidden && !busyInFlight && video.readyState >= 2 && video.videoWidth > 0) {
    // Schedule from completion: one fresh frame at a time, with no polling delay.
    void sendFrame().finally(() => {
      if (running && obstacleAiEnabled && frameTimer === null) frameTimer = setTimeout(scheduleFrame, 0);
    });
    return;
  }
  frameTimer = setTimeout(scheduleFrame, 95);
}

async function sendFrame() {
  busyInFlight = true;
  const generation = mediaGeneration;
  const controller = new AbortController();
  frameRequest = controller;
  const startedAt = performance.now();
  try {
    const scale = Math.min(1, (window.IS_STATIC_CLOUD ? window.EdgeRuntimeProfile?.captureWidth || 544 : 640) / video.videoWidth);
    const cw = Math.round(video.videoWidth * scale);
    const ch = Math.round(video.videoHeight * scale);
    if (captureCanvas.width !== cw) captureCanvas.width = cw;
    if (captureCanvas.height !== ch) captureCanvas.height = ch;

    captureCtx.save();
    if ($("mirrorCam").checked) {
      captureCtx.translate(cw, 0);
      captureCtx.scale(-1, 1);
    }
    captureCtx.drawImage(video, 0, 0, cw, ch);
    captureCtx.restore();

    const blob = await new Promise((res) => captureCanvas.toBlob(res, "image/jpeg", 0.75));
    if (!blob || !running || generation !== mediaGeneration) return;

    const { lang } = getLangAndVoice();
    const fd = new FormData();
    fd.append("frame", blob, "frame.jpg");
    fd.append("session", SESSION);
    fd.append("conf", "0.32");
    fd.append("cam_height", "1.45");
    fd.append("cam_pitch", "10");
    fd.append("desk_mode", $("deskMode").checked ? "true" : "false");
    const allowDepth = $("depthPillars").checked && !(window.IS_STATIC_CLOUD && window.EdgeRuntimeProfile?.depthAllowed === false);
    fd.append("depth_pillars", allowDepth ? "true" : "false");
    fd.append("smart_ped", $("smartPed").checked ? "true" : "false");
    fd.append("voice_style", $("voiceStyle").value || "short");
    fd.append("reroute", pendingReroute ? "true" : "false");
    fd.append("lang", lang);
    const pose = typeof window.getNavPose === "function" ? window.getNavPose() : null;
    fd.append("geo_tag_allowed", pose ? "true" : "false");
    if (pose && Number.isFinite(pose.lat) && Number.isFinite(pose.lon)) {
      fd.append("lat", String(pose.lat));
      fd.append("lon", String(pose.lon));
      if (Number.isFinite(pose.heading)) fd.append("heading", String(pose.heading));
    }
    pendingReroute = false;

    if (window.IS_STATIC_CLOUD) {
      try { sessionStorage.setItem("edge-nav-ai-active", "1"); } catch {}
    }
    const resp = await fetch("/api/perceive", { method: "POST", body: fd, signal: controller.signal });
    if (!resp.ok) {
      window.recordPrototypeEvent?.("perception_error", { status: resp.status });
      throw new Error(`Camera analysis unavailable (${resp.status})`);
    }
    const data = await resp.json();
    if (running && generation === mediaGeneration) {
      if (!perceptionReady) {
        perceptionReady = true;
        window.updateCameraAccessibility?.("running");
      }
      window.recordPrototypeFrame?.(performance.now() - startedAt, data);
      renderPerception(data);
    }
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
    if (err.name !== "AbortError" && running && generation === mediaGeneration) {
      setObstacleAiEnabled(false, "Obstacle AI unavailable. Camera, AR route and map remain available.");
    }
  } finally {
    // Let mobile CPUs cool and the camera/UI breathe between worker inferences.
    const elapsed = performance.now() - startedAt;
    const delay = window.IS_STATIC_CLOUD
      ? Math.max(200, (window.EdgeRuntimeProfile?.inferencePeriodMs || 500) - elapsed, Math.min(1500, elapsed * 0.5))
      : Math.max(0, 100 - elapsed);
    busyInFlight = false;
    if (frameRequest === controller) frameRequest = null;
    if (running && obstacleAiEnabled && generation === mediaGeneration && frameTimer === null) {
      frameTimer = setTimeout(scheduleFrame, delay);
    }
  }
}

const ACTION_LABELS_KM = {
  continue: "ផ្លូវស្រឡះ · CLEAR",
  bear_left: "⬅ គេចទៅឆ្វេង · ESCAPE LEFT",
  bear_right: "គេចទៅស្តាំ ➡ · ESCAPE RIGHT",
  slow: "ប្រយ័ត្ន · SLOW DOWN",
  stop: "ឈប់សិន! · STOP",
  reroute: "ផ្លូវស្ទះ · ប្តូរផ្លូវ (REROUTE)",
};

let lastPerceptionData = null;
window.getLatestPerception = () => lastPerceptionData;
window.captureLiveCameraBlob = async () => {
  if (!running || !video || video.readyState < 2 || !video.videoWidth) return null;
  const cw = Math.min(960, video.videoWidth);
  const ch = Math.round(video.videoHeight * (cw / video.videoWidth));
  const c = document.createElement("canvas");
  c.width = cw; c.height = ch;
  c.getContext("2d").drawImage(video, 0, 0, cw, ch);
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.85));
};

function renderPerception(data) {
  lastPerceptionData = data;
  window.MapNavigation?.obstacle(data);
  const { step, cue, metrics, infer_ms, depth_ms } = data;
  const { lang } = getLangAndVoice();

  // Hand off 60 FPS 3D AR ground carpet + obstacle box rendering to ARView
  if (window.ARView) {
    window.ARView.setPerception(data);
  }

  // Big visual Escape Direction Banner on HUD
  const escSide = step.escape_side;
  const escBanner = $("escapeBanner");
  if (step.action !== "continue" && escSide) {
    const modeTag = step.feedback_mode === "tap_only" ? " (🎧 សញ្ញាត្រចៀក · មិនរំខានសំឡេង)" : "";
    escBanner.hidden = false;
    escBanner.textContent = (escSide === "left" ? "⬅ សូមគេចទៅឆ្វេង" : "សូមគេចទៅស្តាំ ➡") + modeTag;
  } else {
    escBanner.hidden = true;
  }

  const badge = $("actionBadge");
  badge.className = `action-badge ${step.action}`;
  badge.textContent = ACTION_LABELS_KM[step.action] || step.action.toUpperCase();

  currentTap = cue.ear_tap;
  wakeEarTaps();
  const earLabel = cue.ear_tap.ear === "left" ? "ឆ្វេង (Left)"
    : cue.ear_tap.ear === "right" ? "ស្តាំ (Right)"
    : cue.ear_tap.ear;
  $("earCue").textContent = `🎧 Taps: ${earLabel}`;
  triggerHaptic(cue.haptic);

  if (cue.tts) {
    $("spokenText").textContent = cue.tts;
    if ($("liveTtsPill")) {
      $("liveTtsPill").hidden = false;
      $("liveTtsPill").textContent = `TTS: ${cue.tts}`;
    }
    speakAlert(cue.tts, step.action === "stop" || step.action === "reroute");
    window.announceWalkingGuidance?.(cue.tts);
  } else if (step.feedback_mode === "tap_only") {
    $("spokenText").textContent = "🎧 មនុស្សដើរជិត — ណែនាំដោយសញ្ញាត្រចៀកស្ងាត់ៗ (No voice spam)";
  } else if (step.action === "continue") {
    $("spokenText").textContent = lang === "km" ? "ផ្លូវខាងមុខស្រឡះល្អ។" : "Silent while path is clear.";
    if ($("liveTtsPill")) $("liveTtsPill").hidden = true;
  }

  const busyMapKm = { clear: "ស្រឡះ (CLEAR)", moderate: "មធ្យម (MODERATE)", congested: "ស្ទះខ្លាំង (BLOCKED)" };
  $("busyLevel").textContent = busyMapKm[step.busyness_level] || step.busyness_level.toUpperCase();
  $("busyScore").textContent = step.busyness_score.toFixed(2);
  $("busyFill").style.width = `${Math.min(100, Math.round(step.busyness_score * 100))}%`;
  $("clrLeft").textContent = `${step.side_clearance_m.left.toFixed(1)}m`;
  $("clrAhead").textContent = `${step.side_clearance_m.ahead.toFixed(1)}m`;
  $("clrRight").textContent = `${step.side_clearance_m.right.toFixed(1)}m`;

  if (data.auto_reroute && data.auto_reroute.triggered && typeof window.applyCameraDynamicReroute === "function") {
    window.applyCameraDynamicReroute(data.auto_reroute);
  }

  $("stMs").textContent = `${infer_ms} / ${depth_ms || 0} ms`;
  if ($("liveArTelemetryPill")) {
    const modelTag = window.IS_STATIC_CLOUD ? "D-FINE + DepthV2" : "YOLO11n + DepthV2";
    const totalMs = Math.round((infer_ms || 0) + (depth_ms || 0));
    $("liveArTelemetryPill").textContent = `LIVE AR CAMERA | ${totalMs} ms (${modelTag})`;
  }
  $("stPedSup").textContent = `${metrics.suppressed_ped_alerts || 0}`;
  $("stRaw").textContent = `${metrics.raw_detection_frames}`;
  $("stSpoken").textContent = `${metrics.spoken_alerts}`;
  if ($("stReroutes")) $("stReroutes").textContent = `${metrics.camera_reroutes || 0}`;
  $("stRed").textContent = `${metrics.alert_reduction_pct}%`;
}

$("btnStart").onclick = () => startWebcam();
if ($("obstacleAiOn")) $("obstacleAiOn").onchange = e => setObstacleAiEnabled(e.target.checked);
$("btnFlipCam").onclick = flipCamera;
$("btnStop").onclick = stopMedia;
$("mirrorCam").onchange = syncMirrorClass;
if ($("arCarpetOn")) {
  $("arCarpetOn").onchange = (e) => window.ARView?.setEnabled(e.target.checked);
}
if ($("btnArMode")) {
  $("btnArMode").onclick = () => {
    ensureAudio();
    if (!window.ARView) return;
    const on = window.ARView.toggleSplitMode();
    if (on) window.requestCompassPermission?.();
    $("btnArMode").textContent = on ? "ទិដ្ឋភាពធម្មតា · Standard view" : "ទិដ្ឋភាព AR · AR view";
    $("emptyHint").style.display = (on || running) ? "none" : "";
  };
}
if ($("btnArClose")) {
  $("btnArClose").onclick = () => {
    if (!window.ARView) return;
    window.ARView.setSplitMode(false);
    if ($("btnArMode")) $("btnArMode").textContent = "ទិដ្ឋភាព AR · AR view";
    if (!running) $("emptyHint").style.display = "";
  };
}
if ($("btnArExpand")) {
  $("btnArExpand").onclick = () => window.ARView?.toggleExpandCam();
}
if ($("btnArDetour")) {
  $("btnArDetour").onclick = () => $("btnReroute")?.click();
}
$("cameraSelect").onchange = () => { if (running && activeStream) startWebcam(); };
$("videoFile").onchange = (e) => startVideoFile(e.target.files[0]);
$("btnReroute").onclick = async () => {
  ensureAudio();
  if (running) {
    pendingReroute = true;
    return;
  }
  // Desk-demo convenience: allow testing Camera->GPS hazard projection & rerouting even before opening webcam
  const pose = typeof window.getNavPose === "function" ? window.getNavPose() : null;
  if (!pose || !Number.isFinite(pose.lat)) {
    addLogLine("⚠ សូមកំណត់ទីតាំង GPS ឬ ចុច 🎓 RUPP មុនសាកល្បងប្តូរផ្លូវវាង។");
    return;
  }
  const tiny = document.createElement("canvas");
  tiny.width = 64;
  tiny.height = 48;
  const blob = await new Promise((r) => tiny.toBlob(r, "image/jpeg", 0.7));
  if (!blob) return;
  const fd = new FormData();
  fd.append("frame", blob, "sim_block.jpg");
  fd.append("session", SESSION);
  fd.append("reroute", "true");
  fd.append("depth_pillars", "false");
  fd.append("lang", getLangAndVoice().lang);
  fd.append("lat", String(pose.lat));
  fd.append("lon", String(pose.lon));
  if (Number.isFinite(pose.heading)) fd.append("heading", String(pose.heading));
  const resp = await fetch("/api/perceive", { method: "POST", body: fd });
  if (resp.ok) renderPerception(await resp.json());
};
$("btnTestKm").onclick = () => {
  ensureAudio();
  const sample = $("voiceStyle").value === "short"
    ? "សសរ គេចស្តាំ។"
    : "ប្រយ័ត្ន! មានសសរខាងមុខ ចម្ងាយ 2 ម៉ែត្រ សូមគេចទៅស្តាំ។";
  speakAlert(sample, true);
};
$("btnTestTaps").onclick = () => {
  ensureAudio();
  playEarTap("left", 1400, 0.07);
  setTimeout(() => playEarTap("right", 1400, 0.07), 380);
};
$("btnReset").onclick = async () => {
  const fd = new FormData();
  fd.append("session", SESSION);
  await fetch("/api/reset", { method: "POST", body: fd });
  $("alertLog").innerHTML = "";
  $("stPedSup").textContent = "0";
  $("stRaw").textContent = "0";
  $("stSpoken").textContent = "0";
  if ($("stReroutes")) $("stReroutes").textContent = "0";
  $("stRed").textContent = "0.0%";
};

if (window.EdgeRuntimeProfile?.recovery) {
  const recoveryNotice = getLangAndVoice().lang === "km"
    ? "បានផ្អាក AI រកឧបសគ្គ ដើម្បីកុំឱ្យទំព័រផ្ទុកឡើងវិញលើទូរស័ព្ទ។ ចុច AI off ដើម្បីបើកវិញ។"
    : "Obstacle AI paused after a phone memory reload. Camera and map stay active; tap AI off to retry.";
  addLogLine(recoveryNotice);
  window.addEventListener?.("DOMContentLoaded", () => {
    window.MapNavigation?.setAiState(false, recoveryNotice);
    const status = $("accessStatus");
    if (status) status.textContent = recoveryNotice;
  }, { once: true });
}

  window.onModelProgress = (info) => {
    const barWrap = $("modelProgressWrap");
    const barFill = $("modelProgressFill");
    const barLabel = $("modelProgressLabel");
    if (!barWrap || !barFill || !barLabel) return;
    if (!info || info.status === "ready" || info.progress >= 100) {
      barWrap.hidden = true;
      return;
    }
    barWrap.hidden = false;
    const pct = Math.max(2, Math.min(99, Math.round(info.progress || 0)));
    barFill.style.width = `${pct}%`;
    barLabel.textContent = info.worker === "depth"
      ? `Loading Depth AI… ${pct}%`
      : `Loading Obstacle AI… ${pct}%`;
  };
  checkHealth();
listCameras();
syncMirrorClass();
