"use strict";
// Spoken-place walking navigation (<= 3 km): say a place -> search Google Maps -> confirm by voice ->
// turn-by-turn Khmer guidance with steering ear-taps. Obstacle alerts (app.js) always take priority.
// Uses globals from app.js: $, SESSION, speakAlert, hushVoice, ensureAudio, getLangAndVoice, addLogLine, voicePlaying.
(() => {
  const NAV = {
    active: false, routeLoading: false, busy: false, timer: null, lastSimT: 0,
    candidates: [], idx: 0, awaitingConfirm: false, dest: null, last: null,
    points: [], cum: [], baselinePoints: [], hazards: [], comparison: null, mode: "balanced",
    simAlong: 0, simHeading: null,
    pos: null, positionTime: 0, hadLiveGps: false, pauseReason: null, accuracy: null, gpsHeading: null, compass: null, manual: false,
    compassSin: null, compassCos: null, hasAbsCompass: false, iosYawOffset: null, compassPermAsked: false,
    lmap: null, safeLine: null, baseLine: null, walkerDot: null, walkerCone: null, destDot: null, originDot: null, hzGroup: null,
    previewDest: null, renderedDestName: null, fitBoundsPending: false,
    mapNavMode: false, follow: false, mapStyle: "street", voiceMuted: false,
    lastTickPos: null, lastTickHdg: null, lastTickAt: 0, simPaused: false, viewMode: "dashboard",
    indoorFloor: 0, indoorAnnounced: false,
  };
  window.navTap = null;
  let interactionGeneration = 0;
  let activeRouteController = null;
  let activeRecognition = null;
  let gpsWatchId = null;
  let positionPromise = null;
  let micOpening = false;
  window.isRouteLoading = () => Boolean(NAV.routeLoading);
  window.getWalkingInstruction = () => NAV.active ? NAV.last?.instruction : null;
  window.getNavSnapshot = () => ({
    active: NAV.active,
    destName: NAV.dest?.name || "",
    remaining_m: NAV.last?.remaining_m ?? NAV.cum[NAV.cum.length - 1] ?? null,
    eta_min: NAV.last?.eta_min ?? null,
    instruction: NAV.last?.instruction || "",
    comparison: NAV.comparison,
    hazardCount: NAV.hazards.length,
    indoorFloor: NAV.indoorFloor,
    pos: NAV.pos,
    accuracy: NAV.accuracy,
  });
  window.stopWalkingNavigation = () => {
    interactionGeneration++;
    activeRouteController?.abort();
    activeRouteController = null;
    NAV.routeLoading = false;
    NAV.awaitingConfirm = false;
    activeMicStop?.(false);
    activeRecognition?.abort();
    activeRecognition = null;
    if (gpsWatchId !== null && typeof navigator !== "undefined") navigator.geolocation?.clearWatch(gpsWatchId);
    gpsWatchId = null;
    $("btnMic").classList.remove("listening");
    $("btnMic").setAttribute("aria-pressed", "false");
    $("navHeard").textContent = "";
    void stopNav({ silent: true });
  };

  window.getNavPose = () => {
    if (!NAV.pos) return null;
    const sim = NAV.active && $("simWalk")?.checked;
    if (!sim && (!Number.isFinite(NAV.accuracy) || NAV.accuracy > 30 || NAV.manual || Date.now() - NAV.positionTime > 15000)) return null;
    const heading = sim ? NAV.simHeading : (NAV.compass ?? NAV.gpsHeading ?? (NAV.last ? NAV.last.heading : null));
    return { lat: NAV.pos.lat, lon: NAV.pos.lon, heading: Number.isFinite(heading) ? heading : null, active: NAV.active };
  };

  const isKm = () => getLangAndVoice().lang === "km";
  const T = (km, en) => (isKm() ? km : en);
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fmtDist = (m) => (m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`);

  // ---------- geometry ----------
  const R = 6371000, rad = (d) => (d * Math.PI) / 180, deg = (r) => (r * 180) / Math.PI;
  function hav(a, b) {
    const dl = rad(b.lat - a.lat), dn = rad(b.lon - a.lon);
    const h = Math.sin(dl / 2) ** 2 + Math.cos(rad(a.lat)) * Math.cos(rad(b.lat)) * Math.sin(dn / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
  }
  function brg(a, b) {
    const y = Math.sin(rad(b.lon - a.lon)) * Math.cos(rad(b.lat));
    const x = Math.cos(rad(a.lat)) * Math.sin(rad(b.lat)) - Math.sin(rad(a.lat)) * Math.cos(rad(b.lat)) * Math.cos(rad(b.lon - a.lon));
    return (deg(Math.atan2(y, x)) + 360) % 360;
  }
  function setRoute(points) {
    NAV.points = points.map(([lat, lon]) => ({ lat, lon }));
    NAV.cum = [0];
    for (let i = 1; i < NAV.points.length; i++) NAV.cum.push(NAV.cum[i - 1] + hav(NAV.points[i - 1], NAV.points[i]));
  }
  function pointAt(along) {
    const pts = NAV.points, c = NAV.cum;
    for (let i = 1; i < pts.length; i++) {
      if (c[i] >= along) {
        const t = (along - c[i - 1]) / (c[i] - c[i - 1] || 1), a = pts[i - 1], b = pts[i];
        return { lat: a.lat + (b.lat - a.lat) * t, lon: a.lon + (b.lon - a.lon) * t, heading: brg(a, b) };
      }
    }
    const n = pts.length;
    return { ...pts[n - 1], heading: brg(pts[n - 2], pts[n - 1]) };
  }

  // ---------- location ----------
  function showGps() {
    if (!NAV.pos) return;
    const sim = NAV.active && $("simWalk")?.checked ? " · SIM" : NAV.manual ? " · manual" : "";
    const acc = NAV.accuracy != null ? ` (±${Math.round(NAV.accuracy)} m)` : "";
    if ($("gpsInfo")) $("gpsInfo").textContent = `📍 ${NAV.pos.lat.toFixed(5)}, ${NAV.pos.lon.toFixed(5)}${acc}${sim}`;
    const gpsPill = $("statusGps");
    if (gpsPill) {
      const ok = Boolean($("simWalk")?.checked) || (Number.isFinite(NAV.accuracy) && NAV.accuracy <= 30 && !NAV.manual);
      gpsPill.textContent = sim ? "GPS: SIM" : NAV.manual ? "GPS: Manual" : `GPS ±${Math.round(NAV.accuracy || 0)}m`;
      gpsPill.setAttribute?.("data-state", ok ? "ok" : "warn");
    }
    if (NAV.lmap) {
      try {
        drawWalkerOnLeaflet(NAV.lmap);
        if (NAV.points.length < 2 && !NAV.previewDest && !NAV.routeLoading) {
          NAV.lmap.setView([NAV.pos.lat, NAV.pos.lon], 17, { animate: false });
        }
      } catch {}
    }
  }
  function acceptGpsSample(coords, timestamp) {
    const raw = { lat: coords.latitude, lon: coords.longitude };
    const acc = Number.isFinite(coords.accuracy) ? coords.accuracy : 999;
    const now = timestamp || Date.now();
    if (NAV.pos && !NAV.manual && NAV.positionTime > 0) {
      const dtS = Math.max(0.25, (now - NAV.positionTime) / 1000);
      const jumpM = hav(NAV.pos, raw);
      // Reject sudden impossible GPS teleports (> 14 m/s walking speed) when accuracy is mediocre
      if (dtS < 5 && jumpM > Math.max(35, dtS * 14) && acc > 15) return false;
      // Gentle accuracy-weighted EMA smoothing to dampen sidewalk jitter
      const w = acc <= 10 ? 0.72 : acc <= 25 ? 0.50 : 0.30;
      NAV.pos = {
        lat: NAV.pos.lat * (1 - w) + raw.lat * w,
        lon: NAV.pos.lon * (1 - w) + raw.lon * w,
      };
    } else {
      NAV.pos = raw;
    }
    NAV.positionTime = now;
    NAV.accuracy = acc;
    if (Number.isFinite(coords.heading) && (coords.speed || 0) > 0.5) {
      NAV.gpsHeading = coords.heading;
      // Blend GPS course gently into compass vector when actively walking to counter metal interference
      if (NAV.compassSin != null && NAV.compassCos != null) {
        const gr = rad(coords.heading);
        NAV.compassSin = NAV.compassSin * 0.88 + Math.sin(gr) * 0.12;
        NAV.compassCos = NAV.compassCos * 0.88 + Math.cos(gr) * 0.12;
        NAV.compass = (deg(Math.atan2(NAV.compassSin, NAV.compassCos)) + 360) % 360;
      }
    }
    return true;
  }
  function startGps() {
    if (gpsWatchId !== null || NAV.manual) return;
    if (typeof navigator === "undefined" || !navigator.geolocation) {
      $("gpsInfo").textContent = T("📍 មិនមាន GPS — ចុច កំណត់ទីតាំង", "📍 No GPS — set location");
      return;
    }
    gpsWatchId = navigator.geolocation.watchPosition(
      (p) => {
        if (NAV.manual || (NAV.active && $("simWalk").checked)) return;
        if (!acceptGpsSample(p.coords, p.timestamp)) return;
        showGps();
      },
      (err) => {
        if (!NAV.pos) $("gpsInfo").textContent = `📍 GPS: ${err.message} — ${T("ចុច 📍 កំណត់ទីតាំង", "click 📍 to set location")}`;
      },
      { enableHighAccuracy: true, maximumAge: 1000, timeout: 20000 },
    );
  }
  // ---------- 3D tilt-compensated mobile compass + circular EMA smoothing ----------
  function getScreenAngle() {
    if (screen.orientation && typeof screen.orientation.angle === "number") return screen.orientation.angle;
    if (typeof window.orientation === "number") return (window.orientation + 360) % 360;
    return 0;
  }

  function w3cTiltCompensatedHeading(alpha, beta, gamma) {
    // Projects both the rear-camera forward ray (-Z, immune to 90-deg upright gimbal flip!)
    // and the device top-edge ray (+Y, used when phone is held flat) onto Earth East/North.
    const a = rad(alpha), b = rad(beta || 0), g = rad(gamma || 0);
    const ca = Math.cos(a), sa = Math.sin(a);
    const cb = Math.cos(b), sb = Math.sin(b);
    const cg = Math.cos(g), sg = Math.sin(g);

    // Rear-camera ray R * [0, 0, -1]^T in Earth (East, North)
    const camE = -ca * sg - sa * sb * cg;
    const camN = -sa * sg + ca * sb * cg;
    const camHoriz = Math.hypot(camE, camN); // ~1.0 when upright (beta ~ 90), ~0.0 when flat (beta ~ 0)

    // Screen-top ray rotated by screen orientation for flat-in-palm usage
    const scr = rad(getScreenAngle());
    const tx = Math.sin(scr), ty = Math.cos(scr); // portrait=0 -> [0,1,0], landscape=90 -> [1,0,0]
    const x2 = cg * tx;
    const y2 = cb * ty + sb * sg * tx;
    const topE = ca * x2 - sa * y2;
    const topN = sa * x2 + ca * y2;

    // Smoothly blend from flat screen-top (camHoriz <= 0.35) to upright rear-camera (camHoriz >= 0.65)
    const wCam = Math.max(0, Math.min(1, (camHoriz - 0.35) / 0.30));
    const e = topE * (1 - wCam) + camE * wCam;
    const n = topN * (1 - wCam) + camN * wCam;
    if (Math.hypot(e, n) < 1e-4) return null;
    return (deg(Math.atan2(e, n)) + 360) % 360;
  }

  function pushCompassSample(rawDeg) {
    if (!Number.isFinite(rawDeg)) return;
    const r = rad(rawDeg);
    const s = Math.sin(r), c = Math.cos(r);
    if (NAV.compassSin == null || NAV.compassCos == null) {
      NAV.compassSin = s;
      NAV.compassCos = c;
    } else {
      const alpha = 0.18; // Circular vector low-pass filter (~50 Hz -> smooth ~0.25s response, zero 0/360 wrap jump)
      NAV.compassSin = NAV.compassSin * (1 - alpha) + s * alpha;
      NAV.compassCos = NAV.compassCos * (1 - alpha) + c * alpha;
    }
    NAV.compass = (deg(Math.atan2(NAV.compassSin, NAV.compassCos)) + 360) % 360;
  }

  window.addEventListener("deviceorientationabsolute", (e) => {
    if (e.alpha == null) return;
    NAV.hasAbsCompass = true;
    const h = w3cTiltCompensatedHeading(e.alpha, e.beta, e.gamma);
    if (h != null) pushCompassSample(h);
  }, true);

  window.addEventListener("deviceorientation", (e) => {
    if (NAV.hasAbsCompass) return;
    if (e.webkitCompassHeading != null && !(e.webkitCompassAccuracy > 50)) {
      const upright = Math.abs(e.beta || 0) >= 65 || Math.abs(e.gamma || 0) >= 55;
      const w3c = e.alpha != null ? w3cTiltCompensatedHeading(e.alpha, e.beta, e.gamma) : null;
      const iosFlat = (e.webkitCompassHeading + getScreenAngle()) % 360;
      if (!upright && w3c != null) {
        // Calibrate iOS arbitrary alpha boot offset while phone tilt is below gimbal zone
        NAV.iosYawOffset = (iosFlat - w3c + 360) % 360;
      }
      if (upright && w3c != null && NAV.iosYawOffset != null) {
        // Use gimbal-free 3D rear-camera ray when holding iPhone upright to film the street!
        pushCompassSample((w3c + NAV.iosYawOffset) % 360);
      } else {
        pushCompassSample(iosFlat);
      }
    } else if (e.absolute && e.alpha != null) {
      const h = w3cTiltCompensatedHeading(e.alpha, e.beta, e.gamma);
      if (h != null) pushCompassSample(h);
    }
  }, true);

  window.requestCompassPermission = () => {
    if (NAV.compassPermAsked) return;
    if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
      NAV.compassPermAsked = true;
      // A rejection must not cause unrelated future taps to ask again.
      DeviceOrientationEvent.requestPermission().catch(() => {});
    }
  };

  function setLocationManually() {
    const cur = NAV.pos ? `${NAV.pos.lat.toFixed(6)}, ${NAV.pos.lon.toFixed(6)}` : "11.568200, 104.890700";
    const v = prompt(T("បញ្ចូលទីតាំង (lat, lon) ពី Google Maps — ទុកទទេ ដើម្បីប្រើ GPS", "Enter location as lat, lon (copy from Google Maps) — leave empty to use GPS"), cur);
    if (v === null) return;
    const m = v.match(/(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)/);
    if (!m) { NAV.manual = false; void ensurePosition(); return; }
    NAV.manual = true;
    NAV.pos = { lat: +m[1], lon: +m[2] };
    NAV.positionTime = Date.now();
    NAV.accuracy = 5;
    showGps();
    refreshHazards();
  }

  function setRuppPreset() {
    NAV.manual = true;
    NAV.pos = { lat: 11.568200, lon: 104.890700 };
    NAV.positionTime = Date.now();
    NAV.accuracy = 5;
    showGps();
    addLogLine(T("📍 បានកំណត់ទីតាំងសាកល្បងនៅ RUPP (សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ)", "📍 Set demo location to RUPP Phnom Penh"));
    refreshHazards();
  }

  // ---------- voice input (Universal Web Audio 16 kHz WAV -> /api/nav/stt + Khmer command matching) ----------
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const STOP_RE = /ឈប់|បោះបង់|ឈប់នាំផ្លូវ|\bstop\b|\bcancel\b/i;
  const REPEAT_RE = /ម្តងទៀត|ម្ដងទៀត|និយាយម្តងទៀត|\brepeat\b|\bagain\b/i;
  const NO_RE = /^(?:ទេ|អត់ទេ|អត់|មិនមែន|មិនយក|ផ្សេង|បន្ទាប់|មួយទៀត|កន្លែងផ្សេង)$|\bno\b|\bnext\b|\bnope\b/i;
  const YES_RE = /^(?:បាទ|បាត|បា|ចាស|ចា៎ស|ចា|ចា៎|យល់ព្រម|អូខេ|ទៅ|តោះ|ត្រូវហើយ|ហ្នឹងហើយ)$/i;
  const YES_SUB_RE = /បាទ|បាត|ចាស|ចា៎ស|យល់ព្រម|អូខេ|ត្រូវហើយ|ហ្នឹងហើយ|\bok\b|okay|\byes\b|yeah|\bgo\b|sure/i;

  let activeMicStop = null; // Allows tapping 🎤 a second time to finish recording immediately

  function encodeWav16k(floatChunks, inRate) {
    let totalLen = 0;
    for (const c of floatChunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let off = 0;
    for (const c of floatChunks) { merged.set(c, off); off += c.length; }

    const outRate = 16000;
    const ratio = inRate / outRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    const pcm16 = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) sum += merged[j];
      const s = Math.max(-1, Math.min(1, sum / (end - start)));
      pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }

    const buf = new ArrayBuffer(44 + pcm16.length * 2);
    const dv = new DataView(buf);
    const putStr = (pos, str) => { for (let i = 0; i < str.length; i++) dv.setUint8(pos + i, str.charCodeAt(i)); };
    putStr(0, "RIFF");
    dv.setUint32(4, 36 + pcm16.length * 2, true);
    putStr(8, "WAVE");
    putStr(12, "fmt ");
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true);          // PCM
    dv.setUint16(22, 1, true);          // Mono
    dv.setUint32(24, outRate, true);    // 16000 Hz
    dv.setUint32(28, outRate * 2, true);
    dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true);         // 16-bit
    putStr(36, "data");
    dv.setUint32(40, pcm16.length * 2, true);
    new Int16Array(buf, 44).set(pcm16);
    return new Blob([buf], { type: "audio/wav" });
  }

  function fallbackBrowserSR(onText) {
    if (!SR) {
      $("navHeard").textContent = T("🎤 មិនអាចបើកមេក្រូបាន — សូមអនុញ្ញាត Microphone ឬ វាយឈ្មោះកន្លែង", "🎤 Could not access microphone — allow Mic or type the place");
      $("navQuery").focus();
      return;
    }
    const rec = new SR();
    const generation = interactionGeneration;
    activeRecognition = rec;
    rec.lang = isKm() ? "km-KH" : "en-US";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    $("btnMic").classList.add("listening");
    $("btnMic").setAttribute("aria-pressed", "true");
    rec.onresult = (e) => {
      if (generation !== interactionGeneration) return;
      const t = e.results[0][0].transcript.trim();
      $("navHeard").textContent = `🗣 “${t}”`;
      onText(t);
    };
    rec.onerror = (e) => {
      if (generation !== interactionGeneration) return;
      $("navHeard").textContent = `🎤 ${e.error === "no-speech" ? T("មិនឮសំឡេង — ចុច 🎤 ម្តងទៀត", "No speech heard — press 🎤 again") : e.error}`;
    };
    rec.onend = () => {
      if (activeRecognition === rec) activeRecognition = null;
      $("btnMic").classList.remove("listening");
      $("btnMic").setAttribute("aria-pressed", "false");
    };
    try { rec.start(); } catch { rec.onend(); }
  }

  async function listenOnce(onText) {
    const generation = interactionGeneration;
    if (micOpening) return;
    if (activeRecognition) { activeRecognition.stop(); return; }
    // Tapping 🎤 while already recording finishes and transcribes immediately
    if (activeMicStop) {
      activeMicStop(true);
      return;
    }
    hushVoice();
    // Static hosting has no /api/nav/stt service. Use native speech directly,
    // avoiding a separate microphone acquisition and a guaranteed failed upload.
    if (window.IS_STATIC_CLOUD) return fallbackBrowserSR(onText);
    if (!navigator.mediaDevices?.getUserMedia) {
      return fallbackBrowserSR(onText);
    }

    let stream;
    micOpening = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (error) {
      if (generation !== interactionGeneration) return;
      if (error.name === "NotAllowedError" || error.name === "SecurityError") {
        $("navHeard").textContent = T("សូមអនុញ្ញាតមីក្រូហ្វូន ឬវាយឈ្មោះទីតាំង", "Microphone access is blocked. Allow it in website settings or type a destination.");
        return;
      }
      return fallbackBrowserSR(onText);
    } finally {
      micOpening = false;
    }
    if (generation !== interactionGeneration) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }

    const actx = (typeof window.getSharedAudioCtx === "function" && window.getSharedAudioCtx())
      || new (window.AudioContext || window.webkitAudioContext)();
    if (actx.state === "suspended") {
      try { await actx.resume(); } catch {}
    }
    if (generation !== interactionGeneration) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }

    const src = actx.createMediaStreamSource(stream);
    const proc = actx.createScriptProcessor(4096, 1, 1);
    const mute = actx.createGain();
    mute.gain.value = 0; // Keep processor alive withoutspeaker feedback

    const chunks = [];
    const tStart = performance.now();
    let noiseSum = 0, noiseCount = 0;
    let heardVoice = false;
    let firstVoiceT = 0;
    let lastVoiceT = 0;
    let finished = false;

    $("btnMic").classList.add("listening");
    $("btnMic").setAttribute("aria-pressed", "true");
    $("navHeard").textContent = NAV.awaitingConfirm
      ? T("🎤 កំពុងស្តាប់... និយាយ “បាទ / yes” ឬ “ទេ / no”", "🎤 Listening... say “yes / បាទ” or “no / ទេ”")
      : T("🎤 ស្តាប់ទាំងខ្មែរ & English... (ឧ. ផ្សារធំថ្មី, RUPP, IFL)", "🎤 Bilingual Khmer + English... (e.g. RUPP, IFL, Central Market)");

    const finish = async (shouldSend) => {
      if (finished) return;
      finished = true;
      activeMicStop = null;
      $("btnMic").classList.remove("listening");
      $("btnMic").setAttribute("aria-pressed", "false");
      try { proc.disconnect(); src.disconnect(); mute.disconnect(); } catch {}
      stream.getTracks().forEach((t) => t.stop());

      if (!shouldSend || !chunks.length) {
        $("navHeard").textContent = T("🎤 មិនឮសំឡេង — ចុច 🎤 ហើយនិយាយម្តងទៀត", "🎤 No speech heard — tap 🎤 and speak again");
        return;
      }

      $("navHeard").textContent = T("⏳ កំពុងបំប្លែងសំឡេង (ខ្មែរ + English)...", "⏳ Recognizing speech (Khmer + English)...");
      try {
        const wav = encodeWav16k(chunks, actx.sampleRate || 48000);
        const fd = new FormData();
        fd.append("audio", wav, "speech.wav");
        fd.append("lang", getLangAndVoice().lang);
        const r = await fetch("/api/nav/stt", { method: "POST", body: fd });
        const d = await r.json();
        if (generation !== interactionGeneration) return;
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        const text = (d.text || "").trim();
        const altText = (d.alt_text || "").trim();
        if (!text) {
          $("navHeard").textContent = T("🎤 មិនច្បាស់សំឡេង — សូមចុច 🎤 និយាយជិតមេក្រូម្តងទៀត", "🎤 Could not catch that — tap 🎤 and try again");
          return;
        }
        const shown = d.cleaned && d.cleaned !== text && !NAV.awaitingConfirm ? `${text} → ${d.cleaned}` : text;
        const langBadge = d.detected_lang === "en" ? " [EN]" : " [KM]";
        $("navHeard").textContent = `🗣${langBadge} “${shown}”`;
        onText(text, altText);
      } catch (err) {
        if (generation !== interactionGeneration) return;
        $("navHeard").textContent = `⚠ ${err.message}`;
      }
    };

    activeMicStop = finish;

    proc.onaudioprocess = (e) => {
      if (finished) return;
      const input = e.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(input));

      let sumSq = 0;
      for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      const now = performance.now();
      const elapsed = now - tStart;

      if (elapsed < 260) {
        noiseSum += rms;
        noiseCount += 1;
      }
      const floor = noiseCount ? Math.min(0.035, Math.max(0.007, noiseSum / noiseCount)) : 0.012;
      const thresh = Math.max(0.016, floor * 2.1);

      if (rms >= thresh) {
        if (!heardVoice) {
          heardVoice = true;
          firstVoiceT = now;
          $("navHeard").textContent = T("🎤 កំពុងស្តាប់សំឡេងរបស់អ្នក... (ឈប់និយាយ 1 វិនាទី ឬ ចុច 🎤)", "🎤 Hearing you... (pause 1s or tap 🎤 when done)");
        }
        lastVoiceT = now;
      }

      const maxWait = NAV.awaitingConfirm ? 4500 : 6800;
      if (heardVoice && (now - firstVoiceT) >= 420 && (now - lastVoiceT) >= 950) {
        finish(true);
      } else if (!heardVoice && elapsed >= 5200) {
        finish(false);
      } else if (elapsed >= maxWait) {
        finish(heardVoice);
      }
    };

    src.connect(proc);
    proc.connect(mute);
    mute.connect(actx.destination);
  }

  function syncConfirmPromptUI() {
    const card = $("navConfirmCard");
    const titleEl = $("holdMicTitle");
    const subEl = $("holdMicSub");
    const c = NAV.awaitingConfirm ? NAV.candidates[NAV.idx] : null;
    if (card) card.hidden = !c;
    if (c) {
      if ($("confirmTitle")) {
        $("confirmTitle").textContent = `📍 ${c.name} · ${fmtDist(c.distance_m)}`;
      }
      if ($("confirmPrompt")) {
        $("confirmPrompt").textContent = T(
          "តើអ្នកចង់ចាប់ផ្តើមនាំផ្លូវទៅទីនេះទេ? ចុចឱ្យជាប់ 🎤 និយាយ «បាទ / ទេ» ឬចុចខាងក្រោម។",
          "Start walking navigation here? Hold 🎤 and say “Yes / No” (or “បាទ / ទេ”), or tap below.",
        );
      }
      if (titleEl) titleEl.textContent = T("ចុចឱ្យជាប់ និយាយ «បាទ ឬ ទេ» · HOLD TO SAY YES / NO", "HOLD TO SAY YES / NO · និយាយ «បាទ ឬ ទេ»");
      if (subEl) subEl.textContent = `📍 ${c.name} (${fmtDist(c.distance_m)})`;
    } else {
      if (titleEl) titleEl.textContent = "ចុចឱ្យជាប់ ដើម្បីនិយាយ · HOLD TO SPEAK";
      if (subEl) subEl.textContent = "ឈ្មោះកន្លែង · បាទ / ទេ · Yes / No · សួរសំណួរ";
    }
  }

  // Open the mic only after Pip has finished speaking, so it doesn't hear itself
  function listenAfterSpeech(onText) {
    // Starting a new speech session can prompt again on Safari. Keep results
    // available and let the walker choose Go or explicitly tap/hold the mic to reply.
    syncConfirmPromptUI();
    $("navHeard").textContent = T("ចុចឱ្យជាប់ 🎤 ហើយនិយាយ «បាទ / ទេ» ឬចុច «✓ បាទ / Yes»", "Hold 🎤 and say “Yes / No” (បាទ / ទេ), or tap ✓ Yes.");
  }

  function handleUtterance(text, altText = "") {
    if (NAV.awaitingConfirm) return handleConfirm(text, altText);
    if (NAV.active) {
      if (STOP_RE.test(text) || (altText && STOP_RE.test(altText))) return stopNav();
      if (REPEAT_RE.test(text) || (altText && REPEAT_RE.test(altText))) return repeatNav();
    }
    if (window.tryHandleWalkingQuestion?.(text, altText)) return;
    searchPlace(text, altText);
  }

  function handleConfirm(text, altText = "") {
    const clean = (text || "").trim().replace(/[។៕?!.,]/g, "");
    const cleanAlt = (altText || "").trim().replace(/[។៕?!.,]/g, "");
    if (NO_RE.test(clean) || (cleanAlt && NO_RE.test(cleanAlt))) {
      NAV.idx += 1;
      if (NAV.idx < NAV.candidates.length) {
        renderResults();
        speakAlert(NAV.candidates[NAV.idx].prompt, true);
        listenAfterSpeech(handleUtterance);
      } else {
        NAV.awaitingConfirm = false;
        syncConfirmPromptUI();
        speakAlert(T("មិនមានលទ្ធផលផ្សេងទៀតទេ។ សូមនិយាយឈ្មោះកន្លែងម្តងទៀត។", "No more results. Please say the place again."), true);
      }
      return;
    }
    if (YES_RE.test(clean) || YES_SUB_RE.test(clean) || (cleanAlt && (YES_RE.test(cleanAlt) || YES_SUB_RE.test(cleanAlt)))) {
      NAV.awaitingConfirm = false;
      syncConfirmPromptUI();
      startNav(NAV.candidates[NAV.idx]);
      return;
    }
    NAV.awaitingConfirm = false;   // anything else: treat it as a new place name
    syncConfirmPromptUI();
    searchPlace(text, altText);
  }

  // ---------- search & start ----------
  async function postForm(url, fields, externalSignal) {
    const fd = new FormData();
    for (const [k, v] of Object.entries(fields)) fd.append(k, v ?? "");
    const controller = new AbortController();
    const onExternalAbort = () => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) controller.abort();
      else externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
    const timeout = setTimeout(() => controller.abort(), 22000);
    try {
      const r = await fetch(url, { method: "POST", body: fd, signal: controller.signal });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      return d;
    } finally {
      clearTimeout(timeout);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    }
  }

  function applyDesktopFallbackOrigin() {
    if (NAV.pos || window.EdgeRuntimeProfile?.mobile !== false) return null;
    NAV.manual = true;
    NAV.pos = { lat: 11.568200, lon: 104.890700 };
    NAV.positionTime = Date.now();
    NAV.accuracy = 5;
    showGps();
    return NAV.pos;
  }

  function ensurePosition() {
    if (NAV.pos) { startGps(); return Promise.resolve(NAV.pos); }
    if (positionPromise) return positionPromise;
    if (typeof navigator === "undefined" || !navigator.geolocation) {
      return Promise.resolve(applyDesktopFallbackOrigin());
    }
    $("gpsInfo").textContent = T("📍 កំពុងចាប់ទីតាំង GPS...", "📍 Getting GPS location...");
    const generation = interactionGeneration;
    positionPromise = new Promise((resolve) => {
      navigator.geolocation.getCurrentPosition(
        (p) => {
          if (generation !== interactionGeneration) { resolve(null); return; }
          NAV.pos = { lat: p.coords.latitude, lon: p.coords.longitude };
          NAV.positionTime = p.timestamp || Date.now();
          NAV.accuracy = p.coords.accuracy;
          showGps();
          startGps();
          resolve(NAV.pos);
        },
        () => resolve(NAV.pos || applyDesktopFallbackOrigin()),
        { enableHighAccuracy: true, timeout: 6000, maximumAge: 30000 },
      );
    }).finally(() => { positionPromise = null; });
    return positionPromise;
  }

  async function searchPlace(q, altQ = "") {
    const generation = interactionGeneration;
    q = (q || "").trim();
    if (!q) return;
    $("navQuery").value = q;
    const pos = await ensurePosition();
    if (generation !== interactionGeneration) return;
    if (!pos) {
      speakAlert(T("មិនទាន់មានទីតាំង GPS ទេ។ សូមកំណត់ទីតាំងសិន។", "No GPS location yet. Please set your location."), true);
      return;
    }
    $("navResults").innerHTML = `<li class="muted">${T("កំពុងស្វែងរក...", "Searching...")}</li>`;
    let d;
    try {
      d = await postForm("/api/nav/search", {
        query: q,
        alt_query: altQ || "",
        lat: pos.lat,
        lon: pos.lon,
        lang: getLangAndVoice().lang,
      });
    } catch (err) {
      if (generation !== interactionGeneration) return;
      $("navResults").innerHTML = `<li class="muted">⚠ ${esc(err.message)}</li>`;
      speakAlert(T("ការស្វែងរកមានបញ្ហា សូមព្យាយាមម្តងទៀត។", "Search failed, please try again."), true);
      return;
    }
    if (generation !== interactionGeneration) return;
    if (d.cleaned_query) $("navQuery").value = d.cleaned_query;
    NAV.candidates = d.candidates || [];
    NAV.idx = 0;
    if (d.provider_error) addLogLine("⚠ " + d.provider_error);
    renderResults(d.too_far);
    speakAlert(d.speak, true);
    if (NAV.candidates.length) {
      NAV.awaitingConfirm = true;
      listenAfterSpeech(handleUtterance);
    }
  }

  function destinationPinHtml(label) {
    const badge = label ? `<span class="gmap-dest-label">${esc(label)}</span>` : "";
    return `${badge}<svg width="36" height="46" viewBox="0 0 38 48" aria-hidden="true"><path d="M19 1C9 1 2 8 2 18c0 12 17 28 17 28s17-16 17-28C36 8 29 1 19 1Z" fill="#ea4335" stroke="#ffffff" stroke-width="2.2"/><circle cx="19" cy="18" r="6.2" fill="#991b1b"/></svg>`;
  }

  function isLiveGpsReady() {
    return Boolean($("simWalk")?.checked) || (
      Boolean(NAV.pos) && !NAV.manual && Number.isFinite(NAV.accuracy) && NAV.accuracy <= 30 && (Date.now() - NAV.positionTime <= 15000)
    );
  }

  function syncSimWalkPrompt() {
    const btn = $("btnStartSimWalk");
    if (!btn) return;
    btn.hidden = !(NAV.active && NAV.points.length >= 2 && !isLiveGpsReady());
  }

  function updateInlineRouteBadge() {
    const badge = $("inlineRouteBadge");
    const fitBtn = $("btnInlineFitRoute");
    if (NAV.points.length >= 2 && NAV.dest) {
      const distM = NAV.last?.remaining_m ?? NAV.cum[NAV.cum.length - 1] ?? NAV.dest.distance_m ?? 0;
      const etaMin = NAV.last?.eta_min || Math.max(1, Math.round(distM / 68));
      if (badge) {
        badge.hidden = false;
        badge.textContent = `🏁 ${NAV.dest.name} · ${fmtDist(distM)} · ~${etaMin} ${T("នាទី", "min")}`;
      }
      if (fitBtn) fitBtn.hidden = false;
    } else if (NAV.routeLoading && NAV.dest) {
      if (badge) {
        badge.hidden = false;
        badge.textContent = `⏳ ${NAV.dest.name} · ${T("កំពុងរកផ្លូវ...", "Finding route...")}`;
      }
      if (fitBtn) fitBtn.hidden = false;
    } else if (NAV.previewDest) {
      if (badge) {
        badge.hidden = false;
        const dTxt = NAV.previewDest.distance_m != null ? ` · ${fmtDist(NAV.previewDest.distance_m)}` : "";
        badge.textContent = `📍 ${NAV.previewDest.name}${dTxt}`;
      }
      if (fitBtn) fitBtn.hidden = false;
    } else {
      if (badge) badge.hidden = true;
      if (fitBtn) fitBtn.hidden = true;
    }
  }

  function previewCandidateOnMap(c) {
    NAV.previewDest = c || null;
    updateInlineRouteBadge();
    const map = ensureLeafletMap();
    if (!map || typeof window.L === "undefined") return;
    const L = window.L;
    const richMap = typeof map.createPane === "function";
    if (!c || !Number.isFinite(c.lat) || !Number.isFinite(c.lon)) {
      if (NAV.points.length < 2) {
        NAV.destinationPin?.setOpacity?.(0);
        NAV.destDot?.setStyle?.({ opacity: 0, fillOpacity: 0 });
      }
      return;
    }
    if (richMap) {
      const icon = L.divIcon({
        className: "navigation-destination-pin",
        iconSize: [36, 46],
        iconAnchor: [18, 44],
        html: destinationPinHtml(c.name),
      });
      if (!NAV.destinationPin) {
        NAV.destinationPin = L.marker([c.lat, c.lon], { icon, interactive: false, zIndexOffset: 450 }).addTo(map);
      } else {
        NAV.destinationPin.setLatLng([c.lat, c.lon]);
        NAV.destinationPin.setIcon?.(icon);
      }
      NAV.renderedDestName = c.name || "";
      NAV.destinationPin.setOpacity?.(1);
    } else if (!NAV.destDot) {
      NAV.destDot = L.circleMarker([c.lat, c.lon], {
        radius: 7, color: "#ffffff", weight: 2, fillColor: "#ef4444", fillOpacity: 1,
      }).addTo(map);
    } else {
      NAV.destDot.setLatLng([c.lat, c.lon]);
      NAV.destDot.setStyle?.({ opacity: 1, fillOpacity: 1 });
    }
    drawWalkerOnLeaflet(map);
    try {
      if (NAV.pos && (Math.abs(NAV.pos.lat - c.lat) > 1e-5 || Math.abs(NAV.pos.lon - c.lon) > 1e-5)) {
        map.fitBounds?.(L.latLngBounds([[NAV.pos.lat, NAV.pos.lon], [c.lat, c.lon]]), { padding: [36, 36], maxZoom: 17 });
      } else {
        map.setView?.([c.lat, c.lon], 17, { animate: false });
      }
    } catch {}
  }

  function renderResults(tooFar) {
    const ul = $("navResults");
    ul.innerHTML = "";
    if (!NAV.candidates.length) {
      if (!NAV.active) previewCandidateOnMap(null);
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = tooFar
        ? `${tooFar.name} — ${fmtDist(tooFar.distance_m)} (> 3 km)`
        : T("រកមិនឃើញក្នុងរង្វង់ 3 គីឡូម៉ែត្រ", "Nothing found within 3 km");
      ul.appendChild(li);
      return;
    }
    if (!NAV.active && NAV.candidates[NAV.idx]) {
      previewCandidateOnMap(NAV.candidates[NAV.idx]);
    }
    NAV.candidates.forEach((c, i) => {
      const li = document.createElement("li");
      li.className = "nav-cand" + (i === NAV.idx ? " sel" : "");
      li.innerHTML = `<div><strong>${esc(c.name)}</strong><small>${esc(c.address || "")}</small></div><span class="dist">${fmtDist(c.distance_m)}</span>`;
      const selectCandidate = () => {
        NAV.idx = i;
        NAV.awaitingConfirm = false;
        ensureAudio();
        startNav(c);
      };
      li.onclick = selectCandidate;
      const go = document.createElement("button");
      go.className = "btn tiny primary";
      go.textContent = T("ទៅ", "Go");
      go.setAttribute("aria-label", T(`ទៅ ${c.name}`, `Navigate to ${c.name}`));
      go.onclick = (e) => { e?.stopPropagation?.(); selectCandidate(); };
      li.appendChild(go);
      ul.appendChild(li);
    });
  }

  function arrivalClockText(etaMin) {
    const dt = new Date(Date.now() + Math.max(1, etaMin || 1) * 60000);
    const hh = String(dt.getHours()).padStart(2, "0");
    const mm = String(dt.getMinutes()).padStart(2, "0");
    const period = dt.getHours() < 12 ? T("ព្រឹក", "morning") : dt.getHours() < 17 ? T("រសៀល", "afternoon") : T("ល្ងាច", "evening");
    return `${period} ${hh}:${mm} ${T("មកដល់", "Arrival")}`;
  }

  function syncArHudState(d) {
    renderDestinationMap(d);
    const chip = $("arSafetyChip");
    if (chip) {
      if (NAV.active && NAV.comparison && NAV.comparison.safety_assessed !== false) {
        chip.hidden = false;
        const isShort = (NAV.comparison.mode || NAV.mode) === "shortest";
        const red = Math.max(0, Math.round(NAV.comparison.risk_reduction_pct || 0));
        chip.textContent = isShort ? "🔴 Shortest" : `🛡 Safe (-${red}% risk)`;
        chip.style.background = isShort ? "rgba(220, 38, 38, 0.84)" : "rgba(22, 163, 74, 0.84)";
      } else {
        chip.hidden = true;
      }
    }

    const hl = $("arSheetHeadline");
    const sub = $("arSheetSub");
    if (hl && sub) {
      if (!NAV.active) {
        hl.textContent = T("ជ្រើសរើសទីតាំងដើម្បីចាប់ផ្តើម AR", "Select Destination for AR Walk");
        sub.textContent = T("ចុច 🎓 RUPP + ស្វែងរកទីតាំង ≤ 3 km", "Tap 🎓 RUPP + search a place ≤ 3 km");
      } else if (d && d.status === "arrived") {
        hl.textContent = `🏁 ${NAV.dest ? NAV.dest.name : T("បានមកដល់", "Arrived")}`;
        sub.textContent = T("បានមកដល់គោលដៅ", "Arrived at destination");
      } else if (d && ["gps_weak", "route_unavailable", "service_unavailable"].includes(d.status)) {
        hl.textContent = T("បានផ្អាកការណែនាំផ្លូវ", "Walking directions paused");
        sub.textContent = d.instruction;
      } else {
        const remM = d ? d.remaining_m : (NAV.cum[NAV.cum.length - 1] || 0);
        const eta = d ? d.eta_min : Math.max(1, Math.round(remM / 60));
        hl.textContent = `${fmtDist(remM)}  ${eta}${T("នាទី", "min")}`;
        const safeNote = NAV.comparison && NAV.comparison.safety_assessed !== false && (NAV.comparison.mode || NAV.mode) !== "shortest"
          ? ` · 🛡 -${Math.max(0, Math.round(NAV.comparison.risk_reduction_pct || 0))}% risk`
          : "";
        sub.textContent = `${arrivalClockText(eta)}${safeNote}`;
      }
    }

    if (!window.ARView) return;
    if (!NAV.active || !NAV.pos || NAV.points.length < 2 || (d && ["gps_weak", "route_unavailable", "service_unavailable"].includes(d.status))) {
      window.ARView.setNavState(null);
      return;
    }

    const sim = $("simWalk")?.checked;
    const progressM = sim ? NAV.simAlong : (d && Number.isFinite(d.progress_m) ? d.progress_m : 0);
    const lookNear = pointAt(Math.min(NAV.cum[NAV.cum.length - 1], progressM + 12));
    const lookFar = pointAt(Math.min(NAV.cum[NAV.cum.length - 1], progressM + 28));
    const nearBearing = hav(NAV.pos, lookNear) > 1.5 ? brg(NAV.pos, lookNear) : lookNear.heading;
    const farBearing = hav(NAV.pos, lookFar) > 2.5 ? brg(NAV.pos, lookFar) : lookFar.heading;
    const curHeading = sim
      ? NAV.simHeading
      : (NAV.compass ?? NAV.gpsHeading ?? (d && d.heading != null ? d.heading : nearBearing));

    window.ARView.setNavState({
      active: true,
      heading: curHeading,
      nearBearing,
      farBearing,
      nextDistM: d && d.next ? d.next.dist_m : (d ? d.remaining_m : Math.round(NAV.cum[NAV.cum.length - 1])),
      nextTurnType: d && d.next ? d.next.type : "straight",
      remainingM: d ? d.remaining_m : Math.round(NAV.cum[NAV.cum.length - 1]),
      etaMin: d ? d.eta_min : 1,
    });
  }

  window.onArSplitModeChanged = (_isSplit) => {
    // Keep the dashboard layout (Camera on top + Satellite Map below inside .viewport-card); never hijack the whole page.
    const map = ensureLeafletMap();
    if (map) {
      setTimeout(() => {
        try {
          map.invalidateSize();
          if (NAV.points.length >= 2) drawLeafletMap();
          else if (NAV.pos) {
            map.setView([NAV.pos.lat, NAV.pos.lon], 17);
            drawWalkerOnLeaflet(map);
          }
        } catch {}
      }, 90);
    }
    syncArHudState(NAV.last);
  };
  function setBaselineRoute(points) {
    NAV.baselinePoints = (points || []).map(([lat, lon]) => ({ lat, lon }));
  }

  function updateHazardBadge() {
    const btn = $("btnClearHazards");
    if (btn) {
      const n = NAV.hazards.length;
      btn.textContent = T(`🧹 ${n} ឧបសគ្គ`, `🧹 ${n} Hazards`);
    }
    renderHazardList();
  }

  function renderHazardList() {
    const list = $("hazardList");
    const countEl = $("hazardDrawerCount");
    if (countEl) countEl.textContent = String(NAV.hazards.length);
    if (!list || typeof document === "undefined") return;
    list.innerHTML = "";
    if (!NAV.hazards.length) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = T("មិនទាន់មានឧបសគ្គដែលបានកត់ត្រាដោយកាមេរ៉ាទេ។", "No camera-tagged street hazards recorded yet.");
      list.appendChild(li);
      return;
    }
    NAV.hazards.forEach((hz) => {
      const li = document.createElement("li");
      li.className = "hazard-item";
      const label = isKm() ? (hz.name_km || hz.label) : (hz.name_en || hz.label);
      const sev = hz.effective_severity ?? hz.severity ?? 0.8;
      li.innerHTML = `<div><strong>⚠ ${esc(label)}</strong><small>${hz.blocked ? "BLOCKED" : "CAUTION"} · sev ${sev}</small></div>`;
      const focusBtn = document.createElement("button");
      focusBtn.className = "btn tiny";
      focusBtn.type = "button";
      focusBtn.textContent = T("មើល", "Focus");
      focusBtn.onclick = () => {
        if (NAV.lmap) NAV.lmap.setView?.([hz.lat, hz.lon], 18);
      };
      li.appendChild(focusBtn);
      list.appendChild(li);
    });
  }

  function renderTurnList(upcoming) {
    const ul = $("navTurnList");
    const wrap = $("navItineraryWrap");
    if (!ul || !wrap || typeof document === "undefined") return;
    const items = Array.isArray(upcoming) ? upcoming : [];
    wrap.hidden = !NAV.active || items.length === 0;
    ul.innerHTML = "";
    items.forEach((m, i) => {
      const li = document.createElement("li");
      li.className = i === 0 ? "turn-item current" : "turn-item";
      const icon = ICONS[m.type] || "⬆";
      const street = m.name ? ` · ${esc(m.name)}` : "";
      li.innerHTML = `<span class="turn-ic" aria-hidden="true">${icon}</span><span class="turn-copy"><strong>${esc(m.turn)}</strong>${street}</span><span class="turn-dist">${fmtDist(m.dist_m || 0)}</span>`;
      ul.appendChild(li);
    });
  }

  function syncModeCards(activeMode) {
    const container = $("routeModeCards");
    if (!container) return;
    container.querySelectorAll?.("[data-mode]")?.forEach((btn) => {
      const isSel = btn.dataset.mode === activeMode;
      btn.classList.toggle("active", isSel);
      btn.setAttribute("aria-pressed", String(isSel));
    });
  }

  function saveRecentDestination(c) {
    if (!c || !c.name || !Number.isFinite(c.lat) || !Number.isFinite(c.lon)) return;
    try {
      const raw = JSON.parse(localStorage.getItem("edge-nav-recent-dests") || "[]");
      const filtered = raw.filter((x) => x.name !== c.name);
      filtered.unshift({ name: c.name, lat: c.lat, lon: c.lon, address: c.address || "" });
      localStorage.setItem("edge-nav-recent-dests", JSON.stringify(filtered.slice(0, 5)));
      renderQuickDestinations();
    } catch {}
  }

  function renderQuickDestinations() {
    const box = $("quickDestChips");
    if (!box || typeof document === "undefined") return;
    let recent = [];
    try { recent = JSON.parse(localStorage.getItem("edge-nav-recent-dests") || "[]"); } catch {}
    const presets = [
      { label: "RUPP", query: "RUPP" },
      { label: "IFL", query: "IFL" },
      { label: "ITC", query: "ITC" },
      { label: "ផ្សារធំថ្មី", query: "ផ្សារធំថ្មី" },
      { label: "TK Avenue", query: "TK Avenue" },
    ];
    box.innerHTML = "";
    recent.slice(0, 3).forEach((r) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-chip recent";
      btn.textContent = `🕘 ${r.name}`;
      btn.onclick = () => {
        ensureAudio();
        NAV.awaitingConfirm = false;
        startNav(r);
      };
      box.appendChild(btn);
    });
    presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-chip";
      btn.textContent = p.label;
      btn.onclick = () => {
        ensureAudio();
        NAV.awaitingConfirm = false;
        searchPlace(p.query);
      };
      box.appendChild(btn);
    });
  }

  function renderSafetySummary() {
    const box = $("navSafetySummary");
    if (!box || typeof document === "undefined") return;
    const c = NAV.comparison;
    if (!c) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    if (c.safety_assessed === false) {
      box.textContent = T("មិនមានការវាយតម្លៃសុវត្ថិភាពផ្លូវ · ផ្លូវដើរបម្រុង", "Route safety not assessed · fallback walking directions");
      box.classList.add("baseline-mode");
      return;
    }
    const isShort = (c.mode || NAV.mode) === "shortest";
    box.classList.toggle("baseline-mode", isShort);
    const detSign = c.detour_pct >= 0 ? `+${c.detour_pct}%` : `${c.detour_pct}%`;
    const avoided = c.avoided_blocked_segments || 0;
    if (isShort) {
      box.textContent = T(
        `🔴 ផ្លូវខ្លីធម្មតា (Baseline): ${fmtDist(c.shortest_distance_m)} · ផ្លូវធំគ្រោះថ្នាក់ ${Math.round(c.shortest_high_risk_m || 0)}m (មិនគេចផ្លូវគ្រោះថ្នាក់)`,
        `🔴 Shortest Baseline: ${fmtDist(c.shortest_distance_m)} · High-risk exposure ${Math.round(c.shortest_high_risk_m || 0)}m`,
      );
    } else {
      const riskTxt = T(`កាត់បន្ថយហានិភ័យ -${Math.max(0, Math.round(c.risk_reduction_pct || 0))}%`, `Risk -${Math.max(0, Math.round(c.risk_reduction_pct || 0))}%`);
      const hrTxt = (c.shortest_high_risk_m || 0) > 0
        ? T(` · ផ្លូវធំគ្រោះថ្នាក់ -${Math.max(0, Math.round(c.high_risk_reduction_pct || 0))}%`, ` · Arterial exposure -${Math.max(0, Math.round(c.high_risk_reduction_pct || 0))}%`)
        : "";
      const hzTxt = avoided > 0
        ? T(` · វាងផ្លូវស្ទះកាមេរ៉ា ${avoided} កន្លែង`, ` · Avoided ${avoided} camera blockage(s)`)
        : "";
      box.textContent = `🛡 ${riskTxt}${hrTxt} · ${T("ចម្ងាយ", "Dist")} ${detSign}${hzTxt}`;
    }
    const legSafe = $("legendSafeLabel");
    if (legSafe) {
      const modeName = (c.mode || NAV.mode) === "safest" ? "Safest" : (c.mode || NAV.mode) === "shortest" ? "Shortest" : "Safe Balanced";
      legSafe.textContent = Number.isFinite(c.detour_pct) ? `${modeName} (${detSign})` : modeName;
    }
    if ($("legendHazardRow")) {
      $("legendHazardRow").hidden = NAV.hazards.length === 0;
    }
  }

  async function refreshHazards() {
    try {
      const q = NAV.pos ? `?lat=${NAV.pos.lat}&lon=${NAV.pos.lon}` : "";
      const d = await (await fetch(`/api/nav/hazards${q}`)).json();
      if (d.ok) {
        NAV.hazards = d.hazards || [];
        updateHazardBadge();
        if (NAV.active) drawMap();
      }
    } catch {}
  }

  async function clearHazards() {
    try {
      const d = await postForm("/api/nav/hazards/clear", {});
      NAV.hazards = [];
      updateHazardBadge();
      addLogLine(T(`🧹 បានលុបឧបសគ្គលើផែនទី (${d.cleared || 0})`, `🧹 Cleared map hazards (${d.cleared || 0})`));
      if (NAV.active) await switchRouteMode($("routeMode")?.value || NAV.mode);
    } catch {}
  }

  async function switchRouteMode(newMode) {
    NAV.mode = newMode || "balanced";
    if (!NAV.active) return;
    try {
      const d = await postForm("/api/nav/mode", {
        session: SESSION,
        route_mode: NAV.mode,
        lat: NAV.pos ? NAV.pos.lat : "",
        lon: NAV.pos ? NAV.pos.lon : "",
      });
      if (!d.ok || !d.active) return;
      setRoute(d.points);
      setBaselineRoute(d.baseline_points || d.points);
      NAV.comparison = d.comparison || null;
      NAV.hazards = d.hazards || NAV.hazards;
      NAV.simAlong = 0;
      NAV.fitBoundsPending = true;
      updateHazardBadge();
      if (NAV.dest) {
        $("navDest").textContent = `🏁 ${NAV.dest.name} · ${fmtDist(d.distance_m)}`;
      }
      renderSafetySummary();
      if (d.state) {
        NAV.last = d.state;
        renderNav(d.state);
      } else {
        drawMap();
      }
    } catch (err) {
      addLogLine(`⚠ ${err.message}`);
    }
  }

  window.applyCameraDynamicReroute = (ar) => {
    if (!ar || !ar.triggered) return;
    if (ar.hazards) {
      NAV.hazards = ar.hazards;
      updateHazardBadge();
    } else if (ar.hazard) {
      NAV.hazards.push(ar.hazard);
      updateHazardBadge();
    }
    const hz = ar.hazard;
    if (hz) {
      addLogLine(
        T(
          `🚧 កាមេរ៉ា→GPS បានកត់ត្រា [${hz.name_km}] (${hz.lat.toFixed(5)}, ${hz.lon.toFixed(5)})`,
          `🚧 Camera→GPS geo-tagged [${hz.name_en}] (${hz.lat.toFixed(5)}, ${hz.lon.toFixed(5)})`,
        ),
      );
    }
    if (ar.rerouted_nav && ar.points) {
      if (ar.mode && $("routeMode")) $("routeMode").value = ar.mode;
      NAV.mode = ar.mode || NAV.mode;
      setRoute(ar.points);
      if (ar.baseline_points) setBaselineRoute(ar.baseline_points);
      NAV.comparison = ar.comparison || NAV.comparison;
      NAV.simAlong = 0;
      NAV.fitBoundsPending = true;
      if (NAV.dest && ar.distance_m != null) {
        $("navDest").textContent = `🏁 ${NAV.dest.name} · ${fmtDist(ar.distance_m)} · 🛡 ${T("ផ្លូវវាងសុវត្ថិភាព", "Safe Detour")}`;
      }
      renderSafetySummary();
      if (ar.nav_state) {
        NAV.last = ar.nav_state;
        renderNav(ar.nav_state);
      } else {
        drawMap();
      }
    } else {
      if (ar.nav_state) {
        NAV.last = ar.nav_state;
        window.navTap = null;
        renderNav(ar.nav_state);
      }
      drawMap();
    }
  };

  function clearRenderedRouteLayers() {
    NAV.safeLine?.setLatLngs?.([]);
    NAV.baseLine?.setLatLngs?.([]);
    NAV.routeOutline?.setLatLngs?.([]);
    NAV.routeArrowGroup?.clearLayers?.();
    NAV.originDot?.setStyle?.({ opacity: 0, fillOpacity: 0 });
    NAV.destinationPin?.setOpacity?.(0);
    NAV.destDot?.setStyle?.({ opacity: 0, fillOpacity: 0 });
    NAV.renderedRoute = null;
    NAV.renderedBaseline = null;
    NAV.renderedDestName = null;
    updateInlineRouteBadge();
  }

  async function startNav(c) {
    if (!c) return;
    if (!NAV.pos) await ensurePosition();
    if (!NAV.pos) return;
    hushVoice();
    startGps();
    const generation = ++interactionGeneration;
    activeRouteController?.abort();
    const routeController = new AbortController();
    activeRouteController = routeController;

    NAV.mode = $("routeMode") ? $("routeMode").value : "balanced";
    syncModeCards(NAV.mode);
    saveRecentDestination(c);
    clearInterval(NAV.timer);
    NAV.timer = null;
    window.navTap = null;
    NAV.active = false;
    NAV.awaitingConfirm = false;
    syncConfirmPromptUI();
    NAV.routeLoading = true;
    NAV.follow = false;
    NAV.pauseReason = null;
    NAV.dest = c;
    NAV.previewDest = c;
    NAV.last = null;
    NAV.points = [];
    NAV.cum = [];
    NAV.baselinePoints = [];
    NAV.comparison = null;
    clearRenderedRouteLayers();
    window.MapNavigation?.setMapNotice("");
    $("navResults").innerHTML = "";
    $("navStatus").hidden = false;
    $("navDest").textContent = `🏁 ${c.name}`;
    $("navNextText").textContent = T("កំពុងរកផ្លូវដើរ...", "Finding walking route...");
    $("navRemain").textContent = c.distance_m != null ? fmtDist(c.distance_m) : "--";
    $("navHeard").textContent = "";
    const emptyHint = $("emptyHint");
    if (emptyHint) emptyHint.style.display = "none";
    renderSafetySummary();
    renderTurnList([]);
    syncSimWalkPrompt();
    window.requestCompassPermission?.();
    // Stay in the dashboard view (Camera above + Satellite Map below inside .viewport-card) and start camera if off.
    if (typeof running !== "undefined" && !running && typeof startWebcam === "function") {
      void startWebcam();
    }
    previewCandidateOnMap(c);
    syncArHudState(null);

    let d;
    try {
      d = await postForm("/api/nav/start", {
        session: SESSION, lat: NAV.pos.lat, lon: NAV.pos.lon,
        dest_name: c.name, dest_lat: c.lat, dest_lon: c.lon,
        lang: getLangAndVoice().lang, route_mode: NAV.mode,
      }, routeController.signal);
    } catch (err) {
      if (activeRouteController === routeController) activeRouteController = null;
      if (err.name === "AbortError" || generation !== interactionGeneration) return;
      NAV.routeLoading = false;
      updateInlineRouteBadge();
      const errMsg = T("មិនអាចរកផ្លូវបានទេ។", "Could not find a route.") + " " + err.message;
      $("navNextText").textContent = errMsg;
      window.MapNavigation?.setMapNotice(errMsg);
      syncArHudState(null);
      speakAlert(errMsg, true);
      return;
    }
    if (activeRouteController === routeController) activeRouteController = null;
    if (generation !== interactionGeneration) return;
    NAV.routeLoading = false;
    NAV.previewDest = null;
    if (d.provider_error) addLogLine("⚠ " + d.provider_error);
    NAV.active = true;
    NAV.follow = false;
    NAV.hadLiveGps = !NAV.manual && Number.isFinite(NAV.accuracy) && NAV.accuracy <= 30 && (Date.now() - NAV.positionTime <= 15000);
    NAV.pauseReason = null;
    NAV.dest = c;
    NAV.last = d.initial_state ? { ...d.initial_state, steer: { ear: "none", rate_hz: 0, text: "" } } : null;
    NAV.simAlong = 0;
    NAV.lastSimT = performance.now();
    NAV.comparison = d.comparison || null;
    NAV.hazards = d.hazards || [];
    NAV.fitBoundsPending = true;
    setRoute(d.points);
    setBaselineRoute(d.baseline_points || d.points);
    updateHazardBadge();
    const initEta = d.initial_state?.eta_min || Math.max(1, Math.round((d.duration_s || d.distance_m || 60) / 60));
    $("navDest").textContent = `🏁 ${c.name} · ${fmtDist(d.distance_m)}${d.approx ? T(" · តាមទិសដៅត្រង់", " · direction only") : ""}`;
    if (d.initial_state?.instruction) {
      $("navTurnIcon").textContent = d.initial_state.next ? (ICONS[d.initial_state.next.type] || "⬆") : "⬆";
      $("navNextText").textContent = d.initial_state.instruction;
      $("navRemain").textContent = `${T("នៅសល់", "Remaining")} ${d.initial_state.remaining_text || fmtDist(d.distance_m)} · ~${initEta} ${T("នាទី", "min")}`;
    } else {
      $("navNextText").textContent = T("ផ្លូវបានបង្ហាញលើផែនទី · ដើរតាមខ្សែពណ៌ខៀវ", "Route shown on map · Follow the blue path");
      $("navRemain").textContent = `${T("នៅសល់", "Remaining")} ${fmtDist(d.distance_m)} · ~${initEta} ${T("នាទី", "min")}`;
    }
    NAV.lastTickPos = null;
    NAV.lastTickHdg = null;
    NAV.lastTickAt = 0;
    NAV.simPaused = false;
    renderSafetySummary();
    renderTurnList(d.initial_state?.upcoming);
    syncSimWalkPrompt();
    updateInlineRouteBadge();
    syncArHudState(NAV.last);
    speakAlert(d.speak, true);
    clearInterval(NAV.timer);
    NAV.timer = setInterval(navTick, 650);
    drawMap();
  }

  // ---------- guidance loop ----------
  function syncIndoorExitBanner() {
    const banner = $("indoorExitBanner");
    if (!banner) return;
    const activeIndoor = NAV.indoorFloor > 0 && !($("simWalk")?.checked);
    banner.hidden = !activeIndoor;
    if (!activeIndoor) return;
    const fl = NAV.indoorFloor;
    if ($("indoorExitTitle")) {
      $("indoorExitTitle").textContent = T(
        `🏢 អ្នកនៅជាន់ទី ${fl} — សូមចុះទៅជាន់ផ្ទាល់ដី និងចេញទៅក្រៅផ្លូវសិន`,
        `🏢 Floor ${fl} (Indoors) — Go down to Ground Floor & exit to street first`,
      );
    }
    if ($("indoorExitDesc")) {
      $("indoorExitDesc").textContent = T(
        "កាមេរ៉ាកំពុងរកឧបសគ្គ (ជញ្ជាំង សសរ មនុស្ស វត្ថុបាំងផ្លូវ) ជួយអ្នក។ ពេលចេញដល់ផ្លូវក្រៅ ការនាំផ្លូវ GPS នឹងចាប់ផ្តើមដោយស្វ័យប្រវត្តិ ឬចុចប៊ូតុងខាងក្រោម។",
        "Live camera obstacle detection (walls, pillars, people, obstructions) is active to guide you safely. Street turn-by-turn begins automatically once you exit outdoors, or tap below.",
      );
    }
  }

  function exitIndoorMode(announce = true) {
    NAV.indoorFloor = 0;
    NAV.indoorAnnounced = false;
    if ($("buildingFloor")) $("buildingFloor").value = "0";
    syncIndoorExitBanner();
    if (announce && NAV.active) {
      const msg = T("អ្នកបានចេញដល់ផ្លូវក្រៅហើយ។ ចាប់ផ្តើមនាំផ្លូវតាមផ្លូវដើរ។", "You are now outdoors on the street. Starting turn-by-turn walking guidance.");
      speakAlert(msg, true);
      void navTick();
    }
  }

  function simStep() {
    if (NAV.simPaused) { NAV.lastSimT = performance.now(); return; }
    const now = performance.now();
    const dt = Math.min(2.0, Math.max(0.1, (now - (NAV.lastSimT || now)) / 1000));
    NAV.lastSimT = now;
    if (NAV.points.length < 2) return;
    const speed = parseFloat($("simSpeed").value || "3");
    NAV.simAlong = Math.min(NAV.cum[NAV.cum.length - 1], NAV.simAlong + 1.2 * speed * dt);
    const p = pointAt(NAV.simAlong);
    NAV.pos = { lat: p.lat, lon: p.lon };
    NAV.accuracy = 5;
    NAV.simHeading = p.heading;
    showGps();
  }

  function pauseNavigation(reason, message, details = {}) {
    window.navTap = null;
    const remM = details.remaining_m ?? NAV.last?.remaining_m ?? NAV.cum[NAV.cum.length - 1] ?? 0;
    const state = { status: reason, instruction: message, gps_weak: reason === "gps_weak",
      remaining_m: remM,
      remaining_text: remM > 0 ? fmtDist(remM) : "—",
      eta_min: remM > 0 ? Math.max(1, Math.round(remM / 68)) : 0,
      next: null, steer: { ear: "none", rate_hz: 0, text: "" } };
    NAV.last = state;
    syncSimWalkPrompt();
    renderNav(state);
    $("navHeard").textContent = message;
    if (NAV.pauseReason !== reason) {
      window.recordPrototypeEvent?.("navigation_paused", { reason });
      if (!NAV.voiceMuted) speakAlert(message, false, { queue: true });
    }
    NAV.pauseReason = reason;
  }

  async function navTick() {
    if (!NAV.active || NAV.busy) return;
    const generation = interactionGeneration;
    const sim = $("simWalk").checked;
    if (sim) simStep();
    if (!NAV.pos) return;
    // If the walker is starting indoors on an upper floor (e.g. 2nd/3rd floor), guide them to ground floor & street first
    // while keeping live camera obstacle detection active! Auto-transition once a strong outdoor GPS lock (<=15m) arrives.
    if (!sim && NAV.indoorFloor > 0) {
      const strongOutdoorGps = !NAV.manual && Number.isFinite(NAV.accuracy) && NAV.accuracy <= 15 && (Date.now() - NAV.positionTime <= 10000);
      if (strongOutdoorGps && NAV.hadLiveGps) {
        exitIndoorMode(true);
      } else {
        syncIndoorExitBanner();
        const fl = NAV.indoorFloor;
        const msg = T(
          `អ្នកនៅជាន់ទី ${fl} ក្នុងអគារ។ សូមចុះតាមជណ្តើរ ឬជណ្តើរយន្តទៅជាន់ផ្ទាល់ដី និងចេញទៅផ្លូវក្រៅសិន (កាមេរ៉ាកំពុងរកឧបសគ្គ)។`,
          `You are on Floor ${fl} indoors. Take stairs or elevator to Ground Floor and exit to the street first (camera obstacle AI is active).`,
        );
        window.navTap = null;
        $("navTurnIcon").textContent = "🏢";
        $("navNextText").textContent = msg;
        if (!NAV.indoorAnnounced) {
          NAV.indoorAnnounced = true;
          if (!NAV.voiceMuted) speakAlert(msg, true);
        }
        return;
      }
    }
    if (!sim && (NAV.manual || !Number.isFinite(NAV.accuracy) || NAV.accuracy > 30 || Date.now() - NAV.positionTime > 15000)) {
      // On desktop/PC browsers (no physical GPS chip) that never had a <=30m GPS fix, keep the Google-Maps
      // route overview and initial turn direction displayed cleanly without showing a weak-GPS warning.
      if (window.EdgeRuntimeProfile?.mobile === false && !NAV.hadLiveGps && NAV.points.length >= 2) {
        window.navTap = null;
        syncSimWalkPrompt();
        return;
      }
      pauseNavigation("gps_weak", T(
        "ផ្លូវបានបង្ហាញលើផែនទី · រង់ចាំ GPS ច្បាស់ (≤30m) ឬចុច សាកល្បងដើរ ខាងក្រោម។",
        "Route shown on map · Waiting for accurate GPS (≤30 m) or tap Simulate walk below.",
      ));
      return;
    }
    if (!sim) NAV.hadLiveGps = true;
    const heading = sim ? NAV.simHeading : (NAV.compass ?? NAV.gpsHeading);
    const nowMs = Date.now();
    // Skip redundant network/worker updates when stationary (keeps 2.5 s heartbeat; always ticks in simWalk)
    if (!sim && NAV.lastTickPos && !NAV.pauseReason && (nowMs - NAV.lastTickAt) < 2500) {
      const movedM = hav(NAV.lastTickPos, NAV.pos);
      const hdgDiff = (heading != null && NAV.lastTickHdg != null)
        ? Math.abs(((heading - NAV.lastTickHdg + 540) % 360) - 180)
        : 999;
      if (movedM < 1.2 && hdgDiff < 6) return;
    }
    NAV.busy = true;
    try {
      NAV.lastTickPos = { lat: NAV.pos.lat, lon: NAV.pos.lon };
      NAV.lastTickHdg = heading;
      NAV.lastTickAt = nowMs;
      const d = await postForm("/api/nav/update", {
        session: SESSION, lat: NAV.pos.lat, lon: NAV.pos.lon,
        heading: heading == null ? "" : heading,
        accuracy: sim ? 5 : (NAV.accuracy ?? ""),
      });
      if (!NAV.active || generation !== interactionGeneration) return;
      if (!d.ok) { if (d.status === "idle") finishNav(false); return; }
      if (d.points) {
        setRoute(d.points);
        if (d.baseline_points) setBaselineRoute(d.baseline_points);
        NAV.simAlong = 0;
        NAV.fitBoundsPending = true;
      }
      if (d.comparison) {
        NAV.comparison = d.comparison;
        renderSafetySummary();
      }
      if (d.hazards) {
        NAV.hazards = d.hazards;
        updateHazardBadge();
      }
      if (d.provider_error) addLogLine("⚠ " + d.provider_error);
      if (d.status === "gps_weak" || d.status === "route_unavailable") {
        pauseNavigation(d.status, d.instruction, d);
        return;
      }
      if (NAV.pauseReason) window.recordPrototypeEvent?.("navigation_resumed");
      NAV.pauseReason = null;
      NAV.last = d;
      syncSimWalkPrompt();
      renderNav(d);
      window.navTap = d.steer && d.steer.ear !== "none" ? { ear: d.steer.ear, rate_hz: d.steer.rate_hz, freq_hz: 900 } : null;
      if (window.navTap) window.wakeEarTaps?.();
      if (d.steer && d.steer.aligned && typeof window.playAlignedChime === "function") {
        window.playAlignedChime();
      }
      if (d.speak && !NAV.voiceMuted) speakAlert(d.speak, d.status === "arrived" || d.status === "rerouted", { queue: true });
      if (d.status === "arrived") finishNav(true);
    } catch (err) {
      if (NAV.active && generation === interactionGeneration) {
        pauseNavigation("service_unavailable", T("ការណែនាំផ្លូវដាច់។ សូមរង់ចាំការតភ្ជាប់។", "Navigation connection lost. Walking directions paused; retrying."));
      }
    } finally {
      NAV.busy = false;
    }
  }

  const ICONS = { left: "⬅", right: "➡", slight_left: "↖", slight_right: "↗", sharp_left: "↙", sharp_right: "↘", uturn: "↩", roundabout: "⟳", straight: "⬆" };
  function renderNav(d) {
    window.announceWalkingGuidance?.(d.instruction);
    $("navTurnIcon").textContent = d.status === "arrived" ? "🏁" : ["off_route", "gps_weak", "route_unavailable", "service_unavailable"].includes(d.status) ? "⚠" : d.next ? (ICONS[d.next.type] || "⬆") : "⬆";
    $("navNextText").textContent = d.instruction || "";
    $("navRemain").textContent = d.status === "arrived"
      ? T("បានមកដល់ទិសដៅ", "Arrived")
      : `${T("នៅសល់", "Remaining")} ${d.remaining_text} · ~${d.eta_min} ${T("នាទី", "min")}${d.gps_weak ? T(" · GPS ខ្សោយ", " · weak GPS") : ""}`;
    const pill = $("navSteerPill");
    if (pill) {
      if (d.status !== "arrived" && d.steer && d.steer.text) {
        pill.hidden = false;
        pill.textContent = `🧭 ${d.steer.text}`;
        pill.className = "nav-steer-pill" + (d.steer.ear === "left" ? " steer-left" : d.steer.ear === "right" ? " steer-right" : "");
      } else {
        pill.hidden = true;
      }
    }
    renderTurnList(d.upcoming);
    syncArHudState(d);
    updateInlineRouteBadge();
    drawMap();
  }

  function renderDestinationMap(state) {
    window.MapNavigation?.render(state || NAV.last || {}, {
      destination: NAV.dest?.name,
      distance: NAV.cum[NAV.cum.length - 1] || (NAV.routeLoading ? NAV.dest?.distance_m : 0) || 0,
      lang: getLangAndVoice().lang, simulation: Boolean($("simWalk")?.checked),
      safetyAssessed: NAV.comparison?.safety_assessed, voiceMuted: NAV.voiceMuted,
      follow: NAV.follow, mapStyle: NAV.mapStyle,
      routeLoading: NAV.routeLoading,
      hasRoute: NAV.points.length >= 2 && Boolean(NAV.dest),
    });
  }

  function setDestinationMapStyle(style) {
    const map = ensureLeafletMap();
    if (!map) return;
    NAV.mapStyle = style;
    for (const layer of [NAV.streetLayer, NAV.satelliteLayer, NAV.satelliteLabels]) {
      if (layer && map.hasLayer?.(layer)) map.removeLayer(layer);
    }
    window.MapNavigation?.setMapNotice("");
    if (style === "satellite") {
      if (!NAV.satelliteLayer) {
        NAV.satelliteLayer = window.L.tileLayer("https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
          maxZoom: 20, maxNativeZoom: 19,
          attribution: 'Imagery © <a href="https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9">Esri</a>, Vantor, Earthstar Geographics, GIS User Community',
        });
        NAV.satelliteLayer.on("tileerror", () => {
          if (NAV.mapStyle !== "satellite" || ++NAV.satelliteErrors < 3) return;
          setDestinationMapStyle("street");
          window.MapNavigation?.setMapNotice(T("ផែនទីផ្កាយរណបមិនអាចប្រើបាន · បង្ហាញផែនទីផ្លូវ", "Satellite unavailable · showing street map"));
          renderDestinationMap();
        });
        NAV.satelliteLabels = window.L.tileLayer("https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}", { maxZoom: 20, maxNativeZoom: 19, opacity: .9 });
      }
      NAV.satelliteErrors = 0;
      NAV.satelliteLayer.addTo(map);
      NAV.satelliteLabels.addTo(map);
    } else NAV.streetLayer.addTo(map);
    renderDestinationMap();
    const styleBtn = $("btnInlineMapStyle");
    if (styleBtn) styleBtn.textContent = style === "satellite" ? "🛰 Satellite" : "🗺 Street";
  }

  function enterDestinationMap(options = {}) {
    if (!window.MapNavigation) return;
    const alreadyOpen = NAV.mapNavMode;
    NAV.mapNavMode = true;
    $("navStatus").hidden = false;
    if (!alreadyOpen) {
      NAV.follow = false;
      NAV.fitBoundsPending = true;
      window.MapNavigation.open();
      window.ARView?.setSplitMode(true);
    }
    window.ARView?.setEnabled(true);
    if ($("arCarpetOn")) $("arCarpetOn").checked = true;
    const aiOn = window.getObstacleAiEnabled?.() !== false;
    window.MapNavigation.setAiState(aiOn);
    window.MapNavigation.cameraState(typeof running !== "undefined" && running ? aiOn ? "running" : "camera-only" : "stopped");
    if (options.startCamera && typeof running !== "undefined" && !running && typeof startWebcam === "function") void startWebcam();
    if (!alreadyOpen) setDestinationMapStyle(NAV.mapStyle || "street");
    renderDestinationMap();
    requestAnimationFrame(() => {
      NAV.lmap?.invalidateSize({ pan: false });
      if (NAV.lmap && NAV.points.length < 2) NAV.lmap.setView(NAV.pos ? [NAV.pos.lat, NAV.pos.lon] : [11.5564, 104.9282], NAV.pos ? 17 : 12);
      drawMap();
    });
  }
  window.openWalkingView = enterDestinationMap;

  function leaveDestinationMap() {
    if (!NAV.mapNavMode) return;
    NAV.mapNavMode = false;
    window.MapNavigation?.close();
    window.ARView?.setSplitMode(false);
    if (!NAV.active && NAV.points.length < 2) $("navStatus").hidden = true;
    setDestinationMapStyle("street");
    NAV.fitBoundsPending = true;
    requestAnimationFrame(() => { NAV.lmap?.invalidateSize({ pan: false }); drawMap(); });
  }

  function showRouteOverview() {
    if (!NAV.lmap) return;
    NAV.follow = false;
    NAV.fitBoundsPending = true;
    drawMap();
    renderDestinationMap();
    const styleBtn = $("btnInlineMapStyle");
    if (styleBtn) styleBtn.textContent = NAV.mapStyle === "satellite" ? "🛰 Satellite" : "🗺 Street";
  }

  function ensureLeafletMap() {
    const el = $("leafletMap");
    if (!el || typeof window.L === "undefined") return null;
    el.hidden = false;
    const cv = $("navMap");
    if (cv) cv.style.display = "none";
    if (!NAV.lmap) {
      NAV.lmap = window.L.map(el, { zoomControl: false, attributionControl: true });
      NAV.streetLayer = window.L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 20, maxNativeZoom: 19,
        attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      });
      if (NAV.mapStyle === "satellite") {
        NAV.satelliteLayer = window.L.tileLayer("https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
          maxZoom: 20, maxNativeZoom: 19,
          attribution: 'Imagery © <a href="https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9">Esri</a>',
        });
        NAV.satelliteLayer.on?.("tileerror", () => {
          if (NAV.mapStyle !== "satellite" || ++NAV.satelliteErrors < 3) return;
          setDestinationMapStyle("street");
        });
        NAV.satelliteLabels = window.L.tileLayer("https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}", {
          maxZoom: 20, maxNativeZoom: 19, opacity: 0.92,
        });
        NAV.satelliteErrors = 0;
        NAV.satelliteLayer.addTo(NAV.lmap);
        NAV.satelliteLabels.addTo(NAV.lmap);
      } else {
        NAV.streetLayer.addTo(NAV.lmap);
      }
      NAV.lmap.on?.("dragstart zoomstart", event => {
        if (event.type === "zoomstart") return;
        NAV.follow = false;
        renderDestinationMap();
      });
      NAV.hzGroup = window.L.layerGroup().addTo(NAV.lmap);
      // Resize only when the map container changes, rather than on every GPS tick.
      if (typeof ResizeObserver !== "undefined") {
        NAV.mapResizeObserver = new ResizeObserver(() => NAV.lmap.invalidateSize({ pan: false }));
        NAV.mapResizeObserver.observe(el);
      }
    }
    return NAV.lmap;
  }

  function drawWalkerOnLeaflet(map) {
    if (!map || !NAV.pos || typeof window.L === "undefined") return;
    if (NAV.mapNavMode && NAV.last?.status === "gps_weak") return;
    const L = window.L;
    const sim = $("simWalk")?.checked;
    const h = sim
      ? (NAV.simHeading ?? 0)
      : (NAV.compass ?? (NAV.last && NAV.last.heading != null ? NAV.last.heading : 0));

    // 1) AMAP-style translucent blue 62-deg camera view-cone fan radiating ahead of walker
    const coneMeters = 36;
    const fanPts = [[NAV.pos.lat, NAV.pos.lon]];
    const kLon = 111320 * Math.max(0.2, Math.cos(rad(NAV.pos.lat)));
    for (let a = -31; a <= 31; a += 7.75) {
      const ang = rad(h + a);
      fanPts.push([
        NAV.pos.lat + (coneMeters * Math.cos(ang)) / 111320,
        NAV.pos.lon + (coneMeters * Math.sin(ang)) / kLon,
      ]);
    }
    if (!NAV.walkerCone) {
      NAV.walkerCone = L.polygon(fanPts, {
        stroke: false,
        fillColor: "#2563eb",
        fillOpacity: 0.24,
        interactive: false,
      }).addTo(map);
    } else {
      NAV.walkerCone.setLatLngs(fanPts);
    }

    // 2) AMAP-style white-ringed circular puck with rotatable blue navigation arrow inside
    const iconHtml = `
      <div style="width:30px;height:30px;border-radius:50%;background:#ffffff;box-shadow:0 2px 8px rgba(15,23,42,0.38);display:flex;align-items:center;justify-content:center;">
        <svg width="18" height="18" viewBox="0 0 24 24" style="transform:rotate(${Math.round(h)}deg);transition:transform 0.15s linear;">
          <path d="M12 2L20 20L12 15.8L4 20L12 2Z" fill="#1d4ed8"/>
        </svg>
      </div>`;
    if (!NAV.walkerDot) {
      const divIcon = L.divIcon({
        html: iconHtml,
        className: "amap-walker-puck",
        iconSize: [30, 30],
        iconAnchor: [15, 15],
      });
      NAV.walkerDot = L.marker([NAV.pos.lat, NAV.pos.lon], { icon: divIcon, zIndexOffset: 500 }).addTo(map);
    } else {
      NAV.walkerDot.setLatLng([NAV.pos.lat, NAV.pos.lon]);
      const arrow = NAV.walkerDot.getElement()?.querySelector("svg");
      if (arrow) arrow.style.transform = `rotate(${Math.round(h)}deg)`;
    }
  }

  function drawLeafletMap() {
    const map = ensureLeafletMap();
    if (!map || NAV.points.length < 2) return false;
    const L = window.L;

    const baseline = NAV.baselinePoints.length >= 2 ? NAV.baselinePoints : NAV.points;
    const baseChanged = NAV.renderedBaseline !== baseline;
    const routeChanged = NAV.renderedRoute !== NAV.points;
    if (baseChanged) NAV.baseLatLngs = baseline.map((p) => [p.lat, p.lon]);
    if (routeChanged) NAV.safeLatLngs = NAV.points.map((p) => [p.lat, p.lon]);
    const baseLatLngs = NAV.baseLatLngs;
    const safeLatLngs = NAV.safeLatLngs;

    if (!NAV.baseLine) {
      NAV.baseLine = L.polyline(baseLatLngs, { color: "#ef4444", weight: 3.5, opacity: 0.75, dashArray: "7, 7" }).addTo(map);
    } else if (baseChanged) {
      NAV.baseLine.setLatLngs(baseLatLngs);
    }

    const isShortMode = NAV.mode === "shortest";
    const richMap = typeof map.createPane === "function";
    const mainColor = isShortMode ? "#ef4444" : "#059669";
    const mainWeight = 7;
    if (richMap && !NAV.routeOutline) {
      if (!map.getPane("navigationOutline")) map.createPane("navigationOutline").style.zIndex = 390;
      NAV.routeOutline = L.polyline(safeLatLngs, {
        pane: "navigationOutline", color: "#064e3b", weight: 11, opacity: 0.92,
        lineCap: "round", lineJoin: "round", interactive: false,
      }).addTo(map);
    }
    if (NAV.routeOutline) {
      NAV.routeOutline.setStyle({ opacity: 0.92, color: isShortMode ? "#7f1d1d" : "#064e3b" });
      if (routeChanged) NAV.routeOutline.setLatLngs(safeLatLngs);
    }
    NAV.baseLine.setStyle?.({
      color: "#ef4444",
      weight: 4,
      opacity: (!isShortMode && NAV.comparison?.routes_differ !== false) ? 0.88 : 0,
      dashArray: "9, 7",
    });
    if (!NAV.safeLine) {
      NAV.safeLine = L.polyline(safeLatLngs, {
        color: mainColor, weight: mainWeight, opacity: 0.98, lineCap: "round", lineJoin: "round",
      }).addTo(map);
    } else {
      if (NAV.renderedColor !== mainColor || NAV.renderedWeight !== mainWeight) {
        NAV.safeLine.setStyle({ color: mainColor, weight: mainWeight });
      }
      if (routeChanged) NAV.safeLine.setLatLngs(safeLatLngs);
    }
    NAV.renderedColor = mainColor;
    NAV.renderedWeight = mainWeight;
    NAV.renderedBaseline = baseline;
    NAV.renderedRoute = NAV.points;

    const origPt = NAV.points[0];
    if (richMap) {
      if (!NAV.originDot) {
        NAV.originDot = L.circleMarker([origPt.lat, origPt.lon], {
          radius: 6, color: "#174ea6", weight: 3, fillColor: "#ffffff", fillOpacity: 1, interactive: false,
        }).addTo(map);
      } else {
        if (routeChanged) NAV.originDot.setLatLng([origPt.lat, origPt.lon]);
        NAV.originDot.setStyle?.({ opacity: 1, fillOpacity: 1 });
      }
    }

    const destPt = NAV.points[NAV.points.length - 1];
    if (!NAV.destDot) {
      NAV.destDot = L.circleMarker([destPt.lat, destPt.lon], {
        radius: 7, color: "#ffffff", weight: 2, fillColor: "#ef4444", fillOpacity: 1,
      }).addTo(map);
    } else if (routeChanged) {
      NAV.destDot.setLatLng([destPt.lat, destPt.lon]);
    }
    const destLabel = NAV.dest?.name || "";
    if (richMap && !NAV.destinationPin) {
      NAV.destinationPin = L.marker([destPt.lat, destPt.lon], {
        icon: L.divIcon({
          className: "navigation-destination-pin", iconSize: [36, 46], iconAnchor: [18, 44],
          html: destinationPinHtml(destLabel),
        }),
        interactive: false, zIndexOffset: 450,
      }).addTo(map);
      NAV.renderedDestName = destLabel;
    }
    if (NAV.destinationPin) {
      if (routeChanged) NAV.destinationPin.setLatLng([destPt.lat, destPt.lon]);
      if (NAV.renderedDestName !== destLabel) {
        NAV.destinationPin.setIcon?.(L.divIcon({
          className: "navigation-destination-pin", iconSize: [36, 46], iconAnchor: [18, 44],
          html: destinationPinHtml(destLabel),
        }));
        NAV.renderedDestName = destLabel;
      }
      NAV.destinationPin.setOpacity(1);
    }
    NAV.destDot.setStyle?.({ opacity: richMap ? 0 : 1, fillOpacity: richMap ? 0 : 1 });
    if (richMap && !NAV.routeArrowGroup) NAV.routeArrowGroup = L.layerGroup().addTo(map);
    if (NAV.routeArrowGroup && routeChanged) {
      NAV.routeArrowGroup.clearLayers();
      const total = NAV.cum[NAV.cum.length - 1];
      const spacing = Math.max(65, total / 20);
      for (let along = 30; along < total - 18; along += spacing) {
        const p = pointAt(along);
        L.marker([p.lat, p.lon], { interactive: false, zIndexOffset: 300,
          icon: L.divIcon({ className: "navigation-route-arrow", iconSize: [20, 24], iconAnchor: [10, 12],
            html: `<svg width="20" height="24" viewBox="0 0 22 26" style="transform:rotate(${Math.round(p.heading)}deg)" aria-hidden="true"><path d="M11 2 21 20 11 16 1 20Z" fill="white"/></svg>` }),
        }).addTo(NAV.routeArrowGroup);
      }
    }

    const hazardKey = JSON.stringify(NAV.hazards);
    if (NAV.hzGroup && NAV.renderedHazards !== hazardKey) {
      NAV.renderedHazards = hazardKey;
      NAV.hzGroup.clearLayers();
      if ($("legendHazardRow")) $("legendHazardRow").hidden = NAV.hazards.length === 0;
      for (const hz of NAV.hazards) {
        let marker;
        if (richMap && hz.blocked) {
          marker = L.marker([hz.lat, hz.lon], {
            zIndexOffset: 480,
            icon: L.divIcon({
              className: "hazard-x-pin",
              iconSize: [24, 38],
              iconAnchor: [12, 12],
              html: `<div class="hazard-x-badge"><span class="hazard-x-mark">✕</span><span class="hazard-x-label">${esc(isKm() ? (hz.name_km || "ផ្លូវស្ទះ") : "Geo-tagged Blockage")}</span></div>`,
            }),
          });
        } else {
          marker = L.circleMarker([hz.lat, hz.lon], {
            radius: 7,
            color: "#ffffff",
            weight: 1.8,
            fillColor: hz.blocked ? "#dc2626" : "#eab308",
            fillOpacity: 0.95,
          });
        }
        marker.bindPopup(
          `<strong>⚠ ${esc(hz.name_km || hz.label)} (${esc(hz.name_en || hz.label)})</strong><br/>`
          + `Severity: ${hz.effective_severity ?? hz.severity} · ${hz.blocked ? "BLOCKED" : "CAUTION"}`,
        );
        marker.addTo(NAV.hzGroup);
      }
    }

    drawWalkerOnLeaflet(map);

    if (NAV.fitBoundsPending) {
      NAV.fitBoundsPending = false;
      const allPts = safeLatLngs.concat(baseLatLngs);
      if (NAV.pos) allPts.push([NAV.pos.lat, NAV.pos.lon]);
      try {
        map.fitBounds?.(L.latLngBounds(allPts), { padding: [34, 34], maxZoom: 18 });
      } catch {}
    } else if (NAV.active && NAV.follow && NAV.pos && !["gps_weak", "route_unavailable", "service_unavailable"].includes(NAV.last?.status)) {
      map.setView?.([NAV.pos.lat, NAV.pos.lon], Math.max(map.getZoom?.() || 17, 17), { animate: false });
    }
    return true;
  }

  function drawMap() {
    if (NAV.points.length < 2) return;
    if (drawLeafletMap()) return;
    if (NAV.mapNavMode) {
      window.MapNavigation?.setMapNotice(T("មិនអាចបង្ហាញផែនទីផ្ទៃខាងក្រោយ · បង្ហាញផ្លូវ", "Map background unavailable · showing route preview"));
      renderDestinationMap();
    }

    const cv = $("navMap");
    if (!cv) return;
    cv.style.display = "block";
    const W = (cv.width = cv.clientWidth || 320), H = (cv.height = NAV.mapNavMode ? window.innerHeight : 185), g = cv.getContext("2d");
    g.fillStyle = "#0b0e16";
    g.fillRect(0, 0, W, H);
    let all = NAV.points.concat(NAV.baselinePoints || []);
    if (NAV.pos) all = all.concat([NAV.pos]);
    if (NAV.hazards.length) all = all.concat(NAV.hazards);
    const lats = all.map((p) => p.lat), lons = all.map((p) => p.lon);
    const minLat = Math.min(...lats), maxLat = Math.max(...lats), minLon = Math.min(...lons), maxLon = Math.max(...lons);
    const kx = Math.cos(rad((minLat + maxLat) / 2));
    const spanX = Math.max(1e-6, (maxLon - minLon) * kx), spanY = Math.max(1e-6, maxLat - minLat);
    const pad = 16, s = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanY);
    const ox = (W - spanX * s) / 2, oy = (H - spanY * s) / 2;
    const P = (p) => [ox + (p.lon - minLon) * kx * s, H - (oy + (p.lat - minLat) * s)];

    if (NAV.baselinePoints.length >= 2) {
      g.save();
      g.strokeStyle = "rgba(239, 68, 68, 0.8)";
      g.lineWidth = 2.5;
      g.setLineDash([6, 5]);
      g.beginPath();
      NAV.baselinePoints.forEach((p, i) => { const [x, y] = P(p); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
      g.restore();
    }

    g.strokeStyle = NAV.mode === "shortest" ? "#ef4444" : "#3b82f6";
    g.lineWidth = 3.5;
    g.lineJoin = "round";
    g.beginPath();
    NAV.points.forEach((p, i) => { const [x, y] = P(p); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();

    for (const hz of NAV.hazards) {
      const [hx, hy] = P(hz);
      g.fillStyle = "#f97316";
      g.beginPath(); g.arc(hx, hy, 5.5, 0, Math.PI * 2); g.fill();
      g.strokeStyle = "#ffffff"; g.lineWidth = 1.5; g.stroke();
    }

    const [dx, dy] = P(NAV.points[NAV.points.length - 1]);
    g.fillStyle = "#ef4444";
    g.beginPath(); g.arc(dx, dy, 6, 0, Math.PI * 2); g.fill();

    if (NAV.pos) {
      const [ux, uy] = P(NAV.pos);
      const h = NAV.last && NAV.last.heading != null ? NAV.last.heading : null;
      if (h != null) {
        g.strokeStyle = "#38bdf8"; g.lineWidth = 2;
        g.beginPath(); g.moveTo(ux, uy); g.lineTo(ux + 16 * Math.sin(rad(h)), uy - 16 * Math.cos(rad(h))); g.stroke();
      }
      g.fillStyle = "#38bdf8";
      g.beginPath(); g.arc(ux, uy, 6, 0, Math.PI * 2); g.fill();
    }
  }

  function finishNav(arrived) {
    NAV.active = false;
    NAV.routeLoading = false;
    activeRouteController?.abort();
    activeRouteController = null;
    clearInterval(NAV.timer);
    NAV.timer = null;
    window.navTap = null;
    if (window.ARView) window.ARView.setNavState(null);
    if (arrived) {
      syncSimWalkPrompt();
      $("navTurnIcon").textContent = "🏁";
      $("navRemain").textContent = T("បានមកដល់ទិសដៅ", "Arrived");
      syncArHudState({ status: "arrived" });
    } else {
      NAV.dest = null;
      NAV.previewDest = null;
      NAV.points = [];
      NAV.cum = [];
      NAV.baselinePoints = [];
      clearRenderedRouteLayers();
      syncSimWalkPrompt();
      leaveDestinationMap();
      $("navStatus").hidden = !(window.ARView && window.ARView.isSplitMode());
      syncArHudState(null);
    }
  }

  async function stopNav(options = {}) {
    interactionGeneration++;
    finishNav(false);
    if (!options.silent) speakAlert(T("បានឈប់នាំផ្លូវ។", "Navigation stopped."), true);
    try { await postForm("/api/nav/stop", { session: SESSION }); } catch {}
  }

  function repeatNav() {
    if (NAV.last && NAV.last.instruction) speakAlert(NAV.last.instruction, true);
  }

  async function loadProvider() {
    try {
      const d = await (await fetch("/api/nav/provider")).json();
      const baseName = d.provider === "google" ? "Google Places" : "OpenStreetMap";
      $("navProvider").textContent = `Maps: ${baseName} + Safe A* Graph Router · ≤ 3 km`;
      refreshHazards();
    } catch {}
  }

  // ---------- wiring ----------
  window.MapNavigation?.configure({
    exit: () => stopNav(), dashboard: leaveDestinationMap, overview: showRouteOverview,
    recenter: () => { NAV.follow = true; drawMap(); renderDestinationMap(); },
    layers: () => setDestinationMapStyle(NAV.mapStyle === "satellite" ? "street" : "satellite"),
    voice: () => { NAV.voiceMuted = !NAV.voiceMuted; renderDestinationMap(); },
    repeat: repeatNav,
    ai: () => window.setObstacleAiEnabled?.(window.getObstacleAiEnabled?.() === false),
    destination: () => { leaveDestinationMap(); $("navQuery")?.focus({ preventScroll: false }); },
    camera: () => { if (typeof running !== "undefined" && running) stopMedia(); else if (typeof startWebcam === "function") void startWebcam(); },
    flipCamera: () => { if (typeof flipCamera === "function") void flipCamera(); },
    stopAll: () => $("btnStopAll")?.click(),
  });
  if ($("btnResumeMap")) {
    $("btnResumeMap").onclick = () => {
      NAV.follow = false;
      NAV.fitBoundsPending = true;
      drawMap();
      $("viewportMapWrap")?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    };
  }
  if ($("btnInlineMapStyle")) {
    $("btnInlineMapStyle").onclick = () => setDestinationMapStyle(NAV.mapStyle === "satellite" ? "street" : "satellite");
  }
  if ($("btnInlineFitRoute")) {
    $("btnInlineFitRoute").onclick = () => {
      if (NAV.points.length >= 2) {
        showRouteOverview();
      } else if (NAV.previewDest) {
        previewCandidateOnMap(NAV.previewDest);
      }
    };
  }
  if ($("btnInlineMyLoc")) {
    $("btnInlineMyLoc").onclick = () => {
      void (async () => {
        const p = await ensurePosition();
        if (p && NAV.lmap) {
          NAV.follow = NAV.active && NAV.points.length >= 2;
          NAV.lmap.setView?.([p.lat, p.lon], 17);
          drawWalkerOnLeaflet(NAV.lmap);
          renderDestinationMap();
        }
      })();
    };
  }
  if ($("btnStartSimWalk")) {
    $("btnStartSimWalk").onclick = () => {
      if ($("simWalk")) $("simWalk").checked = true;
      NAV.pauseReason = null;
      $("navHeard").textContent = "";
      syncSimWalkPrompt();
      void navTick();
    };
  }
  if ($("simWalk")) {
    $("simWalk").addEventListener("change", () => {
      syncSimWalkPrompt();
      if (NAV.active && $("simWalk").checked) {
        NAV.pauseReason = null;
        $("navHeard").textContent = "";
        void navTick();
      }
    });
  }
  try { sessionStorage.removeItem("edge-nav-view"); } catch {}
  // Initialize the embedded satellite map directly underneath the camera preview (no GPS prompt on load).
  const initialMap = ensureLeafletMap();
  if (initialMap && typeof initialMap.setView === "function") {
    try { initialMap.setView([11.5682, 104.8907], 15); } catch {}
  }
  // Hold-to-speak (pointerdown -> listen, pointerup -> finish & transcribe) + click/Alt+M fallback for screen readers
  let micHoldStartedAt = 0;
  const micBtn = $("btnMic");
  if (micBtn) {
    micBtn.addEventListener?.("pointerdown", (e) => {
      if (e.button != null && e.button !== 0) return;
      ensureAudio();
      navigator.vibrate?.(25);
      micHoldStartedAt = performance.now();
      if (!activeMicStop && !activeRecognition) {
        void listenOnce(handleUtterance);
      }
    });
    const releaseMic = () => {
      if (!micHoldStartedAt) return;
      const heldMs = performance.now() - micHoldStartedAt;
      micHoldStartedAt = 0;
      if (heldMs >= 320) {
        navigator.vibrate?.(15);
        if (activeMicStop) activeMicStop(true);
        else if (activeRecognition) { try { activeRecognition.stop(); } catch {} }
      }
    };
    micBtn.addEventListener?.("pointerup", releaseMic);
    micBtn.addEventListener?.("pointercancel", releaseMic);
    micBtn.onclick = () => {
      // Ignore synthetic click immediately after a hold-to-speak gesture
      if (micHoldStartedAt && (performance.now() - micHoldStartedAt) < 150) return;
      ensureAudio();
      listenOnce(handleUtterance);
    };
  }
  $("btnNavSearch").onclick = () => { ensureAudio(); NAV.awaitingConfirm = false; searchPlace($("navQuery").value); };
  $("navQuery").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { ensureAudio(); NAV.awaitingConfirm = false; searchPlace(e.target.value); }
  });
  $("btnNavStop").onclick = stopNav;
  if ($("btnArStopNav")) $("btnArStopNav").onclick = stopNav;
  $("btnNavRepeat").onclick = repeatNav;
  $("btnSetLoc").onclick = setLocationManually;
  if ($("btnRuppPreset")) $("btnRuppPreset").onclick = setRuppPreset;
  if ($("btnClearHazards")) $("btnClearHazards").onclick = clearHazards;
  if ($("routeMode")) $("routeMode").onchange = (e) => { syncModeCards(e.target.value); switchRouteMode(e.target.value); };
  if ($("routeModeCards")) {
    $("routeModeCards").addEventListener("click", (e) => {
      const btn = e.target?.closest?.("[data-mode]");
      if (!btn) return;
      const mode = btn.dataset.mode;
      if ($("routeMode")) $("routeMode").value = mode;
      syncModeCards(mode);
      switchRouteMode(mode);
    });
  }
  if ($("btnClearSearch")) {
    $("btnClearSearch").onclick = () => {
      if ($("navQuery")) { $("navQuery").value = ""; $("navQuery").focus(); }
      if ($("navResults")) $("navResults").innerHTML = "";
      if ($("navHeard")) $("navHeard").textContent = "";
    };
  }
  if ($("btnSimPause")) {
    $("btnSimPause").onclick = () => {
      NAV.simPaused = !NAV.simPaused;
      $("btnSimPause").textContent = NAV.simPaused ? T("▶ បន្ត", "▶ Resume") : T("⏸ ផ្អាក", "⏸ Pause");
    };
  }
  function setViewMode(mode) {
    NAV.viewMode = mode;
    document.querySelectorAll?.("#viewSwitcher [data-view]")?.forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.view === mode));
    });
    if (mode === "split") {
      enterDestinationMap();
    } else if (mode === "ar") {
      leaveDestinationMap();
      window.ARView?.setSplitMode(true);
    } else {
      leaveDestinationMap();
      window.ARView?.setSplitMode(false);
    }
  }
  if ($("viewSwitcher")) {
    $("viewSwitcher").addEventListener("click", (e) => {
      const btn = e.target?.closest?.("[data-view]");
      if (!btn) return;
      ensureAudio();
      setViewMode(btn.dataset.view);
    });
  }
  if ($("buildingFloor")) {
    $("buildingFloor").onchange = (e) => {
      NAV.indoorFloor = parseInt(e.target.value || "0", 10) || 0;
      NAV.indoorAnnounced = false;
      syncIndoorExitBanner();
      if (NAV.active && NAV.indoorFloor > 0) void navTick();
    };
  }
  if ($("btnConfirmYes")) {
    $("btnConfirmYes").onclick = () => {
      ensureAudio();
      if (NAV.awaitingConfirm && NAV.candidates[NAV.idx]) {
        handleConfirm("yes");
      }
    };
  }
  if ($("btnConfirmNo")) {
    $("btnConfirmNo").onclick = () => {
      ensureAudio();
      if (NAV.awaitingConfirm) {
        handleConfirm("no");
      }
    };
  }
  if ($("btnReachedStreet")) {
    $("btnReachedStreet").onclick = () => exitIndoorMode(true);
  }
  renderQuickDestinations();
  renderHazardList();
  syncIndoorExitBanner();
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (e.altKey && e.key.toLowerCase() === "m" && !["INPUT", "SELECT", "TEXTAREA"].includes(tag)) {
      e.preventDefault();
      $("btnMic").click();
    }
  });

  loadProvider();
})();
