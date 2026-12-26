"use strict";

(() => {
  const textButton = document.getElementById("btnLargeText");
  function setLargeText(enabled) {
    document.documentElement.classList.toggle("large-text", enabled);
    textButton.setAttribute("aria-pressed", String(enabled));
    try { localStorage.setItem("edge-nav-large-text", String(enabled)); } catch {}
  }
  try { setLargeText(localStorage.getItem("edge-nav-large-text") === "true"); } catch {}
  textButton.onclick = () => setLargeText(textButton.getAttribute("aria-pressed") !== "true");

  const status = document.getElementById("accessStatus");
  window.updateCameraAccessibility = (state) => {
    window.MapNavigation?.cameraState(state);
    const messages = {
      starting: "កំពុងបើកកាមេរ៉ា · Opening camera. Allow camera access if asked.",
      loading: "កាមេរ៉ាកំពុងដំណើរការ · Camera on. Loading obstacle detection; guidance is not ready yet. First use downloads the model.",
      "detector-error": "កាមេរ៉ាបានបិទ · Camera stopped. Obstacle detection could not start. Check your connection and tap Start camera to retry.",
      running: "កាមេរ៉ាកំពុងដំណើរការ · Camera on. Obstacle guidance is active.",
      "camera-only": "កាមេរ៉ាកំពុងដំណើរការ · Camera on. Obstacle AI is off; route map and AR navigation remain available.",
      stopped: "កាមេរ៉ាបានបិទ · Camera off. Obstacle guidance is paused.",
      error: "មិនអាចបើកកាមេរ៉ា · Camera unavailable. Check camera permission and try again.",
    };
    status.textContent = messages[state];
    const camPill = document.getElementById("statusCamera");
    if (camPill) {
      const ok = state === "running" || state === "camera-only";
      camPill.textContent = state === "running" ? "Cam + AI" : state === "loading" ? "AI loading…" : state === "camera-only" ? "Cam only" : state === "starting" ? "Opening…" : "Cam off";
      camPill.setAttribute?.("data-state", ok ? "ok" : (state === "loading" || state === "starting") ? "warn" : "idle");
    }
    document.getElementById("btnStart").setAttribute("aria-busy", String(state === "starting"));
    if (state === "camera-only") {
      document.getElementById("actionBadge").textContent = "កាមេរ៉ាបើក · AI បិទ · Camera only";
      document.getElementById("actionBadge").className = "action-badge idle";
      document.getElementById("spokenText").textContent = messages[state];
      document.getElementById("escapeBanner").hidden = true;
      document.getElementById("busyLevel").textContent = "AI បានបិទ · AI off";
      document.getElementById("earCue").textContent = "🎧 Taps: Route only";
      document.getElementById("hapticCue").textContent = "📳 Haptic: None";
    } else if (state === "stopped" || state === "error" || state === "detector-error") {
      document.getElementById("actionBadge").textContent = "មិនទាន់ចាប់ផ្តើម · Camera off";
      document.getElementById("actionBadge").className = "action-badge idle";
      document.getElementById("spokenText").textContent = messages[state];
      document.getElementById("escapeBanner").hidden = true;
      document.getElementById("busyLevel").textContent = "បានផ្អាក · Paused";
      document.getElementById("earCue").textContent = "សញ្ញាត្រចៀក · Ear taps off";
      document.getElementById("hapticCue").textContent = "រំញ័រ · Haptics off";
    }
  };

  // Announce changed guidance only; distance/metrics updates must not flood a screen reader.
  const guidance = document.getElementById("guidanceAnnouncement");
  let previousGuidance = "";
  window.announceWalkingGuidance = (text) => {
    if (!text || text === previousGuidance) return;
    previousGuidance = text;
    guidance.textContent = text;
  };

  document.getElementById("btnRepeatGuidance").onclick = () => {
    ensureAudio();
    const obstacle = running && !document.getElementById("actionBadge").classList.contains("continue");
    const text = obstacle ? document.getElementById("spokenText").textContent
      : window.getWalkingInstruction?.() || (running ? document.getElementById("spokenText").textContent
        : (getLangAndVoice().lang === "km" ? "សូមចាប់ផ្តើមកាមេរ៉ា ឬជ្រើសរើសទីតាំង។" : "Start the camera or choose a destination to begin."));
    speakAlert(text, true);
  };

  document.getElementById("btnStopAll").onclick = () => {
    stopMedia();
    hushVoice();
    window.stopWalkingNavigation?.();
    navigator.vibrate?.(0);
    status.textContent = "បានឈប់ទាំងអស់ · Camera, navigation and audio stopped.";
    window.announceWalkingGuidance(status.textContent);
  };
})();
