"use strict";
// Presentation only: route progress, GPS quality and steering remain in nav.js.
(() => {
  const get = id => document.getElementById(id);
  const screen = get("mapNavScreen");
  const arrows = { left: "↰", right: "↱", slight_left: "↖", slight_right: "↗", sharp_left: "↰", sharp_right: "↱", uturn: "↶", roundabout: "↻", straight: "↑" };
  let bridge = {};
  let previousFocus = null;
  let obstacleTimer = null;
  let mapNotice = "";
  let guidanceHome = null;
  let mapHome = null;
  let aiNotice = "";
  const text = (id, value) => { if (get(id)) get(id).textContent = value; };
  window.MapNavigation = {
    configure(callbacks) {
      bridge = callbacks;
      const actions = { btnMapExit: "exit", btnMapDashboard: "dashboard", btnMapRecenter: "recenter",
        btnMapOverview: "overview", btnMapVoice: "voice", btnMapLayers: "layers", btnMapRepeat: "repeat",
        btnSplitCamera: "camera", btnSplitFlip: "flipCamera", btnSplitStopAll: "stopAll",
        btnSplitAi: "ai", btnSplitDestination: "destination" };
      for (const [id, action] of Object.entries(actions)) get(id)?.addEventListener("click", () => bridge[action]?.());
      document.addEventListener("keydown", event => {
        if (!screen?.hidden && event.key === "Escape") { event.preventDefault(); bridge.dashboard?.(); }
      });
    },
    open() {
      if (!screen) return;
      if (!screen.hidden) return;
      previousFocus = document.activeElement;
      screen.hidden = false;
      document.body.classList.add("map-navigation-mode");
      try { sessionStorage.setItem("edge-nav-view", "split"); } catch {}
      const mapEl = get("leafletMap");
      const navStatus = get("navStatus");
      if (mapEl?.parentElement && navStatus && mapEl.parentElement !== navStatus) {
        mapHome = mapEl.parentElement;
        navStatus.prepend?.(mapEl);
      }
      get("cameraView")?.append?.(get("mapNavHeading"));
      const guidance = get("guidanceAnnouncement");
      if (guidance?.parentElement) { guidanceHome = guidance.parentElement; get("cameraView")?.append?.(guidance); }
      get("mapNavInstruction")?.focus({ preventScroll: true });
    },
    close() {
      if (!screen) return;
      screen.hidden = true;
      document.body.classList.remove("map-navigation-mode");
      try { sessionStorage.removeItem("edge-nav-view"); } catch {}
      if (mapHome && get("leafletMap")) {
        mapHome.prepend?.(get("leafletMap"));
        mapHome = null;
      }
      screen.prepend?.(get("mapNavHeading"));
      if (guidanceHome) guidanceHome.append(get("guidanceAnnouncement"));
      guidanceHome = null;
      if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true });
    },
    setMapNotice(message) { mapNotice = message || ""; },
    setAiState(enabled, reason) {
      const button = get("btnSplitAi");
      button?.setAttribute("aria-pressed", String(enabled));
      text("btnSplitAi", enabled ? "AI on" : "AI off");
      if (enabled) aiNotice = "";
      else if (reason !== undefined) aiNotice = reason || "";
      if (aiNotice) {
        text("mapNavNotice", aiNotice);
        if (get("mapNavNotice")) get("mapNavNotice").hidden = false;
      } else if (!mapNotice && get("mapNavNotice")) {
        get("mapNavNotice").hidden = true;
      }
    },
    cameraState(state) {
      const active = state === "running" || state === "loading" || state === "camera-only";
      const km = (typeof getLangAndVoice === "function" ? getLangAndVoice().lang : "en") === "km";
      const messages = {
        starting: km ? "កំពុងបើកកាមេរ៉ា" : "Opening camera…",
        loading: km ? "កាមេរ៉ាផ្ទាល់ · កំពុងផ្ទុក AI" : "Live camera · AI loading",
        running: km ? "កាមេរ៉ាផ្ទាល់ · AR" : "Live camera · AR",
        "camera-only": km ? "កាមេរ៉ាផ្ទាល់ · AI បានបិទ" : "Live camera · obstacle AI off",
        stopped: km ? "កាមេរ៉ាបានបិទ" : "Camera off",
        error: km ? "មិនអាចបើកកាមេរ៉ា" : "Camera unavailable",
        "detector-error": km ? "មិនអាចប្រើ AI · ចុចបើកម្ដងទៀត" : "Detection unavailable · retry camera",
      };
      text("splitCameraStatus", messages[state] || messages.stopped);
      get("splitCameraStatus")?.setAttribute("data-state", state);
      text("btnSplitCamera", active ? (km ? "បិទកាមេរ៉ា" : "Stop camera") : (km ? "បើកកាមេរ៉ា" : "Start camera"));
      text("btnSplitStopAll", km ? "ឈប់ទាំងអស់" : "Stop all");
      const button = get("btnSplitCamera");
      if (button) button.disabled = state === "starting";
      const placeholder = get("splitCameraPlaceholder");
      if (placeholder) placeholder.hidden = active;
      text("splitCameraHelp", state === "error" || state === "detector-error"
        ? (km ? "សូមអនុញ្ញាតកាមេរ៉ា ហើយចុចបើកកាមេរ៉ាម្ដងទៀត។" : "Check camera permission and tap Start camera to retry.")
        : (km ? "អនុញ្ញាតកាមេរ៉ា ដើម្បីមើលបរិស្ថានជុំវិញជាមួយ AR។" : "Allow camera access to see your surroundings with AR guidance."));
    },
    render(state = {}, context = {}) {
      if (!screen) return;
      const km = context.lang === "km";
      const paused = ["gps_weak", "route_unavailable", "service_unavailable"].includes(state.status);
      const arrived = state.status === "arrived";
      const routeLoading = Boolean(context.routeLoading);
      const hasRoute = context.hasRoute !== false;
      screen.classList.toggle("is-paused", paused);
      const remaining = state.remaining_m ?? context.distance ?? 0;
      const distance = m => m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;
      const turn = state.next;
      text("mapNavTurn", arrived ? "✓" : paused ? "!" : arrows[turn?.type] || "↑");
      text("mapNavDistance", routeLoading ? (km ? "កំពុងរៀបចំផ្លូវ" : "Loading route") : paused ? (km ? "បានផ្អាក" : "Navigation paused") : arrived || !hasRoute ? "" : turn ? distance(turn.dist_m) : (km ? "បន្តទៅមុខ" : "Continue ahead"));
      text("mapNavInstruction", routeLoading ? (km ? "កំពុងរកផ្លូវដើរ…" : "Finding walking route…") : !hasRoute ? (km ? "ជ្រើសរើសទីតាំងដែលត្រូវទៅ" : "Choose a destination") : paused || arrived ? state.instruction : turn?.turn || (km ? "ដើរតាមផ្លូវដែលបានគូស" : "Follow the highlighted route"));
      text("mapNavDestination", context.destination ? `${km ? "ទៅ" : "toward"} ${context.destination}` : "");
      const following = state.following;
      get("mapNavThen").hidden = routeLoading || !hasRoute || paused || arrived || !following;
      text("mapNavThenLabel", km ? "បន្ទាប់" : "Then");
      text("mapNavThenTurn", arrows[following?.type] || "↑");
      get("mapNavThen")?.setAttribute("aria-label", following ? `${km ? "បន្ទាប់" : "Then"} ${following.turn}` : "");
      text("mapNavModeLabel", context.simulation ? (km ? "ការសាកល្បង · ដើរ" : "SIMULATION · WALKING") : (km ? "ការនាំផ្លូវដើរ" : "WALKING"));
      const notice = paused ? "" : aiNotice || mapNotice || (!routeLoading && hasRoute && context.safetyAssessed === false
        ? (km ? "មិនមានការវាយតម្លៃសុវត្ថិភាពផ្លូវ" : "Route safety not assessed") : "");
      get("mapNavNotice").hidden = !notice;
      text("mapNavNotice", notice);
      const eta = Math.max(1, Math.round(state.eta_min ?? remaining / 60));
      text("mapNavEta", routeLoading ? (km ? "កំពុងរកផ្លូវ…" : "Routing…") : !hasRoute ? (km ? "រួចរាល់" : "Ready") : paused ? (km ? "បានផ្អាក" : "Paused") : arrived ? (km ? "បានមកដល់" : "Arrived") : `${eta} ${km ? "នាទី" : "min"}`);
      const clock = new Date(Date.now() + eta * 60000).toLocaleTimeString(km ? "km-KH" : "en-US", { hour: "numeric", minute: "2-digit" });
      text("mapNavArrivalDetails", routeLoading ? (remaining > 0 ? distance(remaining) : "") : !hasRoute ? "" : paused ? distance(remaining) : arrived ? context.destination || "" : `${distance(remaining)} · ${clock}`);
      if (get("btnSplitDestination")) get("btnSplitDestination").hidden = hasRoute || routeLoading;
      text("btnSplitDestination", km ? "ជ្រើសរើសទីតាំង" : "Choose destination");
      text("btnMapExit", km ? "ចេញ" : "Exit");
      const voice = get("btnMapVoice");
      voice?.setAttribute("aria-pressed", String(Boolean(context.voiceMuted)));
      voice?.setAttribute("aria-label", context.voiceMuted ? "បើកសំឡេងនាំផ្លូវ · Unmute navigation voice" : "បិទសំឡេងនាំផ្លូវ · Mute navigation voice");
      get("btnMapRecenter")?.setAttribute("aria-pressed", String(Boolean(context.follow)));
      get("btnMapLayers")?.setAttribute("aria-pressed", String(context.mapStyle === "satellite"));
      get("btnMapLayers")?.setAttribute("aria-label", context.mapStyle === "satellite" ? "ប្ដូរទៅផែនទីផ្លូវ · Switch to street map" : "ប្ដូរទៅផែនទីផ្កាយរណប · Switch to satellite map");
    },
    obstacle(data) {
      const notice = get("mapNavObstacle");
      if (!notice) return;
      if (!data || data.step?.action === "continue") { clearTimeout(obstacleTimer); notice.hidden = true; return; }
      if (!data.cue?.tts) return;
      clearTimeout(obstacleTimer);
      notice.textContent = data.cue.tts;
      notice.hidden = false;
      obstacleTimer = setTimeout(() => { notice.hidden = true; }, 6000);
    },
  };
})();
