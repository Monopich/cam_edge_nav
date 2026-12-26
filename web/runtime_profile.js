"use strict";
// Choose conservative phone defaults before any AI worker is constructed.
(() => {
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "")
    || (/Mac/i.test(navigator.platform || "") && navigator.maxTouchPoints > 1);
  let recovery = false, aiEnabled = true;
  try {
    recovery = sessionStorage.getItem("edge-nav-ai-active") === "1";
    aiEnabled = !recovery && sessionStorage.getItem("edge-nav-ai-enabled") !== "false";
    sessionStorage.removeItem("edge-nav-ai-active");
  } catch {}
  window.EdgeRuntimeProfile = { mobile, recovery, aiEnabled, depthAllowed: !mobile,
    cameraWidth: mobile ? 640 : 960, cameraHeight: mobile ? 480 : 540,
    captureWidth: mobile ? 384 : 544, inferencePeriodMs: mobile ? 1000 : 500,
    renderIntervalMs: mobile ? 1000 / 24 : 0 };
  window.addEventListener("pagehide", () => {
    try { sessionStorage.removeItem("edge-nav-ai-active"); } catch {}
    window.releaseBrowserPerception?.();
  });
})();
