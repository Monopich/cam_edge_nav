"use strict";
/**
 * 3D Ground-Plane Perspective AR Live Navigation Renderer (AMAP / Live-View Style)
 * + Master's Thesis Innovation: Real-Time Obstacle-Aware AR Carpet Deflection.
 *
 * Renders a 60 FPS perspective-projected 3D walking ribbon directly onto the live
 * street camera overlay canvas, combining:
 *   1) Macro GPS + Compass lookahead bearings (12 m near + 28 m far turn curvature)
 *   2) Device pitch tilt compensation (keeps carpet anchored to sidewalk plane)
 *   3) Micro YOLO + Depth obstacle avoidance (smoothly bends AR carpet around < 3.5 m hazards)
 *   4) Perspective-foreshortened on-carpet distance HUD ("↑ 113 m")
 */
(() => {
  const rad = (d) => (d * Math.PI) / 180;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const angleDiff = (a, b) => ((b - a + 540) % 360) - 180;

  const AR = {
    enabled: true,
    splitMode: false,      // True = AMAP Top-Camera + Bottom-Connected-Map split layout
    expandedCam: false,    // Expand AR camera inside split mode
    manualYawOffset: 0,    // Desktop mouse-drag pan offset (deg) for easy laptop supervisor demos!
    pitchDeg: 11.5,        // Smoothed camera pitch below horizon (deg)
    camHeightM: 1.45,
    // Smoothed animation state (60 FPS interpolation)
    nearYawDeg: 0,
    farYawDeg: 0,
    obsShiftM: 0,          // Lateral obstacle avoidance shift (- = left, + = right)
    obsDistM: 2.6,
    pulsePhase: 0,
    lastFrameT: performance.now(),
    // Latest data from perception (app.js) and GPS navigator (nav.js)
    perception: null,
    nav: null,
    banners: [],
    bannersExpiresAt: 0,
    // Cached DOM & layout dimensions (avoid 60 Hz DOM lookups & layout reflows)
    rafId: null,
    videoEl: null,
    overlayEl: null,
    ctx: null,
    voiceSelectEl: null,
    wrapW: 640,
    wrapH: 400,
    dpr: 1,
    dragging: false,
  };

  function needsRenderLoop() {
    if (document.hidden) return false;
    if (AR.dragging || AR.splitMode || (AR.nav && AR.nav.active) || AR.perception) return true;
    const v = AR.videoEl;
    return Boolean(v && v.readyState >= 2 && v.videoWidth > 0 && !v.paused);
  }

  function ensureRenderLoop() {
    if (AR.rafId != null) return;
    if (!needsRenderLoop()) return;
    AR.lastFrameT = performance.now();
    AR.rafId = requestAnimationFrame(renderLoop);
  }

  function syncCanvasMetrics() {
    const overlay = AR.overlayEl || document.getElementById("overlay");
    if (!overlay) return;
    const wrap = overlay.parentElement;
    const W = (wrap ? wrap.clientWidth : overlay.clientWidth) || 640;
    const H = (wrap ? wrap.clientHeight : overlay.clientHeight) || 400;
    const maxDpr = window.EdgeRuntimeProfile?.mobile ? 1.5 : 2;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    AR.wrapW = W;
    AR.wrapH = H;
    AR.dpr = dpr;
    const pw = Math.round(W * dpr);
    const ph = Math.round(H * dpr);
    if (overlay.width !== pw) overlay.width = pw;
    if (overlay.height !== ph) overlay.height = ph;
  }

  // Track phone upright pitch angle so AR ground horizon follows real camera tilt
  window.addEventListener("deviceorientation", (e) => {
    if (e.beta == null) return;
    // When holding phone upright in portrait (beta ~ 75..95 deg), beta=90 is horizontal (pitch 0),
    // beta=78 means tilted slightly down toward sidewalk (pitch ~ 12 deg).
    const b = Number(e.beta);
    if (b >= 45 && b <= 125) {
      const targetPitch = clamp(92 - b, 3, 28);
      AR.pitchDeg = AR.pitchDeg * 0.85 + targetPitch * 0.15;
    }
  }, true);

  function getTurnArrowGlyph(turnType, nearYaw) {
    if (turnType === "left" || turnType === "sharp_left") return "↰";
    if (turnType === "right" || turnType === "sharp_right") return "↱";
    if (turnType === "slight_left") return "↖";
    if (turnType === "slight_right") return "↗";
    if (turnType === "uturn") return "↩";
    if (nearYaw <= -24) return "↖";
    if (nearYaw >= 24) return "↗";
    return "↑";
  }

  /**
   * Project 3D ground coordinate (X_meters_right, Y=camHeightM_down, Z_meters_forward)
   * onto 2D viewport rectangle (ox, oy, dw, dh).
   */
  function projectGroundPoint(X, Z, ox, oy, dw, dh, pitchDeg) {
    const vfov = rad(48);
    const hfov = rad(62);
    const fy = (dh * 0.5) / Math.tan(vfov * 0.5);
    const fx = (dw * 0.5) / Math.tan(hfov * 0.5);
    const th = rad(pitchDeg);
    const Hc = AR.camHeightM;

    const Yc = Hc * Math.cos(th) - Z * Math.sin(th);
    const Zc = Hc * Math.sin(th) + Z * Math.cos(th);
    if (Zc <= 0.15) return null;

    return {
      u: ox + dw * 0.5 + fx * (X / Zc),
      v: oy + dh * 0.50 + fy * (Yc / Zc),
      scale: fx / Zc,
    };
  }

  function updateSmoothedTargets(dt) {
    const k = 1 - Math.exp(-dt * 7.5); // Responsive, jitter-free 60 FPS damping

    let targetNearYaw = AR.manualYawOffset;
    let targetFarYaw = AR.manualYawOffset;

    if (AR.nav && AR.nav.active) {
      const camHdg = AR.nav.heading;
      if (camHdg != null && AR.nav.nearBearing != null) {
        targetNearYaw = clamp(angleDiff(camHdg, AR.nav.nearBearing) + AR.manualYawOffset, -50, 50);
      }
      if (camHdg != null && AR.nav.farBearing != null) {
        targetFarYaw = clamp(angleDiff(camHdg, AR.nav.farBearing) + AR.manualYawOffset, -68, 68);
      } else {
        targetFarYaw = targetNearYaw;
      }
    }

    // Micro Obstacle-Avoidance Deflection from YOLO + Depth Free-Space
    let targetObsShift = 0;
    let targetObsDist = 2.6;
    const step = AR.perception?.step;
    if (step) {
      if (step.action === "bear_left" || step.escape_side === "left") {
        targetObsShift = -0.82;
      } else if (step.action === "bear_right" || step.escape_side === "right") {
        targetObsShift = +0.82;
      }
      if (step.primary && Number.isFinite(step.primary.dist_m)) {
        targetObsDist = clamp(step.primary.dist_m, 1.3, 4.2);
      }
    }

    AR.nearYawDeg += (targetNearYaw - AR.nearYawDeg) * k;
    AR.farYawDeg += (targetFarYaw - AR.farYawDeg) * k;
    AR.obsShiftM += (targetObsShift - AR.obsShiftM) * k;
    AR.obsDistM += (targetObsDist - AR.obsDistM) * k;
    AR.pulsePhase = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
      ? 0.5 : (AR.pulsePhase + dt * 0.85) % 1.0;
  }

  /**
   * Draw the 3D AR Blue Walking Carpet + "↑ 113 m" Ground Typography + Detection Boxes
   */
  function drawArCarpet(ctx, ox, oy, dw, dh) {
    if (!AR.enabled) return;
    if (document.body.classList.contains("map-navigation-mode") && !AR.nav?.active) return;

    const step = AR.perception?.step;
    const isStop = step && (step.action === "stop" || step.action === "reroute");
    const isAvoiding = Math.abs(AR.obsShiftM) > 0.16 && !isStop;
    const hasNav = Boolean(AR.nav && AR.nav.active);

    // Only draw carpet if navigation is active, split AR mode is open, or camera is running
    if (!hasNav && !AR.splitMode && !AR.perception) return;

    const maxZ = isStop ? clamp(AR.obsDistM + 0.3, 1.8, 3.2) : 13.5;
    const minZ = 0.92;
    const N = 26;

    const leftPts = [];
    const rightPts = [];
    const centerPts = [];

    for (let i = 0; i <= N; i++) {
      const t = i / N;
      // Quadratic spacing gives finer polygon resolution close to the bottom of the screen
      const z = minZ + (maxZ - minZ) * (t * t * 0.65 + t * 0.35);

      // 1) Macro GPS route curvature
      const yawBlend = clamp((z - 2.0) / 9.5, 0, 1);
      const localYaw = AR.nearYawDeg * (1 - yawBlend) + AR.farYawDeg * yawBlend;
      const xGps = (z - minZ) * Math.tan(rad(localYaw)) * 0.72;

      // 2) Micro obstacle-avoidance Gaussian curve (peaks alongside obstacle, rejoins GPS path smoothly)
      const dz = (z - (AR.obsDistM + 0.35)) / 1.85;
      const entryRamp = clamp((z - minZ) / 1.1, 0, 1);
      const xObs = AR.obsShiftM * entryRamp * Math.exp(-(dz * dz) * 0.55);

      const cx = xGps + xObs;
      // Sidewalk ribbon half-width in meters (0.62 m near feet -> graceful taper at far horizon)
      const halfW = (0.64 - 0.24 * t) * (i === N && !isStop ? 0.55 : 1.0);

      const pL = projectGroundPoint(cx - halfW, z, ox, oy, dw, dh, AR.pitchDeg);
      const pR = projectGroundPoint(cx + halfW, z, ox, oy, dw, dh, AR.pitchDeg);
      const pC = projectGroundPoint(cx, z, ox, oy, dw, dh, AR.pitchDeg);
      if (pL && pR && pC) {
        leftPts.push(pL);
        rightPts.push(pR);
        centerPts.push({ ...pC, z, cx });
      }
    }

    if (leftPts.length < 4) return;

    ctx.save();
    // Clip strictly to the active video/camera viewport
    ctx.beginPath();
    ctx.rect(ox, oy, dw, dh);
    ctx.clip();

    // Build closed 3D ribbon polygon (with subtle pointed arrow cap at the far horizon like AMAP)
    const tipC = centerPts[centerPts.length - 1];
    const prevC = centerPts[centerPts.length - 2];
    const tipDx = tipC.u - prevC.u;
    const tipDy = tipC.v - prevC.v;

    ctx.beginPath();
    leftPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.u, p.v) : ctx.lineTo(p.u, p.v)));
    if (!isStop) {
      ctx.lineTo(tipC.u + tipDx * 0.85, tipC.v + tipDy * 0.85);
    }
    for (let i = rightPts.length - 1; i >= 0; i--) {
      ctx.lineTo(rightPts[i].u, rightPts[i].v);
    }
    ctx.closePath();

    // AMAP-style vibrant translucent blue carpet gradient (morphs color when avoiding hazard or stopping!)
    const botY = leftPts[0].v;
    const topY = tipC.v;
    const grad = ctx.createLinearGradient(0, botY, 0, topY);
    if (isStop) {
      grad.addColorStop(0.0, "rgba(239, 68, 68, 0.86)");
      grad.addColorStop(0.7, "rgba(249, 115, 22, 0.78)");
      grad.addColorStop(1.0, "rgba(245, 158, 11, 0.35)");
    } else if (isAvoiding) {
      grad.addColorStop(0.0, "rgba(14, 165, 233, 0.86)");
      grad.addColorStop(0.55, "rgba(16, 185, 129, 0.80)");
      grad.addColorStop(1.0, "rgba(34, 197, 94, 0.28)");
    } else {
      grad.addColorStop(0.0, "rgba(10, 122, 245, 0.88)");
      grad.addColorStop(0.65, "rgba(24, 148, 255, 0.78)");
      grad.addColorStop(1.0, "rgba(56, 189, 248, 0.22)");
    }
    ctx.fillStyle = grad;
    ctx.fill();

    // Crisp luminous side rails along the 3D carpet
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = isStop
      ? "rgba(254, 202, 202, 0.85)"
      : isAvoiding
        ? "rgba(167, 243, 208, 0.85)"
        : "rgba(186, 230, 253, 0.78)";
    ctx.beginPath();
    leftPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.u, p.v) : ctx.lineTo(p.u, p.v)));
    ctx.moveTo(rightPts[0].u, rightPts[0].v);
    rightPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.u, p.v) : ctx.lineTo(p.u, p.v)));
    ctx.stroke();

    // Animated forward-gliding chevron pulse inside the blue carpet
    if (!isStop && centerPts.length > 8) {
      const pIdx = clamp(Math.floor(2 + AR.pulsePhase * (centerPts.length - 5)), 1, centerPts.length - 3);
      const cA = centerPts[pIdx];
      const lA = leftPts[pIdx];
      const rA = rightPts[pIdx];
      const cNext = centerPts[pIdx + 2];
      const alpha = Math.sin(AR.pulsePhase * Math.PI) * 0.45;
      ctx.strokeStyle = `rgba(255, 255, 255, ${alpha.toFixed(3)})`;
      ctx.lineWidth = Math.max(2, (rA.u - lA.u) * 0.045);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(lA.u * 0.75 + cA.u * 0.25, lA.v * 0.75 + cA.v * 0.25);
      ctx.lineTo(cNext.u, cNext.v);
      ctx.lineTo(rA.u * 0.75 + cA.u * 0.25, rA.v * 0.75 + cA.v * 0.25);
      ctx.stroke();
    }

    // --- Perspective-Foreshortened On-Carpet Distance & Arrow ("↑ 113 m") ---
    // Anchor at ~2.1 m ahead on the carpet (right in the wide lower-middle ribbon just like AMAP!)
    const hudIdx = centerPts.findIndex((p) => p.z >= 2.05);
    const idxUse = hudIdx >= 1 ? hudIdx : Math.min(4, centerPts.length - 2);
    const anchor = centerPts[idxUse];
    const aheadPt = centerPts[Math.min(centerPts.length - 1, idxUse + 2)];
    const ribbonW = Math.abs(rightPts[idxUse].u - leftPts[idxUse].u);

    if (ribbonW >= 46) {
      let distNumber = "";
      let unitText = "m";
      let arrowGlyph = "↑";

      if (isStop) {
        arrowGlyph = "✋";
        distNumber = "STOP";
        unitText = step?.primary ? `${step.primary.dist_m.toFixed(1)} m` : "";
      } else if (hasNav) {
        const nextDist = AR.nav.nextDistM != null ? AR.nav.nextDistM : AR.nav.remainingM;
        const dVal = Math.max(0, Math.round(nextDist || 0));
        if (dVal >= 1000) {
          distNumber = (dVal / 1000).toFixed(1);
          unitText = "km";
        } else {
          distNumber = String(dVal);
          unitText = "m";
        }
        arrowGlyph = getTurnArrowGlyph(AR.nav.nextTurnType, AR.farYawDeg);
      } else if (isAvoiding) {
        arrowGlyph = AR.obsShiftM < 0 ? "↖" : "↗";
        distNumber = AR.obsShiftM < 0 ? "LEFT" : "RIGHT";
        unitText = "safe path";
      } else {
        const clrM = step?.side_clearance_m?.ahead;
        arrowGlyph = "↑";
        distNumber = clrM != null ? clrM.toFixed(1) : "AR";
        unitText = clrM != null ? "m clear" : "Ready";
      }

      // Compute subtle horizontal shear along carpet direction so text lies flat on the perspective ribbon
      const dx = aheadPt.u - anchor.u;
      const dy = Math.max(12, anchor.v - aheadPt.v);
      const shearX = clamp(-dx / (dy * 2.2), -0.45, 0.45);
      const baseSize = clamp(ribbonW * 0.30, 18, 54);

      ctx.save();
      ctx.translate(anchor.u, anchor.v);
      // Perspective ground foreshortening: slightly wider horizontally, compressed vertically (0.72)
      ctx.transform(1, 0, shearX, 0.74, 0, 0);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
      ctx.shadowColor = "rgba(3, 35, 82, 0.45)";
      ctx.shadowBlur = 6;

      // 1) Bold Arrow above number ("↑")
      ctx.font = `900 ${Math.round(baseSize * 0.88)}px system-ui, "Segoe UI Symbol", sans-serif`;
      ctx.fillText(arrowGlyph, 0, -baseSize * 0.95);

      // 2) Large Distance Number ("113")
      ctx.font = `800 ${Math.round(baseSize * 1.12)}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.fillText(distNumber, 0, 0);

      // 3) Unit label below ("m")
      if (unitText) {
        ctx.font = `700 ${Math.round(baseSize * 0.50)}px system-ui, -apple-system, sans-serif`;
        ctx.fillStyle = "rgba(240, 249, 255, 0.92)";
        ctx.fillText(unitText, 0, baseSize * 0.84);
      }
      ctx.restore();
    }

    ctx.restore();
  }

  /**
   * Draw YOLO + Depth detected obstacles cleanly over the AR scene
   */
  function drawDetectionsOverlay(ctx, ox, oy, dw, dh, lang) {
    const step = AR.perception?.step;
    if (!step) return;

    // Subtle corridor guides only in Thesis Dashboard mode (keep AR Live View ultra-clean like AMAP!)
    if (!AR.splitMode) {
      const xL = ox + dw * 0.30;
      const xR = ox + dw * 0.70;
      ctx.save();
      ctx.font = "700 13px 'Khmer OS Battambang', system-ui, sans-serif";
      ctx.fillStyle = "rgba(147, 160, 192, 0.85)";
      ctx.textAlign = "center";
      ctx.fillText("⬅ ឆ្វេង (LEFT)", ox + dw * 0.15, oy + 24);
      ctx.fillStyle = "rgba(56, 189, 248, 0.95)";
      ctx.fillText(
        step.crowd_mode ? "ផ្លូវមនុស្សច្រើន · CROWD FLOW (EAR-TAP)" : "ផ្លូវដើរ · AR SAFE CORRIDOR (<3m)",
        ox + dw * 0.50,
        oy + 24,
      );
      ctx.fillStyle = "rgba(147, 160, 192, 0.85)";
      ctx.fillText("ស្តាំ (RIGHT) ➡", ox + dw * 0.85, oy + 24);

      ctx.strokeStyle = "rgba(56, 189, 248, 0.32)";
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(xL, oy + 34);
      ctx.lineTo(xL, oy + dh);
      ctx.moveTo(xR, oy + 34);
      ctx.lineTo(xR, oy + dh);
      ctx.stroke();
      ctx.restore();
    }

    for (const obj of step.objects || []) {
      const [bx1, by1, bx2, by2] = obj.box;
      const x = ox + bx1 * dw;
      const y = oy + by1 * dh;
      const bw = (bx2 - bx1) * dw;
      const bh = (by2 - by1) * dh;

      const isQuietPed = obj.label === "pedestrian" && ["passing", "receding", "tap_only"].includes(obj.ped_role);
      const isDepthStruct = obj.src === "depth";
      const isTrafficSignal = obj.label === "traffic_light" || obj.label === "traffic_sign";

      let color = "#22c55e";
      if (isTrafficSignal) {
        color = obj.signal_color === "red" || obj.label === "traffic_sign" ? "#ef4444"
          : obj.signal_color === "green" ? "#22c55e"
          : "#facc15";
      } else if (isQuietPed) color = "#38bdf8";
      else if (obj.confirmed && obj.dist_m <= 1.2) color = "#ef4444";
      else if (isDepthStruct) color = "#e879f9";
      else if (obj.confirmed && obj.dist_m <= 3.0) color = "#f59e0b";

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = obj.confirmed ? 2.8 : 1.4;
      if (isDepthStruct) ctx.setLineDash([8, 4]);
      ctx.strokeRect(x, y, bw, bh);
      ctx.restore();

      const dispName = lang === "km" ? (obj.name_km || obj.name) : obj.name;
      const suffix = isDepthStruct ? " [Depth]" : isQuietPed ? " [Tap]" : "";
      const label = `${dispName} · ${obj.dist_m.toFixed(1)}m${suffix}`;
      ctx.font = "700 12.5px 'Khmer OS Battambang', system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 12;
      ctx.fillStyle = color;
      ctx.fillRect(x, Math.max(oy, y - 22), tw, 22);
      ctx.fillStyle = "#06080e";
      ctx.fillText(label, x + 6, Math.max(oy + 15, y - 6));
    }
  }

  /**
   * Demand-driven 60 FPS Master Canvas Loop — renders smooth AR carpet when camera, AR, or nav is active,
   * and sleeps completely (0% CPU) when idle or tab is hidden.
   */
  function renderLoop(now) {
    AR.rafId = null;
    if (!needsRenderLoop()) {
      if (AR.ctx && AR.overlayEl) AR.ctx.clearRect(0, 0, AR.overlayEl.width, AR.overlayEl.height);
      return;
    }
    const interval = window.EdgeRuntimeProfile?.renderIntervalMs || 0;
    if (now - AR.lastFrameT < interval) { AR.rafId = requestAnimationFrame(renderLoop); return; }
    const dt = clamp((now - AR.lastFrameT) / 1000, 0.004, 0.1);
    AR.lastFrameT = now;
    updateSmoothedTargets(dt);

    const video = AR.videoEl || (AR.videoEl = document.getElementById("video"));
    const overlay = AR.overlayEl || (AR.overlayEl = document.getElementById("overlay"));
    if (video && overlay) {
      const ctx = AR.ctx || (AR.ctx = overlay.getContext("2d"));
      const W = AR.wrapW || 640;
      const H = AR.wrapH || 400;
      const dpr = AR.dpr || 1;
      const pw = Math.round(W * dpr);
      const ph = Math.round(H * dpr);
      if (overlay.width !== pw) overlay.width = pw;
      if (overlay.height !== ph) overlay.height = ph;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const hasLiveVideo = video.readyState >= 2 && video.videoWidth > 0 && !video.paused;
      // The navigation split must show a real video feed, never a synthetic street preview.
      if (!hasLiveVideo && document.body.classList.contains("map-navigation-mode")) {
        AR.rafId = requestAnimationFrame(renderLoop);
        return;
      }
      let ox = 0, oy = 0, dw = W, dh = H;

      if (hasLiveVideo) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        // In split AR Live View mode, video uses object-fit: cover to fill the screen like AMAP!
        const cover = AR.splitMode || document.body.classList.contains("map-navigation-mode");
        const scale = cover ? Math.max(W / vw, H / vh) : Math.min(W / vw, H / vh);
        dw = vw * scale;
        dh = vh * scale;
        ox = (W - dw) * 0.5;
        oy = (H - dh) * 0.5;
      } else if (AR.splitMode || (AR.nav && AR.nav.active)) {
        // Desk preview background when navigating before opening webcam
        const sky = ctx.createLinearGradient(0, 0, 0, H);
        sky.addColorStop(0, "#0f172a");
        sky.addColorStop(0.46, "#1e293b");
        sky.addColorStop(0.48, "#111827");
        sky.addColorStop(1, "#090d16");
        ctx.fillStyle = sky;
        ctx.fillRect(0, 0, W, H);

        // Subtle perspective sidewalk tile lines for desk simulation
        ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
        ctx.lineWidth = 1;
        for (let xm = -3; xm <= 3; xm += 0.75) {
          const pNear = projectGroundPoint(xm, 1.0, 0, 0, W, H, AR.pitchDeg);
          const pFar = projectGroundPoint(xm, 14.0, 0, 0, W, H, AR.pitchDeg);
          if (pNear && pFar) {
            ctx.beginPath();
            ctx.moveTo(pNear.u, pNear.v);
            ctx.lineTo(pFar.u, pFar.v);
            ctx.stroke();
          }
        }
      }

      // 1) Draw 3D AR Blue Ground Carpet FIRST (underneath obstacle boxes so obstacles stand ON the carpet!)
      drawArCarpet(ctx, ox, oy, dw, dh);

      // 2) Draw YOLO + Depth Obstacle Boxes & Labels over the carpet
      const vs = AR.voiceSelectEl || (AR.voiceSelectEl = document.getElementById("voiceSelect"));
      const lang = (vs?.value || "km").split("|")[0];
      drawDetectionsOverlay(ctx, ox, oy, dw, dh, lang);

      // 3) Draw detected Khmer Banner / Logo highlight boxes (auto-expires after TTL)
      if (AR.banners.length && performance.now() <= AR.bannersExpiresAt) {
        drawBannerOverlay(ctx, ox, oy, dw, dh, lang);
      } else if (AR.banners.length) {
        AR.banners = [];
      }
    }

    AR.rafId = requestAnimationFrame(renderLoop);
  }

  function drawBannerOverlay(ctx, ox, oy, dw, dh, lang) {
    ctx.save();
    for (const b of AR.banners) {
      const box = b && Array.isArray(b.box) && b.box.length === 4 ? b.box : null;
      if (!box) continue;
      const x1 = ox + box[0] * dw;
      const y1 = oy + box[1] * dh;
      const bw = Math.max(24, (box[2] - box[0]) * dw);
      const bh = Math.max(18, (box[3] - box[1]) * dh);

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([7, 4]);
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.setLineDash([]);

      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fillRect(x1, y1, bw, bh);

      const label = (lang === "km" ? (b.label_km || b.label_en) : (b.label_en || b.label_km)) || "🏷 Banner / Logo";
      ctx.font = "700 13px 'Noto Sans Khmer', system-ui, sans-serif";
      const tw = Math.min(dw - 16, ctx.measureText(label).width + 16);
      const lx = clamp(x1, ox + 6, ox + dw - tw - 6);
      const ly = Math.max(oy + 24, y1 - 6);
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.fillRect(lx, ly - 20, tw, 22);
      ctx.fillStyle = "#e0f2fe";
      ctx.fillText(label, lx + 8, ly - 5, tw - 14);
    }
    ctx.restore();
  }

  // Allow dragging horizontally on the camera viewport on desktop to test 3D AR carpet rotation!
  function bindDesktopCameraDrag() {
    const wrap = document.querySelector(".video-wrap");
    if (!wrap) return;
    let dragging = false;
    let startX = 0;
    let startYaw = 0;

    wrap.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      dragging = true;
      AR.dragging = true;
      startX = e.clientX;
      startYaw = AR.manualYawOffset;
      ensureRenderLoop();
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - startX;
      AR.manualYawOffset = clamp(startYaw - dx * 0.22, -48, 48);
    });
    window.addEventListener("pointerup", () => {
      dragging = false;
      AR.dragging = false;
      // Gently recenter manual drag offset if released near 0
      if (Math.abs(AR.manualYawOffset) < 4) AR.manualYawOffset = 0;
    });
    wrap.addEventListener("dblclick", () => {
      AR.manualYawOffset = 0;
    });
  }

  // Public bridge API for app.js & nav.js
  window.ARView = {
    setEnabled(flag) {
      AR.enabled = Boolean(flag);
      ensureRenderLoop();
    },
    setPerception(data) {
      AR.perception = data;
      ensureRenderLoop();
    },
    setNavState(navInfo) {
      AR.nav = navInfo;
      ensureRenderLoop();
    },
    setBannerDetections(banners, ttlMs = 7000) {
      AR.banners = Array.isArray(banners) ? banners.slice(0, 4) : [];
      AR.bannersExpiresAt = performance.now() + Math.max(1500, ttlMs);
      ensureRenderLoop();
    },
    setSplitMode(active) {
      AR.splitMode = Boolean(active);
      document.getElementById("btnArMode")?.setAttribute("aria-pressed", String(AR.splitMode));
      document.body.classList.toggle("ar-live-mode", AR.splitMode);
      if (!AR.splitMode) {
        AR.expandedCam = false;
        document.body.classList.remove("ar-cam-expanded");
      }
      syncCanvasMetrics();
      ensureRenderLoop();
      if (typeof window.onArSplitModeChanged === "function") {
        window.onArSplitModeChanged(AR.splitMode);
      }
    },
    toggleSplitMode() {
      this.setSplitMode(!AR.splitMode);
      return AR.splitMode;
    },
    toggleExpandCam() {
      AR.expandedCam = !AR.expandedCam;
      document.body.classList.toggle("ar-cam-expanded", AR.expandedCam);
      syncCanvasMetrics();
      if (typeof window.onArSplitModeChanged === "function") {
        window.onArSplitModeChanged(AR.splitMode);
      }
    },
    isSplitMode() {
      return AR.splitMode;
    },
    wake() {
      syncCanvasMetrics();
      ensureRenderLoop();
    },
  };

  window.addEventListener("DOMContentLoaded", () => {
    AR.videoEl = document.getElementById("video");
    AR.overlayEl = document.getElementById("overlay");
    AR.voiceSelectEl = document.getElementById("voiceSelect");
    syncCanvasMetrics();
    const wrap = AR.overlayEl?.parentElement;
    if (wrap && typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        syncCanvasMetrics();
        ensureRenderLoop();
      }).observe(wrap);
    }
    AR.videoEl?.addEventListener("play", ensureRenderLoop);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) ensureRenderLoop();
    });
    bindDesktopCameraDrag();
    ensureRenderLoop();
  });
})();
