// Behavioral regressions for camera restarts and incremental Leaflet updates.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function testCamera() {
  const timers = new Map();
  let timerId = 0, renders = 0, resolveFetch, requests = 0;
  const context2d = { save() {}, restore() {}, translate() {}, scale() {}, drawImage() {}, clearRect() {} };
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      checked: false, value: '', style: {},
      classList: { toggle() {} },
      getContext: () => context2d,
      readyState: 2, videoWidth: 640, videoHeight: 480,
      pause() {},
    });
    return elements.get(id);
  }
  const window = { ARView: { setPerception(data) { if (data) renders++; } } };
  const context = vm.createContext({
    window, document: {
      hidden: false, getElementById: element,
      createElement: () => ({ width: 0, height: 0, getContext: () => context2d,
        toBlob: (done) => done(new Blob(['frame'])) }),
    }, navigator: {}, console, Blob, FormData, AbortController, URL,
    performance: { now: () => 0 }, requestAnimationFrame() {},
    setTimeout(fn, delay) { const id = ++timerId; timers.set(id, { fn, delay }); return id; },
    clearTimeout(id) { timers.delete(id); },
    fetch() { requests++; return new Promise((resolve) => { resolveFetch = resolve; }); },
  });
  const source = fs.readFileSync('web/app.js', 'utf8')
    .replace(/checkHealth\(\);\s*listCameras\(\);\s*syncMirrorClass\(\);\s*$/, '');
  vm.runInContext(source, context);
  const run = (code) => vm.runInContext(code, context);
  run('beginLoop()');
  await Promise.resolve();
  assert.equal(requests, 1);
  assert.equal(timers.size, 0, 'No polling timer while inference is pending');
  run('stopMedia(); beginLoop(); stopMedia(); beginLoop()');
  assert.equal(timers.size, 1, 'Camera restarts leave exactly one timer');
  resolveFetch({ ok: true, json: async () => ({ stale: true }) });
  await new Promise(setImmediate);
  assert.equal(renders, 0, 'An old camera response cannot restore stale overlays');
  assert.equal(timers.size, 1);
  run('stopMedia()');
  assert.equal(timers.size, 0);
  run('beginLoop()');
  await Promise.resolve();
  assert.equal(requests, 2);
  run('renderPerception = () => {};');
  // Successful responses respect the capture budget.
  resolveFetch({ ok: true, json: async () => ({}) });
  await new Promise(setImmediate);
  assert.equal(timers.size, 1);
  assert.equal([...timers.values()][0].delay, 100);
  run('stopMedia()');

  window.IS_STATIC_CLOUD = true;
  run('beginLoop()');
  await Promise.resolve();
  resolveFetch({ ok: true, json: async () => ({}) });
  await new Promise(setImmediate);
  assert.equal([...timers.values()][0].delay, 500, 'Static inference reserves time for camera and UI');
  run('stopMedia()');
  window.IS_STATIC_CLOUD = false;

  let clearedPerception = 0;
  window.ARView.setPerception = (data) => { if (data) renders++; else clearedPerception++; };
  run('beginLoop()');
  await Promise.resolve();
  const clearsBeforeFail = clearedPerception;
  resolveFetch({ ok: false, status: 503 });
  await new Promise(setImmediate);
  assert.equal(run('running'), true, 'Camera preview stays open when obstacle AI fails');
  assert.equal(run('obstacleAiEnabled'), false, 'Backend inference failure disables obstacle AI and stops stale obstacle guidance');
  assert.ok(clearedPerception > clearsBeforeFail, 'Inference failure clears stale obstacle overlays');
  assert.equal(timers.size, 0, 'No further inference frames run while obstacle AI is off');
  run('setObstacleAiEnabled(true)');
  await Promise.resolve();
  assert.equal(run('obstacleAiEnabled'), true);
  run('stopMedia()');

  let grantCamera, stoppedTracks = 0;
  let cameraPrompts = 0;
  context.navigator.mediaDevices = { getUserMedia: () => { cameraPrompts++; return new Promise((resolve) => { grantCamera = resolve; }); } };
  run('ensureAudio = () => {}; startWebcam()');
  run('startWebcam()');
  assert.equal(cameraPrompts, 1, 'Repeated Start taps cannot open duplicate camera requests');
  run('stopMedia()');
  grantCamera({ getTracks: () => [{ stop() { stoppedTracks++; } }] });
  await new Promise(setImmediate);
  assert.equal(stoppedTracks, 1, 'Stop releases a camera granted after cancellation');
  assert.equal(run('running'), false);

  let rejectPlayback;
  context.Audio = class {
    pause() {}
    play() { return new Promise((_, reject) => { rejectPlayback = reject; }); }
  };
  element('voiceOn').checked = true;
  context.window.fallbacks = 0;
  run('fallbackBrowserSpeech = () => { window.fallbacks++; }; speakAlert("Turn left", true, { noLog: true })');
  run('hushVoice()');
  rejectPlayback(new Error('Delayed playback error'));
  await new Promise(setImmediate);
  assert.equal(context.window.fallbacks, 0, 'Delayed audio failures cannot restart speech after Stop all');
}

function testMap() {
  const counts = { polylineCreates: 0, routeUpdates: 0, hazardClears: 0, iconCreates: 0 };
  const layer = () => ({
    addTo() { return this; },
    setLatLngs() { counts.routeUpdates++; }, setLatLng() {}, setStyle() {},
    bindPopup() {}, getElement: () => ({ querySelector: () => ({ style: {} }) }),
  });
  const map = { invalidateSize() {} };
  const L = {
    map: () => map, tileLayer: layer,
    layerGroup: () => ({ ...layer(), clearLayers() { counts.hazardClears++; } }),
    polyline: () => { counts.polylineCreates++; return layer(); },
    polygon: layer, circleMarker: layer, marker: layer,
    divIcon: () => { counts.iconCreates++; return {}; },
  };
  const context = vm.createContext({
    window: { L, addEventListener() {} }, $: () => ({ style: {}, checked: false }), console,
    ResizeObserver: class { observe() {} },
  });
  const source = fs.readFileSync('web/nav.js', 'utf8');
  // Expose closure functions without running browser event wiring or network calls.
  vm.runInContext(source.slice(0, source.indexOf('  // ---------- wiring ----------'))
    + 'window.test = { NAV, setRoute, drawLeafletMap }; })();', context);
  const { NAV, setRoute, drawLeafletMap } = context.window.test;
  setRoute(Array.from({ length: 500 }, (_, i) => [11.56 + i * 0.00001, 104.9]));
  NAV.pos = { lat: 11.56, lon: 104.9 };
  NAV.hazards = [{ lat: 11.56, lon: 104.9, label: 'obstacle', blocked: true }];
  drawLeafletMap();
  for (let i = 0; i < 100; i++) drawLeafletMap();
  assert.equal(counts.polylineCreates, 2);
  // The walker cone changes each tick; neither route polyline changes.
  assert.equal(counts.routeUpdates, 100);
  assert.equal(counts.hazardClears, 1);
  assert.equal(counts.iconCreates, 1);
  setRoute([[11.57, 104.9], [11.58, 104.9]]);
  NAV.hazards = [];
  drawLeafletMap();
  assert.equal(counts.routeUpdates, 103, 'Route changes refresh both polylines and walker cone');
  assert.equal(counts.hazardClears, 2, 'Removed hazards disappear');
}

async function testMobileProfileAndImmediateSplitOpen() {
  const storage = new Map([['edge-nav-ai-active', '1']]);
  let pagehideHandler = null;
  let released = 0;
  const win = {
    addEventListener(name, fn) { if (name === 'pagehide') pagehideHandler = fn; },
    releaseBrowserPerception() { released++; },
  };
  vm.runInNewContext(fs.readFileSync('web/runtime_profile.js', 'utf8'), {
    window: win,
    navigator: { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) Mobile/15E148', platform: 'iPhone', maxTouchPoints: 5 },
    sessionStorage: {
      getItem: (k) => storage.has(k) ? storage.get(k) : null,
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
    },
  });
  assert.equal(win.EdgeRuntimeProfile.mobile, true);
  assert.equal(win.EdgeRuntimeProfile.depthAllowed, false, 'Phones disable background depth worker to prevent OOM reloads');
  assert.equal(win.EdgeRuntimeProfile.recovery, true, 'Interrupted in-flight AI session triggers low-memory recovery');
  assert.equal(win.EdgeRuntimeProfile.aiEnabled, false, 'Recovery boots with obstacle AI paused to break crash loops');
  assert.equal(win.EdgeRuntimeProfile.cameraWidth, 640);
  assert.equal(win.EdgeRuntimeProfile.captureWidth, 384);
  assert.equal(win.EdgeRuntimeProfile.inferencePeriodMs, 1000);
  pagehideHandler();
  assert.equal(released, 1);

  // Verify startNav opens split camera-map view immediately before /api/nav/start resolves.
  let resolveRoute;
  let openedSplit = 0;
  let startedCam = 0;
  let lastRenderContext = null;
  const els = new Map();
  const canvasCtx = { fillRect() {}, save() {}, restore() {}, setLineDash() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, arc() {}, fill() {} };
  const $ = (id) => {
    if (!els.has(id)) els.set(id, {
      checked: id === 'simWalk', hidden: true, textContent: '', innerHTML: '', value: 'balanced', style: {},
      classList: { add() {}, remove() {}, toggle() {} }, setAttribute() {}, addEventListener() {},
      getContext: () => canvasCtx,
    });
    return els.get(id);
  };
  const navWin = {
    addEventListener() {},
    MapNavigation: {
      open() { openedSplit++; },
      close() {},
      setMapNotice() {},
      setAiState() {},
      cameraState() {},
      render(_state, ctx) { lastRenderContext = ctx; },
    },
    ARView: { setSplitMode() {}, setEnabled() {}, setNavState() {}, isSplitMode: () => true },
  };
  const navSource = fs.readFileSync('web/nav.js', 'utf8');
  vm.runInNewContext(navSource.slice(0, navSource.indexOf('  // ---------- wiring ----------'))
    + 'window.test = { NAV, startNav }; })();', {
    window: navWin, $, SESSION: 'test-session', console, FormData, AbortController, performance: { now: () => 0 },
    requestAnimationFrame: (fn) => fn(), setTimeout, clearTimeout, setInterval: () => 1, clearInterval() {},
    running: false, startWebcam: () => { startedCam++; }, hushVoice() {}, speakAlert() {},
    getLangAndVoice: () => ({ lang: 'en' }), addLogLine() {},
    fetch: () => new Promise((resolve) => { resolveRoute = resolve; }),
  });
  const { NAV, startNav } = navWin.test;
  NAV.pos = { lat: 11.5682, lon: 104.8907 };
  NAV.accuracy = 8;
  NAV.positionTime = Date.now();
  const pendingStart = startNav({ name: 'Central Market', lat: 11.5664, lon: 104.8955, distance_m: 750 });
  assert.equal(openedSplit, 0, 'Stay in the two-column dashboard layout without full-screen takeover');
  assert.equal(NAV.mapNavMode, false);
  assert.equal(startedCam, 1, 'Camera starts inside the user tap gesture while route loads');
  assert.equal(NAV.routeLoading, true);
  assert.equal(lastRenderContext.routeLoading, true);
  assert.equal(lastRenderContext.hasRoute, false);

  resolveRoute({
    ok: true,
    json: async () => ({
      ok: true,
      points: [[11.5682, 104.8907], [11.5664, 104.8955]],
      distance_m: 750,
      comparison: { mode: 'balanced', safety_assessed: true },
      hazards: [],
      speak: 'Starting safe navigation.',
    }),
  });
  await pendingStart;
  assert.equal(NAV.routeLoading, false);
  assert.equal(NAV.active, true);
  assert.equal(lastRenderContext.routeLoading, false);
  assert.equal(lastRenderContext.hasRoute, true);
}

(async () => {
  await testCamera();
  testMap();
  await testMobileProfileAndImmediateSplitOpen();
  console.log('Camera scheduling, stale response, mobile memory profile, immediate split view, and incremental map checks passed.');
})().catch((error) => { console.error(error); process.exitCode = 1; });
