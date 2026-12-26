const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const start = [11.568, 104.89], end = [11.568, 104.894];

function runtime(routeResponse, graphResponse) {
  const window = { location: { origin: 'https://example.static.hf.space' }, fetch: async url => {
    if (String(url).includes('routed-foot')) return new Response(JSON.stringify(
      typeof routeResponse === 'function' ? await routeResponse() : routeResponse));
    if (String(url).includes('interpreter') && graphResponse) return new Response(JSON.stringify(graphResponse));
    return new Response('', { status: 503 });
  } };
  const source = fs.readFileSync('web/cloud_edge.js', 'utf8');
  const tail = source.lastIndexOf('})();');
  vm.runInNewContext(source.slice(0, tail) +
    'window.test = { computeSafeRouteBrowser, buildBrowserNav, stepBrowserNav, recordHazard };' + source.slice(tail),
    { window, URL, Response, console, performance, document: {} });
  return window;
}
const route = { code: 'Ok', routes: [{ distance: 436, duration: 400,
  geometry: { coordinates: [[start[1], start[0]], [end[1], end[0]]] },
  legs: [{ steps: [{ distance: 50, maneuver: { modifier: 'right', location: [104.892, 11.568] } }] }] }] };

async function browserRouting() {
  for (const invalid of [{ code: 'NoRoute', routes: [] }, { code: 'Ok', routes: [{ distance: 100 }] }]) {
    const window = runtime(invalid);
    const fd = new FormData();
    Object.entries({ lat: start[0], lon: start[1], dest_lat: end[0], dest_lon: end[1], lang: 'en' })
      .forEach(([key, value]) => fd.append(key, value));
    assert.equal((await window.fetch('/api/nav/start', { body: fd })).status, 503);
    assert.equal((await (await window.fetch('/api/nav/update', { body: fd })).json()).status, 'idle');
  }
  const window = runtime(route), api = window.test;
  const fallback = await api.computeSafeRouteBrowser(...start, ...end);
  assert.equal(fallback.approx, false);
  assert.equal(fallback.safety_assessed, false);
  assert.equal(fallback.comparison.risk_reduction_pct, null);
  assert.equal(fallback.steps[0].type, 'right', 'Fallback retains turn instructions');
  for (const lang of ['en', 'km']) {
    const live = runtime(route);
    const fd = new FormData();
    Object.entries({ lat: start[0], lon: start[1], dest_lat: end[0], dest_lon: end[1], lang })
      .forEach(([key, value]) => fd.append(key, value));
    const response = await live.fetch('/api/nav/start', { body: fd });
    assert.equal(response.status, 200, 'Valid fallback can start navigation');
    const data = await response.json();
    assert.equal(data.comparison.safety_assessed, false);
    assert.ok(lang === 'km' ? /[\u1780-\u17ff]/.test(data.speak) : data.speak.includes('not been assessed'));
    assert.ok(!data.speak.includes('???'), 'Khmer messages retain Unicode text');
  }
  const nav = api.buildBrowserNav(fallback, 'Gate', ...end, 'en', 'balanced');
  for (const accuracy of [NaN, 31, 150, -1]) {
    const state = api.stepBrowserNav(nav, ...end, 90, accuracy);
    assert.equal(state.status, 'gps_weak');
    assert.equal(state.steer.ear, 'none');
    assert.equal(nav.progress, 0);
  }
  assert.notEqual(api.stepBrowserNav(nav, end[0] + 0.001, end[1], 90, 5).status, 'arrived',
    'Projection beyond the destination from another street is not arrival');
  nav.routePaused = true;
  assert.equal(api.stepBrowserNav(nav, ...end, 90, 5).status, 'route_unavailable');
  api.recordHazard(start[0], 104.892, null, 'open_drain', 0, 1);
  await assert.rejects(api.computeSafeRouteBrowser(...start, ...end), /No mapped walking route/);

  const graph = { elements: [
    { type: 'node', id: 1, lat: start[0], lon: start[1] },
    { type: 'node', id: 2, lat: end[0], lon: end[1] },
    { type: 'way', id: 10, nodes: [1, 2], tags: { highway: 'footway' } },
  ] };
  const blocked = runtime(route, graph).test;
  blocked.recordHazard(start[0], 104.892, null, 'open_drain', 0, 1);
  for (const mode of ['balanced', 'shortest', 'safest']) {
    await assert.rejects(blocked.computeSafeRouteBrowser(...start, ...end, mode), /confirmed blockage/);
  }

  // OSRM fallback accepts realistic POI centroid snapping (~80 m) but rejects > 350 m snaps.
  const snappedRoute = { code: 'Ok', routes: [{ distance: 436, duration: 400,
    geometry: { coordinates: [[start[1], start[0] + 0.0007], [end[1], end[0] + 0.0007]] }, legs: [] }] };
  const snapped = await runtime(snappedRoute).test.computeSafeRouteBrowser(...start, ...end);
  assert.equal(snapped.provider, 'osrm_fallback');

  const tooFarRoute = { code: 'Ok', routes: [{ distance: 436, duration: 400,
    geometry: { coordinates: [[start[1], start[0] + 0.004], [end[1], end[0]]] }, legs: [] }] };
  await assert.rejects(runtime(tooFarRoute).test.computeSafeRouteBrowser(...start, ...end), /No mapped walking route/);

  // Secondary OSRM mirror succeeds when routing.openstreetmap.de is unavailable.
  const backupWindow = { location: { origin: 'https://example.static.hf.space' }, fetch: async url => {
    if (String(url).includes('project-osrm.org')) return new Response(JSON.stringify(route));
    return new Response('', { status: 503 });
  } };
  const source = fs.readFileSync('web/cloud_edge.js', 'utf8');
  const tail = source.lastIndexOf('})();');
  vm.runInNewContext(source.slice(0, tail) +
    'window.test = { computeSafeRouteBrowser };' + source.slice(tail),
    { window: backupWindow, URL, Response, console, performance, document: {} });
  const backup = await backupWindow.test.computeSafeRouteBrowser(...start, ...end);
  assert.equal(backup.provider, 'osrm_fallback');
}

async function frontendPauses() {
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, { checked: false, style: {}, classList: { add() {}, toggle() {} } });
    return elements.get(id);
  };
  let requests = 0, announcements = 0;
  const window = { addEventListener() {}, ARView: { setNavState(value) { assert.equal(value, null); } } };
  const source = fs.readFileSync('web/nav.js', 'utf8');
  vm.runInNewContext(source.slice(0, source.indexOf('  // ---------- wiring ----------')) +
    'window.test = { NAV, navTick, pauseNavigation }; })();', {
      window, $, console, getLangAndVoice: () => ({ lang: 'en' }),
      speakAlert() { announcements++; }, fetch() { requests++; },
    });
  const { NAV, navTick } = window.test;
  Object.assign(NAV, { active: true, pos: { lat: start[0], lon: start[1] }, accuracy: 5,
    positionTime: Date.now() - 16000 });
  window.navTap = { ear: 'left' };
  await navTick();
  await navTick();
  assert.equal(requests, 0, 'Stale fixes never reach navigation updates');
  assert.equal(announcements, 1, 'Repeated paused ticks do not repeat speech');
  assert.equal(window.navTap, null);
  assert.equal(NAV.last.status, 'gps_weak');
  assert.equal(window.getNavPose(), null, 'Stale fixes never geotag camera hazards');
  NAV.positionTime = Date.now(); NAV.accuracy = 100;
  assert.equal(window.getNavPose(), null, 'Weak fixes never geotag camera hazards');
}

async function cancelledRoutesStayStopped() {
  for (const abortRequest of [true, false]) {
    let release;
    const window = runtime(() => new Promise(resolve => { release = resolve; }));
    const fd = new FormData();
    Object.entries({ lat: start[0], lon: start[1], dest_lat: end[0], dest_lon: end[1] })
      .forEach(([key, value]) => fd.append(key, value));
    const controller = new AbortController();
    const request = window.fetch('/api/nav/start', { body: fd, signal: controller.signal });
    const rejected = assert.rejects(request, { name: 'AbortError' });
    await new Promise(setImmediate);
    if (abortRequest) controller.abort();
    else await window.fetch('/api/nav/stop', { method: 'POST' });
    release(route);
    await rejected;
    await new Promise(setImmediate);
    assert.equal((await (await window.fetch('/api/nav/update', { body: fd })).json()).status, 'idle',
      'Delayed route results cannot restart cancelled navigation');
  }
}

function evaluation() {
  const window = {};
  vm.runInNewContext(fs.readFileSync('web/evaluation.js', 'utf8'), {
    window, document: { getElementById: () => null }, navigator: { userAgent: 'Test phone' },
  });
  assert.equal(window.getPrototypeReport().capture_to_result_ms.p95, null);
  for (const ms of [40, 20, 50, 10, 30]) window.recordPrototypeFrame(ms, { infer_ms: 5, step: { action: 'continue' } });
  window.recordPrototypeEvent('navigation_paused', { reason: 'gps_weak' });
  const report = window.getPrototypeReport();
  assert.equal(report.capture_to_result_ms.p50, 30);
  assert.equal(report.capture_to_result_ms.p95, 50);
  report.frames.length = 0;
  assert.equal(window.getPrototypeReport().frames.length, 5, 'Reports do not expose mutable samples');
}

async function coarseGpsStillRendersRouteOnMap() {
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) {
      elements.set(id, {
        checked: false, hidden: true, textContent: '', innerHTML: '', value: 'balanced', style: {},
        classList: { add() {}, remove() {}, toggle() {} }, setAttribute() {}, addEventListener() {},
        appendChild(child) { (this.children ||= []).push(child); },
      });
    }
    return elements.get(id);
  };
  let fitCalls = 0, startCalls = 0, updateCalls = 0, pinUpdates = 0, polylineDraws = 0;
  const layer = () => ({
    addTo() { return this; },
    setLatLngs(pts) { if (pts?.length >= 2) polylineDraws++; },
    setLatLng() { pinUpdates++; },
    setIcon() { pinUpdates++; },
    setOpacity() {},
    setStyle() {},
    bindPopup() {},
    clearLayers() {},
    getElement: () => ({ querySelector: () => ({ style: {} }) }),
  });
  const map = {
    invalidateSize() {},
    createPane: () => ({ style: {} }),
    getPane: () => ({ style: {} }),
    fitBounds() { fitCalls++; },
    setView() {},
  };
  const L = {
    map: () => map, tileLayer: layer, layerGroup: layer,
    polyline: (pts) => { if (pts?.length >= 2) polylineDraws++; return layer(); },
    polygon: layer, circleMarker: layer,
    marker: () => { pinUpdates++; return layer(); },
    divIcon: (opts) => opts,
    latLngBounds: (pts) => pts,
  };
  const document = {
    createElement: () => ({
      className: '', textContent: '', innerHTML: '', onclick: null,
      setAttribute() {}, appendChild(child) { (this.children ||= []).push(child); },
    }),
  };
  const window = { L, addEventListener() {}, EdgeRuntimeProfile: { mobile: false }, ARView: { setNavState() {} } };
  const source = fs.readFileSync('web/nav.js', 'utf8');
  vm.runInNewContext(source.slice(0, source.indexOf('  // ---------- wiring ----------')) +
    'window.test = { NAV, renderResults, startNav, navTick }; })();', {
      window, document, $, SESSION: 'coarse-gps-test', console, FormData, AbortController,
      performance: { now: () => 0 }, setTimeout, clearTimeout, setInterval: () => 1, clearInterval() {},
      hushVoice() {}, ensureAudio() {}, addLogLine() {}, speakAlert() {},
      getLangAndVoice: () => ({ lang: 'km' }),
      navigator: { geolocation: { watchPosition: () => 1 } },
      fetch: async (url) => {
        if (String(url).includes('/api/nav/start')) {
          startCalls++;
          return {
            ok: true,
            json: async () => ({
              ok: true,
              points: [start, [11.5681, 104.8920], end],
              baseline_points: [start, end],
              distance_m: 707,
              duration_s: 600,
              initial_state: { status: 'navigating', instruction: 'បន្តទៅមុខ 120 ម៉ែត្រ រួចបត់ស្តាំ', remaining_m: 707, remaining_text: '707 ម៉ែត្រ', eta_min: 10, next: { type: 'right', turn: 'បត់ស្តាំ', dist_m: 120 } },
              comparison: { mode: 'balanced', safety_assessed: true, routes_differ: true },
              hazards: [],
              speak: 'ចាប់ផ្តើមនាំផ្លូវទៅ RUPP',
            }),
          };
        }
        if (String(url).includes('/api/nav/update')) updateCalls++;
        return { ok: true, json: async () => ({ ok: true }) };
      },
    });
  const { NAV, renderResults, startNav, navTick } = window.test;
  // Simulate desktop / indoor Wi-Fi location with >30m uncertainty and Simulate walk OFF
  Object.assign(NAV, {
    pos: { lat: start[0], lon: start[1] },
    accuracy: 150,
    positionTime: Date.now(),
    candidates: [{ name: 'សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ (RUPP)', address: 'Phnom Penh', lat: end[0], lon: end[1], distance_m: 707 }],
    idx: 0,
  });
  renderResults();
  assert.ok(pinUpdates >= 1, 'Search results immediately preview destination pin on map');
  assert.ok(fitCalls >= 1, 'Search results frame origin and destination on map');
  const fitBeforeStart = fitCalls;

  // Clicking the candidate card itself (or Go) starts and renders the route even with 150m accuracy
  await startNav(NAV.candidates[0]);
  assert.equal(startCalls, 1, 'Coarse GPS must not block /api/nav/start route calculation');
  assert.equal(NAV.active, true);
  assert.equal(NAV.points.length, 3, 'Route points are loaded for map rendering');
  assert.equal(NAV.follow, false, 'Keep full route overview framed instead of snapping to zoom 17');
  assert.ok(polylineDraws >= 2, 'Google-Maps-style route polyline and outline are drawn on map');
  assert.ok(fitCalls > fitBeforeStart, 'Map fits full route bounds from origin to destination');
  assert.equal($('inlineRouteBadge').hidden, false, 'Route summary badge is visible on map');
  assert.equal($('btnStartSimWalk').hidden, false, 'One-click Simulate walk button appears when live GPS is coarse');

  // Subsequent live guidance tick on desktop PC keeps route + initial turn instruction without GPS error!
  await navTick();
  assert.equal(updateCalls, 0, 'Coarse GPS still pauses live step progression');
  assert.equal(NAV.points.length, 3, 'Paused live guidance never erases the displayed map route');
  assert.equal($('navNextText').textContent, 'បន្តទៅមុខ 120 ម៉ែត្រ រួចបត់ស្តាំ', 'Desktop PC shows turn direction instead of GPS error');
  assert.equal($('navHeard').textContent, '', 'Desktop PC does not show GPS weak error banner');
}

(async () => {
  await browserRouting(); await frontendPauses(); await coarseGpsStillRendersRouteOnMap(); await cancelledRoutesStayStopped(); evaluation();
  console.log('Route failure, blocked fallback, weak/stale GPS, coarse-GPS map route display, paused AR, and session measurement checks passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
