// Browser integration review against an isolated Edge CDP session on port 9223.
// Routes and video are explicit test fixtures; imagery is live. No device permissions are requested.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const path = require('node:path');
let reviewSocket;

(async () => {
  const tabs = await (await fetch('http://127.0.0.1:9223/json/list')).json();
  const tab = tabs.find(t => t.type === 'page' && t.url.startsWith('http://127.0.0.1:8080'));
  assert.ok(tab, 'Open the local app in the isolated review browser first');
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  reviewSocket = socket;
  await new Promise(resolve => socket.addEventListener('open', resolve, { once: true }));
  let id = 0;
  const pending = new Map(), errors = [];
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text);
    if (message.id) {
      const job = pending.get(message.id);
      pending.delete(message.id);
      message.error ? job.reject(new Error(message.error.message)) : job.resolve(message.result);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const current = ++id; pending.set(current, { resolve, reject });
    socket.send(JSON.stringify({ id: current, method, params }));
  });
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  };
  const until = async expression => {
    const deadline = Date.now() + 30000;
    while (Date.now() < deadline) {
      if (await evaluate(expression)) return;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    throw new Error('Timed out: ' + expression);
  };
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Network.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  const loaded = new Promise(resolve => {
    const listener = event => {
      if (JSON.parse(event.data).method !== 'Page.loadEventFired') return;
      socket.removeEventListener('message', listener);
      resolve();
    };
    socket.addEventListener('message', listener);
  });
  await send('Page.reload', { ignoreCache: true });
  await loaded;
  errors.length = 0;
  await until('Boolean(window.MapNavigation && window.getNavPose && window.L)');
  await evaluate(`(() => {
    window.__reviewState = 'navigating';
    const camera = document.createElement('canvas');
    camera.width = 960; camera.height = 540;
    const cameraContext = camera.getContext('2d');
    const drawTestFrame = () => {
      cameraContext.fillStyle = '#273a40'; cameraContext.fillRect(0,0,960,540);
      cameraContext.fillStyle = '#405352'; cameraContext.fillRect(0,240,960,300);
      cameraContext.fillStyle = '#87928b';
      cameraContext.beginPath(); cameraContext.moveTo(410,240); cameraContext.lineTo(550,240); cameraContext.lineTo(860,540); cameraContext.lineTo(100,540); cameraContext.fill();
      cameraContext.fillStyle = '#fff'; cameraContext.font = '24px sans-serif';
      cameraContext.fillText('CAMERA TEST FEED (no physical camera)',250,210);
    };
    drawTestFrame(); setInterval(drawTestFrame,150);
    navigator.mediaDevices.getUserMedia = async () => {
      window.__reviewCameraStream = camera.captureStream(8);
      return window.__reviewCameraStream;
    };
    navigator.mediaDevices.enumerateDevices = async () => [];
    const original = window.fetch;
    const points = [[11.5682,104.8907],[11.5682,104.8943],[11.5664,104.8943],[11.5664,104.8955]];
    const comparison = { mode: 'balanced', safety_assessed: true, detour_pct: 10, risk_reduction_pct: 35, high_risk_reduction_pct: 40, routes_differ: false };
    window.fetch = async (url, init) => {
      const name = String(url);
      const json = value => new Response(JSON.stringify(value), { headers: { 'Content-Type': 'application/json' } });
      if (name.endsWith('/api/perceive')) return json({ok:true,infer_ms:10,step:{action:'continue',objects:[],feedback_mode:'none',busyness_level:'clear',busyness_score:0,side_clearance_m:{left:4,ahead:4,right:4}},cue:{tts:'',ear_tap:{ear:'none',rate_hz:0},haptic:{intensity:'none',pattern_ms:[]}},metrics:{raw_detection_frames:0,spoken_alerts:0,alert_reduction_pct:0}});
      if (name.endsWith('/api/nav/search')) return json({ ok: true, candidates: [{ name: 'Central Market', address: 'Phnom Penh', lat: 11.5664, lon: 104.8955, distance_m: 750, prompt: 'Start walking to Central Market?' }], speak: '' });
      if (name.endsWith('/api/nav/start')) return json({ ok: true, points, distance_m: 750, duration_s: 540, comparison, hazards: [], speak: '' });
      if (name.endsWith('/api/nav/update')) return json({ ok: true, status: window.__reviewState, instruction: window.__reviewState === 'gps_weak' ? 'Location is uncertain. Walking directions paused until GPS improves.' : 'In 120 meters, turn right.', remaining_m: 750, remaining_text: '750 meters', eta_min: 9, next: { type: 'right', turn: 'Turn right', dist_m: 120 }, following: { type: 'left', turn: 'Turn left' }, steer: { ear: 'none', rate_hz: 0 }, comparison });
      if (name.endsWith('/api/nav/stop')) return json({ ok: true });
      return original(url, init);
    };
    document.getElementById('voiceSelect').value = 'en|en-US-AriaNeural';
    document.getElementById('voiceOn').checked = false;
    document.getElementById('btnRuppPreset').click();
    document.getElementById('simWalk').checked = true;
    document.getElementById('navQuery').value = 'Central Market';
    document.getElementById('btnNavSearch').click();
  })()`);
  await until('Boolean(document.querySelector("#navResults button"))');
  await evaluate('document.querySelector("#navResults button").click()');
  await until('document.body.classList.contains("map-navigation-mode") && document.getElementById("mapNavEta").textContent === "9 min"');
  await until('document.getElementById("video").videoWidth > 0 && !document.getElementById("video").paused');
  await until('(() => { const c=document.getElementById("overlay"); return Array.from(c.getContext("2d").getImageData(0,0,c.width,c.height).data).some((v,i)=>i%4===3&&v>0); })()');
  await until('document.querySelectorAll("#leafletMap img.leaflet-tile-loaded").length >= 4');
  await until('Array.from(document.querySelectorAll("#leafletMap img.leaflet-tile")).every(image => image.complete)');
  await new Promise(resolve => setTimeout(resolve, 500));
  fs.mkdirSync('runs/navigation-review', { recursive: true });
  const screenshot = async name => {
    const result = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
    const file = path.resolve('runs/navigation-review', name);
    fs.writeFileSync(file, Buffer.from(result.data, 'base64'));
    return file;
  };
  const mobile = await screenshot('mobile-navigation.png');
  const bounds = await evaluate(`(() => {
    const ids = ['cameraView','leafletMap','mapNavScreen','mapNavInstruction','btnMapExit','btnMapLayers','mapNavEta'];
    return Object.fromEntries(ids.map(id => { const r = document.getElementById(id).getBoundingClientRect(); return [id,{x:r.x,y:r.y,width:r.width,height:r.height}]; }));
  })()`);
  assert.equal(bounds.mapNavScreen.width, 390);
  assert.ok(Math.abs(bounds.cameraView.height - 844 * .52) < 2);
  assert.ok(Math.abs(bounds.mapNavScreen.height - (844 * .48 - 3)) < 2);
  assert.ok(bounds.leafletMap.y >= bounds.cameraView.y + bounds.cameraView.height);
  assert.ok(bounds.mapNavInstruction.y < bounds.cameraView.height, 'Turn instructions overlay the camera');
  assert.ok(bounds.btnMapExit.y + bounds.btnMapExit.height <= 844);
  await evaluate('document.getElementById("btnMapVoice").click()');
  assert.equal(await evaluate('document.getElementById("btnMapVoice").getAttribute("aria-pressed")'), 'true');
  await evaluate('document.getElementById("btnMapLayers").click()');
  assert.equal(await evaluate('document.getElementById("btnMapLayers").getAttribute("aria-pressed")'), 'false');
  await evaluate('document.getElementById("btnMapOverview").click()');
  assert.equal(await evaluate('document.getElementById("btnMapRecenter").getAttribute("aria-pressed")'), 'false');
  await evaluate('document.getElementById("btnSplitCamera").click()');
  assert.equal(await evaluate('document.getElementById("splitCameraPlaceholder").hidden'), false);
  assert.equal(await evaluate('document.getElementById("video").srcObject'), null);
  await evaluate('document.getElementById("btnSplitCamera").click()');
  await until('document.getElementById("video").srcObject !== null && !document.getElementById("video").paused');
  await evaluate('window.__reviewState = "gps_weak"');
  await until('document.getElementById("mapNavEta").textContent === "Paused"');
  await until('(() => { const c=document.getElementById("overlay"); return Array.from(c.getContext("2d").getImageData(0,0,c.width,c.height).data).every((v,i)=>i%4!==3||v===0); })()');
  const paused = await screenshot('paused-navigation.png');
  assert.equal(await evaluate('window.navTap'), null);
  await evaluate('window.__reviewState = "navigating"');
  await until('document.getElementById("mapNavEta").textContent === "9 min"');
  await send('Emulation.setDeviceMetricsOverride', { width: 844, height: 390, deviceScaleFactor: 1, mobile: true });
  await new Promise(resolve => setTimeout(resolve, 300));
  const landscape = await screenshot('landscape-navigation.png');
  await evaluate('document.getElementById("btnMapDashboard").click()');
  assert.equal(await evaluate('document.body.classList.contains("map-navigation-mode")'), false);
  await evaluate('document.getElementById("btnResumeMap").click()');
  assert.equal(await evaluate('document.body.classList.contains("map-navigation-mode")'), true);
  await evaluate('document.getElementById("btnMapExit").click()');
  assert.equal(await evaluate('document.body.classList.contains("map-navigation-mode")'), false);
  assert.equal(await evaluate('window.navTap'), null);
  await evaluate('document.getElementById("btnStopAll").click()');
  assert.equal(await evaluate('document.getElementById("video").srcObject'), null);
  assert.deepEqual(errors, [], 'No browser runtime exceptions');
  console.log(JSON.stringify({ screenshots: [mobile, paused, landscape], bounds, browser_errors: errors,
    verified: ['automatic camera-top/map-bottom split','AR over a test video stream','satellite tiles','camera stop/restart','voice toggle','street map toggle','route overview','GPS pause','dashboard return','resume map','exit','stop all releases camera'] }, null, 2));
  socket.close();
})().catch(error => { reviewSocket?.close(); console.error(error); process.exitCode = 1; });
