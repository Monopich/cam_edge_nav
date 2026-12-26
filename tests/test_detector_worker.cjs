const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function testClient() {
  const workers = [];
  class Worker {
    constructor(url, options) {
      assert.match(url, /detector_worker\.js/);
      assert.equal(options.type, 'module');
      this.messages = [];
      workers.push(this);
    }
    postMessage(message) { this.messages.push(message); }
    terminate() { this.terminated = true; }
    reply(predictions) {
      this.onmessage({ data: { id: this.messages.at(-1).id, predictions } });
    }
  }
  const window = {
    location: { origin: 'https://example.static.hf.space' },
    fetch: async () => new Response('', { status: 404 }),
  };
  vm.runInNewContext(fs.readFileSync('web/cloud_edge.js', 'utf8'), {
    window, Worker, Response, URL, Blob, DOMException, console,
    performance, document: { getElementById: () => null },
  });
  function perceive(signal) {
    const fd = new FormData();
    fd.append('frame', new Blob(['x'.repeat(600)]));
    return window.fetch('/api/perceive', { body: fd, signal });
  }
  const first = perceive();
  await new Promise(setImmediate);
  assert.equal(workers.length, 1);
  assert.ok(workers[0].messages[0].blob instanceof Blob);
  workers[0].reply([]);
  assert.equal((await first).ok, true);
  const controller = new AbortController();
  const second = perceive(controller.signal);
  await new Promise(setImmediate);
  assert.equal(workers.length, 1, 'Reuse the loaded model between frames');
  const cancelled = assert.rejects(second, { name: 'AbortError' });
  controller.abort();
  await cancelled;
  assert.equal(workers[0].terminated, true, 'Stop releases the worker CPU and model');
  const retry = perceive();
  await new Promise(setImmediate);
  assert.equal(workers.length, 2, 'Restart creates a fresh worker');
  workers[0].reply([{ label: 'stale' }]);
  workers[1].onerror({ preventDefault() {}, message: 'Worker unavailable' });
  await assert.rejects(retry, /Worker unavailable/);
  assert.equal(workers[1].terminated, true);
}

async function testWorker() {
  let loads = 0, releases = 0, fail = false;
  const messages = [];
  const env = { backends: { onnx: { wasm: {} } } };
  const context = vm.createContext({
    self: { postMessage: (message) => messages.push(message) },
    URL: { createObjectURL: () => 'blob:frame', revokeObjectURL: () => releases++ },
    loadModule: async () => ({ env, pipeline: async () => {
      loads++;
      return async () => {
        if (fail) throw new Error('Inference failed');
        return [{ label: 'person', score: 0.8 }];
      };
    } }),
  });
  const source = fs.readFileSync('web/detector_worker.js', 'utf8')
    .replace(/import\("https:[^"]+"\)/, 'loadModule()');
  vm.runInContext(source, context);
  await context.self.onmessage({ data: { id: 1, blob: {} } });
  assert.equal(messages[0].predictions[0].label, 'person');
  fail = true;
  await context.self.onmessage({ data: { id: 2, blob: {} } });
  assert.equal(loads, 1);
  assert.equal(env.backends.onnx.wasm.numThreads, 1);
  assert.equal(messages[1].error, 'Inference failed');
  assert.equal(releases, 2, 'Both success and failure release frame URLs');

  // Mobile worker must disable ORT CPU arena retention and never fall back to larger unquantized models.
  const mobileAttempts = [];
  const mobileMessages = [];
  const mobileContext = vm.createContext({
    self: { postMessage: (message) => mobileMessages.push(message) },
    URL: { createObjectURL: () => 'blob:frame', revokeObjectURL() {} },
    loadModule: async () => ({ env, pipeline: async (_task, modelId, opts) => {
      mobileAttempts.push({ modelId, opts });
      throw new Error('WASM OOM');
    } }),
  });
  vm.runInContext(source, mobileContext);
  await mobileContext.self.onmessage({ data: { id: 3, blob: {}, mobile: true } });
  assert.equal(mobileAttempts.length, 1, 'Phones do not retry unquantized or second detector models on OOM');
  assert.equal(mobileAttempts[0].opts.dtype, 'q8');
  assert.equal(mobileAttempts[0].opts.session_options.enableCpuMemArena, false);
  assert.equal(mobileAttempts[0].opts.session_options.enableMemPattern, false);
  assert.match(mobileMessages[0].error, /WASM OOM/);
}

async function testBrowserObstacleAvoidanceAndDepthFusion() {
  const workers = [];
  class Worker {
    constructor(url, options) {
      this.url = url;
      this.options = options;
      this.messages = [];
      workers.push(this);
    }
    postMessage(message) { this.messages.push(message); }
    terminate() { this.terminated = true; }
    reply(payload) {
      this.onmessage({ data: { id: this.messages.at(-1).id, ...payload } });
    }
  }
  const window = {
    location: { origin: 'https://example.static.hf.space' },
    fetch: async () => new Response('', { status: 404 }),
  };
  vm.runInNewContext(fs.readFileSync('web/cloud_edge.js', 'utf8'), {
    window, Worker, Response, URL, Blob, DOMException, console,
    performance, document: { getElementById: () => null },
  });

  // 1) Dining table intruding on the right half of the central corridor must steer LEFT (bear_left), not into the table!
  const fd1 = new FormData();
  fd1.append('frame', new Blob(['x'.repeat(600)]));
  fd1.append('depth_pillars', 'true');
  fd1.append('lang', 'en');
  const p1 = window.fetch('/api/perceive', { body: fd1 });
  await new Promise(setImmediate);
  assert.equal(workers.length, 1);
  workers[0].reply({
    model: 'D-FINE Nano ONNX',
    predictions: [{ label: 'dining table', score: 0.74, box: { xmin: 0.46, ymin: 0.42, xmax: 0.84, ymax: 0.88 } }],
  });
  const res1 = await (await p1).json();
  assert.equal(res1.step.action, 'bear_left');
  assert.equal(res1.step.escape_side, 'left');

  // Reset session state before testing standalone depth-pillar scenario
  await window.fetch('/api/reset', { method: 'POST' });

  // 2) Warm detector frame + subsequent frame with depth_pillars=true spawns background depth_worker.js
  const fdWarm = new FormData();
  fdWarm.append('frame', new Blob(['x'.repeat(600)]));
  fdWarm.append('depth_pillars', 'true');
  const pWarm = window.fetch('/api/perceive', { body: fdWarm });
  await new Promise(setImmediate);
  workers[0].reply({ model: 'D-FINE Nano ONNX', predictions: [] });
  await pWarm;

  const fd2 = new FormData();
  fd2.append('frame', new Blob(['x'.repeat(600)]));
  fd2.append('depth_pillars', 'true');
  fd2.append('lang', 'km');
  const p2 = window.fetch('/api/perceive', { body: fd2 });
  await new Promise(setImmediate);
  workers[0].reply({ model: 'D-FINE Nano ONNX', predictions: [] });
  await p2;
  assert.equal(workers.length, 2, 'Background depth worker starts non-blockingly after warm object detector');
  assert.match(workers[1].url, /depth_worker\.js/);

  // Feed synthetic disparity grid with a close left-center vertical pillar (high disparity = close)
  const gw = 64, gh = 48;
  const grid = new Float32Array(gw * gh).fill(1.0);
  for (let y = 0; y < gh; y++) {
    if (y >= Math.floor(gh * 0.84)) {
      for (let x = 0; x < gw; x++) grid[y * gw + x] = 2.0; // open floor anchor ~1.85 m
    }
    for (let x = 18; x < 28; x++) grid[y * gw + x] = 2.8;  // close pillar ~1.3 m at x in [0.28, 0.44]
  }
  workers[1].reply({ grid, gw, gh, depthMs: 42 });

  const fd3 = new FormData();
  fd3.append('frame', new Blob(['x'.repeat(600)]));
  fd3.append('depth_pillars', 'true');
  fd3.append('lang', 'km');
  const p3 = window.fetch('/api/perceive', { body: fd3 });
  await new Promise(setImmediate);
  workers[0].reply({ model: 'D-FINE Nano ONNX', predictions: [] });
  const res3 = await (await p3).json();
  assert.equal(res3.step.objects[0].label, 'pillar_pole');
  assert.equal(res3.step.objects[0].src, 'depth');
  assert.equal(res3.step.action, 'bear_right');
  assert.equal(res3.cue.tts, 'សសរ គេចស្តាំ។');

  // 3) Mobile profile must never construct depth_worker.js even if depth_pillars=true is sent
  const mobileWorkers = [];
  class MobileWorker {
    constructor(url) { this.url = url; this.messages = []; mobileWorkers.push(this); }
    postMessage(msg) { this.messages.push(msg); }
    terminate() {}
    reply(payload) { this.onmessage({ data: { id: this.messages.at(-1).id, ...payload } }); }
  }
  const mobileWindow = {
    EdgeRuntimeProfile: { mobile: true, depthAllowed: false },
    location: { origin: 'https://example.static.hf.space' },
    fetch: async () => new Response('', { status: 404 }),
  };
  vm.runInNewContext(fs.readFileSync('web/cloud_edge.js', 'utf8'), {
    window: mobileWindow, Worker: MobileWorker, Response, URL, Blob, DOMException, console,
    performance, document: { getElementById: () => null },
  });
  for (let i = 0; i < 3; i++) {
    const fdM = new FormData();
    fdM.append('frame', new Blob(['x'.repeat(600)]));
    fdM.append('depth_pillars', 'true');
    const pM = mobileWindow.fetch('/api/perceive', { body: fdM });
    await new Promise(setImmediate);
    mobileWorkers[0].reply({ model: 'D-FINE Nano ONNX', predictions: [] });
    await pM;
  }
  assert.equal(mobileWorkers.length, 1, 'Phones keep only the quantized object detector worker');
  assert.equal(mobileWorkers[0].messages[0].mobile, true);
}

async function testDepthWorkerScript() {
  let releases = 0;
  const messages = [];
  const env = { backends: { onnx: { wasm: {} } } };
  const context = vm.createContext({
    Float32Array,
    performance,
    self: { postMessage: (msg) => messages.push(msg) },
    URL: { createObjectURL: () => 'blob:depth', revokeObjectURL: () => releases++ },
    loadModule: async () => ({
      env,
      pipeline: async () => async () => ({
        predicted_depth: { dims: [16, 16], data: new Float32Array(256).fill(2.5) },
      }),
    }),
  });
  const source = fs.readFileSync('web/depth_worker.js', 'utf8')
    .replace(/import\("https:[^"]+"\)/, 'loadModule()');
  vm.runInContext(source, context);
  await context.self.onmessage({ data: { id: 7, blob: {} } });
  assert.equal(messages[0].gw, 64);
  assert.equal(messages[0].gh, 48);
  assert.equal(messages[0].grid.length, 64 * 48);
  assert.equal(releases, 1);
}

(async () => {
  await testClient();
  await testWorker();
  await testBrowserObstacleAvoidanceAndDepthFusion();
  await testDepthWorkerScript();
  console.log('Detector worker reuse, abort, restart, error, frame cleanup, and depth-obstacle fusion checks passed.');
})().catch((error) => { console.error(error); process.exitCode = 1; });
