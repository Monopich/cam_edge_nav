// Verify static API interception and preservation of the Python backend.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('web/cloud_edge.js', 'utf8');

function runtime(local) {
  const requests = [];
  const realFetch = async (url) => {
    requests.push(url);
    return local
      ? new Response(JSON.stringify({ backend: 'python' }), { headers: { 'Content-Type': 'application/json' } })
      : new Response('Not found', { status: 404 });
  };
  const window = { location: { origin: 'https://example.static.hf.space' }, fetch: realFetch };
  vm.runInNewContext(source, { window, URL, Response, console, TextEncoder, Blob, document: {} });
  return { window, requests };
}

(async () => {
  const cloud = runtime(false);
  assert.equal((await cloud.window.fetch('/api/health')).ok, true, 'Health does not start or require a detector');
  const provider = await (await cloud.window.fetch('/api/nav/provider')).json();
  assert.equal(cloud.window.IS_STATIC_CLOUD, true);
  assert.equal(provider.safe_router, 'osm_safe_astar');
  assert.equal(provider.radius_m, 3000);
  const stop = await (await cloud.window.fetch('/api/nav/stop', { method: 'POST' })).json();
  assert.equal(stop.ok, true);
  const hazards = await (await cloud.window.fetch('/api/nav/hazards')).json();
  assert.deepEqual(hazards.hazards, []);
  assert.equal((await cloud.window.fetch('/api/unknown')).status, 404);
  await cloud.window.fetch('https://example.org/tiles');
  assert.ok(cloud.requests.includes('https://example.org/tiles'));

  const local = runtime(true);
  const response = await (await local.window.fetch('/api/nav/provider')).json();
  assert.equal(response.backend, 'python');
  assert.equal(local.window.IS_STATIC_CLOUD, undefined);
  console.log('Static runtime and Python backend passthrough checks passed.');
})().catch((err) => { console.error(err); process.exitCode = 1; });
