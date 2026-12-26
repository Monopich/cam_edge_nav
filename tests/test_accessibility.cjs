const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const elements = new Map();
const makeElement = () => ({
  textContent: '', onclick: null, attributes: {}, classes: new Set(),
  setAttribute(key, value) { this.attributes[key] = value; },
  getAttribute(key) { return this.attributes[key]; },
  classList: { contains: () => false, toggle() {} },
});
const get = (id) => {
  if (!elements.has(id)) elements.set(id, makeElement());
  return elements.get(id);
};
const saved = new Map([['edge-nav-large-text', 'true']]);
const calls = [];
const context = vm.createContext({
  document: { getElementById: get, documentElement: makeElement() }, window: {},
  localStorage: { getItem: (key) => saved.get(key), setItem: (key, value) => saved.set(key, value) },
  navigator: { vibrate: (value) => calls.push(['vibrate', value]) },
  running: false, ensureAudio() {},
  getLangAndVoice: () => ({ lang: 'en' }),
  speakAlert: (text) => calls.push(['speak', text]),
  stopMedia: () => calls.push(['camera-stop']), hushVoice: () => calls.push(['hush']),
});
context.window.stopWalkingNavigation = () => calls.push(['navigation-stop']);
vm.runInContext(fs.readFileSync('web/accessibility.js', 'utf8'), context);
assert.equal(get('btnLargeText').getAttribute('aria-pressed'), 'true', 'Restore text preference');
get('btnLargeText').onclick();
assert.equal(saved.get('edge-nav-large-text'), 'false');
assert.equal(get('btnLargeText').getAttribute('aria-pressed'), 'false');

let announcements = 0;
Object.defineProperty(get('guidanceAnnouncement'), 'textContent', {
  set() { announcements++; }, configurable: true,
});
context.window.announceWalkingGuidance('Turn left');
context.window.announceWalkingGuidance('Turn left');
assert.equal(announcements, 1, 'Repeated ticks must not repeat the same screen-reader announcement');
context.window.announceWalkingGuidance('Turn right');
assert.equal(announcements, 2);
context.window.updateCameraAccessibility('error');
assert.match(get('accessStatus').textContent, /Camera unavailable/);
assert.equal(get('escapeBanner').hidden, true);
get('btnRepeatGuidance').onclick();
assert.match(calls.at(-1)[1], /Start the camera/);
get('btnStopAll').onclick();
assert.deepEqual(calls.slice(-4), [['camera-stop'], ['hush'], ['navigation-stop'], ['vibrate', 0]]);
assert.match(get('accessStatus').textContent, /stopped/);

const html = fs.readFileSync('web/index.html', 'utf8');
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
assert.equal(ids.length, new Set(ids).size, 'Each control has a unique ID');
for (const id of ['btnStart', 'btnStop', 'btnMic', 'btnRepeatGuidance', 'btnStopAll', 'voiceSelect', 'navQuery']) {
  assert.ok(ids.includes(id), `Existing functionality retains ${id}`);
}
assert.match(html, /<label for="navQuery">/);
assert.ok(html.indexOf('class="telemetry"') < html.indexOf('class="viewport-card"'), 'Reading order prioritizes written guidance');
assert.match(html, /id="guidanceAnnouncement"[^>]*role="status"/);
assert.match(html, /id="navHeard"[^>]*role="status"/);
console.log('Accessible control, text preference, announcement, stop-all, and markup checks passed.');
