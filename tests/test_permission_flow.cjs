const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

(async () => {
  const counts = { gps: 0, watches: 0, compass: 0, mic: 0, speech: 0 };
  let grantPosition;
  const elements = new Map();
  const $ = (id) => {
    if (!elements.has(id)) elements.set(id, {
      checked: false, style: {}, value: '', addEventListener() {}, setAttribute() {},
      classList: { add() {}, remove() {} },
    });
    return elements.get(id);
  };
  class SpeechRecognition {
    start() { counts.speech++; }
    stop() { this.onend(); }
  }
  const window = { addEventListener() {}, IS_STATIC_CLOUD: true, SpeechRecognition };
  const context = vm.createContext({
    window, $, console, getLangAndVoice: () => ({ lang: 'en' }), hushVoice() {},
    navigator: {
      mediaDevices: { getUserMedia: async () => { counts.mic++; throw new Error('Unexpected mic request'); } },
      geolocation: {
        getCurrentPosition(success) { counts.gps++; grantPosition = success; },
        watchPosition() { counts.watches++; return 1; },
      },
    },
    DeviceOrientationEvent: { requestPermission: async () => { counts.compass++; throw new Error('Denied'); } },
  });
  const source = fs.readFileSync('web/nav.js', 'utf8');
  vm.runInContext(source.slice(0, source.indexOf('  // ---------- wiring ----------'))
    + 'window.test = { ensurePosition, startGps, listenOnce, listenAfterSpeech, NAV }; })();', context);
  const api = window.test;
  assert.equal(counts.gps, 0);
  const first = api.ensurePosition();
  const second = api.ensurePosition();
  assert.equal(first, second, 'Concurrent location needs share one browser request');
  assert.equal(counts.gps, 1);
  grantPosition({ coords: { latitude: 11.56, longitude: 104.9, accuracy: 10 } });
  await first;
  await api.ensurePosition();
  api.startGps();
  assert.equal(counts.watches, 1, 'Only one GPS watcher runs');
  await window.requestCompassPermission();
  await new Promise(setImmediate);
  window.requestCompassPermission();
  assert.equal(counts.compass, 1, 'Compass rejection cannot trigger repeated prompts');
  api.listenAfterSpeech(() => {});
  assert.equal(counts.mic + counts.speech, 0, 'Search results never automatically open microphone');
  await api.listenOnce(() => {});
  assert.equal(counts.speech, 1);
  assert.equal(counts.mic, 0, 'Static voice goes directly to browser recognition');
  assert.equal(counts.compass, 1, 'Voice does not trigger compass access');
  await api.listenOnce(() => {});
  assert.equal(counts.speech, 1, 'Tapping active microphone stops instead of starting another session');
  assert.doesNotMatch(source.slice(source.indexOf('  // ---------- wiring ----------')), /\n  startGps\(\);/);
  console.log('On-demand permissions, shared GPS, explicit voice and static speech checks passed.');
})().catch((error) => { console.error(error); process.exitCode = 1; });
