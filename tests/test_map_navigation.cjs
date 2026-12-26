const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    const classes = new Set(), attributes = new Map();
    elements.set(id, { hidden: true, textContent: '',
      classList: { add: c => classes.add(c), remove: c => classes.delete(c),
        toggle(c, value) { if (value) classes.add(c); else classes.delete(c); }, contains: c => classes.has(c) },
      setAttribute: (k, v) => attributes.set(k, v), getAttribute: k => attributes.get(k),
      addEventListener(name, fn) { this[name] = fn; }, focus() { this.focused = true; } });
  }
  return elements.get(id);
}
const window = {};
vm.runInNewContext(fs.readFileSync('web/map_navigation.js', 'utf8'), {
  window, document: { getElementById: element, body: element('body'), addEventListener() {} },
  setTimeout: () => 1, clearTimeout() {},
});
const ui = window.MapNavigation;
let exits = 0, destinations = 0, aiToggles = 0;
ui.configure({ exit: () => exits++, destination: () => destinations++, ai: () => aiToggles++ });
ui.open();
assert.equal(element('mapNavScreen').hidden, false);
assert.equal(element('body').classList.contains('map-navigation-mode'), true);
ui.render({}, { lang: 'en', hasRoute: false, routeLoading: false });
assert.equal(element('mapNavInstruction').textContent, 'Choose a destination');
assert.equal(element('mapNavEta').textContent, 'Ready');
assert.equal(element('btnSplitDestination').hidden, false);
element('btnSplitDestination').click();
assert.equal(destinations, 1);

ui.render({}, { lang: 'en', destination: 'Market', distance: 750, hasRoute: false, routeLoading: true });
assert.equal(element('mapNavInstruction').textContent, 'Finding walking route…');
assert.equal(element('mapNavEta').textContent, 'Routing…');
assert.equal(element('btnSplitDestination').hidden, true);

ui.setAiState(false, 'Obstacle AI paused for phone memory');
assert.equal(element('btnSplitAi').getAttribute('aria-pressed'), 'false');
assert.equal(element('btnSplitAi').textContent, 'AI off');
assert.equal(element('mapNavNotice').textContent, 'Obstacle AI paused for phone memory');
ui.setAiState(false);
assert.equal(element('mapNavNotice').textContent, 'Obstacle AI paused for phone memory', 'Re-sync without reason preserves active AI notice');
ui.setAiState(true);
assert.equal(element('btnSplitAi').textContent, 'AI on');
assert.equal(element('mapNavNotice').hidden, true);
element('btnSplitAi').click();
assert.equal(aiToggles, 1);
ui.render({ remaining_m: 950, eta_min: 4, next: { type: 'right', turn: 'Turn right', dist_m: 50 },
  following: { type: 'left', turn: 'Turn left' } }, { lang: 'en', destination: 'Market', mapStyle: 'satellite' });
assert.equal(element('mapNavEta').textContent, '4 min');
assert.equal(element('mapNavInstruction').textContent, 'Turn right');
assert.equal(element('mapNavThen').hidden, false);
assert.equal(element('mapNavThen').getAttribute('aria-label'), 'Then Turn left');
ui.render({ status: 'gps_weak', instruction: 'GPS paused', remaining_m: 950 }, { lang: 'en' });
assert.equal(element('mapNavEta').textContent, 'Paused');
assert.equal(element('mapNavThen').hidden, true);
assert.equal(element('mapNavScreen').classList.contains('is-paused'), true);
ui.render({ remaining_m: 950 }, { lang: 'km', safetyAssessed: false });
assert.ok(/[\u1780-\u17ff]/.test(element('mapNavNotice').textContent));
assert.equal(element('mapNavNotice').hidden, false);
ui.obstacle({ cue: { tts: 'Stop, obstacle ahead' }, step: { action: 'stop' } });
ui.obstacle({ cue: {}, step: { action: 'stop' } });
assert.equal(element('mapNavObstacle').hidden, false, 'Speech throttling must not erase an ongoing obstacle warning');
ui.obstacle({ cue: {}, step: { action: 'continue' } });
assert.equal(element('mapNavObstacle').hidden, true);
element('btnMapExit').click();
assert.equal(exits, 1);
ui.close();
assert.equal(element('body').classList.contains('map-navigation-mode'), false);
console.log('Split-view guidance, real following turns, GPS pauses, Khmer labels, obstacle warning persistence, and Exit checks passed.');
