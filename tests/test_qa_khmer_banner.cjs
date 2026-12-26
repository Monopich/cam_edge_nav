const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function makeNode(tag = 'div') {
  return {
    tagName: tag.toUpperCase(),
    hidden: true,
    textContent: '',
    className: '',
    value: '',
    children: [],
    listeners: {},
    appendChild(child) {
      this.children.push(child);
      if (child.textContent) {
        this.textContent = (this.textContent ? `${this.textContent} ` : '') + child.textContent;
      }
      return child;
    },
    addEventListener(evt, fn) {
      this.listeners[evt] = fn;
    },
  };
}

const elements = new Map();
const get = (id) => {
  if (!elements.has(id)) elements.set(id, makeNode());
  return elements.get(id);
};

const spoken = [];
const arHighlights = [];
const fetchCalls = [];

const context = vm.createContext({
  console,
  document: {
    getElementById: get,
    createElement: (tag) => makeNode(tag),
    head: { appendChild() {} },
  },
  window: {
    IS_STATIC_CLOUD: false,
    addEventListener() {},
    getLatestPerception: () => ({
      step: {
        busyness_level: 'moderate',
        side_clearance_m: { ahead: 2.2 },
        objects: [
          { label: 'motorbike', name: 'motorbike', name_km: 'ម៉ូតូ', dist_m: 2.1, side: 'right' },
        ],
      },
    }),
    getNavSnapshot: () => ({
      active: true,
      destName: 'RUPP',
      remaining_m: 310,
      eta_min: 4,
      instruction: 'បត់ឆ្វេងនៅខាងមុខ',
      hazardCount: 1,
      comparison: { safety_assessed: true, risk_reduction_pct: 78 },
    }),
    captureLiveCameraBlob: async () => ({ size: 1234, type: 'image/jpeg' }),
    ARView: {
      setBannerDetections: (banners, ttl) => arHighlights.push({ banners, ttl }),
    },
    announceWalkingGuidance() {},
  },
  FormData: class FakeFormData {
    constructor() { this.fields = {}; }
    append(k, v) { this.fields[k] = v; }
  },
  fetch: async (url, opts) => {
    fetchCalls.push({ url, fields: opts.body.fields });
    return {
      ok: true,
      async json() {
        return {
          ok: true,
          used_vlm: true,
          grounded: true,
          answer: 'ឃើញបដា ធនាគារ ABA នៅខាងមុខ។',
          banners: [{ brand: 'ABA Bank', text_km: 'ធនាគារ ABA', text_en: 'ABA Bank', category: 'bank' }],
          banner_boxes: [{ box: [0.15, 0.1, 0.85, 0.35], score: 0.92, kind: 'banner' }],
        };
      },
    };
  },
  getLangAndVoice: () => ({ lang: 'km', voice: 'km-KH-SreymomNeural' }),
  speakAlert: (text) => spoken.push(text),
});

vm.runInContext(fs.readFileSync('web/qa.js', 'utf8'), context);

(async () => {
  const { WalkingQA, tryHandleWalkingQuestion } = context.window;

  // 1) Khmer brand & banner text matcher
  const bankMatch = WalkingQA.matchKhmerBannerText('ធនាគារ អេស៊ីលីដា ACLEDA');
  assert.equal(bankMatch.matches[0].id, 'acleda');
  assert.match(bankMatch.answer, /អេស៊ីលីដា/);

  const khmerOnly = WalkingQA.matchKhmerBannerText('ឱសថស្ថាន ភ្នំពេញ');
  assert.equal(khmerOnly.matches[0].id, 'pharmacy');

  // 2) Voice intent routing for Khmer banner/logo questions
  assert.equal(tryHandleWalkingQuestion('បដានេះសរសេរថាអ្វី?'), true);
  assert.equal(tryHandleWalkingQuestion('ឈ្មោះហាងអ្វីនៅខាងមុខ?'), true);
  assert.equal(tryHandleWalkingQuestion('What banner is ahead?'), true);
  assert.equal(tryHandleWalkingQuestion('ទៅផ្សារធំថ្មី'), false, 'Navigation destination should not be hijacked as Q&A');

  // 3) Grounded VLM banner reading sends live scene_context & updates AR overlay
  const ans = await WalkingQA.readSignOrLogo('អានបដានេះ');
  assert.match(ans, /ABA/);
  assert.ok(fetchCalls.length >= 1);
  const lastCtx = JSON.parse(fetchCalls.at(-1).fields.scene_context);
  assert.equal(lastCtx.objects[0].label, 'motorbike');
  assert.equal(lastCtx.nav.destName, 'RUPP');
  assert.ok(arHighlights.length >= 1, 'Detected banner box should be sent to ARView');
  assert.equal(arHighlights.at(-1).banners[0].box[0], 0.15);

  // 4) Non-vision Q&A intents (ahead, safety, progress)
  assert.match(WalkingQA.describeAhead(), /ម៉ូតូ/);
  assert.match(WalkingQA.describeSafety(), /78%/);
  assert.match(WalkingQA.describeWhereAndProgress(), /RUPP/);

  // 5) Markup check: visible Q&A & Khmer banner controls in web/index.html
  const html = fs.readFileSync('web/index.html', 'utf8');
  for (const id of ['btnReadSign', 'bannerPhotoInput', 'qaQuickChips', 'qaInput', 'btnQaAsk', 'qaAnswer']) {
    assert.ok(html.includes(`id="${id}"`), `web/index.html must include #${id}`);
  }

  console.log('Khmer banner detection, grounded Q&A, AR highlight, and UI markup checks passed.');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
