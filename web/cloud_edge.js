"use strict";
/**
 * Serverless On-Device Edge-AI & Safe A* Cloud Runtime for Cambodia Edge-Nav.
 *
 * Automatically activates ONLY when hosted on a static cloud host (e.g., Free Hugging Face
 * Static Space `*.static.hf.space`, GitHub Pages, Cloudflare Pages) where no Python FastAPI
 * server is running. When `scripts/run_web_app.py` is running locally, this script stays
 * completely passive so local PyTorch/CUDA inference is used untouched.
 *
 * Includes:
 *   1) In-browser ONNX Object + Depth Detection (D-FINE Nano + Depth-Anything-V2-Small q8)
 *   2) < 3.5 m Pinhole + Size + 3D Depth Distance, Pillar/Wall/Waist-Obstacle Fusion & TTC Engine
 *   3) Bilingual Khmer + English Acronym Normalizer ("RUPP", "IFL", "ITC", "ផ្សារធំថ្មី", etc.)
 *   4) Live OpenStreetMap Nominatim Search + Overpass Multi-Criteria Safe A* Graph Router
 *   5) Closed-Loop Camera -> GPS Spatial Hazard Geo-Projection & Dynamic Safe Detour
 *   6) Pre-cached Cambodian Khmer Neural TTS (`./tts_cache_km/<sha256>.mp3`) + Web Speech fallback
 */
(() => {
  const realFetch = window.fetch.bind(window);
  const EARTH_R = 6371000;
  const MAX_RADIUS_M = 3000;
  const rad = (d) => (d * Math.PI) / 180;
  const deg = (r) => (r * 180) / Math.PI;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function haversineM(lat1, lon1, lat2, lon2) {
    const p1 = rad(lat1), p2 = rad(lat2);
    const dp = p2 - p1, dl = rad(lon2 - lon1);
    const h = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * EARTH_R * Math.asin(Math.min(1, Math.sqrt(h)));
  }

  function bearingDeg(lat1, lon1, lat2, lon2) {
    const p1 = rad(lat1), p2 = rad(lat2), dl = rad(lon2 - lon1);
    const y = Math.sin(dl) * Math.cos(p2);
    const x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
    return (deg(Math.atan2(y, x)) + 360) % 360;
  }

  function angleDiff(a, b) {
    return ((b - a + 540) % 360) - 180;
  }

  function projectGpsPoint(lat, lon, brgVal, distM) {
    const dAng = Math.max(0, distM) / EARTH_R;
    const b = rad((brgVal % 360 + 360) % 360);
    const p1 = rad(lat), l1 = rad(lon);
    const sinP2 = Math.sin(p1) * Math.cos(dAng) + Math.cos(p1) * Math.sin(dAng) * Math.cos(b);
    const p2 = Math.asin(clamp(sinP2, -1, 1));
    const y = Math.sin(b) * Math.sin(dAng) * Math.cos(p1);
    const x = Math.cos(dAng) - Math.sin(p1) * Math.sin(p2);
    const l2 = l1 + Math.atan2(y, x);
    return [Number(deg(p2).toFixed(7)), Number((((deg(l2) + 540) % 360) - 180).toFixed(7))];
  }

  function pointToSegDistM(plat, plon, lat1, lon1, lat2, lon2) {
    const k = (Math.PI / 180) * EARTH_R;
    const kx = k * Math.cos(rad(plat));
    const bx = (lon2 - lon1) * kx, by = (lat2 - lat1) * k;
    const px = (plon - lon1) * kx, py = (plat - lat1) * k;
    const seg2 = bx * bx + by * by;
    const t = seg2 <= 1e-9 ? 0 : clamp((px * bx + py * by) / seg2, 0, 1);
    return Math.hypot(px - t * bx, py - t * by);
  }

  // --- Bilingual Khmer + English Acronym Place Dictionary ---
  const EN_ALIASES = {
    rupp: ["RUPP", ["Royal University of Phnom Penh", "RUPP"]],
    areyoupp: ["RUPP", ["Royal University of Phnom Penh", "RUPP"]],
    ifl: ["IFL", ["Institute of Foreign Languages", "IFL"]],
    itc: ["ITC", ["Institute of Technology of Cambodia", "ITC"]],
    techno: ["ITC (Techno)", ["Institute of Technology of Cambodia", "ITC"]],
    uhs: ["UHS", ["University of Health Sciences"]],
    num: ["NUM", ["National University of Management"]],
    rule: ["RULE", ["Royal University of Law and Economics"]],
    cadt: ["CADT", ["Cambodia Academy of Digital Technology"]],
    aupp: ["AUPP", ["American University of Phnom Penh"]],
    norton: ["Norton University", ["Norton University"]],
    beltei: ["BELTEI", ["BELTEI"]],
    centralmarket: ["Central Market", ["Central Market", "Phsar Thmei"]],
    phsarthmei: ["Phsar Thmei", ["Central Market", "Phsar Thmei"]],
    russianmarket: ["Russian Market", ["Russian Market", "Tuol Tom Poung Market"]],
    orussey: ["Orussey Market", ["Orussey Market"]],
    aeon: ["Aeon Mall", ["Aeon Mall"]],
    aeonmall: ["Aeon Mall", ["Aeon Mall"]],
    tk: ["TK Avenue", ["TK Avenue"]],
    tkavenue: ["TK Avenue", ["TK Avenue"]],
    watphnom: ["Wat Phnom", ["Wat Phnom"]],
    royalpalace: ["Royal Palace", ["Royal Palace"]],
    tuolsleng: ["Tuol Sleng Museum", ["Tuol Sleng Genocide Museum"]],
    s21: ["Tuol Sleng (S21)", ["Tuol Sleng Genocide Museum"]],
    calmette: ["Calmette Hospital", ["Calmette Hospital"]],
    browncoffee: ["Brown Coffee", ["Brown Coffee"]],
    starbucks: ["Starbucks", ["Starbucks"]],
    aba: ["ABA Bank", ["ABA Bank"]],
    ababank: ["ABA Bank", ["ABA Bank"]],
    acleda: ["ACLEDA Bank", ["ACLEDA Bank"]],
  };

  const KM_ALIASES = {
    "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "សាលាភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "ភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "អាយូភីភី": ["Royal University of Phnom Penh", "RUPP"],
    "បណ្ណាល័យហ៊ុនសែន": ["Hun Sen Library"],
    "វិទ្យាស្ថានភាសាបរទេស": ["Institute of Foreign Languages", "IFL"],
    "អាយអេហ្វអិល": ["Institute of Foreign Languages", "IFL"],
    "សាលាតិចណូ": ["Institute of Technology of Cambodia"],
    "តិចណូ": ["Institute of Technology of Cambodia"],
    "ផ្សារធំថ្មី": ["Central Market", "Phsar Thmei"],
    "ផ្សារថ្មី": ["Central Market", "Phsar Thmei"],
    "ផ្សារទួលទំពូង": ["Tuol Tom Poung Market", "Russian Market"],
    "ផ្សាររុស្ស៊ី": ["Russian Market", "Tuol Tom Poung Market"],
    "ផ្សារអូរឫស្សី": ["Orussey Market"],
    "អ៊ីអន": ["Aeon Mall"],
    "ធីខេ": ["TK Avenue"],
    "វត្តភ្នំ": ["Wat Phnom"],
    "វិមានឯករាជ្យ": ["Independence Monument"],
    "ព្រះបរមរាជវាំង": ["Royal Palace"],
    "កាល់ម៉ែត": ["Calmette Hospital"],
    "ពេទ្យកាល់ម៉ែត": ["Calmette Hospital"],
    "កាហ្វេប្រោន": ["Brown Coffee"],
    "អេប៊ីអេ": ["ABA Bank"],
    "ធនាគារអេប៊ីអេ": ["ABA Bank"],
    "អេស៊ីលីដា": ["ACLEDA Bank"],
    "ហាងកាហ្វេ": ["cafe", "coffee"],
    "កាហ្វេ": ["cafe", "coffee"],
    "ភោជនីយដ្ឋាន": ["restaurant"],
    "ហាងបាយ": ["restaurant"],
    "មន្ទីរពេទ្យ": ["hospital", "clinic"],
    "ឱសថស្ថាន": ["pharmacy"],
    "ធនាគារ": ["bank"],
    "ផ្សារ": ["marketplace", "market"],
  };

  function collapseKhmerSpaces(s) {
    return (s || "").replace(/([\u1780-\u17FF])\s+(?=[\u1780-\u17FF])/g, "$1").trim();
  }

  function cleanSpokenQuery(raw) {
    let s = (raw || "").replace(/[\u200b-\u200d\ufeff]/g, "").trim().replace(/^[។៕?!.,;:"'()[\]\s]+|[។៕?!.,;:"'()[\]\s]+$/g, "");
    s = s.replace(/^(?:please|take me to|navigate to|go to|walk to|find|search for)\s+/i, "");
    s = s.replace(/^(?:សូម\s*ជួយ|សូម|នាំ\s*ផ្លូវ\s*ខ្ញុំ|នាំ\s*ផ្លូវ|ដើរ\s*ទៅ|ទៅ\s*កាន់|ទៅ|ស្វែង\s*រក|រក)\s*/g, "");
    s = s.replace(/\s*(?:ផង|នៅ\s*ជិត\s*នេះ|ជិត\s*នេះ|near me|nearby|please)$/gi, "").trim();
    s = s.replace(/\b(?:[A-Za-z]\.?\s+){1,5}[A-Za-z]\.?\b/g, (m) => m.replace(/[^A-Za-z]/g, "").toUpperCase());
    const enKey = s.toLowerCase().replace(/[^a-z0-9]+/g, "");
    if (EN_ALIASES[enKey] && !/[\u1780-\u17FF]/.test(s)) return EN_ALIASES[enKey][0];
    return s || raw;
  }

  function expandQueries(raw) {
    const cleaned = cleanSpokenQuery(raw);
    const col = collapseKhmerSpaces(cleaned);
    const enKey = cleaned.toLowerCase().replace(/[^a-z0-9]+/g, "");
    const out = [];
    const add = (q) => { if (q && !out.some((x) => x.toLowerCase() === q.toLowerCase())) out.push(q); };
    if (EN_ALIASES[enKey]) EN_ALIASES[enKey][1].forEach(add);
    if (KM_ALIASES[col]) KM_ALIASES[col].forEach(add);
    const latin = col.match(/[A-Za-z0-9]{2,24}/g) || [];
    for (const tok of latin) {
      const k = tok.toLowerCase();
      if (EN_ALIASES[k]) EN_ALIASES[k][1].forEach(add);
      else add(tok);
    }
    add(col);
    add(cleaned);
    return out;
  }

  function distWords(m, lang = "km") {
    m = Math.max(0, Number(m) || 0);
    if (m >= 1000) {
      const km = (m / 1000).toFixed(1).replace(/\.0$/, "");
      return lang === "km" ? `${km} គីឡូម៉ែត្រ` : `${km} kilometers`;
    }
    const n = m >= 100 ? Math.round(m / 10) * 10 : m >= 20 ? Math.round(m / 5) * 5 : Math.max(1, Math.round(m));
    return lang === "km" ? `${n} ម៉ែត្រ` : `${n} meters`;
  }

  // --- Spatial Hazard Memory & OSM Safe A* Graph Router ---
  const HAZARDS = [];
  const OSM_GRAPH_CACHE = new Map();
  const HW_RISK = {
    footway: 0.04, pedestrian: 0.04, path: 0.08, living_street: 0.10, cycleway: 0.14,
    steps: 0.18, service: 0.16, residential: 0.22, unclassified: 0.28,
    tertiary: 0.42, tertiary_link: 0.38, secondary: 0.66, secondary_link: 0.62,
    primary: 0.86, primary_link: 0.82, trunk: 0.95, trunk_link: 0.92,
  };
  const HIGH_RISK_HW = new Set(["trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"]);
  const NON_WALK_HW = new Set(["motorway", "motorway_link", "proposed", "construction", "raceway"]);
  const NAMES_EN = {
    pedestrian: "person", motorbike: "parked motorbike", vehicle: "vehicle",
    street_obstruction: "obstacle", pothole: "pothole", open_drain: "open drain",
    pillar_pole: "pillar", wall_obstacle: "wall",
    traffic_light: "traffic light", traffic_sign: "stop sign",
  };
  const NAMES_KM = {
    pedestrian: "មនុស្ស", motorbike: "ម៉ូតូ", vehicle: "រថយន្ត",
    street_obstruction: "ឧបសគ្គ", pothole: "ជង្ហុក", open_drain: "លូអត់គម្រប",
    pillar_pole: "សសរ", wall_obstacle: "ជញ្ជាំង",
    traffic_light: "ភ្លើងស្តុប", traffic_sign: "ស្លាកសញ្ញាឈប់",
  };

  function recordHazard(wLat, wLon, hdg, label, distM = 2.5, severity = 0.88) {
    const [hLat, hLon] = hdg != null ? projectGpsPoint(wLat, wLon, hdg, clamp(distM, 1, 14)) : [wLat, wLon];
    for (const ex of HAZARDS) {
      if (haversineM(hLat, hLon, ex.lat, ex.lon) <= 12) {
        ex.lat = Number(((ex.lat + hLat) / 2).toFixed(7));
        ex.lon = Number(((ex.lon + hLon) / 2).toFixed(7));
        ex.severity = Math.max(ex.severity, severity);
        ex.effective_severity = ex.severity;
        ex.blocked = true;
        return ex;
      }
    }
    const rec = {
      hazard_id: `hz-${Date.now()}`,
      label,
      name_en: NAMES_EN[label] || label,
      name_km: NAMES_KM[label] || label,
      lat: hLat,
      lon: hLon,
      severity: Number(severity.toFixed(2)),
      effective_severity: Number(severity.toFixed(2)),
      blocked: true,
      timestamp: Date.now() / 1000,
    };
    HAZARDS.push(rec);
    return rec;
  }

  function edgeHazardCost(lat1, lon1, lat2, lon2) {
    let pen = 0, blocked = false;
    for (const hz of HAZARDS) {
      const d = pointToSegDistM(hz.lat, hz.lon, lat1, lon1, lat2, lon2);
      if (d <= 18) {
        pen += hz.effective_severity * Math.max(0.35, 1 - d / 22);
        if (hz.blocked && d <= 14) blocked = true;
      }
    }
    return { pen, blocked };
  }

  async function fetchOsmGraph(oLat, oLon, dLat, dLon) {
    const midLat = (oLat + dLat) / 2;
    const padM = haversineM(oLat, oLon, dLat, dLon) > 1200 ? 220 : 350;
    const dlat = padM / 111320;
    const dlon = padM / (111320 * Math.max(0.2, Math.cos(rad(midLat))));
    const s = (Math.floor((Math.min(oLat, dLat) - dlat) * 250) / 250).toFixed(4);
    const n = (Math.ceil((Math.max(oLat, dLat) + dlat) * 250) / 250).toFixed(4);
    const w = (Math.floor((Math.min(oLon, dLon) - dlon) * 250) / 250).toFixed(4);
    const e = (Math.ceil((Math.max(oLon, dLon) + dlon) * 250) / 250).toFixed(4);
    const key = `${s}_${w}_${n}_${e}`;
    if (OSM_GRAPH_CACHE.has(key)) return OSM_GRAPH_CACHE.get(key);

    const q = `[out:json][timeout:12];(way["highway"](${s},${w},${n},${e}););out body;>;out skel qt;`;
    const urls = [
      "https://overpass-api.de/api/interpreter",
      "https://overpass.private.coffee/api/interpreter",
      "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ];
    let data = null;
    try {
      // Race Overpass mirrors concurrently and take the fastest valid response.
      const controllers = urls.map(() => (typeof AbortController !== "undefined" ? new AbortController() : null));
      data = await Promise.any(urls.map(async (u, idx) => {
        const ctrl = controllers[idx];
        const t = ctrl ? setTimeout(() => ctrl.abort(), 14000) : null;
        try {
          const r = await realFetch(u, {
            method: "POST",
            body: `data=${encodeURIComponent(q)}`,
            headers: { "Content-Type": "application/x-www-form-urlencoded" },
            ...(ctrl ? { signal: ctrl.signal } : {}),
          });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const json = await r.json();
          if (!json || !json.elements) throw new Error("Empty Overpass payload");
          controllers.forEach((c, j) => { if (j !== idx) c?.abort(); });
          return json;
        } finally {
          if (t) clearTimeout(t);
        }
      }));
    } catch {
      data = null;
    }
    if (!data || !data.elements) throw new Error("Overpass unreachable");

    const rawNodes = new Map();
    const ways = [];
    for (const el of data.elements) {
      if (el.type === "node") rawNodes.set(el.id, [el.lat, el.lon]);
      else if (el.type === "way" && el.tags?.highway && !NON_WALK_HW.has(el.tags.highway) && el.tags.foot !== "no") {
        ways.push(el);
      }
    }
    const nodes = new Map();
    const adj = new Map();
    for (const way of ways) {
      const tags = way.tags || {};
      const hw = tags.highway || "residential";
      let risk = HW_RISK[hw] ?? 0.30;
      const sw = (tags.sidewalk || "").toLowerCase();
      const goodSw = ["both", "yes", "left", "right", "separate"].includes(sw);
      if (goodSw) risk -= 0.15;
      else if (sw === "no" || sw === "none") risk += 0.20;
      else if (hw === "primary" || hw === "trunk") risk += 0.08;
      risk = clamp(risk, 0.02, 1.0);
      const highRisk = (HIGH_RISK_HW.has(hw) && !goodSw) || risk >= 0.62;
      const name = tags["name:km"] || tags.name || "";

      const nids = (way.nodes || []).filter((id) => rawNodes.has(id));
      for (const id of nids) {
        if (!nodes.has(id)) { nodes.set(id, rawNodes.get(id)); adj.set(id, []); }
      }
      for (let i = 0; i < nids.length - 1; i++) {
        const u = nids[i], v = nids[i + 1];
        const [lat1, lon1] = nodes.get(u), [lat2, lon2] = nodes.get(v);
        const len = haversineM(lat1, lon1, lat2, lon2);
        if (len < 0.4) continue;
        adj.get(u).push({ u, v, lat1, lon1, lat2, lon2, len, brg: bearingDeg(lat1, lon1, lat2, lon2), risk, highRisk, name });
        adj.get(v).push({ u: v, v: u, lat1: lat2, lon1: lon2, lat2: lat1, lon2: lon1, len, brg: bearingDeg(lat2, lon2, lat1, lon1), risk, highRisk, name });
      }
    }
    if (!nodes.size) throw new Error("Empty OSM graph");
    // Identify largest connected component so origin/dest never snap to isolated campus footpaths
    const visited = new Set();
    let mainNodes = new Set();
    for (const start of nodes.keys()) {
      if (visited.has(start) || !(adj.get(start)?.length)) continue;
      const comp = new Set();
      const stack = [start];
      visited.add(start);
      while (stack.length) {
        const u = stack.pop();
        comp.add(u);
        for (const edge of adj.get(u) || []) {
          if (!visited.has(edge.v)) { visited.add(edge.v); stack.push(edge.v); }
        }
      }
      if (comp.size > mainNodes.size) mainNodes = comp;
    }
    const g = { nodes, adj, mainNodes };
    OSM_GRAPH_CACHE.set(key, g);
    const maxCachedGraphs = window.EdgeRuntimeProfile?.mobile ? 1 : 2;
    while (OSM_GRAPH_CACHE.size > maxCachedGraphs) OSM_GRAPH_CACHE.delete(OSM_GRAPH_CACHE.keys().next().value);
    return g;
  }

  function fastDistM(lat1, lon1, lat2, lon2, cosLat) {
    const dy = (lat2 - lat1) * 111320;
    const dx = (lon2 - lon1) * 111320 * cosLat;
    return Math.hypot(dx, dy);
  }

  function astarGraph(g, startId, goalId, betaS, betaV, avoidBlocks, hzCache = null) {
    const [gLat, gLon] = g.nodes.get(goalId);
    const cosLat = Math.cos(rad(gLat));
    const gScore = new Map([[startId, 0]]);
    const came = new Map();
    const closed = new Set();
    const [sLat, sLon] = g.nodes.get(startId);
    // Simple binary min-heap array
    const pq = [[fastDistM(sLat, sLon, gLat, gLon, cosLat), startId]];
    const push = (item) => {
      pq.push(item);
      let i = pq.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (pq[p][0] <= pq[i][0]) break;
        [pq[p], pq[i]] = [pq[i], pq[p]];
        i = p;
      }
    };
    const pop = () => {
      const top = pq[0];
      const last = pq.pop();
      if (pq.length) {
        pq[0] = last;
        let i = 0;
        while (true) {
          let l = i * 2 + 1, r = l + 1, s = i;
          if (l < pq.length && pq[l][0] < pq[s][0]) s = l;
          if (r < pq.length && pq[r][0] < pq[s][0]) s = r;
          if (s === i) break;
          [pq[i], pq[s]] = [pq[s], pq[i]];
          i = s;
        }
      }
      return top;
    };

    const checkHz = HAZARDS.length > 0 && (betaV > 0 || avoidBlocks);
    while (pq.length) {
      const [, u] = pop();
      if (closed.has(u)) continue;
      if (u === goalId) {
        const path = [];
        let cur = goalId;
        while (came.has(cur)) { const e = came.get(cur); path.push(e); cur = e.u; }
        return path.reverse();
      }
      closed.add(u);
      const gu = gScore.get(u);
      for (const e of g.adj.get(u) || []) {
        if (closed.has(e.v)) continue;
        let hPen = 0, blk = false;
        if (checkHz) {
          let hc = hzCache ? hzCache.get(e) : null;
          if (!hc) {
            hc = edgeHazardCost(e.lat1, e.lon1, e.lat2, e.lon2);
            if (hzCache) hzCache.set(e, hc);
          }
          hPen = hc.pen; blk = hc.blocked;
        }
        if (avoidBlocks && blk) continue;
        const cost = e.len * (1 + betaS * e.risk + betaV * hPen);
        const tent = gu + cost;
        if (tent < (gScore.get(e.v) ?? Infinity)) {
          gScore.set(e.v, tent);
          came.set(e.v, e);
          const [vLat, vLon] = g.nodes.get(e.v);
          push([tent + fastDistM(vLat, vLon, gLat, gLon, cosLat), e.v]);
        }
      }
    }
    return null;
  }

  function nearestNode(g, lat, lon) {
    let best = null, bestD = Infinity;
    const cosLat = Math.cos(rad(lat));
    const pool = g.mainNodes && g.mainNodes.size ? g.mainNodes : g.nodes.keys();
    for (const id of pool) {
      if (!(g.adj.get(id)?.length)) continue;
      const [nLat, nLon] = g.nodes.get(id);
      const d = fastDistM(lat, lon, nLat, nLon, cosLat);
      if (d < bestD) { bestD = d; best = id; }
    }
    return [best, bestD];
  }

  function turnFromDelta(d) {
    const ad = Math.abs(d);
    if (ad < 28) return null;
    const s = d > 0 ? "right" : "left";
    if (ad >= 148) return "uturn";
    if (ad >= 105) return `sharp_${s}`;
    if (ad >= 45) return s;
    return `slight_${s}`;
  }

  function routeUnavailable(message) {
    const error = new Error(message);
    error.status = 503;
    error.code = "route_unavailable";
    return error;
  }

  async function computeSafeRouteBrowser(oLat, oLon, dLat, dLon, mode = "balanced") {
    const t0 = performance.now();
    const MODES = {
      shortest: { bs: 0, bv: 0, alpha: 0 },
      balanced: { bs: 1.85, bv: 5.5, alpha: 0.30 },
      safest: { bs: 3.80, bv: 9.5, alpha: 0.60 },
    };
    const cfg = MODES[mode] || MODES.balanced;
    try {
      const g = await fetchOsmGraph(oLat, oLon, dLat, dLon);
      const [u, du] = nearestNode(g, oLat, oLon);
      const [v, dv] = nearestNode(g, dLat, dLon);
      if (!u || !v || du > 350 || dv > 350) throw new Error("Map connection exceeds 350 m");
      const hzCache = new Map();
      const baseEdges = astarGraph(g, u, v, 0, 0, false, hzCache);
      if (!baseEdges) throw new Error("No graph path");

      const evalE = (arr) => {
        let dist = 0, riskM = 0, hrM = 0, blk = 0;
        for (const e of arr) {
          dist += e.len;
          riskM += e.len * e.risk;
          if (e.highRisk) hrM += e.len;
          if (HAZARDS.length) {
            let hc = hzCache.get(e);
            if (!hc) { hc = edgeHazardCost(e.lat1, e.lon1, e.lat2, e.lon2); hzCache.set(e, hc); }
            if (hc.blocked) blk++;
          }
        }
        return { dist, riskM, hrM, blk, avgR: dist > 0 ? riskM / dist : 0 };
      };
      const bStat = evalE(baseEdges);
      let chosen = astarGraph(g, u, v, cfg.bs, cfg.bv, true, hzCache);
      if (!chosen) throw routeUnavailable("No mapped route avoids the confirmed blockage. Walking directions paused.");
      // Keep the advertised detour bound unless the baseline is physically blocked.
      if (mode !== "shortest" && bStat.blk === 0 && evalE(chosen).dist > bStat.dist * (1 + cfg.alpha)) {
        let lo = 0, hi = cfg.bs, best = baseEdges;
        for (let i = 0; i < 6; i++) {
          const mid = (lo + hi) / 2;
          const candidate = astarGraph(g, u, v, mid, cfg.bv, true, hzCache);
          if (candidate && evalE(candidate).dist <= bStat.dist * (1 + cfg.alpha)) { best = candidate; lo = mid; }
          else hi = mid;
        }
        chosen = best;
      }
      let sStat = evalE(chosen);

      const toPts = (arr) => {
        const pts = [[oLat, oLon]];
        arr.forEach((e, i) => {
          if (i === 0 && haversineM(oLat, oLon, e.lat1, e.lon1) > 2.5) pts.push([e.lat1, e.lon1]);
          pts.push([e.lat2, e.lon2]);
        });
        if (haversineM(pts[pts.length - 1][0], pts[pts.length - 1][1], dLat, dLon) > 2.5) pts.push([dLat, dLon]);
        return pts;
      };

      const pts = toPts(chosen), basePts = toPts(baseEdges);
      let totalM = 0, baseM = 0;
      for (let i = 1; i < pts.length; i++) totalM += haversineM(...pts[i - 1], ...pts[i]);
      for (let i = 1; i < basePts.length; i++) baseM += haversineM(...basePts[i - 1], ...basePts[i]);

      const steps = chosen.length ? [{ type: "depart", lat: chosen[0].lat1, lon: chosen[0].lon1, distance_m: chosen[0].len }] : [];
      let acc = chosen[0]?.len || 0;
      for (let i = 1; i < chosen.length; i++) {
        const dAng = angleDiff(chosen[i - 1].brg, chosen[i].brg);
        const tt = turnFromDelta(dAng);
        if (tt && (Math.abs(dAng) >= 48 || acc >= 16)) {
          steps.push({ type: tt, lat: chosen[i].lat1, lon: chosen[i].lon1, distance_m: chosen[i].len });
          acc = chosen[i].len;
        } else {
          acc += chosen[i].len;
        }
      }

      const riskRed = bStat.riskM > 0 ? Number((100 * (1 - sStat.riskM / bStat.riskM)).toFixed(1)) : 0;
      const hrRed = bStat.hrM > 0 ? Number((100 * (1 - sStat.hrM / bStat.hrM)).toFixed(1)) : 0;
      const detourPct = Number((100 * (totalM - baseM) / Math.max(1, baseM)).toFixed(1));
      return {
        points: pts,
        baseline_points: basePts,
        steps,
        distance_m: Math.round(totalM),
        duration_s: Math.round(totalM),
        approx: false,
        safety_assessed: true,
        provider: "osm_safe_astar_edge",
        comparison: {
          mode,
          safety_assessed: true,
          safe_distance_m: Number(totalM.toFixed(1)),
          shortest_distance_m: Number(baseM.toFixed(1)),
          detour_pct: detourPct,
          safe_avg_risk: Number(sStat.avgR.toFixed(3)),
          shortest_avg_risk: Number(bStat.avgR.toFixed(3)),
          safe_high_risk_m: Number(sStat.hrM.toFixed(1)),
          shortest_high_risk_m: Number(bStat.hrM.toFixed(1)),
          risk_reduction_pct: riskRed,
          high_risk_reduction_pct: hrRed,
          avoided_blocked_segments: Math.max(0, bStat.blk - sStat.blk),
          routes_differ: pts.length !== basePts.length || riskRed > 0.5,
          solve_ms: Number((performance.now() - t0).toFixed(1)),
        },
      };
    } catch (error) {
      if (error.code === "route_unavailable") throw error;
      console.warn("[SafeRoute] Overpass graph unavailable, trying OSRM fallback:", error?.message || error);
      const osrmUrls = [
        `https://routing.openstreetmap.de/routed-foot/route/v1/driving/${oLon},${oLat};${dLon},${dLat}?overview=full&geometries=geojson&steps=true`,
        `https://router.project-osrm.org/route/v1/foot/${oLon},${oLat};${dLon},${dLat}?overview=full&geometries=geojson&steps=true`,
      ];
      let lastFallbackErr = null;
      for (const osrmUrl of osrmUrls) {
        const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
        const timer = ctrl ? setTimeout(() => ctrl.abort(), 10000) : null;
        try {
          const r = await realFetch(osrmUrl, ctrl ? { signal: ctrl.signal } : undefined);
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const data = await r.json(), rt = data.routes?.[0];
          const coords = rt?.geometry?.coordinates;
          if (data.code !== "Ok" || !Array.isArray(coords) || coords.length < 2 ||
              !Number.isFinite(rt.distance) || rt.distance <= 0 ||
              !coords.every(p => Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Math.abs(p[0]) <= 180 && Math.abs(p[1]) <= 90)) {
            throw new Error("No mapped walking route returned");
          }
          const pts = coords.map(([ln, lt]) => [lt, ln]);
          if (haversineM(oLat, oLon, ...pts[0]) > 350 || haversineM(dLat, dLon, ...pts[pts.length - 1]) > 350) {
            throw new Error("Route endpoints exceed 350 m from the requested locations");
          }
          for (let i = 1; i < pts.length; i++) {
            if (edgeHazardCost(...pts[i - 1], ...pts[i]).blocked) {
              throw new Error("Available route crosses a confirmed blockage");
            }
          }
          const steps = (rt.legs || []).flatMap(leg => (leg.steps || []).flatMap(step => {
            const m = step.maneuver;
            if (!m?.location || !TURN_EN[m.modifier]) return [];
            return [{ type: m.modifier, lat: m.location[1], lon: m.location[0], distance_m: step.distance }];
          }));
          return { points: pts, baseline_points: pts, steps, distance_m: Math.round(rt.distance),
            duration_s: Math.round(rt.duration || rt.distance), approx: false, safety_assessed: false,
            provider: "osrm_fallback", comparison: { mode, safety_assessed: false,
              safe_distance_m: rt.distance, shortest_distance_m: rt.distance, detour_pct: 0,
              risk_reduction_pct: null, high_risk_reduction_pct: null, avoided_blocked_segments: 0, routes_differ: false } };
        } catch (fallbackErr) {
          lastFallbackErr = fallbackErr;
        } finally {
          if (timer) clearTimeout(timer);
        }
      }
      console.warn("[SafeRoute] OSRM fallback failed:", lastFallbackErr?.message || lastFallbackErr);
      throw routeUnavailable("No mapped walking route is available. Check your connection and retry the route.");
    }
  }

  // --- Client-Side Turn-by-Turn Navigator State ---
  const TURN_KM = { left: "បត់ឆ្វេង", right: "បត់ស្តាំ", slight_left: "បត់ឆ្វេងបន្តិច", slight_right: "បត់ស្តាំបន្តិច", sharp_left: "បត់ឆ្វេងខ្លាំង", sharp_right: "បត់ស្តាំខ្លាំង", uturn: "ត្រឡប់ក្រោយ" };
  const TURN_EN = { left: "turn left", right: "turn right", slight_left: "bear left", slight_right: "bear right", sharp_left: "turn sharp left", sharp_right: "turn sharp right", uturn: "make a U-turn" };
  let activeNav = null;
  let navigationGeneration = 0;
  function checkNavigationRequest(generation, signal) {
    if (signal?.aborted || generation !== navigationGeneration) {
      const error = new Error("Navigation request cancelled");
      error.name = "AbortError";
      throw error;
    }
  }

  function buildBrowserNav(route, destName, destLat, destLon, lang, mode) {
    const pts = route.points;
    const cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + haversineM(...pts[i - 1], ...pts[i]));
    const total = Math.max(0.1, cum[cum.length - 1]);

    const project = (lat, lon) => {
      let bestCross = Infinity, bestAlong = 0;
      const k = (Math.PI / 180) * EARTH_R, kx = k * Math.cos(rad(lat));
      for (let i = 0; i < pts.length - 1; i++) {
        const [a0, a1] = pts[i], [b0, b1] = pts[i + 1];
        const bx = (b1 - a1) * kx, by = (b0 - a0) * k;
        const px = (lon - a1) * kx, py = (lat - a0) * k;
        const s2 = bx * bx + by * by;
        const t = s2 <= 1e-9 ? 0 : clamp((px * bx + py * by) / s2, 0, 1);
        const cr = Math.hypot(px - t * bx, py - t * by);
        if (cr < bestCross) { bestCross = cr; bestAlong = cum[i] + t * (cum[i + 1] - cum[i]); }
      }
      return [bestAlong, bestCross];
    };

    const pointAt = (al) => {
      al = clamp(al, 0, total);
      for (let i = 0; i < cum.length - 1; i++) {
        if (cum[i + 1] >= al) {
          const t = (al - cum[i]) / Math.max(0.01, cum[i + 1] - cum[i]);
          return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t];
        }
      }
      return pts[pts.length - 1];
    };

    const maneuvers = [];
    for (const st of route.steps || []) {
      if (!TURN_KM[st.type]) continue;
      const [al] = project(st.lat, st.lon);
      if (al > 3 && al < total - 3) maneuvers.push({ along: al, type: st.type });
    }

    return {
      pts, cum, total, destName, destLat, destLon, lang, mode,
      baseline_points: route.baseline_points || pts,
      comparison: route.comparison,
      maneuvers, progress: 0, announced: new Set(), steerEar: "none", lastPos: [pts[0][0], pts[0][1], null],
      project, pointAt,
    };
  }

  function stepBrowserNav(nav, lat, lon, heading, accuracy = 5) {
    if (nav.routePaused || !Number.isFinite(accuracy) || accuracy < 0 || accuracy > 30 ||
        !Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
      const message = nav.routePaused
        ? (nav.lang === "km" ? "រកមិនឃើញផ្លូវវាងទេ។ ផ្អាកការណែនាំផ្លូវ។" : "No mapped detour is available. Walking directions paused. Retry the route when ready.")
        : (nav.lang === "km" ? "ទីតាំង GPS មិនច្បាស់។ ផ្អាកការណែនាំផ្លូវ។" : "Location is uncertain. Walking directions paused until GPS improves.");
      return { status: nav.routePaused ? "route_unavailable" : "gps_weak", gps_weak: !nav.routePaused,
        instruction: message, speak: "", remaining_m: Math.round(nav.total - nav.progress),
        remaining_text: distWords(nav.total - nav.progress, nav.lang), eta_min: 0, next: null,
        steer: { ear: "none", rate_hz: 0, text: "" } };
    }
    const km = nav.lang === "km";
    nav.lastPos = [lat, lon, heading];
    const [along, cross] = nav.project(lat, lon);
    if (cross <= 32) nav.progress = Math.max(nav.progress, along);
    const rem = Math.max(0, nav.total - nav.progress);
    const dDest = haversineM(lat, lon, nav.destLat, nav.destLon);

    if ((rem <= 10 && cross <= 15) || dDest <= 10) {
      const msg = km ? `អ្នកបានមកដល់ ${nav.destName} ហើយ។` : `You have arrived at ${nav.destName}.`;
      return {
        status: "arrived", speak: msg, instruction: msg, remaining_m: 0, remaining_text: distWords(0, nav.lang),
        eta_min: 0, progress_m: nav.total, cross_track_m: 0, heading: heading != null ? Math.round(heading) : null,
        next: null, steer: { ear: "none", diff_deg: 0, rate_hz: 0, aligned: false, text: "" },
        hazards: HAZARDS, comparison: nav.comparison, mode: nav.mode,
      };
    }

    const idx = nav.maneuvers.findIndex((m) => m.along > nav.progress + 2);
    const look = nav.pointAt(nav.progress + 15);
    let steer = { ear: "none", diff_deg: null, rate_hz: 0, aligned: false, text: "" };
    if (heading != null && haversineM(lat, lon, ...look) > 2) {
      const diff = angleDiff(heading, bearingDeg(lat, lon, ...look));
      const ad = Math.abs(diff);
      if (nav.steerEar === "none" && ad >= 25) nav.steerEar = diff > 0 ? "right" : "left";
      else if (nav.steerEar !== "none" && ad <= 14) nav.steerEar = "none";
      else if (ad >= 28) nav.steerEar = diff > 0 ? "right" : "left";
      const ear = nav.steerEar;
      const rate = ear === "none" ? 0 : Number((1.3 + Math.min(3.2, ad / 38)).toFixed(2));
      const txt = ear === "left" ? (km ? `⬅ បង្វិលឆ្វេង (${Math.round(ad)}°)` : `⬅ Steer left (${Math.round(ad)}°)`)
        : ear === "right" ? (km ? `បង្វិលស្តាំ (${Math.round(ad)}°) ➡` : `Steer right (${Math.round(ad)}°) ➡`)
          : (km ? "✓ ត្រង់ទិសដៅ" : "✓ On course");
      steer = { ear, diff_deg: Math.round(diff), rate_hz: rate, aligned: false, text: txt };
    }

    let speak = "", instruction = "", nextObj = null;
    if (idx >= 0) {
      const m = nav.maneuvers[idx];
      const dNext = Math.max(0, m.along - nav.progress);
      const tWord = (km ? TURN_KM : TURN_EN)[m.type] || m.type;
      instruction = dNext <= 9
        ? (km ? `${tWord} ឥឡូវនេះ។` : `${tWord} now.`)
        : (km ? `${distWords(dNext, nav.lang)}ទៀត ${tWord}។` : `In ${distWords(dNext, nav.lang)}, ${tWord}.`);
      nextObj = { type: m.type, turn: tWord, dist_m: Math.round(dNext) };
      if (dNext <= 9 && !nav.announced.has(`${idx}:now`)) {
        nav.announced.add(`${idx}:now`);
        speak = instruction;
      } else if (dNext <= 30 && !nav.announced.has(`${idx}:pre`)) {
        nav.announced.add(`${idx}:pre`);
        speak = instruction;
      }
    } else {
      instruction = km
        ? `ដើរត្រង់ ${distWords(rem, "km")}ទៀត ដល់ ${nav.destName}។`
        : `Go straight ${distWords(rem, "en")} to ${nav.destName}.`;
    }

    return {
      status: cross > 32 ? "off_route" : "navigating",
      speak, instruction,
      remaining_m: Math.round(rem),
      remaining_text: distWords(rem, nav.lang),
      eta_min: Math.max(1, Math.round(rem / 60)),
      progress_m: Number(nav.progress.toFixed(1)),
      cross_track_m: Number(cross.toFixed(1)),
      heading: heading != null ? Math.round(heading) : null,
      next: nextObj,
      following: idx >= 0 && nav.maneuvers[idx + 1] ? {
        type: nav.maneuvers[idx + 1].type,
        turn: (km ? TURN_KM : TURN_EN)[nav.maneuvers[idx + 1].type],
      } : null,
      steer,
      hazards: HAZARDS,
      comparison: nav.comparison,
      mode: nav.mode,
    };
  }

  // --- Browser On-Device Object + Async Depth Engine (D-FINE Nano + Depth-Anything-V2-Small) ---
  let detectorWorker = null;
  let detectorRequestId = 0;
  const detectorRequests = new Map();
  let detectorModelLabel = "Loading Browser Edge-AI (D-FINE Nano ONNX)...";

  let depthWorker = null;
  let depthBusy = false;
  let depthDisabled = false;
  let lastDepthRunAt = -99999;
  let latestDepth = null; // { meters: Float32Array, gw, gh, tMs, depthMs }
  const DEPTH_REFRESH_MS = 950;

  const STREET_CLASS_MAP = {
    person: "pedestrian",
    motorcycle: "motorbike", bicycle: "motorbike",
    car: "vehicle", bus: "vehicle", truck: "vehicle", train: "vehicle", boat: "vehicle",
    "traffic light": "traffic_light", "fire hydrant": "pillar_pole", "stop sign": "traffic_sign", "parking meter": "pillar_pole",
    chair: "street_obstruction", couch: "street_obstruction", sofa: "street_obstruction", bench: "street_obstruction",
    "dining table": "street_obstruction", diningtable: "street_obstruction", table: "street_obstruction",
    bed: "street_obstruction", toilet: "street_obstruction", sink: "street_obstruction",
    refrigerator: "street_obstruction", oven: "street_obstruction", tv: "street_obstruction",
    "potted plant": "street_obstruction", vase: "street_obstruction",
    backpack: "street_obstruction", handbag: "street_obstruction", suitcase: "street_obstruction",
    umbrella: "street_obstruction",
    dog: "street_obstruction", cat: "street_obstruction", cow: "street_obstruction",
    horse: "street_obstruction", sheep: "street_obstruction",
  };
  const DESK_CLASS_MAP = {
    bottle: "street_obstruction", "wine glass": "street_obstruction", cup: "street_obstruction",
    bowl: "street_obstruction", laptop: "street_obstruction", keyboard: "street_obstruction",
    "cell phone": "street_obstruction", microwave: "street_obstruction", book: "street_obstruction",
    clock: "street_obstruction", "teddy bear": "street_obstruction", "sports ball": "street_obstruction",
    skateboard: "street_obstruction",
  };
  const SMALL_NOISY_RAW = new Set(["cell phone", "book", "cup", "bottle", "wine glass"]);

  const CLASS_WIDTH_M = {
    pedestrian: 0.50, motorbike: 0.72, vehicle: 1.65, street_obstruction: 0.78,
    pillar_pole: 0.45, wall_obstacle: 1.80, pothole: 0.55, open_drain: 0.60,
  };
  const CLASS_HEIGHT_M = {
    pedestrian: 1.65, motorbike: 1.12, vehicle: 1.52, street_obstruction: 0.88,
    pillar_pole: 2.10, wall_obstacle: 2.30, pothole: 0.25, open_drain: 0.30,
  };
  const OBSTRUCTION_WEIGHT = {
    open_drain: 1.00, wall_obstacle: 1.00, vehicle: 0.95, pillar_pole: 0.90,
    street_obstruction: 0.90, motorbike: 0.80, pothole: 0.75, pedestrian: 0.30,
  };
  const SHORT_NAMES_KM = {
    pedestrian: "មនុស្ស", motorbike: "ម៉ូតូ", vehicle: "រថយន្ត", street_obstruction: "ឧបសគ្គ",
    pothole: "ជង្ហុក", open_drain: "លូ", pillar_pole: "សសរ", wall_obstacle: "ជញ្ជាំង",
  };
  const PATH_X = [0.30, 0.70];
  const PED_PATH_X = [0.37, 0.63];
  const STOP_M = 1.2;
  const ALERT_M = 3.2;

  const PERC_STATS = { frames: 0, rawFrames: 0, spoken: 0, camReroutes: 0 };

  function createPerceptionState() {
    return {
      frameIdx: 0,
      tracks: new Map(),
      prevObjects: [],
      pedMotion: [],
      nextPedId: 1,
      busyHistory: [],
      smoothClear: null,
      committedSide: null,
      committedT: -999,
      flipCand: null,
      flipFrames: 0,
      holdState: null,
      holdFrames: 0,
      lastKey: "",
      lastAlertT: -999,
      lastAction: "continue",
      lastStepT: -999,
      lastHazardT: -999,
      crowdUntilS: -999,
      crowdFrames: 0,
      suppressedPedAlerts: 0,
    };
  }
  let ENG = createPerceptionState();

  function percentileArr(vals, pct) {
    if (!vals.length) return 0;
    const sorted = Array.from(vals).sort((a, b) => a - b);
    const idx = clamp((pct / 100) * (sorted.length - 1), 0, sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function calibrateDisparityGrid(disp, gw, gh, camHeightM = 1.45) {
    const n = gw * gh;
    const clean = new Float32Array(n);
    for (let i = 0; i < n; i++) clean[i] = Math.max(1e-4, Number(disp[i]) || 1e-4);

    const botY0 = Math.floor(gh * 0.84), botY1 = Math.max(botY0 + 1, Math.floor(gh * 0.97));
    const topY0 = Math.floor(gh * 0.16), topY1 = Math.max(topY0 + 1, Math.floor(gh * 0.46));
    const bottom = [], top = [];
    for (let y = botY0; y < botY1; y++) for (let x = 0; x < gw; x++) bottom.push(clean[y * gw + x]);
    for (let y = topY0; y < topY1; y++) for (let x = 0; x < gw; x++) top.push(clean[y * gw + x]);

    const floorDisp = bottom.length ? percentileArr(bottom, 30) : percentileArr(clean, 50);
    const globalMed = percentileArr(clean, 35);
    let expectedFloorM = Math.max(1.3, camHeightM * 1.28);

    if (bottom.length && top.length) {
      const botP50 = percentileArr(bottom, 50);
      const topP35 = percentileArr(top, 35);
      const p15 = percentileArr(clean, 15), p50 = percentileArr(clean, 50), p85 = percentileArr(clean, 85);
      const vertGrad = botP50 / Math.max(1e-4, topP35);
      const relSpread = (p85 - p15) / Math.max(1e-4, p50);
      if (vertGrad < 1.28 && relSpread < 0.36) {
        const flatness = clamp(Math.max((vertGrad - 1.02) / 0.26, relSpread / 0.36), 0, 1);
        expectedFloorM *= (0.48 + 0.52 * flatness);
      }
    }

    const anchorDisp = Math.max(floorDisp, globalMed * 1.15, 1e-3);
    const scale = anchorDisp * expectedFloorM;
    const meters = new Float32Array(n);
    for (let i = 0; i < n; i++) meters[i] = clamp(scale / clean[i], 0.4, 15.0);
    return meters;
  }

  function sampleBoxDepthJS(depthObj, box) {
    if (!depthObj || !depthObj.meters) return null;
    const { meters, gw, gh } = depthObj;
    const [x1, y1, x2, y2] = box;
    const bw = x2 - x1, bh = y2 - y1;
    if (bw < 0.02 || bh < 0.02) return null;
    const cx0 = clamp(Math.round((x1 + bw * 0.20) * gw), 0, gw - 1);
    const cx1 = clamp(Math.max(cx0 + 1, Math.round((x2 - bw * 0.20) * gw)), 1, gw);
    const cy0 = clamp(Math.round((y1 + bh * 0.20) * gh), 0, gh - 1);
    const cy1 = clamp(Math.max(cy0 + 1, Math.round((y2 - bh * 0.20) * gh)), 1, gh);
    const patch = [];
    for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) patch.push(meters[y * gw + x]);
    if (!patch.length) return null;
    const v = percentileArr(patch, 30);
    return v >= 0.25 && v <= 15.0 ? Number(v.toFixed(2)) : null;
  }

  function analyzeDepthFreespaceJS(depthObj, yoloBoxes, maxDistM = 3.05) {
    if (!depthObj || !depthObj.meters) return null;
    const { meters, gw, gh } = depthObj;
    const N_COLS = 16;
    const yTop = Math.floor(gh * 0.26), yMid = Math.floor(gh * 0.52), yBot = Math.floor(gh * 0.80);
    const yL10 = Math.floor(gh * 0.50), yL11 = Math.floor(gh * 0.67), yL21 = Math.floor(gh * 0.84);
    const lowLimitM = Math.min(2.40, maxDistM * 0.82);

    const colDist = [];
    const colKind = [];
    const slicePatch = (y0, y1, x0, x1) => {
      const arr = [];
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) arr.push(meters[y * gw + x]);
      return arr;
    };

    for (let c = 0; c < N_COLS; c++) {
      const x0 = Math.floor((c * gw) / N_COLS);
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * gw) / N_COLS));
      const dFull = percentileArr(slicePatch(yTop, yBot, x0, x1), 30);
      const dUp = percentileArr(slicePatch(yTop, yMid, x0, x1), 35);
      const dLow = percentileArr(slicePatch(yMid, yBot, x0, x1), 35);
      let cd = Number(dFull.toFixed(2));
      const ratio = dUp / Math.max(0.25, dLow);
      if (ratio < 0.55 && dLow > dFull) cd = Number(dLow.toFixed(2));

      const isVert = dUp <= maxDistM && dLow <= maxDistM && ratio >= 0.55 && ratio <= 2.15;
      let kind = isVert ? "tall" : "";
      if (!isVert && yL21 > yL11 && yL11 > yL10) {
        const dL1 = percentileArr(slicePatch(yL10, yL11, x0, x1), 32);
        const dL2 = percentileArr(slicePatch(yL11, yL21, x0, x1), 32);
        const lowRatio = dL1 / Math.max(0.25, dL2);
        if (dL1 <= lowLimitM && dL2 <= lowLimitM && lowRatio >= 0.58 && lowRatio <= 1.36) {
          kind = "low";
          cd = Number(Math.min(cd, dL1, dL2).toFixed(2));
        }
      }
      colDist.push(cd);
      colKind.push(kind);
    }

    const leftCols = colDist.slice(0, 5).sort((a, b) => a - b);
    const aheadCols = colDist.slice(5, 11).sort((a, b) => a - b);
    const rightCols = colDist.slice(11).sort((a, b) => a - b);
    const sideFree = {
      left: Number((leftCols[1] ?? leftCols[0] ?? 10).toFixed(2)),
      ahead: Number((aheadCols[0] ?? 10).toFixed(2)),
      right: Number((rightCols[1] ?? rightCols[0] ?? 10).toFixed(2)),
    };

    const explainedByYolo = (bx1, bx2) => {
      const span = Math.max(1e-4, bx2 - bx1);
      return (yoloBoxes || []).some((yb) => Math.max(0, Math.min(bx2, yb[2]) - Math.max(bx1, yb[0])) / span >= 0.50);
    };

    const obstacles = [];
    let c = 0;
    while (c < N_COLS) {
      if (!colKind[c]) { c++; continue; }
      const start = c;
      let hasTall = colKind[c] === "tall";
      c++;
      while (c < N_COLS && colKind[c] && Math.abs(colDist[c] - colDist[c - 1]) <= 0.85) {
        if (colKind[c] === "tall") hasTall = true;
        c++;
      }
      const end = c;
      const segD = Math.min(...colDist.slice(start, end));
      if (!hasTall && (end - start) < 2 && segD > 1.35) continue;
      const bx1 = Number((start / N_COLS).toFixed(4));
      const bx2 = Number((end / N_COLS).toFixed(4));
      if (explainedByYolo(bx1, bx2)) continue;
      const spanFrac = (end - start) / N_COLS;
      const subLabel = !hasTall ? "street_obstruction" : (spanFrac >= 0.58 ? "wall_obstacle" : "pillar_pole");
      const box = !hasTall ? [bx1, 0.44, bx2, 0.92] : [bx1, 0.10, bx2, 0.92];
      const conf = Number(clamp(1.0 - segD / (maxDistM + 1.2), 0.62, 0.95).toFixed(2));
      obstacles.push({ label: subLabel, raw_label: "depth_vertical_surface", conf, box, dist_m: Number(segD.toFixed(2)) });
    }
    return { side_free_m: sideFree, col_dist_m: colDist, obstacles };
  }

  function maybeScheduleDepthInBackground(blob, camHeightM) {
    if (depthDisabled || depthBusy || typeof Worker === "undefined") return;
    const nowMs = performance.now();
    if (nowMs - lastDepthRunAt < DEPTH_REFRESH_MS) return;
    if (!depthWorker) {
      try {
        depthWorker = new Worker("/static/depth_worker.js?v=1", { type: "module" });
        depthWorker.onmessage = ({ data }) => {
          if (data?.type === "progress") {
            window.onModelProgress?.(data);
            return;
          }
          depthBusy = false;
          if (data.grid && data.gw && data.gh) {
            const meters = calibrateDisparityGrid(data.grid, data.gw, data.gh, camHeightM);
            latestDepth = { meters, gw: data.gw, gh: data.gh, tMs: performance.now(), depthMs: data.depthMs || 0 };
            const info = document.getElementById?.("srvInfo");
            if (info) info.textContent = `${detectorModelLabel} + Depth-V2 · On-device detection`;
          } else if (data.error) {
            depthDisabled = true;
            depthWorker?.terminate();
            depthWorker = null;
          }
        };
        depthWorker.onerror = (ev) => {
          ev?.preventDefault?.();
          depthBusy = false;
          depthDisabled = true;
          depthWorker?.terminate();
          depthWorker = null;
        };
      } catch {
        depthDisabled = true;
        return;
      }
    }
    depthBusy = true;
    lastDepthRunAt = nowMs;
    try {
      depthWorker.postMessage({ id: ++detectorRequestId, blob });
    } catch {
      depthBusy = false;
    }
  }

  function stopDetector(error) {
    detectorWorker?.terminate();
    detectorWorker = null;
    depthWorker?.terminate();
    depthWorker = null;
    depthBusy = false;
    latestDepth = null;
    for (const request of detectorRequests.values()) request.reject(error);
    detectorRequests.clear();
  }
  window.releaseBrowserPerception = () => stopDetector(new DOMException("Perception stopped", "AbortError"));

  function detectInWorker(blob, signal) {
    if (signal?.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
    if (!detectorWorker) {
      detectorWorker = new Worker("/static/detector_worker.js?v=11", { type: "module" });
      detectorWorker.onmessage = ({ data }) => {
        if (data?.type === "progress") {
          window.onModelProgress?.(data);
          return;
        }
        const request = detectorRequests.get(data.id);
        if (!request) return;
        detectorRequests.delete(data.id);
        if (data.error) request.reject(new Error(data.error));
        else {
          window.onModelProgress?.({ worker: "detector", status: "ready", progress: 100 });
          detectorModelLabel = `${data.model || "D-FINE Nano ONNX"} (background worker)`;
          const info = document.getElementById?.("srvInfo");
          if (info) {
            const depthTag = latestDepth ? " + Depth-V2" : "";
            info.textContent = `${detectorModelLabel}${depthTag} · On-device detection`;
          }
          request.resolve(data.predictions);
        }
      };
      detectorWorker.onerror = (event) => {
        event.preventDefault();
        stopDetector(new Error(event.message || "Background detector could not start."));
      };
    }
    const id = ++detectorRequestId;
    const abort = () => stopDetector(new DOMException("Aborted", "AbortError"));
    return new Promise((resolve, reject) => {
      detectorRequests.set(id, { resolve, reject });
      signal?.addEventListener("abort", abort, { once: true });
      try { detectorWorker.postMessage({ id, blob, mobile: Boolean(window.EdgeRuntimeProfile?.mobile) }); }
      catch (error) { stopDetector(error); }
    }).finally(() => signal?.removeEventListener("abort", abort));
  }

  function boxIou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
    return u > 0 ? (ix * iy) / u : 0;
  }

  function sideOfBox(box, label) {
    const [x1, , x2] = box;
    const cx = (x1 + x2) * 0.5;
    const corr = label === "pedestrian" ? PED_PATH_X : PATH_X;
    if (cx >= corr[0] && cx <= corr[1]) return "ahead";
    if (label !== "pedestrian") {
      const overlap = Math.min(x2, PATH_X[1]) - Math.max(x1, PATH_X[0]);
      if (overlap >= 0.08) return "ahead";
    }
    return cx < corr[0] ? "left" : "right";
  }

  function isOwnBody(label, box) {
    return label === "pedestrian" && ((box[1] > 0.45 && box[3] > 0.98 && (box[2] - box[0]) > 0.75) || (box[2] - box[0]) > 0.86);
  }

  function estimateDistanceJS(label, box, camHeight = 1.45, camPitch = 10.0, depthEstM = null) {
    const [x1, y1, x2, y2] = box;
    const bw = clamp(x2 - x1, 0.01, 1.0);
    const bh = clamp(y2 - y1, 0.01, 1.0);
    const yContact = clamp(y2, 0.0, 1.0);
    const angleDeg = camPitch + (yContact - 0.5) * 52.0;
    const groundM = angleDeg > 2.5 ? camHeight / Math.tan(rad(angleDeg)) : null;

    const focalH = 0.5 / Math.tan(rad(68.0 * 0.5));
    const focalV = 0.5 / Math.tan(rad(52.0 * 0.5));
    const widthM = ((CLASS_WIDTH_M[label] || 0.70) * focalH) / bw;
    const heightM = ((CLASS_HEIGHT_M[label] || 1.00) * focalV) / bh;
    const sizeM = bh >= 0.42 ? Math.min(widthM, 0.55 * heightM + 0.45 * widthM) : (0.65 * widthM + 0.35 * heightM);

    let geomM;
    if ((label === "pothole" || label === "open_drain") && groundM !== null) {
      geomM = groundM;
    } else if (groundM !== null && yContact < 0.96) {
      geomM = 0.68 * groundM + 0.32 * sizeM;
    } else {
      geomM = groundM !== null ? Math.min(groundM, sizeM, heightM) : Math.min(sizeM, heightM);
    }
    const distM = (depthEstM !== null && depthEstM > 0.2) ? (0.65 * depthEstM + 0.35 * geomM) : geomM;
    return Number(clamp(distM, 0.4, 15.0).toFixed(2));
  }

  function formatBrowserSpeech(action, hazard, escapeSide, lang, style, feedbackMode) {
    if (feedbackMode === "crowd_notice") {
      if (lang === "km") {
        return style === "short" ? "មនុស្សច្រើន ដើរយឺតៗតាមសញ្ញាត្រចៀក។" : "ផ្លូវមានមនុស្សដើរច្រើន សូមដើរយឺតៗតាមសញ្ញាត្រចៀក។";
      }
      return "Crowded path, follow ear taps.";
    }
    if (action === "continue") return "";
    const lbl = hazard?.label || "";
    const shortKm = SHORT_NAMES_KM[lbl] || hazard?.name_km || "ឧបសគ្គ";
    const nameKm = hazard?.name_km || "ឧបសគ្គ";
    const nameEn = hazard?.name || "obstacle";
    const dirKm = escapeSide === "left" ? "ឆ្វេង" : (escapeSide === "right" ? "ស្តាំ" : "");

    if (lang === "km") {
      if (style === "short") {
        if (action === "reroute") return hazard ? `ឈប់! ${shortKm}បាំងផ្លូវ ប្តូរផ្លូវ។` : "ផ្លូវស្ទះ សូមប្តូរផ្លូវ។";
        if (action === "stop") return dirKm ? `ឈប់! ${shortKm} គេច${dirKm}។` : `ឈប់! មាន${shortKm}។`;
        if (action === "bear_left") return `${shortKm} គេចឆ្វេង។`;
        if (action === "bear_right") return `${shortKm} គេចស្តាំ។`;
        return `ប្រយ័ត្ន ${shortKm}។`;
      }
      const distPhrase = hazard?.dist_m != null ? ` ចម្ងាយ ${Math.max(1, Math.round(hazard.dist_m))} ម៉ែត្រ` : "";
      if (action === "reroute") return hazard ? `ឈប់! មាន${nameKm}បាំងផ្លូវខាងមុខទាំងសងខាង សូមប្តូរផ្លូវផ្សេង។` : "ផ្លូវខាងមុខស្ទះខ្លាំង សូមប្តូរផ្លូវផ្សេង។";
      if (action === "stop") return dirKm ? `ឈប់សិន! មាន${nameKm}នៅជិតខាងមុខ សូមគេចទៅ${dirKm}។` : `ឈប់! មាន${nameKm}នៅជិតខាងមុខ។`;
      if (action === "bear_left") return `ប្រយ័ត្ន! មាន${nameKm}ខាងមុខ${distPhrase} សូមគេចទៅឆ្វេង។`;
      if (action === "bear_right") return `ប្រយ័ត្ន! មាន${nameKm}ខាងមុខ${distPhrase} សូមគេចទៅស្តាំ។`;
      return `ប្រយ័ត្ន! មាន${nameKm}ខាងមុខ${distPhrase}។`;
    }
    const capEn = nameEn.charAt(0).toUpperCase() + nameEn.slice(1);
    if (style === "short") {
      if (action === "reroute") return hazard ? `Stop! ${capEn}, reroute.` : "Path blocked, reroute.";
      if (action === "stop") return escapeSide ? `Stop! ${capEn}, escape ${escapeSide}.` : `Stop! ${capEn}.`;
      if (action === "bear_left" || action === "bear_right") return `${capEn}, escape ${action === "bear_left" ? "left" : "right"}.`;
      return `Caution, ${capEn}.`;
    }
    const art = /^[aeiou]/i.test(nameEn) ? "An" : "A";
    const where = hazard?.dist_m != null ? (hazard.dist_m <= 1.2 ? "close in front of you" : `ahead, ${Math.max(1, Math.round(hazard.dist_m))} meters`) : "ahead";
    if (action === "reroute") return hazard ? `Stop. ${art} ${nameEn} blocks both sides. Rerouting.` : "Sidewalk blocked ahead. Rerouting to a passable path.";
    if (action === "stop") return escapeSide ? `Stop. ${art} ${nameEn} ${where}. Escape ${escapeSide}.` : `Stop. ${art} ${nameEn} ${where}.`;
    if (action === "bear_left" || action === "bear_right") return `${art} ${nameEn} ${where}. Escape ${action === "bear_left" ? "left" : "right"}.`;
    return `Caution. ${art} ${nameEn} ${where}.`;
  }

  async function runBrowserPerception(fd, signal) {
    const t0 = performance.now();
    const blob = fd.get("frame");
    const lang = fd.get("lang") === "en" ? "en" : "km";
    const style = fd.get("voice_style") === "full" ? "full" : "short";
    const manualReroute = fd.get("reroute") === "true";
    const deskMode = fd.get("desk_mode") !== "false";
    const depthPillars = fd.get("depth_pillars") === "true" && window.EdgeRuntimeProfile?.depthAllowed !== false;
    const smartPed = fd.get("smart_ped") !== "false";
    const camHeight = parseFloat(fd.get("cam_height")) || 1.45;
    const camPitch = parseFloat(fd.get("cam_pitch")) || 10.0;
    const baseConf = clamp(parseFloat(fd.get("conf")) || 0.32, 0.15, 0.85);
    const hardConf = Math.max(0.22, Number((baseConf * 0.75).toFixed(3)));
    const wLat = parseFloat(fd.get("lat"));
    const wLon = parseFloat(fd.get("lon"));
    const wHdg = parseFloat(fd.get("heading"));

    const hadWarmDetector = Boolean(detectorWorker) && PERC_STATS.frames >= 1;
    let rawPreds = [];
    if (blob && blob instanceof Blob && blob.size > 500) {
      rawPreds = await detectInWorker(blob, signal);
      if (depthPillars && hadWarmDetector) {
        maybeScheduleDepthInBackground(blob, camHeight);
      }
    }
    const inferMs = Number((performance.now() - t0).toFixed(1));
    PERC_STATS.frames += 1;
    ENG.frameIdx += 1;
    const nowS = performance.now() / 1000;

    const freshDepth = (depthPillars && latestDepth && (performance.now() - latestDepth.tMs) <= 3800) ? latestDepth : null;

    // 1) Map classes, estimate metric distances (with 3D depth box fusion when available), and collect YOLO boxes
    const candidates = [];
    const yoloBoxes = [];
    for (const p of rawPreds || []) {
      const rawLbl = String(p.label || "").toLowerCase().trim();
      const score = Number(p.score ?? 0.5);
      const mapped = STREET_CLASS_MAP[rawLbl] || (deskMode ? DESK_CLASS_MAP[rawLbl] : null);
      if (!mapped) continue;
      const minReq = (mapped === "pedestrian" || SMALL_NOISY_RAW.has(rawLbl)) ? baseConf : hardConf;
      if (score < minReq || !p.box) continue;

      const box = [
        Number(clamp(p.box.xmin, 0, 1).toFixed(4)),
        Number(clamp(p.box.ymin, 0, 1).toFixed(4)),
        Number(clamp(p.box.xmax, 0, 1).toFixed(4)),
        Number(clamp(p.box.ymax, 0, 1).toFixed(4)),
      ];
      if (box[2] - box[0] < 0.015 || box[3] - box[1] < 0.015) continue;
      if (isOwnBody(mapped, box)) continue;
      yoloBoxes.push(box);
      const boxDepth = freshDepth ? sampleBoxDepthJS(freshDepth, box) : null;
      candidates.push({
        label: mapped,
        raw_label: rawLbl,
        conf: Number(score.toFixed(2)),
        box,
        dist_m: estimateDistanceJS(mapped, box, camHeight, camPitch, boxDepth),
      });
    }

    // 2) Fuse class-agnostic depth pillars, walls, closed doors & waist-high obstacles
    const depthInfo = freshDepth ? analyzeDepthFreespaceJS(freshDepth, yoloBoxes) : null;
    if (depthInfo?.obstacles?.length) {
      for (const dob of depthInfo.obstacles) candidates.push(dob);
    }

    // 3) Sort by confidence and run IoU Non-Maximum Suppression
    candidates.sort((a, b) => b.conf - a.conf);
    const objects = [];
    for (const d of candidates) {
      if (objects.some((o) => boxIou(o.box, d.box) > (o.label === d.label ? 0.35 : 0.55))) continue;
      const side = sideOfBox(d.box, d.label);
      objects.push({
        label: d.label,
        name: NAMES_EN[d.label] || d.label,
        name_km: NAMES_KM[d.label] || "ឧបសគ្គ",
        src: d.raw_label === "depth_vertical_surface" ? "depth" : "yolo",
        conf: d.conf,
        box: d.box,
        side,
        dist_m: d.dist_m,
        band: d.dist_m <= STOP_M ? "stop" : (d.dist_m <= ALERT_M ? "alert" : "beyond"),
      });
    }

    if (objects.length) PERC_STATS.rawFrames += 1;

    // 4) Temporal track confirmation (fast-path high-confidence / close hazards on mobile frame rates)
    const n = ENG.frameIdx;
    for (const o of objects) {
      const tKey = `${o.label}|${o.side}`;
      let recent = (ENG.tracks.get(tKey) || []).filter((f) => f >= n - 2);
      if (!recent.length && ENG.prevObjects.some((p) => p.label === o.label && boxIou(p.box, o.box) >= 0.25)) {
        recent = [n - 1];
      }
      recent.push(n);
      ENG.tracks.set(tKey, recent);
      o.frames_seen = recent.length;
      const immediateHard = o.label !== "pedestrian" && ((o.dist_m <= STOP_M && o.conf >= 0.45) || (o.dist_m <= 2.8 && o.conf >= 0.56));
      const immediatePed = o.label === "pedestrian" && o.dist_m <= 1.45 && o.conf >= 0.62;
      o.confirmed = recent.length >= 2 || immediateHard || immediatePed;
    }
    ENG.prevObjects = objects;
    for (const [k, frames] of ENG.tracks.entries()) {
      if (frames[frames.length - 1] < n - 2) ENG.tracks.delete(k);
    }

    // 5) Pedestrian Time-to-Collision (TTC) & Crowd Flow Mode
    const activePedTracks = [];
    for (const o of objects) {
      if (o.label !== "pedestrian") continue;
      const cx = (o.box[0] + o.box[2]) * 0.5;
      let bestTr = null, bestDx = 999;
      for (const tr of ENG.pedMotion) {
        if (nowS - tr.t > 1.8) continue;
        const dx = Math.abs(cx - tr.cx);
        if (dx < 0.24 && dx < bestDx) { bestDx = dx; bestTr = tr; }
      }
      if (!bestTr) {
        activePedTracks.push({ id: ENG.nextPedId++, t0: nowS, d0: o.dist_m, cx0: cx, t: nowS, dist_m: o.dist_m, cx });
        o.ped_role = o.dist_m <= 1.55 ? "collision" : "tap_only";
      } else {
        const dt = Math.max(0.05, nowS - bestTr.t0);
        const vClose = (bestTr.d0 - o.dist_m) / dt;
        const vLat = (cx - bestTr.cx0) / dt;
        const ttc = vClose > 0.15 ? o.dist_m / vClose : null;
        const predCx = cx + vLat * 0.9;
        if (Math.abs(vLat) >= 0.18 && (predCx < PED_PATH_X[0] - 0.04 || predCx > PED_PATH_X[1] + 0.04)) {
          o.ped_role = "passing";
        } else if (o.dist_m > 1.55 && vClose <= 0.12) {
          o.ped_role = "receding";
        } else if (o.dist_m <= STOP_M || (ttc !== null && ttc <= 2.4 && o.dist_m <= 2.4) || o.dist_m <= 1.55) {
          o.ped_role = "collision";
        } else {
          o.ped_role = "tap_only";
        }
        const resetRef = (nowS - bestTr.t0) >= 1.1;
        activePedTracks.push({
          id: bestTr.id,
          t0: resetRef ? bestTr.t : bestTr.t0,
          d0: resetRef ? bestTr.dist_m : bestTr.d0,
          cx0: resetRef ? bestTr.cx : bestTr.cx0,
          t: nowS, dist_m: o.dist_m, cx,
        });
      }
    }
    const matchedIds = new Set(activePedTracks.map((t) => t.id));
    for (const tr of ENG.pedMotion) {
      if (!matchedIds.has(tr.id) && (nowS - tr.t) <= 0.9) activePedTracks.push(tr);
    }
    ENG.pedMotion = activePedTracks;

    const pedsNear = objects.filter((o) => o.label === "pedestrian" && o.dist_m <= 4.0);
    ENG.crowdFrames = (smartPed && pedsNear.length >= 3) ? (ENG.crowdFrames + 1) : 0;
    let enteredCrowdNow = false;
    if (ENG.crowdFrames >= 2 && nowS >= ENG.crowdUntilS) {
      ENG.crowdUntilS = nowS + 15.0;
      enteredCrowdNow = true;
    }
    const crowdActive = smartPed && (nowS < ENG.crowdUntilS);

    // 6) Asymmetric EMA Side Clearance & Busyness Score
    const rawClr = { left: 10.0, ahead: 10.0, right: 10.0 };
    if (depthInfo?.side_free_m) {
      rawClr.left = Math.min(rawClr.left, depthInfo.side_free_m.left);
      rawClr.ahead = Math.min(rawClr.ahead, depthInfo.side_free_m.ahead);
      rawClr.right = Math.min(rawClr.right, depthInfo.side_free_m.right);
    }
    for (const o of objects) {
      if (!o.confirmed) continue;
      if (o.label === "pedestrian" && (o.ped_role === "passing" || o.ped_role === "receding")) continue;
      rawClr[o.side] = Math.min(rawClr[o.side], o.dist_m);
    }
    if (!ENG.smoothClear || (nowS - ENG.lastStepT) > 1.8) {
      ENG.smoothClear = {
        left: Number(Math.min(4.5, rawClr.left).toFixed(2)),
        ahead: Number(Math.min(4.5, rawClr.ahead).toFixed(2)),
        right: Number(Math.min(4.5, rawClr.right).toFixed(2)),
      };
    } else {
      for (const s of ["left", "ahead", "right"]) {
        const cur = Math.min(4.5, rawClr[s]);
        const prev = ENG.smoothClear[s];
        const alpha = cur < prev ? 0.72 : 0.35;
        ENG.smoothClear[s] = Number((prev + alpha * (cur - prev)).toFixed(2));
      }
    }
    const clr = { ...ENG.smoothClear };

    const nearby = objects.filter((o) => o.dist_m <= 4.5);
    let weightedBusy = 0;
    for (const o of nearby) {
      const w = OBSTRUCTION_WEIGHT[o.label] ?? 0.5;
      weightedBusy += w * Math.max(0.25, 1 - o.dist_m / 5.0) * (o.side === "ahead" ? 1.25 : 0.75);
    }
    ENG.busyHistory.push(clamp(weightedBusy / 1.8, 0, 1));
    if (ENG.busyHistory.length > 10) ENG.busyHistory.shift();
    const busyScore = Number((ENG.busyHistory.reduce((a, b) => a + b, 0) / ENG.busyHistory.length).toFixed(2));
    const busyLevel = busyScore >= 0.68 ? "congested" : (busyScore >= 0.35 ? "moderate" : "clear");

    // 7) Priority Hazard Selection, Continuous Escape-Side Scoring & Dropout Hold
    const inPath = [];
    for (const o of objects) {
      if (!o.confirmed || o.side !== "ahead" || o.dist_m > ALERT_M) continue;
      if (o.label === "pedestrian" && smartPed && (o.ped_role === "passing" || o.ped_role === "receding")) {
        ENG.suppressedPedAlerts += 1;
        continue;
      }
      inPath.push(o);
    }
    inPath.sort((a, b) => {
      const pa = ((a.label === "pothole" || a.label === "open_drain") && a.dist_m <= 2.0) ? 0 : (a.label !== "pedestrian" ? 1 : 2);
      const pb = ((b.label === "pothole" || b.label === "open_drain") && b.dist_m <= 2.0) ? 0 : (b.label !== "pedestrian" ? 1 : 2);
      return pa !== pb ? pa - pb : a.dist_m - b.dist_m;
    });
    let primary = inPath[0] || null;

    const sticky = (nowS - ENG.committedT) <= 2.5;
    const roomLeft = clr.left >= (sticky && ENG.committedSide === "left" ? 1.42 : 1.60);
    const roomRight = clr.right >= (sticky && ENG.committedSide === "right" ? 1.42 : 1.60);

    let escapeSide = null;
    if (primary) {
      if (roomLeft && !roomRight) {
        escapeSide = ENG.committedSide = "left"; ENG.committedT = nowS; ENG.flipCand = null; ENG.flipFrames = 0;
      } else if (roomRight && !roomLeft) {
        escapeSide = ENG.committedSide = "right"; ENG.committedT = nowS; ENG.flipCand = null; ENG.flipFrames = 0;
      } else if (roomLeft && roomRight) {
        const leftGap = primary.box[0];
        const rightGap = 1.0 - primary.box[2];
        const advRight = (rightGap - leftGap) * 1.8 + (Math.min(4.5, clr.right) - Math.min(4.5, clr.left)) / 2.2;
        const preferred = advRight >= 0 ? "right" : "left";
        const margin = Math.abs(advRight);
        if (ENG.committedSide && sticky) {
          if (preferred === ENG.committedSide) {
            ENG.flipCand = null; ENG.flipFrames = 0; ENG.committedT = nowS; escapeSide = ENG.committedSide;
          } else if (margin >= 0.28) {
            ENG.flipFrames = ENG.flipCand === preferred ? ENG.flipFrames + 1 : 1;
            ENG.flipCand = preferred;
            if (ENG.flipFrames >= 2 || margin >= 0.68) {
              ENG.committedSide = preferred; ENG.committedT = nowS; ENG.flipCand = null; ENG.flipFrames = 0;
            }
            escapeSide = ENG.committedSide;
          } else {
            ENG.flipCand = null; ENG.flipFrames = 0; ENG.committedT = nowS; escapeSide = ENG.committedSide;
          }
        } else {
          escapeSide = ENG.committedSide = preferred; ENG.committedT = nowS; ENG.flipCand = null; ENG.flipFrames = 0;
        }
      }
    }

    let action = "continue";
    if (manualReroute) action = "reroute";
    else if (!primary) action = (busyLevel === "congested" && !roomLeft && !roomRight) ? "reroute" : "continue";
    else if (!roomLeft && !roomRight) action = (busyLevel === "congested" || primary.band === "stop") ? "reroute" : "stop";
    else if (primary.band === "stop") action = "stop";
    else if (escapeSide === "left") action = "bear_left";
    else if (escapeSide === "right") action = "bear_right";
    else action = "slow";

    const dtPrev = ENG.lastStepT > -100 ? Math.max(0.05, nowS - ENG.lastStepT) : 0.25;
    const holdWindowS = Math.max(0.38, Math.min(0.95, dtPrev * 1.65));
    if (action === "continue" && !manualReroute && ENG.holdState && ENG.holdFrames < 2 && (nowS - ENG.lastHazardT) <= holdWindowS) {
      ENG.holdFrames += 1;
      action = ENG.holdState.action;
      escapeSide = ENG.holdState.escapeSide;
      primary = ENG.holdState.primary;
    } else if (action !== "continue" && primary) {
      ENG.lastHazardT = nowS;
      ENG.holdFrames = 0;
      ENG.holdState = (action === "bear_left" || action === "bear_right") ? { action, escapeSide, primary } : null;
    } else {
      ENG.holdState = null;
      ENG.holdFrames = 0;
    }

    // 8) Tiered Speech & Stereo Ear-Tap Decision
    let feedbackMode = "none";
    let shouldSpeak = false;
    if (enteredCrowdNow && (!primary || primary.label === "pedestrian")) {
      feedbackMode = "crowd_notice";
      shouldSpeak = true;
      ENG.lastAlertT = nowS;
    } else if (action !== "continue") {
      const pedTapOnly = primary && primary.label === "pedestrian" && smartPed && (primary.ped_role === "tap_only" || (crowdActive && primary.dist_m > 0.95));
      if (pedTapOnly) {
        feedbackMode = "tap_only";
        if (ENG.holdFrames === 0) ENG.suppressedPedAlerts += 1;
      } else if (ENG.holdFrames > 0) {
        feedbackMode = "voice";
      } else {
        feedbackMode = "voice";
        const sitKey = `${action}|${escapeSide || ""}|${primary?.label || ""}|${primary?.band || ""}`;
        const urgentChange = (action === "stop" || action === "reroute") && action !== ENG.lastAction;
        const voiceReady = (nowS - ENG.lastAlertT) >= 1.6;
        if (manualReroute || urgentChange || (sitKey !== ENG.lastKey && voiceReady) || (nowS - ENG.lastAlertT) >= 5.5) {
          shouldSpeak = true;
          ENG.lastKey = sitKey;
          ENG.lastAlertT = nowS;
        }
      }
    } else if ((nowS - ENG.lastHazardT) >= 1.8) {
      ENG.lastKey = "";
      ENG.committedSide = null;
      ENG.flipCand = null;
      ENG.flipFrames = 0;
    }
    ENG.lastAction = action;
    ENG.lastStepT = nowS;

    let tts = (shouldSpeak || feedbackMode === "crowd_notice")
      ? formatBrowserSpeech(action, primary, escapeSide, lang, style, feedbackMode)
      : "";

    // 9) Closed-Loop Camera -> GPS Dynamic Detour
    let autoReroute = null;
    if (fd.get("geo_tag_allowed") !== "false" && (manualReroute || (busyLevel === "congested" && !roomLeft && !roomRight && primary && primary.label !== "pedestrian"))) {
      const useLat = Number.isFinite(wLat) ? wLat : activeNav?.lastPos?.[0];
      const useLon = Number.isFinite(wLon) ? wLon : activeNav?.lastPos?.[1];
      const useHdg = Number.isFinite(wHdg) ? wHdg : activeNav?.lastPos?.[2];
      if (Number.isFinite(useLat) && Number.isFinite(useLon)) {
        const hz = recordHazard(useLat, useLon, useHdg, primary?.label || "street_obstruction", primary?.dist_m || 2.5, 0.92);
        PERC_STATS.camReroutes += 1;
        action = "reroute";
        if (activeNav) {
          const generation = navigationGeneration;
          const detMode = activeNav.mode === "shortest" ? "balanced" : activeNav.mode;
          try {
            const newRt = await computeSafeRouteBrowser(useLat, useLon, activeNav.destLat, activeNav.destLon, detMode);
            checkNavigationRequest(generation, signal);
            activeNav = buildBrowserNav(newRt, activeNav.destName, activeNav.destLat, activeNav.destLon, activeNav.lang, detMode);
            const navSt = stepBrowserNav(activeNav, useLat, useLon, useHdg);
            const msg = lang === "km"
              ? `កាមេរ៉ារកឃើញ${hz.name_km}ស្ទះផ្លូវខាងមុខ។ បានប្តូរទៅផ្លូវវាងសុវត្ថិភាពថ្មីហើយ។`
              : `Camera detected ${hz.name_en} blocking the path ahead. Rerouted to a safer detour.`;
            tts = msg;
            autoReroute = {
              triggered: true, rerouted_nav: true, hazard: hz, hazards: HAZARDS, mode: detMode,
              points: activeNav.pts, baseline_points: activeNav.baseline_points,
              distance_m: Math.round(activeNav.total), comparison: activeNav.comparison,
              nav_state: navSt, speak: msg,
            };
          } catch (error) {
            if (error.name === "AbortError") throw error;
            activeNav.routePaused = true;
            action = "stop";
            tts = lang === "km" ? "រកមិនឃើញផ្លូវវាងទេ។ សូមឈប់ ហើយជ្រើសរើសផ្លូវម្ដងទៀត។" : "No mapped detour is available. Stop and retry the route when ready.";
            autoReroute = { triggered: true, rerouted_nav: false, hazard: hz, hazards: HAZARDS,
              nav_state: stepBrowserNav(activeNav, useLat, useLon, useHdg), speak: tts };
          }

        } else {
          autoReroute = { triggered: true, rerouted_nav: false, hazard: hz, hazards: HAZARDS };
        }
      }
    }

    if (tts) PERC_STATS.spoken += 1;
    const redPct = PERC_STATS.rawFrames > 0 ? Number((100 * (1 - PERC_STATS.spoken / PERC_STATS.rawFrames)).toFixed(1)) : 0;

    const isGentle = feedbackMode === "tap_only";
    const earTap = feedbackMode === "crowd_notice" ? { ear: escapeSide || "both", rate_hz: 1.8, freq_hz: 900 }
      : action === "bear_left" ? { ear: "left", rate_hz: isGentle ? 2.0 : 3.2, freq_hz: isGentle ? 1150 : 1400 }
        : action === "bear_right" ? { ear: "right", rate_hz: isGentle ? 2.0 : 3.2, freq_hz: isGentle ? 1150 : 1400 }
          : action === "slow" ? { ear: "both", rate_hz: 1.5, freq_hz: 700 }
            : action === "stop" ? { ear: escapeSide || "both", rate_hz: 5.5, freq_hz: 320 }
              : action === "reroute" ? { ear: "both", rate_hz: 4.0, freq_hz: 520 }
                : { ear: "none", rate_hz: 0, freq_hz: 0 };

    return {
      ok: true,
      infer_ms: inferMs,
      depth_ms: freshDepth ? freshDepth.depthMs : 0,
      fps: inferMs > 0 ? Number((1000 / inferMs).toFixed(1)) : 30,
      device: "Browser WebAssembly/WebGPU",
      step: {
        frame: ENG.frameIdx,
        action,
        escape_side: escapeSide,
        feedback_mode: feedbackMode,
        crowd_mode: crowdActive,
        primary,
        primary_hazard: primary,
        objects,
        side_clearance_m: clr,
        busyness_score: busyScore,
        busyness_level: busyLevel,
        suppressed_ped_alerts: ENG.suppressedPedAlerts,
      },
      cue: {
        tts,
        ear_tap: earTap,
        haptic: {
          intensity: (action === "stop" || action === "reroute") ? "urgent" : (action === "continue" ? "none" : (isGentle ? "light" : "medium")),
          pattern_ms: action === "stop" ? [200, 80, 200] : (action === "continue" ? [] : [90]),
        },
      },
      auto_reroute: autoReroute,
      metrics: {
        frames: PERC_STATS.frames,
        raw_detection_frames: PERC_STATS.rawFrames,
        spoken_alerts: PERC_STATS.spoken,
        suppressed_ped_alerts: ENG.suppressedPedAlerts,
        alert_reduction_pct: redPct,
        camera_reroutes: PERC_STATS.camReroutes,
      },
    };
  }

  // --- Pre-Cached Cambodian Khmer Neural TTS Hash Lookup ---
  async function sha256Prefix24(str) {
    const bytes = new TextEncoder().encode(str);
    const hashBuf = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hashBuf)).map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 24);
  }

  function jsonResp(obj, status = 200) {
    return new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  }

  // --- Cloud Fetch Router (Active ONLY when no Python backend exists) ---
  async function handleCloudApi(urlStr, init) {
    const u = new URL(urlStr, window.location.origin);
    const path = u.pathname;

    if (path === "/api/health") {
      return jsonResp({ ok: true, model: detectorModelLabel, gpu_name: "On-Device Browser Cloud" });
    }
    if (path === "/api/nav/provider") {
      return jsonResp({ provider: "openstreetmap", safe_router: "osm_safe_astar", radius_m: MAX_RADIUS_M, active_hazards: HAZARDS.length });
    }
    if (path === "/api/nav/hazards") {
      return jsonResp({ ok: true, hazards: HAZARDS });
    }
    if (path === "/api/nav/hazards/clear") {
      const n = HAZARDS.length;
      HAZARDS.length = 0;
      return jsonResp({ ok: true, cleared: n });
    }
    if (path === "/api/reset") {
      PERC_STATS.frames = 0; PERC_STATS.rawFrames = 0; PERC_STATS.spoken = 0; PERC_STATS.camReroutes = 0;
      ENG = createPerceptionState();
      latestDepth = null;
      return jsonResp({ ok: true });
    }
    if (path === "/api/tts") {
      const voice = u.searchParams.get("voice") || "km-KH-SreymomNeural";
      const text = u.searchParams.get("text") || "";
      const h = await sha256Prefix24(`${voice}|${text}`);
      const cachedResp = await realFetch(`./tts_cache_km/${h}.mp3`);
      if (cachedResp.ok && (cachedResp.headers.get("content-type") || "").includes("audio")) {
        return cachedResp;
      }
      return new Response("Not in static cache", { status: 404 });
    }
    if (path === "/api/perceive") {
      const data = await runBrowserPerception(init?.body, init?.signal);
      return jsonResp(data);
    }
    if (path === "/api/nav/search") {
      const fd = init?.body;
      const rawQ = String(fd.get("query") || "").trim();
      const lat = parseFloat(fd.get("lat")), lon = parseFloat(fd.get("lon"));
      const lang = fd.get("lang") === "en" ? "en" : "km";
      const cleaned = cleanSpokenQuery(rawQ);
      const variants = expandQueries(rawQ);
      const boxR = MAX_RADIUS_M * 1.25;
      const dlat = boxR / 111320, dlon = boxR / (111320 * Math.max(0.2, Math.cos(rad(lat))));
      const merged = [];
      for (const qv of variants.slice(0, 3)) {
        const params = new URLSearchParams({
          q: qv, format: "jsonv2", limit: "8", bounded: "1",
          viewbox: `${lon - dlon},${lat + dlat},${lon + dlon},${lat - dlat}`,
          "accept-language": lang === "km" ? "km,en" : "en",
        });
        const r = await realFetch(`https://nominatim.openstreetmap.org/search?${params}`);
        if (r.ok) {
          for (const it of await r.json()) {
            const cLat = parseFloat(it.lat), cLon = parseFloat(it.lon);
            const d = haversineM(lat, lon, cLat, cLon);
            const name = it.name || String(it.display_name || qv).split(",")[0];
            if (!merged.some((m) => haversineM(cLat, cLon, m.lat, m.lon) < 18 && m.name === name)) {
              merged.push({
                name, address: it.display_name || "", lat: cLat, lon: cLon,
                distance_m: Math.round(d),
                prompt: lang === "km"
                  ? `រកឃើញ ${name} ចម្ងាយ ${distWords(d, "km")}។ ចាប់ផ្តើមនាំផ្លូវទេ? និយាយ បាទ ឬ ទេ។`
                  : `Found ${name}, ${distWords(d, "en")} away. Start navigation? Say yes or no.`,
              });
            }
          }
        }
        if (merged.some((m) => m.distance_m <= MAX_RADIUS_M)) break;
      }
      merged.sort((a, b) => a.distance_m - b.distance_m);
      const within = merged.filter((m) => m.distance_m <= MAX_RADIUS_M).slice(0, 5);
      const speak = within.length
        ? within[0].prompt
        : (lang === "km" ? `រកមិនឃើញ ${cleaned} ក្នុងរង្វង់ 3 គីឡូម៉ែត្រទេ។` : `Could not find ${cleaned} within 3 kilometers.`);
      return jsonResp({ ok: true, query: rawQ, cleaned_query: cleaned, provider: "openstreetmap", candidates: within, speak });
    }
    if (path === "/api/nav/start") {
      const generation = ++navigationGeneration;
      const fd = init?.body;
      const lat = parseFloat(fd.get("lat")), lon = parseFloat(fd.get("lon"));
      const dLat = parseFloat(fd.get("dest_lat")), dLon = parseFloat(fd.get("dest_lon"));
      const name = String(fd.get("dest_name") || "Destination");
      const lang = fd.get("lang") === "en" ? "en" : "km";
      const mode = String(fd.get("route_mode") || "balanced");
      if (![lat, lon, dLat, dLon].every(Number.isFinite) || Math.abs(lat) > 90 || Math.abs(dLat) > 90 || Math.abs(lon) > 180 || Math.abs(dLon) > 180) {
        return jsonResp({ ok: false, detail: "Invalid origin or destination coordinates" }, 400);
      }
      if (haversineM(lat, lon, dLat, dLon) > MAX_RADIUS_M) return jsonResp({ ok: false, detail: "Destination exceeds the 3 km limit" }, 400);
      const rt = await computeSafeRouteBrowser(lat, lon, dLat, dLon, mode);
      checkNavigationRequest(generation, init?.signal);
      activeNav = buildBrowserNav(rt, name, dLat, dLon, lang, mode);
      const previewNav = buildBrowserNav(rt, name, dLat, dLon, lang, mode);
      const initialState = stepBrowserNav(previewNav, lat, lon, null, 5);
      const mins = Math.max(1, Math.round(activeNav.total / 60));
      let speak = lang === "km"
        ? `ចាប់ផ្តើមនាំផ្លូវទៅ ${name}។ ផ្លូវដើរ ${distWords(activeNav.total, "km")} ប្រហែល ${mins} នាទី។ បានជ្រើសរើសផ្លូវសុវត្ថិភាព។`
        : `Starting safe navigation to ${name}. ${distWords(activeNav.total, "en")}, about ${mins} minutes.`;
      if (!rt.safety_assessed) speak = lang === "km"
        ? `ចាប់ផ្តើមនាំផ្លូវទៅ ${name}។ មិនមានការវាយតម្លៃសុវត្ថិភាពផ្លូវទេ។`
        : `Starting walking directions to ${name}. Route safety has not been assessed.`;
      return jsonResp({
        ok: true, provider: rt.provider, mode, approx: rt.approx,
        points: activeNav.pts, baseline_points: activeNav.baseline_points,
        comparison: activeNav.comparison, hazards: HAZARDS,
        distance_m: Math.round(activeNav.total), duration_s: Math.round(activeNav.total),
        initial_state: initialState, speak,
      });
    }
    if (path === "/api/nav/mode") {
      const generation = ++navigationGeneration;
      const fd = init?.body;
      const mode = String(fd.get("route_mode") || "balanced");
      if (!activeNav) return jsonResp({ ok: true, active: false, mode });
      const lat = parseFloat(fd.get("lat")) || activeNav.lastPos[0];
      const lon = parseFloat(fd.get("lon")) || activeNav.lastPos[1];
      const rt = await computeSafeRouteBrowser(lat, lon, activeNav.destLat, activeNav.destLon, mode);
      checkNavigationRequest(generation, init?.signal);
      activeNav = buildBrowserNav(rt, activeNav.destName, activeNav.destLat, activeNav.destLon, activeNav.lang, mode);
      const st = stepBrowserNav(activeNav, lat, lon, activeNav.lastPos[2]);
      return jsonResp({
        ok: true, active: true, mode, points: activeNav.pts, baseline_points: activeNav.baseline_points,
        comparison: activeNav.comparison, hazards: HAZARDS, distance_m: Math.round(activeNav.total), state: st,
      });
    }
    if (path === "/api/nav/update") {
      if (!activeNav) return jsonResp({ ok: false, status: "idle" });
      const fd = init?.body;
      const lat = parseFloat(fd.get("lat")), lon = parseFloat(fd.get("lon"));
      const hRaw = parseFloat(fd.get("heading"));
      const st = stepBrowserNav(activeNav, lat, lon, Number.isFinite(hRaw) ? hRaw : null, parseFloat(fd.get("accuracy")));
      if (st.status === "arrived") activeNav = null;
      return jsonResp({ ok: true, ...st });
    }
    if (path === "/api/nav/stop") {
      navigationGeneration++;
      activeNav = null;
      return jsonResp({ ok: true });
    }
    return jsonResp({ ok: false, detail: "Unknown endpoint" }, 404);
  }

  // Probe once on startup: if Python FastAPI server isn't present, activate Serverless Static Cloud Mode!
  let modePromise = (async () => {
    try {
      const r = await realFetch("/api/health", { cache: "no-store" });
      const ct = r.headers.get("content-type") || "";
      if (r.ok && ct.includes("application/json")) {
        return "local_backend";
      }
    } catch {}
    window.IS_STATIC_CLOUD = true;
    return "static_cloud";
  })();

  window.fetch = async (input, init) => {
    const urlStr = typeof input === "string" ? input : (input?.url || "");
    const u = new URL(urlStr, window.location.origin);
    if (u.origin === window.location.origin && u.pathname.startsWith("/api/")) {
      const mode = await modePromise;
      if (mode === "static_cloud") {
        try {
          if (init?.signal && u.pathname.startsWith("/api/nav/")) {
            return await new Promise((resolve, reject) => {
              const signal = init.signal;
              const abort = () => { const error = new Error("Navigation request cancelled"); error.name = "AbortError"; reject(error); };
              if (signal.aborted) { abort(); return; }
              signal.addEventListener("abort", abort, { once: true });
              handleCloudApi(u.href, init).then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
            });
          }
          return await handleCloudApi(u.href, init);
        }
        catch (error) {
          if (error.name === "AbortError" || !u.pathname.startsWith("/api/nav/")) throw error;
          return jsonResp({ ok: false, status: error.code || "service_unavailable", detail: error.message || "Service unavailable" }, error.status || 503);
        }
      }
    }
    return realFetch(input, init);
  };
})();
