"use strict";
/**
 * Grounded Bilingual (Khmer + English) Scene Q&A + Khmer Banner / Logo Detector.
 * - Answers spoken or typed Khmer/English questions about obstacles ahead, traffic
 *   signals, remaining distance/ETA, route safety, and street banners/logos using
 *   live perception + navigation state.
 * - Detects and reads Khmer/English shop banners, brand logos, building signs, and
 *   floor numbers using:
 *     1) Grounded Gemini Vision (/api/qa/vision with live YOLO/route context when configured)
 *     2) On-device Khmer + English OCR (Tesseract.js "khm+eng" with contrast preprocessing
 *        and banner-region cropping) + Cambodia Khmer/English brand & sign catalog.
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const isKm = () => (typeof getLangAndVoice === "function" ? getLangAndVoice().lang : "km") === "km";
  const T = (km, en) => (isKm() ? km : en);

  const SIGN_PATTERNS = [
    // Universities & Landmarks
    { id: "rupp", cat: "university", re: /\bRUPP\b|ROYAL\s+UNIVERSITY|សាកលវិទ្យាល័យ\s*ភូមិន្ទ\s*ភ្នំពេញ/i, km: "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ (RUPP)", en: "Royal University of Phnom Penh (RUPP)" },
    { id: "ifl", cat: "university", re: /\bIFL\b|FOREIGN\s+LANGUAGES|វិទ្យាស្ថាន\s*ភាសា\s*បរទេស/i, km: "វិទ្យាស្ថានភាសាបរទេស (IFL)", en: "Institute of Foreign Languages (IFL)" },
    { id: "itc", cat: "university", re: /\bITC\b|\bTECHNO\b|TECHNOLOGY\s+OF\s+CAMBODIA|វិទ្យាស្ថាន\s*បច្ចេកវិទ្យា\s*កម្ពុជា/i, km: "វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា (ITC)", en: "Institute of Technology of Cambodia (ITC)" },
    { id: "num", cat: "university", re: /\bNUM\b|NATIONAL\s+UNIVERSITY\s+OF\s+MANAGEMENT|សាកលវិទ្យាល័យ\s*ជាតិ\s*គ្រប់គ្រង/i, km: "សាកលវិទ្យាល័យជាតិគ្រប់គ្រង (NUM)", en: "National University of Management (NUM)" },
    { id: "rule", cat: "university", re: /\bRULE\b|ROYAL\s+UNIVERSITY\s+OF\s+LAW|សាកលវិទ្យាល័យ\s*ភូមិន្ទ\s*នីតិសាស្ត្រ/i, km: "សាកលវិទ្យាល័យភូមិន្ទនីតិសាស្ត្រ (RULE)", en: "Royal University of Law and Economics (RULE)" },
    { id: "phsar_thmei", cat: "market", re: /PHSAR\s*THMEI|CENTRAL\s*MARKET|ផ្សារ\s*ធំ\s*ថ្មី/i, km: "ផ្សារធំថ្មី (Central Market)", en: "Central Market (Phsar Thmei)" },

    // Banks & Finance
    { id: "aba", cat: "bank", re: /\bABA\b(?:\s*BANK)?|ធនាគារ\s*អេប៊ីអេ/i, km: "ធនាគារ ABA", en: "ABA Bank" },
    { id: "acleda", cat: "bank", re: /\bACLEDA\b|អេស៊ីលីដា/i, km: "ធនាគារ អេស៊ីលីដា (ACLEDA)", en: "ACLEDA Bank" },
    { id: "wing", cat: "bank", re: /\bWING\s*(?:BANK|MONEY)?\b|ធនាគារ\s*វីង|វីង\s*វេរលុយ/i, km: "ធនាគារ វីង (Wing Bank)", en: "Wing Bank" },
    { id: "canadia", cat: "bank", re: /\bCANADIA\b|កាណាឌីយ៉ា/i, km: "ធនាគារ កាណាឌីយ៉ា (Canadia)", en: "Canadia Bank" },
    { id: "sathapana", cat: "bank", re: /\bSATHAPANA\b|ស្ថាបនា/i, km: "ធនាគារ ស្ថាបនា (Sathapana)", en: "Sathapana Bank" },
    { id: "chip_mong_bank", cat: "bank", re: /CHIP\s*MONG\s*BANK|ធនាគារ\s*ជីប\s*ម៉ុង/i, km: "ធនាគារ ជីប ម៉ុង (Chip Mong Bank)", en: "Chip Mong Bank" },
    { id: "khqr", cat: "bank", re: /\bKHQR\b|\bBAKONG\b|បាគង/i, km: "ស្លាកទូទាត់ KHQR / បាគង", en: "KHQR / Bakong payment sign" },

    // Coffee & F&B
    { id: "brown", cat: "cafe", re: /\bBROWN\s*(?:COFFEE|ROASTERY)?\b|កាហ្វេ\s*ប្រោន/i, km: "កាហ្វេប្រោន (Brown Coffee)", en: "Brown Coffee" },
    { id: "amazon", cat: "cafe", re: /CAF[EÉ]\s*AMAZON|\bAMAZON\b|កាហ្វេ\s*អាម៉ាហ្សូន|អាម៉ាហ្សូន/i, km: "កាហ្វេ អាម៉ាហ្សូន (Café Amazon)", en: "Café Amazon" },
    { id: "tube_coffee", cat: "cafe", re: /TUBE\s*COFFEE|ធូប\s*កាហ្វេ/i, km: "ធូប កាហ្វេ (Tube Coffee)", en: "Tube Coffee" },
    { id: "starbucks", cat: "cafe", re: /\bSTARBUCKS\b|ស្តាបាក់/i, km: "ហាងកាហ្វេ Starbucks", en: "Starbucks Coffee" },
    { id: "koi_the", cat: "cafe", re: /\bKOI\s*TH[EÉ]\b|កូអ៊ី/i, km: "ហាងតែ KOI Thé", en: "KOI Thé" },
    { id: "mixue", cat: "cafe", re: /\bMIXUE\b|មីស៊ុយ/i, km: "ហាងការ៉េម Mixue", en: "Mixue Ice Cream & Tea" },

    // Convenience & Marts
    { id: "seven_eleven", cat: "mart", re: /7[-\s]?ELEVEN|\b711\b/i, km: "ហាង 7-Eleven", en: "7-Eleven convenience store" },
    { id: "circle_k", cat: "mart", re: /CIRCLE\s*K/i, km: "ហាង Circle K", en: "Circle K convenience store" },
    { id: "aeon", cat: "mart", re: /\bAEON\b|MAXVALU|អ៊ីអន/i, km: "ផ្សារទំនើប អ៊ីអន (AEON)", en: "AEON / MaxValu" },
    { id: "lucky", cat: "mart", re: /\bLUCKY\s*(?:SUPERMARKET|EXPRESS|BURGER)?\b|ផ្សារ\s*ឡាក់គី/i, km: "ផ្សារទំនើប ឡាក់គី (Lucky)", en: "Lucky Supermarket" },

    // Telecoms
    { id: "smart", cat: "telecom", re: /\bSMART\s*(?:AXIATA|SHOP)?\b|ស្មាត/i, km: "ក្រុមហ៊ុន Smart", en: "Smart Axiata" },
    { id: "cellcard", cat: "telecom", re: /\bCELLCARD\b|សែលកាត/i, km: "ក្រុមហ៊ុន សែលកាត (Cellcard)", en: "Cellcard" },
    { id: "metfone", cat: "telecom", re: /\bMETFONE\b|មិត្តហ្វូន/i, km: "ក្រុមហ៊ុន មិត្តហ្វូន (Metfone)", en: "Metfone" },

    // Fuel Stations
    { id: "ptt", cat: "fuel", re: /\bPTT\b|ភីធីធី/i, km: "ស្ថានីយ៍ប្រេង PTT", en: "PTT Gas Station" },
    { id: "tela", cat: "fuel", re: /\bTELA\b|តេលា/i, km: "ស្ថានីយ៍ប្រេង តេលា (Tela)", en: "Tela Gas Station" },
    { id: "total", cat: "fuel", re: /\bTOTAL(?:ENERGIES)?\b|តូតាល់/i, km: "ស្ថានីយ៍ប្រេង TotalEnergies", en: "TotalEnergies Station" },

    // Generic Khmer + English Storefronts & Safety Signs
    { id: "pharmacy", cat: "health", re: /\bPHARMACY\b|DRUGSTORE|ឱសថស្ថាន|ហាងលក់ថ្នាំ/i, km: "ឱសថស្ថាន (Pharmacy)", en: "Pharmacy" },
    { id: "hospital", cat: "health", re: /\bHOSPITAL\b|\bCLINIC\b|មន្ទីរពេទ្យ|គ្លីនិក|មណ្ឌលសុខភាព/i, km: "មន្ទីរពេទ្យ / គ្លីនិក", en: "Hospital or clinic" },
    { id: "bank_generic", cat: "bank", re: /\bBANK\b|\bATM\b|ធនាគារ/i, km: "ធនាគារ / ទូ ATM", en: "Bank or ATM" },
    { id: "cafe_generic", cat: "cafe", re: /\bCOFFEE\b|\bCAF[EÉ]\b|ហាងកាហ្វេ|កាហ្វេ/i, km: "ហាងកាហ្វេ (Coffee shop)", en: "Coffee shop" },
    { id: "restaurant", cat: "food", re: /\bRESTAURANT\b|ភោជនីយដ្ឋាន|អាហារដ្ឋាន|ហាងបាយ|គុយទាវ/i, km: "ភោជនីយដ្ឋាន / អាហារដ្ឋាន", en: "Restaurant / Eatery" },
    { id: "mart_generic", cat: "mart", re: /\bMART\b|SUPERMARKET|ផ្សារទំនើប|ម៉ាត/i, km: "ផ្សារទំនើប / ម៉ាត", en: "Mart / Supermarket" },
    { id: "hotel", cat: "lodging", re: /\bHOTEL\b|GUESTHOUSE|សណ្ឋាគារ|ផ្ទះសំណាក់/i, km: "សណ្ឋាគារ / ផ្ទះសំណាក់", en: "Hotel / Guesthouse" },
    { id: "school_generic", cat: "university", re: /\bSCHOOL\b|\bUNIVERSITY\b|\bINSTITUTE\b|សាលារៀន|សាកលវិទ្យាល័យ|វិទ្យាស្ថាន/i, km: "សាលារៀន / សាកលវិទ្យាល័យ", en: "School / University" },
    { id: "police", cat: "safety", re: /\bPOLICE\b|ប៉ុស្តិ៍នគរបាល|នគរបាល/i, km: "ប៉ុស្តិ៍នគរបាល (Police)", en: "Police station" },
    { id: "exit", cat: "wayfinding", re: /\bEXIT\b|ច្រកចេញ/i, km: "ស្លាកច្រកចេញ (EXIT)", en: "EXIT sign" },
    { id: "entrance", cat: "wayfinding", re: /\bENTRANCE\b|ច្រកចូល/i, km: "ស្លាកច្រកចូល (Entrance)", en: "Entrance sign" },
    { id: "stairs", cat: "wayfinding", re: /\bSTAIRS?\b|ជណ្តើរ(?!យន្ត)/i, km: "ស្លាកជណ្តើរ (Stairs)", en: "Stairs sign" },
    { id: "elevator", cat: "wayfinding", re: /\bELEVATOR\b|\bLIFT\b|ជណ្តើរយន្ត/i, km: "ស្លាកជណ្តើរយន្ត (Elevator)", en: "Elevator sign" },
    { id: "floor", cat: "wayfinding", re: /\bFLOOR\s*([0-9G]+)\b|\b([1-9])(?:ST|ND|RD|TH)\s*FLOOR\b|\b([1-9])F\b|ជាន់ទី\s*([០-៩0-9]+)/i, km: "ស្លាកលេខជាន់អគារ", en: "Building floor sign" },
    { id: "stop_sign", cat: "traffic", re: /\bSTOP\b|ឈប់/i, km: "ស្លាកសញ្ញាឈប់ (STOP)", en: "STOP sign" },
    { id: "danger", cat: "traffic", re: /\bDANGER\b|\bCAUTION\b|គ្រោះថ្នាក់|ប្រយ័ត្ន|ហាមចូល|NO\s*ENTRY/i, km: "ស្លាកព្រមានគ្រោះថ្នាក់ / ហាមចូល", en: "Danger / Caution / No Entry sign" },
  ];

  const KHMER_RUN_RE = /[\u1780-\u17FF][\u1780-\u17FF\u17E0-\u17E9\s\u200B]{1,}/g;

  const Q_SIGN_RE = /បដា|ផ្លាក|ស្លាកយីហោ|អានបដា|អានស្លាក|អាន|ឡូហ្គោ|ឈ្មោះហាង|ហាងអ្វី|អគារអ្វី|ស្លាកអ្វី|សរសេរ(?:ថា)?អ្វី|\bbanner\b|\bsignboard\b|\bbillboard\b|\bstorefront\b|\bread\s*(?:this\s*)?(?:sign|banner|logo|text)\b|\bwhat\s*(?:logo|shop|store|brand|banner|sign|building)\b|\blogo\b|\bbrand\b/i;
  const Q_AHEAD_RE = /មានអ្វី|ខាងមុខ|ឧបសគ្គ|ភ្លើងស្តុប|ស្លាកចរាចរណ៍|what.?s\s*ahead|what\s+is\s+(?:in\s+front|ahead)|any\s+obstacle|traffic\s+light|stop\s+sign/i;
  const Q_WHERE_RE = /នៅឯណា|នៅសល់|ប៉ុន្មានម៉ែត្រ|ប៉ុន្មាននាទី|ផ្លូវបត់|where\s+am\s+i|how\s+far|remaining|how\s+long|next\s+turn|\beta\b/i;
  const Q_SAFE_RE = /សុវត្ថិភាព|គ្រោះថ្នាក់|ផ្លូវស្ទះ|អាចដើរបាន|ដើរបានទេ|ដើរបានអត់|ផ្លូវនេះ|ស្រឡះទេ|is\s+(?:it|the\s+path|this\s+route)\s+safe|can\s+i\s+walk|walkable|any\s+hazard|blocked/i;

  let tesseractLoading = null;
  let ocrWorkerPromise = null;
  let ocrWorkerLang = "";

  function extractKhmerPhrases(rawText) {
    if (!rawText) return [];
    const found = rawText.match(KHMER_RUN_RE) || [];
    return found
      .map((s) => s.replace(/\u200b/g, "").replace(/\s+/g, " ").trim())
      .filter((s) => s.length >= 2);
  }

  function matchKhmerBannerText(rawText) {
    const cleaned = (rawText || "").replace(/\s+/g, " ").trim();
    const matches = [];
    const seenIds = new Set();
    const specificCats = new Set();

    for (const entry of SIGN_PATTERNS) {
      if (seenIds.has(entry.id)) continue;
      if (entry.re.test(cleaned)) {
        const isGeneric = entry.id.endsWith("_generic");
        if (isGeneric && specificCats.has(entry.cat)) continue;
        seenIds.add(entry.id);
        if (!isGeneric) specificCats.add(entry.cat);
        matches.push(entry);
      }
    }

    const khmerPhrases = extractKhmerPhrases(cleaned);
    let answer = "";
    if (matches.length) {
      const labels = matches.slice(0, 3).map((m) => (isKm() ? m.km : m.en)).join(", ");
      if (khmerPhrases.length && isKm()) {
        const snippet = khmerPhrases.join(" ").slice(0, 60);
        answer = `ឃើញបដា / ឡូហ្គោ: ${labels}។ អក្សរខ្មែរ: «${snippet}»។`;
      } else {
        answer = T(`ឃើញបដា / ឡូហ្គោ: ${labels}។`, `Detected banner or logo: ${labels}.`);
      }
    } else if (khmerPhrases.length) {
      const snippet = khmerPhrases.join(" ").slice(0, 80);
      answer = T(`អក្សរខ្មែរលើបដា: «${snippet}»។`, `Khmer banner text reads: "${snippet}".`);
    } else if (cleaned.length >= 3) {
      const snippet = cleaned.slice(0, 90);
      answer = T(`អក្សរលើស្លាក: «${snippet}»`, `Sign text reads: "${snippet}"`);
    }

    return { cleaned, matches, khmerPhrases, answer };
  }

  function buildSceneContext() {
    const p = window.getLatestPerception?.();
    const snap = window.getNavSnapshot?.();
    const objects = (p?.step?.objects || [])
      .slice()
      .sort((a, b) => (a.dist_m ?? 99) - (b.dist_m ?? 99))
      .slice(0, 5)
      .map((o) => ({
        label: o.label,
        name: o.name || o.label,
        name_km: o.name_km || "",
        dist_m: typeof o.dist_m === "number" ? Number(o.dist_m.toFixed(1)) : null,
        side: o.side || "ahead",
      }));
    const nav = snap?.active
      ? {
          active: true,
          destName: snap.destName || "",
          remaining_m: snap.remaining_m != null ? Math.round(snap.remaining_m) : null,
          eta_min: snap.eta_min || null,
          instruction: snap.instruction || "",
          hazardCount: snap.hazardCount || 0,
        }
      : { active: false };
    return {
      objects,
      busyness: p?.step?.busyness_level || null,
      nav,
    };
  }

  function showAnswer(text, speak = true, meta = null) {
    const box = $("qaAnswer");
    if (box) {
      box.hidden = false;
      box.textContent = "";

      if (meta?.source || (meta?.tags && meta.tags.length)) {
        const metaRow = document.createElement("div");
        metaRow.className = "qa-meta-row";
        if (meta.source) {
          const badge = document.createElement("span");
          badge.className = "qa-source-badge";
          badge.textContent = meta.source;
          metaRow.appendChild(badge);
        }
        for (const tag of (meta.tags || []).slice(0, 3)) {
          const chip = document.createElement("span");
          chip.className = "qa-banner-chip";
          chip.textContent = tag;
          metaRow.appendChild(chip);
        }
        box.appendChild(metaRow);
      }

      const body = document.createElement("div");
      body.className = "qa-answer-text";
      body.textContent = text;
      box.appendChild(body);
    }
    if (speak && typeof speakAlert === "function") {
      speakAlert(text, true);
    }
    window.announceWalkingGuidance?.(text);
  }

  function describeAhead() {
    const p = window.getLatestPerception?.();
    if (!p || !p.step) {
      return T(
        "កាមេរ៉ាមិនទាន់បើកទេ។ សូមចាប់ផ្តើមកាមេរ៉ា ដើម្បីពិនិត្យឧបសគ្គ និងភ្លើងស្តុបខាងមុខ។",
        "The camera is not running yet. Start the camera to inspect obstacles and traffic signs ahead.",
      );
    }
    const objs = p.step.objects || [];
    const signals = objs.filter((o) => o.label === "traffic_light" || o.label === "traffic_sign");
    const near = objs
      .filter((o) => o.dist_m <= 5.0 && o.label !== "traffic_light" && o.label !== "traffic_sign")
      .sort((a, b) => a.dist_m - b.dist_m)
      .slice(0, 3);

    const parts = [];
    if (signals.length) {
      const s = signals[0];
      const name = isKm() ? (s.name_km || "ភ្លើងស្តុប") : (s.name || "traffic signal");
      parts.push(T(`ឃើញ ${name} នៅខាងមុខ`, `Detected ${name} ahead`));
    }
    if (near.length) {
      const desc = near.map((o) => {
        const nm = isKm() ? (o.name_km || o.name) : o.name;
        const side = isKm()
          ? (o.side === "left" ? "ខាងឆ្វេង" : o.side === "right" ? "ខាងស្តាំ" : "ខាងមុខ")
          : (o.side === "left" ? "on the left" : o.side === "right" ? "on the right" : "ahead");
        return `${nm} (${o.dist_m.toFixed(1)}m ${side})`;
      }).join(", ");
      parts.push(T(`មាន ${desc}`, `Ahead: ${desc}`));
    } else if (!signals.length) {
      const clr = p.step.side_clearance_m?.ahead;
      parts.push(T(
        `ផ្លូវខាងមុខស្រឡះល្អ (${clr ? clr.toFixed(1) : "3+"} ម៉ែត្រ)។`,
        `Path ahead looks clear (${clr ? clr.toFixed(1) : "3+"} meters).`,
      ));
    }
    return parts.join("។ ") + (isKm() ? "។" : ".");
  }

  function describeWhereAndProgress() {
    const snap = window.getNavSnapshot?.();
    if (!snap || !snap.active) {
      if (snap?.pos) {
        return T(
          `ទីតាំង GPS បច្ចុប្បន្ន ±${Math.round(snap.accuracy || 0)} ម៉ែត្រ។ មិនទាន់មានគោលដៅនាំផ្លូវទេ។`,
          `GPS is active (±${Math.round(snap.accuracy || 0)} m). No active destination yet.`,
        );
      }
      return T("មិនទាន់មានទីតាំង GPS ឬគោលដៅនាំផ្លូវទេ។", "No GPS fix or active destination yet.");
    }
    if (snap.indoorFloor > 0) {
      return T(
        `អ្នកនៅជាន់ទី ${snap.indoorFloor} ក្នុងអគារ។ សូមចុះទៅជាន់ផ្ទាល់ដី និងចេញទៅផ្លូវក្រៅជាមុនសិន។`,
        `You are on Floor ${snap.indoorFloor} indoors. Go down to the ground floor and exit to the street first.`,
      );
    }
    const rem = snap.remaining_m != null ? `${Math.round(snap.remaining_m)} m` : "";
    const eta = snap.eta_min || 1;
    const inst = snap.instruction || "";
    return T(
      `គោលដៅ ${snap.destName} នៅសល់ ${rem} ប្រហែល ${eta} នាទី។ ${inst}`,
      `Heading to ${snap.destName}, ${rem} remaining, about ${eta} minutes. ${inst}`,
    ).trim();
  }

  function describeSafety() {
    const snap = window.getNavSnapshot?.();
    const p = window.getLatestPerception?.();
    const parts = [];
    if (snap?.comparison?.safety_assessed) {
      const red = Math.max(0, Math.round(snap.comparison.risk_reduction_pct || 0));
      parts.push(T(
        `ផ្លូវនេះកាត់បន្ថយហានិភ័យបាន ${red}% ហើយមានឧបសគ្គកាមេរ៉ា ${snap.hazardCount || 0} កន្លែងលើផែនទី។`,
        `This route reduces arterial risk by ${red}%, with ${snap.hazardCount || 0} camera-tagged hazards on the map.`,
      ));
    }
    if (p?.step) {
      const lvl = p.step.busyness_level;
      parts.push(T(
        lvl === "congested" ? "ផ្លូវខាងមុខស្ទះខ្លាំង សូមប្រយ័ត្ន ឬប្តូរផ្លូវវាង។"
          : lvl === "moderate" ? "ផ្លូវខាងមុខមានឧបសគ្គមធ្យម សូមដើរយឺតៗ។"
          : "ស្ថានភាពផ្លូវខាងមុខស្រឡះសុវត្ថិភាព។",
        lvl === "congested" ? "Path ahead is congested; slow down or detour."
          : lvl === "moderate" ? "Moderate obstacles ahead; walk carefully."
          : "Immediate path ahead is clear and safe.",
      ));
    }
    return parts.join(" ") || T("សូមចាប់ផ្តើមកាមេរ៉ា ឬជ្រើសរើសផ្លូវ ដើម្បីវាយតម្លៃសុវត្ថិភាព។", "Start the camera or select a route to assess safety.");
  }

  async function ensureTesseract() {
    if (window.Tesseract) return window.Tesseract;
    if (!tesseractLoading) {
      tesseractLoading = new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js";
        s.onload = () => resolve(window.Tesseract);
        s.onerror = () => reject(new Error("Could not load browser OCR library"));
        document.head.appendChild(s);
      });
    }
    return tesseractLoading;
  }

  async function getOcrWorker(langCode = "khm+eng") {
    const Tess = await ensureTesseract();
    if (ocrWorkerPromise && ocrWorkerLang === langCode) return ocrWorkerPromise;
    if (typeof Tess.createWorker === "function") {
      ocrWorkerLang = langCode;
      ocrWorkerPromise = Tess.createWorker(langCode).catch(async () => {
        if (langCode !== "eng") {
          ocrWorkerLang = "eng";
          return Tess.createWorker("eng");
        }
        throw new Error("OCR worker init failed");
      });
      return ocrWorkerPromise;
    }
    return null;
  }

  async function preprocessBannerCanvas(blob, box = null) {
    if (typeof createImageBitmap !== "function" || typeof document === "undefined") return blob;
    try {
      const bmp = await createImageBitmap(blob);
      const sx = box ? Math.max(0, Math.floor(box[0] * bmp.width)) : 0;
      const sy = box ? Math.max(0, Math.floor(box[1] * bmp.height)) : 0;
      const sw = box ? Math.max(32, Math.floor((box[2] - box[0]) * bmp.width)) : bmp.width;
      const sh = box ? Math.max(24, Math.floor((box[3] - box[1]) * bmp.height)) : bmp.height;

      const scale = sw < 560 ? Math.min(2.0, 640 / sw) : 1.0;
      const cw = Math.round(sw * scale);
      const ch = Math.round(sh * scale);

      const canvas = document.createElement("canvas");
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext("2d");
      ctx.filter = "contrast(1.35) brightness(1.04)";
      ctx.drawImage(bmp, sx, sy, sw, sh, 0, 0, cw, ch);
      bmp.close?.();
      return canvas;
    } catch {
      return blob;
    }
  }

  async function recognizeWithKhmerFallback(imageSource) {
    const worker = await getOcrWorker("khm+eng");
    if (worker) {
      const res = await worker.recognize(imageSource);
      return { text: res?.data?.text || "", langUsed: ocrWorkerLang || "khm+eng" };
    }
    const Tess = await ensureTesseract();
    try {
      const res = await Tess.recognize(imageSource, "khm+eng");
      return { text: res?.data?.text || "", langUsed: "khm+eng" };
    } catch {
      const res = await Tess.recognize(imageSource, "eng");
      return { text: res?.data?.text || "", langUsed: "eng" };
    }
  }

  function highlightBannersOnAr(bannerBoxes, labelKm, labelEn) {
    if (!window.ARView?.setBannerDetections) return;
    const boxes = Array.isArray(bannerBoxes) && bannerBoxes.length
      ? bannerBoxes
      : [{ box: [0.1, 0.08, 0.9, 0.48], score: 0.7 }];
    window.ARView.setBannerDetections(
      boxes.slice(0, 3).map((b, idx) => ({
        box: b.box,
        label_km: idx === 0 ? labelKm : "🏷 បដា / ស្លាក",
        label_en: idx === 0 ? labelEn : "🏷 Banner / Sign",
      })),
      7500,
    );
  }

  async function queryVisionBackend(question, blob, ocrText = "") {
    if (window.IS_STATIC_CLOUD) return null;
    try {
      const fd = new FormData();
      fd.append("question", question);
      fd.append("lang", isKm() ? "km" : "en");
      fd.append("scene_context", JSON.stringify(buildSceneContext()));
      if (ocrText) fd.append("ocr_text", ocrText);
      fd.append("frame", blob, "sign.jpg");
      const r = await fetch("/api/qa/vision", { method: "POST", body: fd });
      if (!r.ok) return null;
      return await r.json();
    } catch {
      return null;
    }
  }

  async function readSignOrLogo(question = "Read any Khmer or English shop banner, logo, signboard, or floor number", customBlob = null) {
    const blob = customBlob || (await window.captureLiveCameraBlob?.());
    if (!blob) {
      const msg = T(
        "សូមចាប់ផ្តើមកាមេរ៉ា ឬជ្រើសរើសរូបបដាជាមុនសិន ដើម្បីអានបដា ឬឡូហ្គោខ្មែរ។",
        "Please start the camera or pick a banner photo first to read Khmer banners or logos.",
      );
      showAnswer(msg, true);
      return msg;
    }
    showAnswer(
      T("📷 កំពុងស្កេនបដា / ឡូហ្គោខ្មែរ...", "📷 Scanning Khmer banner & logo..."),
      false,
      { source: T("កំពុងវិភាគ...", "Scanning...") },
    );

    let bannerBoxes = [];
    // 1) Try grounded Gemini Vision + backend banner localization
    const vlmData = await queryVisionBackend(question, blob);
    if (vlmData) {
      if (Array.isArray(vlmData.banner_boxes)) bannerBoxes = vlmData.banner_boxes;
      if (vlmData.used_vlm && vlmData.answer) {
        const bannerTags = (vlmData.banners || [])
          .map((b) => (isKm() ? (b.text_km || b.brand || b.text_en) : (b.brand || b.text_en || b.text_km)))
          .filter(Boolean);
        const topLabelKm = bannerTags[0] || "🏷 បដា / ឡូហ្គោ";
        const topLabelEn = (vlmData.banners?.[0]?.brand || vlmData.banners?.[0]?.text_en || "🏷 Banner / Logo");
        highlightBannersOnAr(bannerBoxes, topLabelKm, topLabelEn);
        const srcLabel = vlmData.dataset_source && vlmData.dataset_hints?.length
          ? "LLM + KhmerST Dataset"
          : (vlmData.grounded ? "Gemini Vision · Grounded" : "Gemini Vision");
        showAnswer(`👁 ${vlmData.answer}`, true, {
          source: srcLabel,
          tags: bannerTags,
        });
        return vlmData.answer;
      }
    }

    // 2) On-device Khmer + English OCR (Tesseract.js khm+eng) with banner crop + contrast boost
    try {
      const targets = [];
      if (bannerBoxes.length) {
        targets.push(await preprocessBannerCanvas(blob, bannerBoxes[0].box));
      }
      targets.push(await preprocessBannerCanvas(blob, null));

      let bestMatch = { cleaned: "", matches: [], khmerPhrases: [], answer: "" };
      let langUsed = "khm+eng";
      for (const target of targets) {
        const res = await recognizeWithKhmerFallback(target);
        langUsed = res.langUsed || langUsed;
        const m = matchKhmerBannerText(res.text);
        if (m.matches.length > bestMatch.matches.length || (m.answer && !bestMatch.answer)) {
          bestMatch = m;
        }
        if (bestMatch.matches.length > 0 || bestMatch.khmerPhrases.length > 0) break;
      }

      if (bestMatch.answer) {
        const tags = bestMatch.matches.map((m) => (isKm() ? m.km : m.en));
        if (!tags.length && bestMatch.khmerPhrases.length) {
          tags.push(bestMatch.khmerPhrases[0].slice(0, 32));
        }
        highlightBannersOnAr(
          bannerBoxes,
          tags[0] || "🏷 បដាខ្មែរ",
          bestMatch.matches[0]?.en || bestMatch.khmerPhrases[0]?.slice(0, 32) || "🏷 Banner",
        );
        showAnswer(`📷 ${bestMatch.answer}`, true, {
          source: `Khmer OCR (${langUsed})`,
          tags,
        });
        return bestMatch.answer;
      }

      // 3) Fallback to YOLO traffic sign/light if visible
      const p = window.getLatestPerception?.();
      const sig = (p?.step?.objects || []).find((o) => o.label === "traffic_light" || o.label === "traffic_sign");
      let answer;
      if (sig) {
        answer = T(
          `ឃើញ ${sig.name_km || "ស្លាកសញ្ញាចរាចរណ៍"} នៅខាងមុខ។`,
          `Detected ${sig.name || "traffic sign"} ahead.`,
        );
      } else {
        answer = T(
          "មិនឃើញអក្សរខ្មែរ ឬបដា/ឡូហ្គោច្បាស់ទេ។ សូមលើកកាមេរ៉ាឱ្យត្រង់ទៅបដា រួចសាកម្តងទៀត។",
          "No clear Khmer banner or logo detected. Point the camera directly at the banner and try again.",
        );
      }
      showAnswer(`📷 ${answer}`, true, { source: `Khmer OCR (${langUsed})` });
      return answer;
    } catch {
      const fallback = describeAhead();
      showAnswer(fallback, true);
      return fallback;
    }
  }

  async function answerQuestion(q) {
    const clean = (q || "").trim();
    if (!clean) return;
    if (Q_SIGN_RE.test(clean)) {
      await readSignOrLogo(clean);
      return;
    }
    if (Q_AHEAD_RE.test(clean)) {
      showAnswer(describeAhead(), true, { source: T("កាមេរ៉ាផ្ទាល់", "Live Perception") });
      return;
    }
    if (Q_WHERE_RE.test(clean)) {
      showAnswer(describeWhereAndProgress(), true, { source: T("ការនាំផ្លូវ GPS", "GPS Navigation") });
      return;
    }
    if (Q_SAFE_RE.test(clean)) {
      showAnswer(describeSafety(), true, { source: T("វាយតម្លៃសុវត្ថិភាព", "Safety Assessment") });
      return;
    }

    // General visual/scene question: try grounded Gemini Vision first, else combine live perception + nav
    const blob = await window.captureLiveCameraBlob?.();
    if (blob) {
      const vlmData = await queryVisionBackend(clean, blob);
      if (vlmData?.used_vlm && vlmData.answer) {
        showAnswer(`👁 ${vlmData.answer}`, true, {
          source: vlmData.grounded ? "Gemini Vision · Grounded" : "Gemini Vision",
        });
        return;
      }
    }
    showAnswer(`${describeAhead()} ${describeWhereAndProgress()}`.trim(), true, {
      source: T("សង្ខេបស្ថានភាព", "Scene Summary"),
    });
  }

  // Called by nav.js handleUtterance() before place search so voice mic natively supports Q&A!
  window.tryHandleWalkingQuestion = (text, altText = "") => {
    const combined = `${text || ""} ${altText || ""}`.trim();
    if (!combined) return false;
    if (Q_SIGN_RE.test(combined) || Q_AHEAD_RE.test(combined) || Q_WHERE_RE.test(combined) || Q_SAFE_RE.test(combined)) {
      void answerQuestion(text || altText);
      return true;
    }
    return false;
  };

  window.WalkingQA = {
    answerQuestion,
    readSignOrLogo,
    describeAhead,
    describeWhereAndProgress,
    describeSafety,
    matchKhmerBannerText,
    extractKhmerPhrases,
    buildSceneContext,
  };

  window.addEventListener("DOMContentLoaded", () => {
    $("btnReadSign")?.addEventListener("click", () => {
      typeof ensureAudio === "function" && ensureAudio();
      void readSignOrLogo();
    });
    $("bannerPhotoInput")?.addEventListener("change", (e) => {
      const file = e.target?.files?.[0];
      if (!file) return;
      typeof ensureAudio === "function" && ensureAudio();
      void readSignOrLogo("Read this Khmer banner, shop signboard, or brand logo", file);
      e.target.value = "";
    });
    $("btnQaAsk")?.addEventListener("click", () => {
      typeof ensureAudio === "function" && ensureAudio();
      void answerQuestion($("qaInput")?.value || "");
    });
    $("qaInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        typeof ensureAudio === "function" && ensureAudio();
        void answerQuestion(e.target.value);
      }
    });
    $("qaQuickChips")?.addEventListener("click", (e) => {
      const btn = e.target?.closest?.("[data-qa]");
      if (!btn) return;
      typeof ensureAudio === "function" && ensureAudio();
      void answerQuestion(btn.dataset.qa);
    });
  });
})();
