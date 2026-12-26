"""Grounded Bilingual (Khmer + English) Scene Q&A and Banner/Logo Detection.

Provides:
  1) Cambodia-specific Khmer/English brand, logo, and shop-banner catalog
     (banks, cafes, marts, telcos, universities, pharmacies, hospitals, signs).
  2) Lightweight OpenCV/NumPy banner/signboard region localization for live
     camera frames (works offline on CPU without external weights).
  3) Grounded multimodal prompt & response parser for Gemini Vision that fuses
     live YOLO/Depth detections, active walking route context, and banner crops.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass(frozen=True)
class SignEntry:
    id: str
    pattern: re.Pattern[str]
    km: str
    en: str
    category: str


CAMBODIA_SIGN_CATALOG: tuple[SignEntry, ...] = (
    # Universities & Landmarks
    SignEntry(
        "rupp",
        re.compile(r"\bRUPP\b|ROYAL\s+UNIVERSITY|សាកលវិទ្យាល័យ\s*ភូមិន្ទ\s*ភ្នំពេញ", re.I),
        "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ (RUPP)",
        "Royal University of Phnom Penh (RUPP)",
        "university",
    ),
    SignEntry(
        "ifl",
        re.compile(r"\bIFL\b|FOREIGN\s+LANGUAGES|វិទ្យាស្ថាន\s*ភាសា\s*បរទេស", re.I),
        "វិទ្យាស្ថានភាសាបរទេស (IFL)",
        "Institute of Foreign Languages (IFL)",
        "university",
    ),
    SignEntry(
        "itc",
        re.compile(r"\bITC\b|\bTECHNO\b|TECHNOLOGY\s+OF\s+CAMBODIA|វិទ្យាស្ថាន\s*បច្ចេកវិទ្យា\s*កម្ពុជា", re.I),
        "វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា (ITC)",
        "Institute of Technology of Cambodia (ITC)",
        "university",
    ),
    SignEntry(
        "num",
        re.compile(r"\bNUM\b|NATIONAL\s+UNIVERSITY\s+OF\s+MANAGEMENT|សាកលវិទ្យាល័យ\s*ជាតិ\s*គ្រប់គ្រង", re.I),
        "សាកលវិទ្យាល័យជាតិគ្រប់គ្រង (NUM)",
        "National University of Management (NUM)",
        "university",
    ),
    SignEntry(
        "rule",
        re.compile(r"\bRULE\b|ROYAL\s+UNIVERSITY\s+OF\s+LAW|សាកលវិទ្យាល័យ\s*ភូមិន្ទ\s*នីតិសាស្ត្រ", re.I),
        "សាកលវិទ្យាល័យភូមិន្ទនីតិសាស្ត្រ និងវិទ្យាសាស្ត្រសេដ្ឋកិច្ច (RULE)",
        "Royal University of Law and Economics (RULE)",
        "university",
    ),
    SignEntry(
        "phsar_thmei",
        re.compile(r"PHSAR\s*THMEI|CENTRAL\s*MARKET|ផ្សារ\s*ធំ\s*ថ្មី", re.I),
        "ផ្សារធំថ្មី (Central Market)",
        "Central Market (Phsar Thmei)",
        "market",
    ),
    # Banks & Finance
    SignEntry(
        "aba",
        re.compile(r"\bABA\b(?:\s*BANK)?|ធនាគារ\s*អេប៊ីអេ", re.I),
        "ធនាគារ ABA",
        "ABA Bank",
        "bank",
    ),
    SignEntry(
        "acleda",
        re.compile(r"\bACLEDA\b|អេស៊ីលីដា", re.I),
        "ធនាគារ អេស៊ីលីដា (ACLEDA)",
        "ACLEDA Bank",
        "bank",
    ),
    SignEntry(
        "wing",
        re.compile(r"\bWING\s*(?:BANK|MONEY)?\b|ធនាគារ\s*វីង|វីង\s*វេរលុយ", re.I),
        "ធនាគារ វីង (Wing Bank)",
        "Wing Bank",
        "bank",
    ),
    SignEntry(
        "canadia",
        re.compile(r"\bCANADIA\b|កាណាឌីយ៉ា", re.I),
        "ធនាគារ កាណាឌីយ៉ា (Canadia Bank)",
        "Canadia Bank",
        "bank",
    ),
    SignEntry(
        "sathapana",
        re.compile(r"\bSATHAPANA\b|ស្ថាបនា", re.I),
        "ធនាគារ ស្ថាបនា (Sathapana Bank)",
        "Sathapana Bank",
        "bank",
    ),
    SignEntry(
        "chip_mong_bank",
        re.compile(r"CHIP\s*MONG\s*BANK|ធនាគារ\s*ជីប\s*ម៉ុង", re.I),
        "ធនាគារ ជីប ម៉ុង (Chip Mong Bank)",
        "Chip Mong Bank",
        "bank",
    ),
    SignEntry(
        "khqr",
        re.compile(r"\bKHQR\b|\bBAKONG\b|បាគង", re.I),
        "ស្លាកទូទាត់ KHQR / បាគង",
        "KHQR / Bakong payment sign",
        "bank",
    ),
    # Coffee & F&B
    SignEntry(
        "brown",
        re.compile(r"\bBROWN\s*(?:COFFEE|ROASTERY)?\b|កាហ្វេ\s*ប្រោន", re.I),
        "កាហ្វេប្រោន (Brown Coffee)",
        "Brown Coffee",
        "cafe",
    ),
    SignEntry(
        "amazon",
        re.compile(r"CAF[EÉ]\s*AMAZON|\bAMAZON\b|កាហ្វេ\s*អាម៉ាហ្សូន|អាម៉ាហ្សូន", re.I),
        "កាហ្វេ អាម៉ាហ្សូន (Café Amazon)",
        "Café Amazon",
        "cafe",
    ),
    SignEntry(
        "tube_coffee",
        re.compile(r"TUBE\s*COFFEE|ធូប\s*កាហ្វេ", re.I),
        "ធូប កាហ្វេ (Tube Coffee)",
        "Tube Coffee",
        "cafe",
    ),
    SignEntry(
        "starbucks",
        re.compile(r"\bSTARBUCKS\b|ស្តាបាក់", re.I),
        "ហាងកាហ្វេ Starbucks",
        "Starbucks Coffee",
        "cafe",
    ),
    SignEntry(
        "koi_the",
        re.compile(r"\bKOI\s*TH[EÉ]\b|កូអ៊ី", re.I),
        "ហាងតែ KOI Thé",
        "KOI Thé",
        "cafe",
    ),
    SignEntry(
        "mixue",
        re.compile(r"\bMIXUE\b|មីស៊ុយ", re.I),
        "ហាងការ៉េម Mixue",
        "Mixue Ice Cream & Tea",
        "cafe",
    ),
    # Convenience & Marts
    SignEntry(
        "seven_eleven",
        re.compile(r"7[-\s]?ELEVEN|\b711\b", re.I),
        "ហាង 7-Eleven",
        "7-Eleven convenience store",
        "mart",
    ),
    SignEntry(
        "circle_k",
        re.compile(r"CIRCLE\s*K", re.I),
        "ហាង Circle K",
        "Circle K convenience store",
        "mart",
    ),
    SignEntry(
        "aeon",
        re.compile(r"\bAEON\b|MAXVALU|អ៊ីអន", re.I),
        "ផ្សារទំនើប អ៊ីអន (AEON / MaxValu)",
        "AEON / MaxValu",
        "mart",
    ),
    SignEntry(
        "lucky",
        re.compile(r"\bLUCKY\s*(?:SUPERMARKET|EXPRESS|BURGER)?\b|ផ្សារ\s*ឡាក់គី", re.I),
        "ផ្សារទំនើប ឡាក់គី (Lucky)",
        "Lucky Supermarket",
        "mart",
    ),
    # Telecoms
    SignEntry(
        "smart",
        re.compile(r"\bSMART\s*(?:AXIATA|SHOP)?\b|ស្មាត", re.I),
        "ក្រុមហ៊ុន Smart",
        "Smart Axiata",
        "telecom",
    ),
    SignEntry(
        "cellcard",
        re.compile(r"\bCELLCARD\b|សែលកាត", re.I),
        "ក្រុមហ៊ុន សែលកាត (Cellcard)",
        "Cellcard",
        "telecom",
    ),
    SignEntry(
        "metfone",
        re.compile(r"\bMETFONE\b|មិត្តហ្វូន", re.I),
        "ក្រុមហ៊ុន មិត្តហ្វូន (Metfone)",
        "Metfone",
        "telecom",
    ),
    # Fuel Stations
    SignEntry(
        "ptt",
        re.compile(r"\bPTT\b|ភីធីធី", re.I),
        "ស្ថានីយ៍ប្រេង PTT",
        "PTT Gas Station",
        "fuel",
    ),
    SignEntry(
        "tela",
        re.compile(r"\bTELA\b|តេលា", re.I),
        "ស្ថានីយ៍ប្រេង តេលា (Tela)",
        "Tela Gas Station",
        "fuel",
    ),
    SignEntry(
        "total",
        re.compile(r"\bTOTAL(?:ENERGIES)?\b|តូតាល់", re.I),
        "ស្ថានីយ៍ប្រេង TotalEnergies",
        "TotalEnergies Station",
        "fuel",
    ),
    # Generic Khmer + English Banners / Storefronts / Safety Signs
    SignEntry(
        "pharmacy",
        re.compile(r"\bPHARMACY\b|DRUGSTORE|ឱសថស្ថាន|ហាងលក់ថ្នាំ", re.I),
        "ឱសថស្ថាន (Pharmacy)",
        "Pharmacy",
        "health",
    ),
    SignEntry(
        "hospital",
        re.compile(r"\bHOSPITAL\b|\bCLINIC\b|មន្ទីរពេទ្យ|គ្លីនិក|មណ្ឌលសុខភាព", re.I),
        "មន្ទីរពេទ្យ / គ្លីនិក",
        "Hospital or clinic",
        "health",
    ),
    SignEntry(
        "bank_generic",
        re.compile(r"\bBANK\b|\bATM\b|ធនាគារ", re.I),
        "ធនាគារ / ទូ ATM",
        "Bank or ATM",
        "bank",
    ),
    SignEntry(
        "cafe_generic",
        re.compile(r"\bCOFFEE\b|\bCAF[EÉ]\b|ហាងកាហ្វេ|កាហ្វេ", re.I),
        "ហាងកាហ្វេ (Coffee shop)",
        "Coffee shop",
        "cafe",
    ),
    SignEntry(
        "restaurant",
        re.compile(r"\bRESTAURANT\b|ភោជនីយដ្ឋាន|អាហារដ្ឋាន|ហាងបាយ|គុយទាវ", re.I),
        "ភោជនីយដ្ឋាន / អាហារដ្ឋាន",
        "Restaurant / Eatery",
        "food",
    ),
    SignEntry(
        "mart_generic",
        re.compile(r"\bMART\b|SUPERMARKET|ផ្សារទំនើប|ម៉ាត", re.I),
        "ផ្សារទំនើប / ម៉ាត",
        "Mart / Supermarket",
        "mart",
    ),
    SignEntry(
        "hotel",
        re.compile(r"\bHOTEL\b|GUESTHOUSE|សណ្ឋាគារ|ផ្ទះសំណាក់", re.I),
        "សណ្ឋាគារ / ផ្ទះសំណាក់",
        "Hotel / Guesthouse",
        "lodging",
    ),
    SignEntry(
        "school",
        re.compile(r"\bSCHOOL\b|\bUNIVERSITY\b|\bINSTITUTE\b|សាលារៀន|សាកលវិទ្យាល័យ|វិទ្យាស្ថាន", re.I),
        "សាលារៀន / សាកលវិទ្យាល័យ",
        "School / University",
        "university",
    ),
    SignEntry(
        "police",
        re.compile(r"\bPOLICE\b|ប៉ុស្តិ៍នគរបាល|នគរបាល", re.I),
        "ប៉ុស្តិ៍នគរបាល (Police)",
        "Police station",
        "safety",
    ),
    SignEntry(
        "exit",
        re.compile(r"\bEXIT\b|ច្រកចេញ", re.I),
        "ស្លាកច្រកចេញ (EXIT)",
        "EXIT sign",
        "wayfinding",
    ),
    SignEntry(
        "entrance",
        re.compile(r"\bENTRANCE\b|ច្រកចូល", re.I),
        "ស្លាកច្រកចូល (Entrance)",
        "Entrance sign",
        "wayfinding",
    ),
    SignEntry(
        "stairs",
        re.compile(r"\bSTAIRS?\b|ជណ្តើរ(?!យន្ត)", re.I),
        "ស្លាកជណ្តើរ (Stairs)",
        "Stairs sign",
        "wayfinding",
    ),
    SignEntry(
        "elevator",
        re.compile(r"\bELEVATOR\b|\bLIFT\b|ជណ្តើរយន្ត", re.I),
        "ស្លាកជណ្តើរយន្ត (Elevator)",
        "Elevator sign",
        "wayfinding",
    ),
    SignEntry(
        "floor",
        re.compile(r"\bFLOOR\s*([0-9G]+)\b|\b([1-9])(?:ST|ND|RD|TH)\s*FLOOR\b|\b([1-9])F\b|ជាន់ទី\s*([០-៩0-9]+)", re.I),
        "ស្លាកលេខជាន់អគារ",
        "Building floor sign",
        "wayfinding",
    ),
    SignEntry(
        "stop_sign",
        re.compile(r"\bSTOP\b|ឈប់", re.I),
        "ស្លាកសញ្ញាឈប់ (STOP)",
        "STOP sign",
        "traffic",
    ),
    SignEntry(
        "danger",
        re.compile(r"\bDANGER\b|\bCAUTION\b|គ្រោះថ្នាក់|ប្រយ័ត្ន|ហាមចូល|NO\s*ENTRY", re.I),
        "ស្លាកព្រមានគ្រោះថ្នាក់ / ហាមចូល",
        "Danger / Caution / No Entry sign",
        "traffic",
    ),
)

KHMER_RUN_RE = re.compile(r"[\u1780-\u17FF][\u1780-\u17FF\u17E0-\u17E9\s\u200B]{1,}")
KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")


def extract_khmer_phrases(raw_text: str) -> list[str]:
    """Return cleaned Khmer Unicode runs found in OCR output."""
    if not raw_text:
        return []
    phrases: list[str] = []
    for match in KHMER_RUN_RE.findall(raw_text):
        cleaned = re.sub(r"\s+", " ", match.replace("\u200b", "")).strip()
        if len(cleaned) >= 2:
            phrases.append(cleaned)
    return phrases


def match_khmer_banner_text(raw_text: str, lang: str = "km") -> dict[str, Any]:
    """Match OCR or VLM text against known Cambodian brands, logos, and Khmer banners."""
    cleaned = re.sub(r"\s+", " ", (raw_text or "")).strip()
    matches: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    specific_categories: set[str] = set()

    for entry in CAMBODIA_SIGN_CATALOG:
        if entry.id in seen_ids:
            continue
        if entry.pattern.search(cleaned):
            is_generic = entry.id.endswith("_generic")
            if is_generic and entry.category in specific_categories:
                continue
            seen_ids.add(entry.id)
            if not is_generic:
                specific_categories.add(entry.category)
            matches.append(
                {
                    "id": entry.id,
                    "km": entry.km,
                    "en": entry.en,
                    "category": entry.category,
                }
            )

    khmer_phrases = extract_khmer_phrases(cleaned)
    has_khmer = bool(KHMER_CHAR_RE.search(cleaned))

    if matches:
        labels = ", ".join(m["km"] if lang == "km" else m["en"] for m in matches[:3])
        if khmer_phrases and lang == "km":
            snippet = " ".join(khmer_phrases)[:60]
            answer = f"ឃើញបដា / ឡូហ្គោ: {labels}។ អក្សរខ្មែរ: «{snippet}»។"
        elif lang == "km":
            answer = f"ឃើញបដា / ឡូហ្គោ: {labels}។"
        else:
            answer = f"Detected banner or logo: {labels}."
    elif khmer_phrases:
        snippet = " ".join(khmer_phrases)[:80]
        if lang == "km":
            answer = f"អក្សរខ្មែរលើបដា: «{snippet}»។"
        else:
            answer = f"Khmer banner text reads: \"{snippet}\"."
    elif len(cleaned) >= 3:
        snippet = cleaned[:80]
        if lang == "km":
            answer = f"អក្សរលើស្លាក: «{snippet}»។"
        else:
            answer = f"Sign text reads: \"{snippet}\"."
    else:
        answer = ""

    return {
        "cleaned_text": cleaned,
        "has_khmer": has_khmer,
        "khmer_phrases": khmer_phrases,
        "matches": matches,
        "answer": answer,
    }


def detect_banner_regions(np_img: np.ndarray, max_regions: int = 4) -> list[dict[str, Any]]:
    """Locate rectangular high-contrast banner/signboard/logo candidate regions.

    Returns normalized bounding boxes ``[x1, y1, x2, y2]`` in ``[0, 1]`` sorted by score.
    Designed to run in < 10 ms on CPU without external model weights.
    """
    if np_img is None or np_img.ndim < 2:
        return []
    h, w = np_img.shape[:2]
    if h < 40 or w < 40:
        return []

    if cv2 is None:
        return []

    scale = min(1.0, 480.0 / float(max(w, h)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(np_img, (sw, sh), interpolation=cv2.INTER_AREA)

    if small.ndim == 3:
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
    else:
        gray = small
        sat = np.zeros_like(gray)

    # Combine edge magnitude and morphological closing to find signboard/banner rectangles
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 55, 155)
    kernel_w = max(9, sw // 26)
    kernel_h = max(3, sh // 64)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(sw * sh)
    candidates: list[dict[str, Any]] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        area_ratio = area / img_area
        if area_ratio < 0.015 or area_ratio > 0.65:
            continue
        aspect = bw / max(1.0, float(bh))
        # Shop banners are typically wide rectangles (1.2..10), logos can be near-square (0.7..1.5)
        if aspect < 0.65 or aspect > 11.0:
            continue

        roi_gray = gray[y : y + bh, x : x + bw]
        roi_edges = edges[y : y + bh, x : x + bw]
        roi_sat = sat[y : y + bh, x : x + bw]

        contrast = float(np.std(roi_gray)) / 64.0
        edge_density = float(np.mean(roi_edges > 0))
        color_pop = float(np.mean(roi_sat > 85))

        if contrast < 0.35 or edge_density < 0.025:
            continue

        # Shop banners/logos usually sit in upper 75% of a street-level camera frame
        cy_norm = (y + bh * 0.5) / float(sh)
        upper_bonus = 1.2 if cy_norm <= 0.68 else 0.85
        aspect_bonus = 1.15 if 1.4 <= aspect <= 7.5 else 0.95
        score = min(1.0, (0.42 * min(contrast, 1.5) + 0.38 * min(edge_density * 6.0, 1.2) + 0.20 * color_pop) * upper_bonus * aspect_bonus)

        # Pad slightly so Khmer subscripts/vowels above and below letters are not clipped
        pad_x = int(round(bw * 0.04))
        pad_y = int(round(bh * 0.08))
        nx1 = max(0.0, (x - pad_x) / float(sw))
        ny1 = max(0.0, (y - pad_y) / float(sh))
        nx2 = min(1.0, (x + bw + pad_x) / float(sw))
        ny2 = min(1.0, (y + bh + pad_y) / float(sh))

        candidates.append(
            {
                "box": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                "score": round(float(score), 3),
                "kind": "banner" if aspect >= 1.5 else "logo_or_sign",
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Simple non-maximum suppression so overlapping boxes do not duplicate
    kept: list[dict[str, Any]] = []
    for cand in candidates:
        bx1, by1, bx2, by2 = cand["box"]
        overlaps = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["box"]
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a1 = max(1e-6, (bx2 - bx1) * (by2 - by1))
            a2 = max(1e-6, (kx2 - kx1) * (ky2 - ky1))
            if inter / min(a1, a2) > 0.55:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
        if len(kept) >= max_regions:
            break

    return kept


def parse_scene_context(scene_context_raw: str | None) -> dict[str, Any]:
    """Safely parse optional JSON scene_context sent by the frontend."""
    if not scene_context_raw:
        return {}
    try:
        data = json.loads(scene_context_raw)
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def build_grounded_vlm_prompt(
    question: str,
    lang: str = "km",
    scene_context: dict[str, Any] | None = None,
    banner_regions: list[dict[str, Any]] | None = None,
    ocr_text: str = "",
    dataset_hints: list[dict[str, Any]] | None = None,
) -> str:
    """Build a concise, grounded prompt for Khmer/English scene Q&A and banner/logo reading.

    Combines live perception/route telemetry, raw Khmer OCR text, and retrieved KhmerST
    dataset lexicon hints so the LLM/VLM accurately reads Cambodian banners & logos.
    """
    ctx = scene_context or {}
    lang_norm = "km" if lang == "km" else "en"

    evidence_lines: list[str] = []
    objects = ctx.get("objects")
    if isinstance(objects, list) and objects:
        top_objs = []
        for obj in objects[:5]:
            if not isinstance(obj, dict):
                continue
            name = obj.get("name") or obj.get("label") or "object"
            dist = obj.get("dist_m")
            side = obj.get("side") or "ahead"
            if isinstance(dist, (int, float)):
                top_objs.append(f"{name} ({dist:.1f}m {side})")
            else:
                top_objs.append(f"{name} ({side})")
        if top_objs:
            evidence_lines.append("Live detector objects: " + ", ".join(top_objs))

    nav = ctx.get("nav")
    if isinstance(nav, dict) and nav.get("active"):
        dest = nav.get("destName") or "destination"
        rem = nav.get("remaining_m")
        inst = nav.get("instruction") or ""
        rem_str = f", {int(round(rem))}m remaining" if isinstance(rem, (int, float)) else ""
        evidence_lines.append(f"Active walking route: heading to {dest}{rem_str}. Next: {inst}")

    if banner_regions:
        evidence_lines.append(
            f"Candidate banner/signboard regions detected: {len(banner_regions)} "
            "(focus carefully on Khmer script, shop banners, brand logos, and signboards)."
        )

    clean_ocr = re.sub(r"\s+", " ", (ocr_text or "")).strip()[:220]
    if clean_ocr:
        evidence_lines.append(f'Raw Khmer/English OCR draft (may contain subscript errors): "{clean_ocr}"')

    if dataset_hints:
        hint_phrases = [str(h.get("text", "")).strip() for h in dataset_hints[:5] if isinstance(h, dict) and h.get("text")]
        if hint_phrases:
            evidence_lines.append(
                "Similar authentic Khmer street-sign phrases from KhmerST dataset lexicon (use only if visually confirmed in image): "
                + " | ".join(hint_phrases)
            )

    evidence_block = "\n".join(evidence_lines) if evidence_lines else "No extra sensor telemetry."
    lang_instr = (
        "Respond in natural, clear Khmer (ភាសាខ្មែរ). Include the brand name and corrected Khmer banner text if visible."
        if lang_norm == "km"
        else "Respond in clear, concise English. Include any visible Khmer banner text/translation and brand/logo name."
    )

    return (
        "You are an assistive walking guide for a visually impaired pedestrian in urban Cambodia.\n"
        "Use ONLY what is visible in the image and the live sensor/OCR evidence below. "
        "Correct noisy Khmer OCR subscripts using visual evidence from the image. "
        "If a banner or sign is too blurry to read, say so honestly instead of guessing.\n"
        f"{lang_instr}\n"
        "Return strict JSON with keys:\n"
        '  "answer": string (1-2 short spoken sentences answering the user),\n'
        '  "banners": array of objects {"brand": string, "text_km": string, "text_en": string, "category": string}\n'
        "Do not wrap the JSON in markdown fences.\n\n"
        f"Live sensor & Khmer OCR dataset evidence:\n{evidence_block}\n\n"
        f"User question: {question}"
    )


def parse_vlm_qa_response(raw_text: str, lang: str = "km") -> dict[str, Any]:
    """Parse structured JSON from Gemini Vision with graceful fallback to plain text."""
    text = (raw_text or "").strip()
    if not text:
        return {"answer": "", "banners": []}

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            answer = str(parsed.get("answer") or "").strip()
            raw_banners = parsed.get("banners")
            banners: list[dict[str, str]] = []
            if isinstance(raw_banners, list):
                for b in raw_banners[:5]:
                    if not isinstance(b, dict):
                        continue
                    banners.append(
                        {
                            "brand": str(b.get("brand") or "").strip(),
                            "text_km": str(b.get("text_km") or "").strip(),
                            "text_en": str(b.get("text_en") or "").strip(),
                            "category": str(b.get("category") or "sign").strip(),
                        }
                    )
            if answer:
                return {"answer": answer, "banners": banners}
    except (ValueError, TypeError):
        pass

    matched = match_khmer_banner_text(cleaned, lang=lang)
    return {
        "answer": cleaned,
        "banners": [
            {
                "brand": m["en"],
                "text_km": m["km"],
                "text_en": m["en"],
                "category": m["category"],
            }
            for m in matched["matches"][:3]
        ],
    }
