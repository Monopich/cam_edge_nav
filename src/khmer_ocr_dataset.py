"""Khmer OCR Dataset (KhmerST) Loader, Lexicon RAG, and CER Evaluation Utilities.

Supports:
  1) Loading real Cambodian scene-text OCR datasets:
       - Hugging Face: ``SoyVitou/KhmerST-Dataset-OCR-Cropped`` (KhmerST benchmark)
       - Local folder: ``labels.csv`` or ``labels.jsonl`` + images
  2) Building a compact Khmer street-banner lexicon (``data/khmer_ocr_lexicon.json``)
     that grounds the LLM/VLM with authentic Cambodian shop, bank, road, and sign phrases.
  3) Fuzzy Khmer character n-gram + edit-distance retrieval to help an LLM correct
     noisy Khmer OCR subscripts/vowels without hallucinating.
  4) Standard Khmer Character Error Rate (CER) metrics for thesis evaluation.
"""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEXICON_PATH = ROOT / "data" / "khmer_ocr_lexicon.json"
DEFAULT_HF_DATASET = "SoyVitou/KhmerST-Dataset-OCR-Cropped"

KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")

# Built-in KhmerST-aligned starter phrases so lexicon grounding works offline immediately
BUILTIN_KHMER_LEXICON: tuple[str, ...] = (
    "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ",
    "វិទ្យាស្ថានភាសាបរទេស",
    "វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា",
    "ធនាគារ អេស៊ីលីដា",
    "ធនាគារ អេប៊ីអេ",
    "ធនាគារ វីង",
    "ធនាគារ កាណាឌីយ៉ា",
    "ធនាគារ ស្ថាបនា",
    "ធនាគារ ជីប ម៉ុង",
    "កាហ្វេប្រោន",
    "កាហ្វេ អាម៉ាហ្សូន",
    "ធូប កាហ្វេ",
    "ហាងកាហ្វេ",
    "ឱសថស្ថាន",
    "មន្ទីរពេទ្យ",
    "គ្លីនិក",
    "ភោជនីយដ្ឋាន",
    "អាហារដ្ឋាន",
    "ផ្សារទំនើប",
    "ផ្សារធំថ្មី",
    "សណ្ឋាគារ",
    "ផ្ទះសំណាក់",
    "សាលារៀន",
    "ប៉ុស្តិ៍នគរបាល",
    "ស្ថានីយ៍ប្រេងឥន្ធនៈ",
    "ច្រកចេញ",
    "ច្រកចូល",
    "ជណ្តើរយន្ត",
    "ជណ្តើរ",
    "ហាមចូល",
    "ប្រយ័ត្នគ្រោះថ្នាក់",
    "ឈប់",
    "ជាន់ទី១",
    "ជាន់ទី២",
    "ជាន់ទី៣",
    "ហាងលក់ទូរស័ព្ទ",
    "ហាងកាត់សក់",
    "ហាងបោកអ៊ុត",
    "ម៉ាត ២៤ម៉ោង",
    "វេរលុយ",
)


_KHMER_ABOVE_VOWELS = "\u17b7\u17b8\u17b9\u17ba"
_KHMER_RE_U_BEFORE_ABOVE_S1 = re.compile(rf"([កខចឆដឋណតថផសហឡអ])\u17bb([{_KHMER_ABOVE_VOWELS}])")
_KHMER_RE_U_BEFORE_ABOVE_S2 = re.compile(rf"([ងញនមយរលវប])\u17bb([{_KHMER_ABOVE_VOWELS}])")
_KHMER_RE_VOWEL_BEFORE_SHIFTER = re.compile(r"([\u17b6-\u17c5])([\u17c9\u17ca])")


def normalize_khmer_text(text: str) -> str:
    """Normalize Unicode NFC, canonicalize Khmer visual-equivalent sequences, and clean whitespace."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", str(text))
    # Strip invisible zero-width formatting characters
    norm = (
        norm.replace("\u200b", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\ufeff", "")
    )
    # Canonicalize split Khmer vowels into standard single codepoints
    norm = norm.replace("\u17c1\u17b8", "\u17be")  # េ + ី -> ើ
    norm = norm.replace("\u17c1\u17b6", "\u17c4")  # េ + ា -> ោ
    # Fix reversed sign/vowel pairs (canonical order: vowel before ំ/ះ, shifter before vowel)
    norm = norm.replace("\u17c6\u17b6", "\u17b6\u17c6")
    norm = norm.replace("\u17c6\u17bb", "\u17bb\u17c6")
    norm = norm.replace("\u17c7\u17bb", "\u17bb\u17c7")
    norm = norm.replace("\u17c7\u17c1", "\u17c1\u17c7")
    norm = _KHMER_RE_VOWEL_BEFORE_SHIFTER.sub(r"\2\1", norm)
    # Canonicalize visually identical ុ + above-vowel (e.g. អុី -> អ៊ី, បុី -> ប៉ី)
    norm = _KHMER_RE_U_BEFORE_ABOVE_S1.sub("\\1\u17ca\\2", norm)
    norm = _KHMER_RE_U_BEFORE_ABOVE_S2.sub("\\1\u17c9\\2", norm)
    return re.sub(r"\s+", " ", norm).strip()


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(prediction: str, reference: str) -> float:
    """Compute Character Error Rate (CER) on normalized Khmer/English text."""
    pred = normalize_khmer_text(prediction)
    ref = normalize_khmer_text(reference)
    if not ref:
        return 0.0 if not pred else 1.0
    dist = levenshtein_distance(pred, ref)
    return round(dist / float(len(ref)), 4)


def _char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def build_lexicon_from_labels(
    labels: list[str],
    source_name: str = DEFAULT_HF_DATASET,
    max_entries: int = 2500,
) -> dict[str, Any]:
    """Build a deduplicated, frequency-ranked Khmer OCR lexicon dictionary."""
    counts: Counter[str] = Counter()
    for raw in labels:
        cleaned = normalize_khmer_text(raw)
        if len(cleaned) < 2 or len(cleaned) > 80:
            continue
        counts[cleaned] += 1

    # Always include built-in urban Cambodia storefront phrases as a floor
    for phrase in BUILTIN_KHMER_LEXICON:
        norm = normalize_khmer_text(phrase)
        if norm and norm not in counts:
            counts[norm] = 1

    ranked = [
        {"text": text, "count": int(cnt), "has_khmer": bool(KHMER_CHAR_RE.search(text))}
        for text, cnt in counts.most_common(max_entries)
    ]
    return {
        "source": source_name,
        "total_labels_indexed": int(sum(counts.values())),
        "unique_phrases": len(ranked),
        "entries": ranked,
    }


def save_lexicon(lexicon: dict[str, Any], path: Path = DEFAULT_LEXICON_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lexicon, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_lexicon(path: Path = DEFAULT_LEXICON_PATH) -> dict[str, Any]:
    """Load saved KhmerST lexicon, or return the built-in offline starter lexicon."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except Exception:
            pass
    return build_lexicon_from_labels([], source_name="builtin_cambodia_starter")


def retrieve_similar_khmer_phrases(
    query_text: str,
    lexicon: dict[str, Any] | None = None,
    top_k: int = 5,
    min_score: float = 0.25,
) -> list[dict[str, Any]]:
    """Retrieve closest Khmer street-text phrases from the OCR dataset lexicon.

    Uses a fast character-bigram Jaccard + normalized Levenshtein similarity score
    so noisy Khmer OCR outputs (missing subscripts/vowels) still match authentic phrases.
    """
    q = normalize_khmer_text(query_text)
    if len(q) < 2:
        return []

    lex = lexicon if lexicon is not None else load_lexicon()
    entries = lex.get("entries") or []
    q_bi = _char_bigrams(q)
    q_compact = re.sub(r"\s+", "", q)

    scored: list[dict[str, Any]] = []
    for item in entries:
        phrase = normalize_khmer_text(item.get("text", "") if isinstance(item, dict) else str(item))
        if len(phrase) < 2:
            continue
        p_compact = re.sub(r"\s+", "", phrase)
        if q_compact in p_compact or p_compact in q_compact:
            score = 0.92 if q_compact != p_compact else 1.0
        else:
            p_bi = _char_bigrams(phrase)
            inter = len(q_bi & p_bi)
            union = len(q_bi | p_bi)
            jaccard = (inter / float(union)) if union else 0.0
            if jaccard < 0.12:
                continue
            max_len = max(len(q_compact), len(p_compact), 1)
            edit_sim = 1.0 - (levenshtein_distance(q_compact, p_compact) / float(max_len))
            score = 0.55 * edit_sim + 0.45 * jaccard

        if score >= min_score:
            scored.append({"text": phrase, "score": round(float(score), 3)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def load_local_ocr_records(dataset_dir: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load (image_path, label) pairs from a local directory with labels.csv or labels.jsonl."""
    records: list[dict[str, Any]] = []
    jsonl_path = dataset_dir / "labels.jsonl"
    csv_path = dataset_dir / "labels.csv"

    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            label = normalize_khmer_text(row.get("label") or row.get("text") or "")
            img_rel = row.get("image") or row.get("filename") or ""
            img_path = (dataset_dir / img_rel) if img_rel else None
            if label:
                records.append({"image_path": str(img_path) if img_path else "", "label": label})
                if limit and len(records) >= limit:
                    break
    elif csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                label = normalize_khmer_text(row.get("label") or row.get("text") or "")
                img_rel = row.get("image") or row.get("filename") or ""
                img_path = (dataset_dir / img_rel) if img_rel else None
                if label:
                    records.append({"image_path": str(img_path) if img_path else "", "label": label})
                    if limit and len(records) >= limit:
                        break
    return records
