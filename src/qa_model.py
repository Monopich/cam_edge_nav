"""Trainable Grounded Bilingual (Khmer + English) Scene Q&A Model Utilities.

Replaces rule-based regex intent routing with a fine-tuned neural language model:
  - Arch 1: ``qwen-qlora`` -> Qwen2.5-1.5B-Instruct fine-tuned with LoRA / 4-bit QLoRA (PEFT)
  - Arch 2: ``mt5``        -> google/mt5-small (or mt5-base) fine-tuned Seq2Seq

Both architectures consume the exact same structured sensor evidence:
  [YOLO Detections + Depth] + [Trained KhmerCRNN OCR Output] + [Safe Route Context] + [User Question]
and generate grounded spoken-style answers in Khmer or English.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any

from src.khmer_ocr_dataset import normalize_khmer_text

KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

SYSTEM_PROMPT = (
    "You are an assistive walking guide for a visually impaired pedestrian in urban Cambodia. "
    "Answer concisely in 1-2 spoken sentences in the requested language (Khmer or English) "
    "using ONLY the provided obstacle detections, Khmer OCR text, and route context. "
    "If information is missing or blurry, state that honestly instead of guessing."
)


def format_grounded_qa_input(
    question: str,
    lang: str = "km",
    detections: list[dict[str, Any]] | None = None,
    ocr_text: str = "",
    route_context: dict[str, Any] | None = None,
) -> str:
    """Serialize live perception, trained OCR output, and route state into a model prompt."""
    lang_label = "Khmer (ភាសាខ្មែរ)" if lang == "km" else "English"

    det_parts: list[str] = []
    for d in (detections or [])[:6]:
        if not isinstance(d, dict):
            continue
        lbl = str(d.get("label") or d.get("name") or "obstacle").strip()
        dist = d.get("dist_m")
        side = str(d.get("side") or "ahead").strip()
        if isinstance(dist, (int, float)):
            det_parts.append(f"{lbl} ({dist:.1f}m, {side})")
        else:
            det_parts.append(f"{lbl} ({side})")
    det_str = "; ".join(det_parts) if det_parts else "none"

    ocr_str = normalize_khmer_text(ocr_text) or "none"

    rc = route_context or {}
    route_parts: list[str] = []
    if rc.get("dest"):
        route_parts.append(f"destination={rc['dest']}")
    if isinstance(rc.get("remaining_m"), (int, float)):
        route_parts.append(f"remaining={int(round(rc['remaining_m']))}m")
    if rc.get("next_turn"):
        route_parts.append(f"next_turn={rc['next_turn']}")
    if rc.get("rerouted"):
        reason = rc.get("reroute_reason") or "blocked sidewalk"
        route_parts.append(f"rerouted=yes ({reason})")
    route_str = "; ".join(route_parts) if route_parts else "no active route"

    return (
        f"Language: {lang_label}\n"
        f"Detections: {det_str}\n"
        f"Khmer OCR: {ocr_str}\n"
        f"Route: {route_str}\n"
        f"Question: {normalize_khmer_text(question)}"
    )


def format_chat_messages(example: dict[str, Any], include_answer: bool = True) -> list[dict[str, str]]:
    """Build standard chat messages list for Qwen2.5-1.5B-Instruct LoRA/QLoRA fine-tuning."""
    user_text = format_grounded_qa_input(
        question=example.get("question", ""),
        lang=example.get("lang", "km"),
        detections=example.get("detections"),
        ocr_text=example.get("ocr_text", ""),
        route_context=example.get("route_context"),
    )
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    if include_answer:
        msgs.append({"role": "assistant", "content": normalize_khmer_text(example.get("answer", ""))})
    return msgs


def _lcs_length(a: str, b: str) -> int:
    """Character-level Longest Common Subsequence length (works for spaceless Khmer)."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0]
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(curr[j - 1] if curr[j - 1] >= prev[j] else prev[j])
        prev = curr
    return prev[-1]


def compute_char_rouge_l(prediction: str, reference: str) -> float:
    """Compute character-level ROUGE-L F1 (suitable for both Khmer and English)."""
    p = re.sub(r"\s+", "", normalize_khmer_text(prediction))
    r = re.sub(r"\s+", "", normalize_khmer_text(reference))
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    lcs = _lcs_length(p, r)
    prec = lcs / float(len(p))
    rec = lcs / float(len(r))
    if prec + rec == 0.0:
        return 0.0
    return round(2.0 * prec * rec / (prec + rec), 4)


def check_response_language(text: str, expected_lang: str) -> bool:
    """Verify whether the generated answer matches the requested language (km vs en)."""
    norm = normalize_khmer_text(text)
    if not norm:
        return False
    km_chars = len(KHMER_CHAR_RE.findall(norm))
    en_chars = len(LATIN_CHAR_RE.findall(norm))
    if expected_lang == "km":
        return km_chars >= max(3, int(en_chars * 0.4))
    return en_chars >= max(3, km_chars)


def evaluate_qa_predictions(
    predictions: list[str],
    references: list[str],
    langs: list[str],
) -> dict[str, Any]:
    """Compute thesis Q&A evaluation metrics: Char ROUGE-L, Exact Match %, Language Accuracy %."""
    if not references:
        return {
            "samples": 0,
            "mean_char_rouge_l": None,
            "exact_match_pct": 0.0,
            "language_accuracy_pct": 0.0,
        }
    rouge_scores: list[float] = []
    exact = 0
    lang_ok = 0
    for pred, ref, lang in zip(predictions, references, langs):
        p = normalize_khmer_text(pred)
        r = normalize_khmer_text(ref)
        rouge_scores.append(compute_char_rouge_l(p, r))
        if p == r:
            exact += 1
        if check_response_language(p, lang):
            lang_ok += 1
    n = len(references)
    return {
        "samples": n,
        "mean_char_rouge_l": round(sum(rouge_scores) / n, 4),
        "exact_match_pct": round(100.0 * exact / n, 2),
        "language_accuracy_pct": round(100.0 * lang_ok / n, 2),
    }


def load_qa_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("question") and row.get("answer"):
            records.append(row)
    return records


def save_qa_jsonl(records: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_starter_qa_dataset(num_examples: int = 360, seed: int = 42) -> list[dict[str, Any]]:
    """Generate a balanced bilingual Cambodia assistive-navigation Q&A starter dataset.

    Covers 5 core thesis scenarios in both Khmer and English:
      1) Path blockage & safety checks
      2) Closest obstacle & distance reporting
      3) Khmer/English shop banner reading (grounded in OCR text)
      4) Active route progress & dynamic reroute explanation
      5) Honest abstention when sign/path evidence is blurry or unavailable

    Replace or augment with human-annotated Phnom Penh field Q&A pairs for final thesis evaluation.
    """
    rng = random.Random(seed)

    hazards = [
        ("motorbike", "ម៉ូតូចត", "parked motorbike"),
        ("street_obstruction", "រទេះលក់ដូរ", "street vendor cart"),
        ("pothole", "ជង្ហុកផ្លូវ", "pothole"),
        ("open_drain", "លូបើកគម្រប", "open drain"),
        ("pedestrian", "អ្នកថ្មើរជើង", "pedestrian"),
        ("vehicle", "រថយន្ត", "vehicle"),
    ]
    sides = [
        ("ahead", "ខាងមុខ", "directly ahead"),
        ("left", "ខាងឆ្វេង", "on your left"),
        ("right", "ខាងស្តាំ", "on your right"),
    ]
    banners = [
        ("ធនាគារ អេប៊ីអេ ABA", "ធនាគារ ABA", "ABA Bank"),
        ("ធនាគារ អេស៊ីលីដា ACLEDA", "ធនាគារ អេស៊ីលីដា (ACLEDA)", "ACLEDA Bank"),
        ("កាហ្វេប្រោន Brown Coffee", "ហាងកាហ្វេប្រោន (Brown Coffee)", "Brown Coffee"),
        ("កាហ្វេ អាម៉ាហ្សូន Café Amazon", "ហាងកាហ្វេ អាម៉ាហ្សូន (Café Amazon)", "Café Amazon"),
        ("ឱសថស្ថាន Pharmacy", "ឱសថស្ថាន", "Pharmacy"),
        ("សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ RUPP", "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ (RUPP)", "Royal University of Phnom Penh (RUPP)"),
        ("មន្ទីរពេទ្យ Hospital", "មន្ទីរពេទ្យ", "Hospital"),
        ("ហាង 7-Eleven", "ហាង 7-Eleven", "7-Eleven convenience store"),
        ("ផ្សារធំថ្មី Central Market", "ផ្សារធំថ្មី (Central Market)", "Central Market"),
        ("ច្រកចេញ EXIT", "ស្លាកច្រកចេញ (EXIT)", "EXIT sign"),
    ]
    destinations = [
        ("RUPP", "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ"),
        ("Central Market", "ផ្សារធំថ្មី"),
        ("IFL", "វិទ្យាស្ថានភាសាបរទេស"),
        ("Brown Coffee", "កាហ្វេប្រោន"),
        ("ACLEDA Bank", "ធនាគារ អេស៊ីលីដា"),
    ]
    turns = [
        ("turn left in 30m", "បត់ឆ្វេងក្នុងចម្ងាយ ៣០ ម៉ែត្រ"),
        ("turn right in 45m", "បត់ស្តាំក្នុងចម្ងាយ ៤៥ ម៉ែត្រ"),
        ("continue straight 80m", "ដើរត្រង់ទៅមុខ ៨០ ម៉ែត្រ"),
    ]

    records: list[dict[str, Any]] = []
    for i in range(num_examples):
        lang = "km" if i % 2 == 0 else "en"
        scenario = i % 5
        hz_en_key, hz_km, hz_en = rng.choice(hazards)
        side_key, side_km, side_en = rng.choice(sides)
        dist = round(rng.uniform(0.9, 4.5), 1)
        dest_en, dest_km = rng.choice(destinations)
        rem_m = rng.randint(60, 1800)
        turn_en, turn_km = rng.choice(turns)
        ocr_raw, brand_km, brand_en = rng.choice(banners)

        if scenario == 0:
            # Blocked vs clear visible path
            blocked = rng.random() < 0.65
            if blocked:
                dets = [{"label": hz_en_key, "dist_m": dist, "side": side_key}]
                if lang == "km":
                    q = rng.choice(["តើផ្លូវខាងមុខស្ទះទេ?", "តើអាចដើរទៅមុខបានទេ?", "ផ្លូវនេះសុវត្ថិភាពទេ?"])
                    a = f"ផ្លូវខាងមុខមានឧបសគ្គ៖ មាន{hz_km}នៅ{side_km} ចម្ងាយប្រហែល {dist} ម៉ែត្រ។ សូមប្រយ័ត្ន និងជៀសវាង។"
                else:
                    q = rng.choice(["Is the path ahead blocked?", "Can I walk forward safely?", "Any hazards ahead?"])
                    a = f"Caution: a {hz_en} is detected {side_en} about {dist} meters away. Move carefully around it."
            else:
                dets = []
                if lang == "km":
                    q = rng.choice(["តើផ្លូវខាងមុខស្រឡះទេ?", "តើអាចដើរទៅមុខបានទេ?"])
                    a = "មិនឃើញឧបសគ្គជិតៗក្នុងកាមេរ៉ាពេលនេះទេ ប៉ុន្តែសូមបន្តប្រយ័ត្នចំពោះផ្លូវខាងមុខបន្តទៀត។"
                else:
                    q = rng.choice(["Is the path ahead clear?", "Is it safe to walk forward?"])
                    a = "No close obstacles are visible in the current camera view, though conditions farther ahead are not yet observed."
            records.append({
                "id": f"qa_{i:04d}",
                "scenario": "path_safety",
                "lang": lang,
                "question": q,
                "detections": dets,
                "ocr_text": "",
                "route_context": {"dest": dest_km if lang == "km" else dest_en, "remaining_m": rem_m},
                "answer": a,
            })

        elif scenario == 1:
            # Obstacle description
            dets = [{"label": hz_en_key, "dist_m": dist, "side": side_key}]
            if lang == "km":
                q = rng.choice(["តើមានអ្វីនៅខាងមុខខ្ញុំ?", "ប្រាប់ពីឧបសគ្គជុំវិញខ្ញុំ។"])
                a = f"នៅ{side_km} ចម្ងាយ {dist} ម៉ែត្រ មាន{hz_km}។"
            else:
                q = rng.choice(["What is in front of me?", "Describe nearby obstacles."])
                a = f"There is a {hz_en} {side_en} at about {dist} meters."
            records.append({
                "id": f"qa_{i:04d}",
                "scenario": "obstacle_qa",
                "lang": lang,
                "question": q,
                "detections": dets,
                "ocr_text": "",
                "route_context": {},
                "answer": a,
            })

        elif scenario == 2:
            # Khmer/English banner reading grounded in trained OCR text
            if lang == "km":
                q = rng.choice(["អានបដាខាងមុខ។", "តើហាងខាងមុខឈ្មោះអ្វី?", "ស្លាកនោះសរសេរថាអ្វី?"])
                a = f"បដាខាងមុខគឺ {brand_km}។ អក្សរលើស្លាក៖ «{ocr_raw}»។"
            else:
                q = rng.choice(["Read that banner.", "What shop is in front of me?", "What does the sign say?"])
                a = f"The banner reads {brand_en} (sign text: \"{ocr_raw}\")."
            records.append({
                "id": f"qa_{i:04d}",
                "scenario": "banner_reading",
                "lang": lang,
                "question": q,
                "detections": [],
                "ocr_text": ocr_raw,
                "route_context": {},
                "answer": a,
            })

        elif scenario == 3:
            # Route status & dynamic rerouting explanation
            rerouted = rng.random() < 0.55
            rc: dict[str, Any] = {
                "dest": dest_km if lang == "km" else dest_en,
                "remaining_m": rem_m,
                "next_turn": turn_km if lang == "km" else turn_en,
                "rerouted": rerouted,
                "reroute_reason": f"{hz_km}បិទផ្លូវដើរ" if lang == "km" else f"{hz_en} blocking sidewalk",
            }
            if rerouted:
                if lang == "km":
                    q = rng.choice(["ហេតុអ្វីបានជាប្តូរផ្លូវ?", "តើនៅសល់ប៉ុន្មានម៉ែត្រទៀត?"])
                    a = f"ប្រព័ន្ធបានប្តូរផ្លូវថ្មីដោយសារមាន{hz_km}បិទផ្លូវដើរ។ នៅសល់ {rem_m} ម៉ែត្រទៀតដល់ {dest_km} ហើយបន្ទាប់មក{turn_km}។"
                else:
                    q = rng.choice(["Why did we take another route?", "Why did the route change?"])
                    a = f"The route changed to avoid a {hz_en} blocking the sidewalk. You have {rem_m} meters left to {dest_en}; next, {turn_en}."
            else:
                if lang == "km":
                    q = rng.choice(["តើនៅសល់ប៉ុន្មានម៉ែត្រទៀត?", "ផ្លូវបត់បន្ទាប់ទៅណា?"])
                    a = f"នៅសល់ប្រហែល {rem_m} ម៉ែត្រទៀតដល់ {dest_km}។ បន្ទាប់មក{turn_km}។"
                else:
                    q = rng.choice(["How far is left?", "What is the next turn?"])
                    a = f"You have about {rem_m} meters remaining to {dest_en}. Next, {turn_en}."
            records.append({
                "id": f"qa_{i:04d}",
                "scenario": "route_explanation",
                "lang": lang,
                "question": q,
                "detections": [],
                "ocr_text": "",
                "route_context": rc,
                "answer": a,
            })

        else:
            # Honest abstention when OCR is empty / blurry
            if lang == "km":
                q = rng.choice(["អានបដានោះឱ្យខ្ញុំបន្តិច។", "តើហាងនៅខាងស្តាំឈ្មោះអ្វី?"])
                a = "សុំទោស មិនឃើញអក្សរច្បាស់លើបដាទេ។ សូមងាកកាមេរ៉ាឱ្យជិត ឬឱ្យចំស្លាកបន្តិច។"
            else:
                q = rng.choice(["Read that sign for me.", "What is the name of the shop?"])
                a = "I cannot read any clear sign text from the current view. Please point the camera closer to the banner."
            records.append({
                "id": f"qa_{i:04d}",
                "scenario": "abstention",
                "lang": lang,
                "question": q,
                "detections": [],
                "ocr_text": "",
                "route_context": {},
                "answer": a,
            })

    return records


class GroundedQAPredictor:
    """Inference wrapper for a fine-tuned Qwen2.5-1.5B LoRA or mT5 Q&A model."""

    def __init__(self, model_dir: Path, arch: str = "auto", device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        meta_path = self.model_dir / "qa_model_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.arch = meta.get("arch", "mt5") if arch == "auto" else arch
        base_model = meta.get("base_model", str(self.model_dir))

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        if self.arch == "qwen-qlora":
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.model = PeftModel.from_pretrained(base, str(self.model_dir))
            if self.device != "cuda":
                self.model.to(self.device)
        else:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()

    def answer(
        self,
        question: str,
        lang: str = "km",
        detections: list[dict[str, Any]] | None = None,
        ocr_text: str = "",
        route_context: dict[str, Any] | None = None,
        max_new_tokens: int = 96,
    ) -> str:
        import torch

        if self.arch == "qwen-qlora":
            msgs = format_chat_messages(
                {
                    "question": question,
                    "lang": lang,
                    "detections": detections,
                    "ocr_text": ocr_text,
                    "route_context": route_context,
                },
                include_answer=False,
            )
            prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = out_ids[0][inputs["input_ids"].shape[1] :]
            return normalize_khmer_text(self.tokenizer.decode(gen, skip_special_tokens=True))

        inp = format_grounded_qa_input(
            question=question,
            lang=lang,
            detections=detections,
            ocr_text=ocr_text,
            route_context=route_context,
        )
        inputs = self.tokenizer(inp, return_tensors="pt", truncation=True, max_length=384).to(self.device)
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=2)
        return normalize_khmer_text(self.tokenizer.decode(out_ids[0], skip_special_tokens=True))
