"""Tiered Tactile + Stereo Ear-Tap + Concise Khmer Micro-Cue / Full-Sentence Guidance.

Supports two spoken styles to prevent audio fatigue while walking:
  - style='short' (Default Micro-Cue, ~1 second):
      e.g. 'សសរ គេចស្តាំ។' ('Pillar, escape right'), 'ឈប់! លូ គេចឆ្វេង។', 'ផ្លូវស្ទះ ប្តូរផ្លូវ។'
  - style='full' (Full Descriptive Sentence):
      e.g. 'ប្រយ័ត្ន! មានសសរខាងមុខ ចម្ងាយ 2 ម៉ែត្រ សូមគេចទៅស្តាំ។'
And respects feedback_mode == 'tap_only' (silent voice, gentle directional ear-taps for
non-threatening pedestrians) and feedback_mode == 'crowd_notice' (one-time crowd announcement).
"""
from __future__ import annotations

DIR_KM = {"left": "ឆ្វេង", "right": "ស្តាំ"}
SHORT_NAMES_KM = {
    "pedestrian": "មនុស្ស",
    "motorbike": "ម៉ូតូ",
    "vehicle": "រថយន្ត",
    "street_obstruction": "ឧបសគ្គ",
    "pothole": "ជង្ហុក",
    "open_drain": "លូ",
    "pillar_pole": "សសរ",
    "wall_obstacle": "ជញ្ជាំង",
}


def build_guidance_cue(step_result: dict, lang: str = "km", style: str = "short") -> dict:
    """Convert EdgePerceptionEngine.step() output into audio-tap, haptic, and Khmer/English TTS commands."""
    action = step_result["action"]
    escape_side = step_result.get("escape_side")
    hazard = step_result.get("primary_hazard")
    speak_now = bool(step_result.get("speak_now"))
    feedback_mode = step_result.get("feedback_mode", "voice" if speak_now else "none")

    if feedback_mode == "crowd_notice":
        tts_km = "មនុស្សច្រើន ដើរយឺតៗតាមសញ្ញាត្រចៀក។" if style == "short" else "ផ្លូវមានមនុស្សដើរច្រើន សូមដើរយឺតៗតាមសញ្ញាត្រចៀក។"
        tts_en = "Crowded path, follow ear taps."
        return {
            "ear_tap": {"ear": escape_side or "both", "rate_hz": 1.8, "freq_hz": 900},
            "haptic": {"intensity": "light", "pattern_ms": [80]},
            "escape_side": escape_side,
            "feedback_mode": feedback_mode,
            "tts": tts_km if lang == "km" else tts_en,
            "tts_km": tts_km,
            "tts_en": tts_en,
        }

    if action == "continue":
        return {
            "ear_tap": {"ear": "none", "rate_hz": 0.0, "freq_hz": 0},
            "haptic": {"intensity": "none", "pattern_ms": []},
            "escape_side": None,
            "feedback_mode": "none",
            "tts": "",
            "tts_km": "",
            "tts_en": "",
        }

    is_gentle_tap = feedback_mode == "tap_only"
    if action == "bear_left":
        ear_tap = {"ear": "left", "rate_hz": 2.0 if is_gentle_tap else 3.2, "freq_hz": 1150 if is_gentle_tap else 1400}
        haptic = {"intensity": "light" if is_gentle_tap else "medium", "pattern_ms": [70] if is_gentle_tap else [90]}
    elif action == "bear_right":
        ear_tap = {"ear": "right", "rate_hz": 2.0 if is_gentle_tap else 3.2, "freq_hz": 1150 if is_gentle_tap else 1400}
        haptic = {"intensity": "light" if is_gentle_tap else "medium", "pattern_ms": [70] if is_gentle_tap else [90, 60, 90]}
    elif action == "slow":
        ear_tap = {"ear": "both", "rate_hz": 1.5, "freq_hz": 700}
        haptic = {"intensity": "light", "pattern_ms": [120]}
    elif action == "stop":
        ear_tap = {"ear": escape_side or "both", "rate_hz": 5.5, "freq_hz": 320}
        haptic = {"intensity": "urgent", "pattern_ms": [200, 80, 200]}
    else:  # reroute
        ear_tap = {"ear": "both", "rate_hz": 4.0, "freq_hz": 520}
        haptic = {"intensity": "urgent", "pattern_ms": [180, 90, 180, 90, 320]}

    if not speak_now or is_gentle_tap:
        tts_km, tts_en = "", ""
    elif style == "short":
        tts_km = format_short_cue_km(action, hazard, escape_side)
        tts_en = format_short_cue_en(action, hazard, escape_side)
    else:
        tts_km = format_spoken_alert_km(action, hazard, escape_side)
        tts_en = format_spoken_alert_en(action, hazard, escape_side)

    return {
        "ear_tap": ear_tap,
        "haptic": haptic,
        "escape_side": escape_side,
        "feedback_mode": feedback_mode,
        "tts": tts_km if lang == "km" else tts_en,
        "tts_km": tts_km,
        "tts_en": tts_en,
    }


def format_short_cue_km(action: str, hazard: dict | None, escape_side: str | None = None) -> str:
    """Ultra-concise ~1s Khmer micro-cue to eliminate voice annoyance while walking."""
    if action == "continue":
        return ""
    if action == "reroute" and not hazard:
        return "ផ្លូវស្ទះ សូមប្តូរផ្លូវ។"

    lbl = (hazard or {}).get("label", "")
    short_km = SHORT_NAMES_KM.get(lbl, (hazard or {}).get("name_km", "ឧបសគ្គ"))
    dir_km = DIR_KM.get(escape_side or "")

    if action == "reroute":
        return f"ឈប់! {short_km}បាំងផ្លូវ ប្តូរផ្លូវ។"
    if action == "stop":
        return f"ឈប់! {short_km} គេច{dir_km}។" if dir_km else f"ឈប់! មាន{short_km}។"
    if action == "bear_left":
        return f"{short_km} គេចឆ្វេង។"
    if action == "bear_right":
        return f"{short_km} គេចស្តាំ។"
    return f"ប្រយ័ត្ន {short_km}។"


def format_short_cue_en(action: str, hazard: dict | None, escape_side: str | None = None) -> str:
    if action == "continue":
        return ""
    if action == "reroute" and not hazard:
        return "Path blocked, reroute."
    name = (hazard or {}).get("name", "obstacle").capitalize()
    if action == "reroute":
        return f"Stop! {name}, reroute."
    if action == "stop":
        return f"Stop! {name}, escape {escape_side}." if escape_side else f"Stop! {name}."
    if action in ("bear_left", "bear_right"):
        side = "left" if action == "bear_left" else "right"
        return f"{name}, escape {side}."
    return f"Caution, {name}."


def format_spoken_alert_km(action: str, hazard: dict | None, escape_side: str | None = None) -> str:
    """Full Cambodian Khmer spoken sentence."""
    if action == "continue":
        return ""
    if action == "reroute" and not hazard:
        return "ផ្លូវខាងមុខស្ទះខ្លាំង សូមប្តូរផ្លូវផ្សេង។"

    name_km = (hazard or {}).get("name_km", "ឧបសគ្គ")
    dist = (hazard or {}).get("dist_m")
    dir_km = DIR_KM.get(escape_side or "")

    if action == "reroute":
        return f"ឈប់! មាន{name_km}បាំងផ្លូវខាងមុខទាំងសងខាង សូមប្តូរផ្លូវផ្សេង។"
    if action == "stop":
        if dir_km:
            return f"ឈប់សិន! មាន{name_km}នៅជិតខាងមុខ សូមគេចទៅ{dir_km}។"
        return f"ឈប់! មាន{name_km}នៅជិតខាងមុខ។"

    dist_phrase = f" ចម្ងាយ {max(1, round(dist))} ម៉ែត្រ" if dist is not None else ""
    if action == "bear_left":
        return f"ប្រយ័ត្ន! មាន{name_km}ខាងមុខ{dist_phrase} សូមគេចទៅឆ្វេង។"
    if action == "bear_right":
        return f"ប្រយ័ត្ន! មាន{name_km}ខាងមុខ{dist_phrase} សូមគេចទៅស្តាំ។"
    if dir_km:
        return f"ប្រយ័ត្ន! មាន{name_km}ខាងមុខ{dist_phrase} សូមគេចទៅ{dir_km}។"
    return f"ប្រយ័ត្ន! មាន{name_km}ខាងមុខ{dist_phrase}។"


def format_spoken_alert_en(action: str, hazard: dict | None, escape_side: str | None = None) -> str:
    if action == "continue":
        return ""
    if action == "reroute" and not hazard:
        return "Sidewalk blocked ahead. Rerouting to a passable path."

    name = (hazard or {}).get("name", "obstacle")
    article = "An" if name[:1].lower() in "aeiou" else "A"
    dist = (hazard or {}).get("dist_m")
    where = (
        "close in front of you"
        if dist is not None and dist <= 1.2
        else f"ahead, {max(1, round(dist))} meters"
        if dist is not None
        else "ahead"
    )

    if action == "reroute":
        return f"Stop. {article} {name} blocks both sides. Rerouting."
    if action == "stop":
        if escape_side in ("left", "right"):
            return f"Stop. {article} {name} {where}. Escape {escape_side}."
        return f"Stop. {article} {name} {where}."
    if action in ("bear_left", "bear_right"):
        direction = "left" if action == "bear_left" else "right"
        return f"{article} {name} {where}. Escape {direction}."
    return f"Caution. {article} {name} {where}."


format_spoken_alert = format_spoken_alert_en
