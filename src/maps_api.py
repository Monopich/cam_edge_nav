"""Place search and walking routes: Google Maps Platform when GOOGLE_MAPS_API_KEY is set,
OpenStreetMap (Nominatim + OSRM foot routing) otherwise or when Google fails.

Google APIs used (enable both in Google Cloud Console):
  - Places API (New): Text Search, biased to a 3 km circle around the walker
  - Routes API: computeRoutes with travelMode WALK
The key is only read on the server and sent in a header, never to the browser or in a URL.
"""
from __future__ import annotations

import logging
import math
import os
import re

import httpx

from .navigation import haversine_m, normalize_google_route, normalize_osrm_route, straight_line_route

log = logging.getLogger("edge-nav.maps")
TIMEOUT_S = 8.0
UA = {"User-Agent": "cambodia-edge-nav/0.1 (assistive navigation research prototype)"}
GOOGLE_PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
GOOGLE_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_FOOT_URLS = (
    "https://routing.openstreetmap.de/routed-foot/route/v1/driving",
    "https://router.project-osrm.org/route/v1/foot",
)
OSRM_FOOT_URL = OSRM_FOOT_URLS[0]


def google_key() -> str:
    return os.getenv("GOOGLE_MAPS_API_KEY", "").strip()


def provider() -> str:
    return "google" if google_key() else "openstreetmap"


def _short(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            msg = exc.response.json().get("error", {}).get("message", "")
        except Exception:
            msg = ""
        return f"HTTP {exc.response.status_code} {msg}"[:160]
    return f"{type(exc).__name__}: {exc}"[:160]


# -------------------------------------------- Khmer spoken query normalizer ----

_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")
_ZW_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_KHMER_INTER_SPACE_RE = re.compile(r"(?<=[\u1780-\u17FF])\s+(?=[\u1780-\u17FF])")

# Spoken Khmer & English carrier prefixes commonly uttered before the actual destination name
_PREFIX_PATTERNS = [
    r"^(?:សូម\s*ជួយ|សូម|ជួយ)\s*",
    r"^(?:ខ្ញុំ\s*ចង់|ចង់)\s*",
    r"^(?:នាំ\s*ផ្លូវ\s*ខ្ញុំ|នាំ\s*ផ្លូវ|នាំ\s*ខ្ញុំ|បង្ហាញ\s*ផ្លូវ|ប្រាប់\s*ផ្លូវ|នាំ)\s*",
    r"^(?:ស្វែង\s*រក\s*ទី\s*តាំង|ស្វែង\s*រក\s*កន្លែង|ស្វែង\s*រក|រក\s*ទី\s*តាំង|រក\s*កន្លែង|រក\s*មើល|រក)\s*",
    r"^(?:ធ្វើ\s*ដំណើរ|ដើរ\s*ទៅ\s*កាន់|ដើរ\s*ទៅ|ជិះ\s*ទៅ|ឆ្ពោះ\s*ទៅ|ទៅ\s*កាន់|ទៅ\s*ឯ|ទៅ\s*លេង|ទៅ)\s*",
    r"^(?:please|can you|could you)\s+",
    r"^(?:i want to go to|take me to|navigate to|guide me to|directions to|walk to|go to|search for|find)\s+",
]

_SUFFIX_PATTERNS = [
    r"\s*(?:នៅ\s*ជិត\s*ខ្ញុំ|ជិត\s*ខ្ញុំ|នៅ\s*ជិត\s*នេះ|ជិត\s*នេះ|នៅ\s*ក្បែរ\s*នេះ|ក្បែរ\s*នេះ|ដែល\s*ជិត\s*ជាង\s*គេ)$",
    r"\s*(?:ផង\s*ណា|ផង\s*បាទ|ផង\s*ចាស|ផង|បន្តិច\s*មើល|បន្តិច|ណា)$",
    r"\s+(?:near me|nearby|close by|please)$",
]

# Colloquial Cambodian Khmer place names, universities, markets, hospitals, brands & generic POI categories
# Keys are space-collapsed Khmer strings so they match regardless of STT word spacing.
KHMER_PLACE_ALIASES: dict[str, list[str]] = {
    # Universities & Schools (Phnom Penh / RUPP area)
    "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "សាលាភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "ភូមិន្ទភ្នំពេញ": ["Royal University of Phnom Penh", "RUPP"],
    "សាលាភូមិន្ទ": ["Royal University of Phnom Penh"],
    "អាយូភីភី": ["Royal University of Phnom Penh", "RUPP"],
    "អាយយូភីភី": ["Royal University of Phnom Penh", "RUPP"],
    "អរយូភីភី": ["Royal University of Phnom Penh", "RUPP"],
    "អាយូភី": ["Royal University of Phnom Penh", "RUPP"],
    "បណ្ណាល័យហ៊ុនសែន": ["Hun Sen Library"],
    "វិទ្យាស្ថានភាសាបរទេស": ["Institute of Foreign Languages", "IFL"],
    "សាលាអាយអេហ្វអិល": ["Institute of Foreign Languages", "IFL"],
    "អាយអេហ្វអិល": ["Institute of Foreign Languages", "IFL"],
    "អាយអេសអិល": ["Institute of Foreign Languages", "IFL"],
    "អាយអែហ្វអិល": ["Institute of Foreign Languages", "IFL"],
    "វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា": ["Institute of Technology of Cambodia"],
    "សាលាតិចណូ": ["Institute of Technology of Cambodia"],
    "តិចណូ": ["Institute of Technology of Cambodia"],
    "អាយធីស៊ី": ["Institute of Technology of Cambodia", "ITC"],
    "ស៊ីអេឌីធី": ["Cambodia Academy of Digital Technology", "CADT"],
    "អេយូភីភី": ["American University of Phnom Penh", "AUPP"],
    "សាកលវិទ្យាល័យវិទ្យាសាស្ត្រសុខាភិបាល": ["University of Health Sciences"],
    "សាលាពេទ្យ": ["University of Health Sciences"],
    "សាកលវិទ្យាល័យជាតិគ្រប់គ្រង": ["National University of Management"],
    "សាកលវិទ្យាល័យភូមិន្ទនីតិសាស្ត្រនិងវិទ្យាសាស្ត្រសេដ្ឋកិច្ច": ["Royal University of Law and Economics"],
    "សាកលវិទ្យាល័យន័រតុន": ["Norton University"],
    "ប៊ែលធី": ["BELTEI"],
    # Markets & Shopping Malls
    "ផ្សារធំថ្មី": ["Central Market", "Phsar Thmei"],
    "ផ្សារថ្មី": ["Central Market", "Phsar Thmei"],
    "ផ្សារទួលទំពូង": ["Tuol Tom Poung Market", "Russian Market"],
    "ផ្សាររុស្ស៊ី": ["Russian Market", "Tuol Tom Poung Market"],
    "ផ្សារអូរឫស្សី": ["Orussey Market"],
    "ផ្សារអូរឬស្សី": ["Orussey Market"],
    "ផ្សារកណ្តាល": ["Phsar Kandal"],
    "ផ្សារកណ្ដាល": ["Phsar Kandal"],
    "ផ្សារចាស់": ["Old Market", "Phsar Chas"],
    "ផ្សារបឹងកេងកង": ["Boeung Keng Kang Market"],
    "ផ្សារទឹកថ្លា": ["Teuk Thla Market"],
    "ផ្សារដេប៉ូ": ["Depo Market"],
    "ផ្សារអូឡាំពិក": ["Olympic Market"],
    "ផ្សារដើមគរ": ["Doeum Kor Market"],
    "ផ្សារដើមគ": ["Doeum Kor Market"],
    "ផ្សារសំណង់១២": ["Samnang 12 Market"],
    "ផ្សារសំណង់12": ["Samnang 12 Market"],
    "ផ្សារទំនើបអ៊ីអន": ["Aeon Mall"],
    "ផ្សារអ៊ីអន": ["Aeon Mall"],
    "អ៊ីអន": ["Aeon Mall"],
    "ធីខេអាវេញូ": ["TK Avenue"],
    "ធីខេ": ["TK Avenue"],
    "ម៉ាក្រូ": ["Makro"],
    "ជីបម៉ុង": ["Chip Mong"],
    "ផ្សារឡាក់គី": ["Lucky Supermarket"],
    "ឡាក់គី": ["Lucky Supermarket"],
    # Landmarks & Pagodas
    "វត្តភ្នំ": ["Wat Phnom"],
    "វិមានឯករាជ្យ": ["Independence Monument"],
    "ព្រះបរមរាជវាំង": ["Royal Palace"],
    "វាំង": ["Royal Palace"],
    "សារមន្ទីរជាតិ": ["National Museum of Cambodia"],
    "សារមន្ទីរទួលស្លែង": ["Tuol Sleng Genocide Museum"],
    "គុកទួលស្លែង": ["Tuol Sleng Genocide Museum"],
    "កោះពេជ្រ": ["Koh Pich"],
    "កោះនរា": ["Koh Norea"],
    "វត្តលង្កា": ["Wat Langka"],
    "វត្តឧណ្ណាលោម": ["Wat Ounalom"],
    "វត្តបទុម": ["Wat Botum"],
    "វត្តសន្សំកុសល": ["Wat Sansam Kosal"],
    # Hospitals
    "មន្ទីរពេទ្យកាល់ម៉ែត": ["Calmette Hospital"],
    "ពេទ្យកាល់ម៉ែត": ["Calmette Hospital"],
    "កាល់ម៉ែត": ["Calmette Hospital"],
    "មន្ទីរពេទ្យមិត្តភាពខ្មែរសូវៀត": ["Khmer-Soviet Friendship Hospital"],
    "ពេទ្យរុស្ស៊ី": ["Khmer-Soviet Friendship Hospital"],
    "មន្ទីរពេទ្យព្រះកុសុមៈ": ["Preah Kossamak Hospital"],
    "ពេទ្យលោកសង្ឃ": ["Preah Kossamak Hospital"],
    "មន្ទីរពេទ្យកុមារជាតិ": ["National Pediatric Hospital"],
    "ពេទ្យកុមារជាតិ": ["National Pediatric Hospital"],
    "មន្ទីរពេទ្យគន្ធបុប្ផា": ["Kantha Bopha Hospital"],
    "គន្ធបុប្ផា": ["Kantha Bopha Hospital"],
    "ពេទ្យអង្គឌួង": ["Preah Ang Duong Hospital"],
    # Popular Cafes, Convenience Stores & Banks
    "កាហ្វេប្រោន": ["Brown Coffee"],
    "ប្រោន": ["Brown Coffee"],
    "កាហ្វេអាម៉ាហ្សូន": ["Amazon", "Café Amazon"],
    "អាម៉ាហ្សូន": ["Amazon", "Café Amazon"],
    "ធូបកាហ្វេ": ["Tube Coffee"],
    "ស្តាបាក់": ["Starbucks"],
    "សេវេនអ៊ីឡេវេន": ["7-Eleven"],
    "សេវេន": ["7-Eleven"],
    "សឺខលខេ": ["Circle K"],
    "ធនាគារអេប៊ីអេ": ["ABA Bank"],
    "អេប៊ីអេ": ["ABA Bank"],
    "ធនាគារអេស៊ីលីដា": ["ACLEDA Bank"],
    "អេស៊ីលីដា": ["ACLEDA Bank"],
    "ធនាគារកាណាឌីយ៉ា": ["Canadia Bank"],
    "កាណាឌីយ៉ា": ["Canadia Bank"],
    "វីង": ["Wing"],
    # Generic Nearby POI Categories (mapped to OSM Nominatim category keywords)
    "ហាងកាហ្វេ": ["cafe", "coffee"],
    "កាហ្វេ": ["cafe", "coffee"],
    "ភោជនីយដ្ឋាន": ["restaurant"],
    "អាហារដ្ឋាន": ["restaurant"],
    "ហាងបាយ": ["restaurant"],
    "កន្លែងញ៉ាំបាយ": ["restaurant"],
    "មន្ទីរពេទ្យ": ["hospital", "clinic"],
    "ពេទ្យ": ["hospital", "clinic"],
    "គ្លីនិក": ["clinic", "hospital"],
    "ឱសថស្ថាន": ["pharmacy"],
    "ហ្វាម៉ាស៊ី": ["pharmacy"],
    "កន្លែងលក់ថ្នាំ": ["pharmacy"],
    "ហាងថ្នាំ": ["pharmacy"],
    "ធនាគារ": ["bank"],
    "អេធីអឹម": ["atm"],
    "ទូដកលុយ": ["atm"],
    "មីនីម៉ាត": ["convenience", "supermarket"],
    "ម៉ាត": ["convenience", "supermarket"],
    "ផ្សារទំនើប": ["supermarket", "mall"],
    "ផ្សារ": ["marketplace", "market"],
    "សាលារៀន": ["school"],
    "សាកលវិទ្យាល័យ": ["university"],
    "វត្ត": ["Wat", "pagoda"],
    "បន្ទប់ទឹក": ["toilets"],
    "បង្គន់": ["toilets"],
    "ចំណតឡានក្រុង": ["bus stop"],
    "សណ្ឋាគារ": ["hotel"],
    "ផ្ទះសំណាក់": ["guesthouse"],
    "ការ៉ាស់សាំង": ["fuel"],
    "ស្ថានីយ៍ប្រេងឥន្ធនៈ": ["fuel"],
}

# Spoken English acronyms, phonetic STT mishearings ("are you pp", "I F L"), & popular Phnom Penh English names.
# Keys are lowercase alphanumeric strings with spaces/punctuation stripped.
ENGLISH_PLACE_ALIASES: dict[str, tuple[str, list[str]]] = {
    # Canonical display name + ordered search queries for Google/OSM
    "rupp": ("RUPP", ["Royal University of Phnom Penh", "RUPP"]),
    "areyoupp": ("RUPP", ["Royal University of Phnom Penh", "RUPP"]),
    "areyoupeepee": ("RUPP", ["Royal University of Phnom Penh", "RUPP"]),
    "rupeepee": ("RUPP", ["Royal University of Phnom Penh", "RUPP"]),
    "royaluniversityofphnompenh": ("Royal University of Phnom Penh", ["Royal University of Phnom Penh", "RUPP"]),
    "ifl": ("IFL", ["Institute of Foreign Languages", "IFL"]),
    "ifell": ("IFL", ["Institute of Foreign Languages", "IFL"]),
    "eyeefel": ("IFL", ["Institute of Foreign Languages", "IFL"]),
    "ifel": ("IFL", ["Institute of Foreign Languages", "IFL"]),
    "instituteofforeignlanguages": ("Institute of Foreign Languages", ["Institute of Foreign Languages", "IFL"]),
    "itc": ("ITC", ["Institute of Technology of Cambodia", "ITC"]),
    "techno": ("ITC (Techno)", ["Institute of Technology of Cambodia", "ITC"]),
    "tekno": ("ITC (Techno)", ["Institute of Technology of Cambodia", "ITC"]),
    "salatechno": ("ITC (Techno)", ["Institute of Technology of Cambodia", "ITC"]),
    "uhs": ("UHS", ["University of Health Sciences"]),
    "num": ("NUM", ["National University of Management"]),
    "rule": ("RULE", ["Royal University of Law and Economics"]),
    "cadt": ("CADT", ["Cambodia Academy of Digital Technology", "CADT"]),
    "aupp": ("AUPP", ["American University of Phnom Penh", "AUPP"]),
    "norton": ("Norton University", ["Norton University"]),
    "nortonuniversity": ("Norton University", ["Norton University"]),
    "beltei": ("BELTEI", ["BELTEI"]),
    "paragon": ("Paragon University", ["Paragon International University"]),
    "hunsenlibrary": ("Hun Sen Library", ["Hun Sen Library"]),
    # Malls, Markets & Districts
    "centralmarket": ("Central Market", ["Central Market", "Phsar Thmei"]),
    "phsarthmei": ("Phsar Thmei", ["Central Market", "Phsar Thmei"]),
    "russianmarket": ("Russian Market", ["Russian Market", "Tuol Tom Poung Market"]),
    "tuoltompoung": ("Tuol Tom Poung Market", ["Tuol Tom Poung Market", "Russian Market"]),
    "orusseymarket": ("Orussey Market", ["Orussey Market"]),
    "orussey": ("Orussey Market", ["Orussey Market"]),
    "olympicmarket": ("Olympic Market", ["Olympic Market"]),
    "aeon": ("Aeon Mall", ["Aeon Mall"]),
    "aeonmall": ("Aeon Mall", ["Aeon Mall"]),
    "tk": ("TK Avenue", ["TK Avenue"]),
    "tkavenue": ("TK Avenue", ["TK Avenue"]),
    "bkk": ("Boeung Keng Kang", ["Boeung Keng Kang Market"]),
    "makro": ("Makro", ["Makro"]),
    "chipmong": ("Chip Mong", ["Chip Mong"]),
    "luckysupermarket": ("Lucky Supermarket", ["Lucky Supermarket"]),
    # Landmarks, Hospitals, Banks & Cafes
    "watphnom": ("Wat Phnom", ["Wat Phnom"]),
    "independencemonument": ("Independence Monument", ["Independence Monument"]),
    "royalpalace": ("Royal Palace", ["Royal Palace"]),
    "nationalmuseum": ("National Museum", ["National Museum of Cambodia"]),
    "tuolsleng": ("Tuol Sleng Museum", ["Tuol Sleng Genocide Museum"]),
    "s21": ("Tuol Sleng (S21)", ["Tuol Sleng Genocide Museum"]),
    "kohpich": ("Koh Pich", ["Koh Pich"]),
    "calmette": ("Calmette Hospital", ["Calmette Hospital"]),
    "calmettehospital": ("Calmette Hospital", ["Calmette Hospital"]),
    "browncoffee": ("Brown Coffee", ["Brown Coffee"]),
    "cafeamazon": ("Café Amazon", ["Café Amazon", "Amazon"]),
    "amazoncoffee": ("Café Amazon", ["Café Amazon", "Amazon"]),
    "tubecoffee": ("Tube Coffee", ["Tube Coffee"]),
    "starbucks": ("Starbucks", ["Starbucks"]),
    "7eleven": ("7-Eleven", ["7-Eleven"]),
    "seveneleven": ("7-Eleven", ["7-Eleven"]),
    "circlek": ("Circle K", ["Circle K"]),
    "aba": ("ABA Bank", ["ABA Bank"]),
    "ababank": ("ABA Bank", ["ABA Bank"]),
    "acleda": ("ACLEDA Bank", ["ACLEDA Bank"]),
    "acledabank": ("ACLEDA Bank", ["ACLEDA Bank"]),
    "canadia": ("Canadia Bank", ["Canadia Bank"]),
    "canadiabank": ("Canadia Bank", ["Canadia Bank"]),
    "wing": ("Wing", ["Wing"]),
}

_EN_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SPACED_ACRONYM_RE = re.compile(r"\b(?:[A-Za-z]\.?\s+){1,5}[A-Za-z]\.?\b")
_EN_VOICE_CMD_RE = re.compile(
    r"^(?:yes|yeah|yep|ok|okay|sure|go|no|nope|next|stop|cancel|repeat|again)$",
    re.IGNORECASE,
)
_KM_VOICE_CMD_RE = re.compile(
    r"^(?:បាទ|បាត|បា|ចាស|ចា៎ស|ចា|យល់ព្រម|អូខេ|ទៅ|តោះ|ត្រូវហើយ|ទេ|អត់ទេ|អត់|ឈប់|បោះបង់|ម្តងទៀត|ម្ដងទៀត)$"
)
_KM_STRONG_VOCAB_RE = re.compile(
    r"(?:សូម|នាំផ្លូវ|បង្ហាញផ្លូវ|ស្វែងរក|ដើរទៅ|ផ្សារ|សាលា|សាកលវិទ្យាល័យ|វិទ្យាស្ថាន|វត្ត|មន្ទីរពេទ្យ|ពេទ្យ|ធនាគារ|ហាង|កាហ្វេ|បណ្ណាល័យ|បន្ទប់ទឹក|ចំណត|វិមាន|ព្រះបរមរាជវាំង)"
)


def normalize_english_key(text: str) -> str:
    """Lowercase alphanumeric key ('R. U. P. P.' -> 'rupp', 'I F L' -> 'ifl')."""
    return _EN_ALNUM_RE.sub("", (text or "").lower())


def _collapse_spaced_acronyms(text: str) -> str:
    """Collapse letter-by-letter STT transcriptions like 'R U P P' or 'I. F. L.' into 'RUPP' / 'IFL'."""
    def _join(m: re.Match[str]) -> str:
        letters = re.sub(r"[^A-Za-z]", "", m.group(0))
        return letters.upper() if 2 <= len(letters) <= 6 else m.group(0)

    return _SPACED_ACRONYM_RE.sub(_join, text)


def collapse_khmer_spaces(text: str) -> str:
    """Remove STT-inserted spaces between Khmer script characters while keeping Latin/number spaces."""
    return _KHMER_INTER_SPACE_RE.sub("", text).strip()


def clean_spoken_place_query(raw: str) -> str:
    """Extract the destination name from a natural spoken Khmer or English utterance."""
    s = _ZW_RE.sub("", raw or "").strip()
    s = s.strip("។៕?!.,;:\"'“”‘’()[] ")
    s = re.sub(r"\s+", " ", s)
    if not s:
        return ""

    cur = s
    for _ in range(4):
        changed = False
        for pat in _PREFIX_PATTERNS:
            nxt = re.sub(pat, "", cur, flags=re.IGNORECASE).strip()
            if nxt and nxt != cur:
                cur = nxt
                changed = True
        if not changed:
            break

    for pat in _SUFFIX_PATTERNS:
        nxt = re.sub(pat, "", cur, flags=re.IGNORECASE).strip()
        if len(nxt) >= 2 and nxt != cur:
            cur = nxt

    cur = _collapse_spaced_acronyms(cur or s)
    en_key = normalize_english_key(cur)
    if en_key in ENGLISH_PLACE_ALIASES and not _KHMER_CHAR_RE.search(cur):
        return ENGLISH_PLACE_ALIASES[en_key][0]
    return cur


def choose_best_bilingual_transcript(
    km_text: str,
    km_conf: float,
    en_text: str,
    en_conf: float,
    preferred_lang: str = "km",
) -> dict[str, str]:
    """Arbitrate parallel Khmer (`km-KH`) and English (`en-US`) STT hypotheses so users can speak
    either Khmer ('ផ្សារធំថ្មី') or English ('RUPP', 'IFL', 'Central Market', 'yes') seamlessly."""
    km_t = (km_text or "").strip()
    en_t = (en_text or "").strip()

    if not km_t and not en_t:
        return {"text": "", "alt_text": "", "cleaned": "", "detected_lang": preferred_lang}
    if not en_t:
        return {
            "text": km_t,
            "alt_text": "",
            "cleaned": clean_spoken_place_query(km_t),
            "detected_lang": "km",
        }
    if not km_t:
        return {
            "text": en_t,
            "alt_text": "",
            "cleaned": clean_spoken_place_query(en_t),
            "detected_lang": "en",
        }

    km_clean = clean_spoken_place_query(km_t)
    km_collapsed = collapse_khmer_spaces(km_clean)
    en_clean = clean_spoken_place_query(en_t)
    en_key = normalize_english_key(en_clean)

    km_exact_alias = km_collapsed in KHMER_PLACE_ALIASES
    km_has_strong_vocab = bool(_KM_STRONG_VOCAB_RE.search(collapse_khmer_spaces(km_t)))
    km_is_cmd = bool(_KM_VOICE_CMD_RE.match(km_collapsed))

    en_exact_alias = en_key in ENGLISH_PLACE_ALIASES
    en_is_cmd = bool(_EN_VOICE_CMD_RE.match(en_t.strip(".,!? ")))

    pick_en = False
    if preferred_lang == "en":
        pick_en = not (km_exact_alias and km_conf > en_conf + 0.10)
    else:
        # UI is in Khmer mode, but user may speak an English acronym/place ('RUPP', 'IFL', 'ABA') or 'yes'/'no'
        if en_exact_alias and (not km_exact_alias or en_conf > km_conf + 0.03):
            pick_en = True
        elif en_is_cmd and not km_is_cmd:
            pick_en = True
        elif not km_exact_alias and not km_has_strong_vocab and not km_is_cmd:
            # Neither exact Khmer landmark nor common Khmer navigation words matched:
            # compare acoustic confidence (English wins on clean Latin pronunciations)
            if en_conf >= km_conf - 0.02 and len(en_key) >= 2:
                pick_en = True

    if pick_en:
        winner, runner_up, det_lang = en_t, km_t, "en"
    else:
        winner, runner_up, det_lang = km_t, en_t, "km"

    return {
        "text": winner,
        "alt_text": runner_up if runner_up.lower() != winner.lower() else "",
        "cleaned": clean_spoken_place_query(winner),
        "detected_lang": det_lang,
    }


def expand_khmer_place_queries(
    raw_query: str,
    translated_en: str | None = None,
    alt_query: str | None = None,
) -> list[str]:
    """Build ordered search query variants across Khmer aliases, English acronyms ('RUPP', 'IFL'), & translations."""
    cleaned = clean_spoken_place_query(raw_query)
    if not cleaned and not alt_query:
        return []

    collapsed = collapse_khmer_spaces(cleaned)
    en_key = normalize_english_key(cleaned)
    variants: list[str] = []

    def _add(q: str) -> None:
        q = (q or "").strip()
        if q and q.lower() not in {v.lower() for v in variants}:
            variants.append(q)

    # 1) Exact English acronym / Phnom Penh English alias ('RUPP' -> 'Royal University of Phnom Penh', 'IFL' -> ...)
    if en_key in ENGLISH_PLACE_ALIASES:
        for alias in ENGLISH_PLACE_ALIASES[en_key][1]:
            _add(alias)

    # 2) Exact Khmer alias / POI category expansion (highest reliability on OpenStreetMap Cambodia)
    if collapsed in KHMER_PLACE_ALIASES:
        for alias in KHMER_PLACE_ALIASES[collapsed]:
            _add(alias)

    # 3) Mixed Khmer + English utterance (e.g. "ទៅ IFL", "នាំផ្លូវទៅ RUPP"): extract embedded Latin token!
    latin_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\s\.\-]{0,30}[A-Za-z0-9]", collapsed)
    for tok in latin_tokens:
        t_clean = _collapse_spaced_acronyms(tok.strip())
        t_key = normalize_english_key(t_clean)
        if t_key in ENGLISH_PLACE_ALIASES:
            for alias in ENGLISH_PLACE_ALIASES[t_key][1]:
                _add(alias)
        elif len(t_clean) >= 2:
            _add(t_clean)

    # 4) Space-collapsed Khmer script or cleaned English query
    _add(collapsed)
    if cleaned != collapsed:
        _add(cleaned)

    # 5) Partial landmark alias match if user included extra words (e.g., "អ៊ីអន សែនសុខ", "កាហ្វេប្រោន ទួលគោក")
    if collapsed not in KHMER_PLACE_ALIASES and _KHMER_CHAR_RE.search(collapsed):
        for k_key, aliases in sorted(KHMER_PLACE_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if len(k_key) >= 4 and k_key in collapsed:
                _add(aliases[0])
                break

    # 6) Secondary STT hypothesis (e.g., parallel en-US or km-KH alt transcript)
    if alt_query:
        alt_clean = clean_spoken_place_query(alt_query)
        alt_en_key = normalize_english_key(alt_clean)
        alt_km_col = collapse_khmer_spaces(alt_clean)
        if alt_en_key in ENGLISH_PLACE_ALIASES:
            for alias in ENGLISH_PLACE_ALIASES[alt_en_key][1]:
                _add(alias)
        if alt_km_col in KHMER_PLACE_ALIASES:
            for alias in KHMER_PLACE_ALIASES[alt_km_col]:
                _add(alias)
        if alt_clean:
            _add(alt_clean)

    # 7) Automatic Khmer -> English translation fallback (catches English-only OSM buildings like "Hun Sen Library")
    if translated_en:
        _add(clean_spoken_place_query(translated_en))

    return variants


def _translate_km_to_en(text: str) -> str | None:
    """Best-effort Khmer -> English place-name translation so English-tagged OSM buildings still match."""
    if not _KHMER_CHAR_RE.search(text or ""):
        return None
    try:
        r = httpx.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "km", "tl": "en", "dt": "t", "q": text},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=2.5,
        )
        r.raise_for_status()
        data = r.json()
        segs = data[0] if isinstance(data, list) and data else []
        out = "".join(seg[0] for seg in segs if isinstance(seg, list) and seg and seg[0]).strip()
        return out or None
    except Exception:
        return None


# ------------------------------------------------------------- place search ----

def search_places(
    query: str,
    lat: float,
    lon: float,
    radius_m: float,
    lang: str = "km",
    alt_query: str | None = None,
) -> tuple[list[dict], str, str | None]:
    """-> (places [{name, address, lat, lon, place_id, source}], provider used, error note or None)."""
    err = None
    cleaned = clean_spoken_place_query(query) or query
    variants = expand_khmer_place_queries(query, alt_query=alt_query)
    if google_key():
        try:
            primary_q = variants[0] if variants else cleaned
            res = _google_search(primary_q, lat, lon, radius_m, lang)
            if not res:
                for alt in variants[1:3]:
                    if alt.lower() != primary_q.lower():
                        res = _google_search(alt, lat, lon, radius_m, lang)
                        if res:
                            break
            return res, "google", None
        except Exception as exc:
            err = f"Google Places failed ({_short(exc)}); used OpenStreetMap"
            log.warning(err)
    return _osm_search(query, lat, lon, radius_m, lang, alt_query=alt_query), "openstreetmap", err


def _google_search(query: str, lat: float, lon: float, radius_m: float, lang: str) -> list[dict]:
    r = httpx.post(
        GOOGLE_PLACES_URL,
        timeout=TIMEOUT_S,
        headers={
            "X-Goog-Api-Key": google_key(),
            "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.location",
        },
        json={
            "textQuery": query,
            "languageCode": "km" if lang == "km" else "en",
            "maxResultCount": 10,
            "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lon}, "radius": float(radius_m)}},
        },
    )
    r.raise_for_status()
    out = []
    for p in r.json().get("places", []):
        loc = p.get("location") or {}
        if "latitude" not in loc:
            continue
        out.append({
            "name": (p.get("displayName") or {}).get("text") or query,
            "address": p.get("formattedAddress", ""),
            "lat": loc["latitude"],
            "lon": loc["longitude"],
            "place_id": p.get("id", ""),
            "source": "google",
        })
    return out


def _nominatim_query(q: str, lat: float, lon: float, radius_m: float, lang: str, bounded: bool = True) -> list[dict]:
    box_r = radius_m * 1.25 if bounded else max(radius_m, 25000.0)
    dlat = box_r / 111320.0
    dlon = box_r / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    params: dict[str, str | int] = {
        "q": q,
        "format": "jsonv2",
        "limit": 10,
        "viewbox": f"{lon - dlon},{lat + dlat},{lon + dlon},{lat - dlat}",
        "accept-language": "km,en" if lang == "km" else "en",
    }
    if bounded:
        params["bounded"] = 1
    else:
        params["countrycodes"] = "kh"

    r = httpx.get(NOMINATIM_URL, timeout=TIMEOUT_S, headers=UA, params=params)
    r.raise_for_status()
    out = []
    for it in r.json():
        out.append({
            "name": it.get("name") or it.get("display_name", q).split(",")[0],
            "address": it.get("display_name", ""),
            "lat": float(it["lat"]),
            "lon": float(it["lon"]),
            "place_id": f"osm:{it.get('osm_type', '')}{it.get('osm_id', '')}",
            "source": "openstreetmap",
        })
    return out


def _osm_search(
    query: str,
    lat: float,
    lon: float,
    radius_m: float,
    lang: str,
    alt_query: str | None = None,
) -> list[dict]:
    has_khmer = bool(_KHMER_CHAR_RE.search(query or ""))
    variants = expand_khmer_place_queries(query, alt_query=alt_query)

    merged: list[dict] = []
    seen_ids: set[str] = set()

    def _merge(items: list[dict]) -> int:
        added_within = 0
        for it in items:
            pid = it["place_id"]
            if pid in seen_ids:
                continue
            if any(haversine_m(it["lat"], it["lon"], m["lat"], m["lon"]) < 18.0 and it["name"] == m["name"] for m in merged):
                continue
            seen_ids.add(pid)
            merged.append(it)
            if haversine_m(lat, lon, it["lat"], it["lon"]) <= radius_m:
                added_within += 1
        return added_within

    # 1) Try local bounded search across primary Khmer + alias variants
    for v in variants[:3]:
        _merge(_nominatim_query(v, lat, lon, radius_m, lang, bounded=True))
        if any(haversine_m(lat, lon, m["lat"], m["lon"]) <= radius_m for m in merged):
            break

    # 2) If still no local <= 3 km match for a Khmer query, auto-translate Khmer -> English and search locally!
    translated_en: str | None = None
    if not any(haversine_m(lat, lon, m["lat"], m["lon"]) <= radius_m for m in merged) and has_khmer:
        translated_en = _translate_km_to_en(collapse_khmer_spaces(query)) or _translate_km_to_en(query)
        if translated_en and translated_en.lower() not in {v.lower() for v in variants}:
            _merge(_nominatim_query(translated_en, lat, lon, radius_m, lang, bounded=True))
            variants.append(translated_en)

    # 3) If still completely empty, run one Cambodia-wide check so we can report "found X, but > 3 km away"
    if not merged and variants:
        best_wide_q = translated_en or variants[0]
        _merge(_nominatim_query(best_wide_q, lat, lon, radius_m, lang, bounded=False))

    merged.sort(key=lambda c: haversine_m(lat, lon, c["lat"], c["lon"]))
    return merged


# ----------------------------------------------------------- walking routes ----

def walking_route(o_lat: float, o_lon: float, d_lat: float, d_lon: float, lang: str = "km") -> tuple[dict, str, str | None]:
    """-> (normalized route, provider used, error note or None). Never raises: the last fallback is
    straight-line guidance toward the destination."""
    err = None
    if google_key():
        try:
            return _google_route(o_lat, o_lon, d_lat, d_lon, lang), "google", None
        except Exception as exc:
            err = f"Google Routes failed ({_short(exc)}); used OpenStreetMap"
            log.warning(err)
    try:
        return _osrm_route(o_lat, o_lon, d_lat, d_lon), "openstreetmap", err
    except Exception as exc:
        note = f"OSM routing failed ({_short(exc)}); straight-line guidance"
        log.warning(note)
        return straight_line_route(o_lat, o_lon, d_lat, d_lon), "straight_line", f"{err}; {note}" if err else note


def _google_route(o_lat: float, o_lon: float, d_lat: float, d_lon: float, lang: str) -> dict:
    r = httpx.post(
        GOOGLE_ROUTES_URL,
        timeout=TIMEOUT_S,
        headers={
            "X-Goog-Api-Key": google_key(),
            "X-Goog-FieldMask": ("routes.distanceMeters,routes.duration,routes.polyline.encodedPolyline,"
                                 "routes.legs.steps.distanceMeters,routes.legs.steps.startLocation,"
                                 "routes.legs.steps.navigationInstruction"),
        },
        json={
            "origin": {"location": {"latLng": {"latitude": o_lat, "longitude": o_lon}}},
            "destination": {"location": {"latLng": {"latitude": d_lat, "longitude": d_lon}}},
            "travelMode": "WALK",
            "languageCode": "km" if lang == "km" else "en",
            "units": "METRIC",
        },
    )
    r.raise_for_status()
    return normalize_google_route(r.json())


def _osrm_route(o_lat: float, o_lon: float, d_lat: float, d_lon: float) -> dict:
    last_exc: Exception | None = None
    for base_url in OSRM_FOOT_URLS:
        try:
            r = httpx.get(
                f"{base_url}/{o_lon},{o_lat};{d_lon},{d_lat}",
                timeout=TIMEOUT_S,
                headers=UA,
                params={"overview": "full", "geometries": "geojson", "steps": "true"},
            )
            r.raise_for_status()
            return normalize_osrm_route(r.json())
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc
