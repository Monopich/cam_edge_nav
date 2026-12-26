"""Spoken-destination walking navigation (<= 3 km) with Khmer turn-by-turn guidance.

Pure logic, no network calls, so it can be unit-tested offline:
  - geometry (haversine, bearing), Google encoded-polyline decode/encode
  - route normalization from the Google Routes API or OSRM foot routing into one format
  - Navigator: turns each GPS fix into short Khmer/English instructions, steering ear-taps,
    off-route detection (-> reroute) and arrival.
"""
from __future__ import annotations

import math
import time

EARTH_R = 6371000.0
MAX_RADIUS_M = 3000.0      # Thesis scope: destinations within 3 km straight-line of the walker
ARRIVE_M = 10.0            # Phone GPS is ~5-10 m in the open; closer than this counts as arrived
PRE_TURN_M = 30.0          # ~25 s of cane walking at 1.2 m/s: time to prepare for the turn
NOW_TURN_M = 9.0           # Close enough to say "turn now"
OFF_ROUTE_M = 25.0         # Sidewalk width + GPS error away from the route line
WEAK_GPS_M = 30.0          # Accuracy worse than this (laptop Wi-Fi fixes): don't judge off-route
LOOKAHEAD_M = 15.0         # Steer toward the route point this far ahead
REASSURE_S = 60.0          # Speak at least once a minute so silence never means "lost"
WALK_MPS = 1.0             # Conservative cane-user pace (~0.9-1.2 m/s) for ETA
ON_COURSE_DEG = 25.0       # Heading error threshold to enter steering ear-taps
EXIT_COURSE_DEG = 14.0     # Hysteresis threshold to stop steering taps once aligned
UTURN_LOCK_DEG = 125.0     # Lock turn direction near +-180 deg so left/right never flips while turning around

TURN_KM = {
    "left": "បត់ឆ្វេង",
    "right": "បត់ស្តាំ",
    "slight_left": "បត់ឆ្វេងបន្តិច",
    "slight_right": "បត់ស្តាំបន្តិច",
    "sharp_left": "បត់ឆ្វេងខ្លាំង",
    "sharp_right": "បត់ស្តាំខ្លាំង",
    "uturn": "ត្រឡប់ក្រោយ",
    "roundabout": "ចូលរង្វង់មូល",
    "straight": "ដើរត្រង់",
}
TURN_EN = {
    "left": "turn left",
    "right": "turn right",
    "slight_left": "bear left",
    "slight_right": "bear right",
    "sharp_left": "turn sharp left",
    "sharp_right": "turn sharp right",
    "uturn": "make a U-turn",
    "roundabout": "enter the roundabout",
    "straight": "go straight",
}
SKIP_TYPES = {"straight", "depart", "arrive"}   # Not announced as turns


# ---------------------------------------------------------------- geometry ----

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(h)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angle_diff(a: float, b: float) -> float:
    """Signed smallest angle from heading a to heading b (+ = b is to the right)."""
    return ((b - a + 540.0) % 360.0) - 180.0


def decode_polyline(encoded: str, precision: int = 5) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    idx, lat, lon, factor = 0, 0, 0, 10 ** precision
    while idx < len(encoded):
        for coord in (0, 1):
            shift, result = 0, 0
            while True:
                b = ord(encoded[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if coord == 0:
                lat += delta
            else:
                lon += delta
        pts.append((lat / factor, lon / factor))
    return pts


def encode_polyline(points: list[tuple[float, float]], precision: int = 5) -> str:
    out: list[str] = []
    prev_lat, prev_lon, factor = 0, 0, 10 ** precision
    for lat, lon in points:
        ilat, ilon = round(lat * factor), round(lon * factor)
        for delta in (ilat - prev_lat, ilon - prev_lon):
            v = ~(delta << 1) if delta < 0 else delta << 1
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        prev_lat, prev_lon = ilat, ilon
    return "".join(out)


# ------------------------------------------------------------------ words ----

def dist_words(meters: float, lang: str = "km") -> str:
    m = max(0.0, float(meters))
    if m >= 1000:
        km = f"{m / 1000:.1f}".rstrip("0").rstrip(".")
        return f"{km} គីឡូម៉ែត្រ" if lang == "km" else f"{km} kilometers"
    n = int(round(m / 10) * 10) if m >= 100 else int(round(m / 5) * 5) if m >= 20 else max(1, int(round(m)))
    return f"{n} ម៉ែត្រ" if lang == "km" else f"{n} meters"


def candidate_prompt(name: str, dist_m: float, lang: str = "km") -> str:
    if lang == "km":
        return f"រកឃើញ {name} ចម្ងាយ {dist_words(dist_m)}។ ចាប់ផ្តើមនាំផ្លូវទេ? និយាយ បាទ ឬ ទេ។"
    return f"Found {name}, {dist_words(dist_m, 'en')} away. Start navigation? Say yes or no."


def search_prompt(query: str, within: list[dict], too_far: dict | None, lang: str = "km") -> str:
    if within:
        return within[0]["prompt"]
    if too_far:
        if lang == "km":
            return f"{too_far['name']} នៅឆ្ងាយ {dist_words(too_far['distance_m'])} លើសពី 3 គីឡូម៉ែត្រ។"
        return f"{too_far['name']} is {dist_words(too_far['distance_m'], 'en')} away, beyond the 3 kilometer limit."
    if lang == "km":
        return f"រកមិនឃើញ {query} ក្នុងរង្វង់ 3 គីឡូម៉ែត្រទេ។"
    return f"Could not find {query} within 3 kilometers."


def start_prompt(name: str, total_m: float, lang: str = "km", approx: bool = False) -> str:
    mins = max(1, round(total_m / WALK_MPS / 60))
    if lang == "km":
        text = f"ចាប់ផ្តើមនាំផ្លូវទៅ {name}។ ផ្លូវដើរ {dist_words(total_m)} ប្រហែល {mins} នាទី។"
        return text + (" មិនមានផ្លូវលម្អិតទេ នឹងនាំតាមទិសដៅត្រង់។" if approx else "")
    text = f"Starting navigation to {name}. {dist_words(total_m, 'en')}, about {mins} minutes."
    return text + (" No detailed path, guiding by direction." if approx else "")


def reroute_prompt(lang: str = "km") -> str:
    return "អ្នកចេញពីផ្លូវ។ បានរកផ្លូវថ្មីហើយ។" if lang == "km" else "You left the route. Found a new route."


def annotate_candidates(
    raw: list[dict], lat: float, lon: float, radius_m: float = MAX_RADIUS_M, lang: str = "km"
) -> tuple[list[dict], dict | None]:
    """Add distance/bearing/prompt to each place; split into within-radius (provider order kept) and the
    nearest one outside the radius (so Pip can say it's too far instead of 'not found')."""
    within, outside = [], []
    for c in raw:
        d = haversine_m(lat, lon, c["lat"], c["lon"])
        item = {**c, "distance_m": round(d), "bearing_deg": round(bearing_deg(lat, lon, c["lat"], c["lon"])),
                "prompt": candidate_prompt(c["name"], d, lang)}
        (within if d <= radius_m else outside).append(item)
    too_far = min(outside, key=lambda x: x["distance_m"]) if outside else None
    return within, too_far


# ------------------------------------------------------- route normalizing ----

def google_maneuver(m: str) -> str:
    m = (m or "").upper()
    if "UTURN" in m:
        return "uturn"
    if "ROUNDABOUT" in m:
        return "roundabout"
    if m == "DEPART":
        return "depart"
    for side in ("LEFT", "RIGHT"):
        s = side.lower()
        if m.endswith(side):
            if "SHARP" in m:
                return f"sharp_{s}"
            if "SLIGHT" in m or "FORK" in m or "RAMP" in m:
                return f"slight_{s}"
            return s
    return "straight"


def osrm_maneuver(mtype: str, modifier: str) -> str:
    mtype, modifier = (mtype or "").lower(), (modifier or "").lower()
    if mtype in ("depart", "arrive"):
        return mtype
    if mtype in ("roundabout", "rotary", "roundabout turn"):
        return "roundabout"
    return {
        "uturn": "uturn", "sharp left": "sharp_left", "left": "left", "slight left": "slight_left",
        "sharp right": "sharp_right", "right": "right", "slight right": "slight_right",
    }.get(modifier, "straight")


def normalize_google_route(data: dict) -> dict:
    routes = data.get("routes") or []
    if not routes:
        raise ValueError("Google returned no walking route")
    r = routes[0]
    pts = decode_polyline((r.get("polyline") or {}).get("encodedPolyline", ""))
    steps = []
    for leg in r.get("legs") or []:
        for st in leg.get("steps") or []:
            loc = (st.get("startLocation") or {}).get("latLng") or {}
            if "latitude" not in loc:
                continue
            nav = st.get("navigationInstruction") or {}
            steps.append({"type": google_maneuver(nav.get("maneuver", "")), "lat": loc["latitude"],
                          "lon": loc["longitude"], "distance_m": float(st.get("distanceMeters", 0)), "name": ""})
    dur = str(r.get("duration", "0s")).rstrip("s") or "0"
    return {"points": pts, "steps": steps, "distance_m": float(r.get("distanceMeters", 0)),
            "duration_s": float(dur), "approx": False}


def normalize_osrm_route(data: dict) -> dict:
    if data.get("code") != "Ok" or not data.get("routes"):
        raise ValueError(f"OSRM returned no route ({data.get('code')})")
    r = data["routes"][0]
    pts = [(c[1], c[0]) for c in r["geometry"]["coordinates"]]
    steps = []
    for leg in r.get("legs") or []:
        for st in leg.get("steps") or []:
            m = st.get("maneuver") or {}
            lon, lat = m["location"]
            steps.append({"type": osrm_maneuver(m.get("type", ""), m.get("modifier", "")), "lat": lat, "lon": lon,
                          "distance_m": float(st.get("distance", 0)), "name": st.get("name", "")})
    return {"points": pts, "steps": steps, "distance_m": float(r.get("distance", 0)),
            "duration_s": float(r.get("duration", 0)), "approx": False}


def straight_line_route(o_lat: float, o_lon: float, d_lat: float, d_lon: float) -> dict:
    d = haversine_m(o_lat, o_lon, d_lat, d_lon)
    return {"points": [(o_lat, o_lon), (d_lat, d_lon)],
            "steps": [{"type": "depart", "lat": o_lat, "lon": o_lon, "distance_m": d, "name": ""}],
            "distance_m": d, "duration_s": d / WALK_MPS, "approx": True}


# --------------------------------------------------------------- navigator ----

class Navigator:
    """Follows one walking route. Call update() with every GPS fix (about once a second)."""

    def __init__(self, route: dict, dest_name: str, dest_lat: float, dest_lon: float, lang: str = "km") -> None:
        pts = [tuple(p) for p in (route.get("points") or [])]
        if len(pts) < 2:
            pts = [pts[0] if pts else (dest_lat, dest_lon), (dest_lat, dest_lon)]
        self.pts: list[tuple[float, float]] = pts
        self.dest_name = dest_name
        self.dest = (dest_lat, dest_lon)
        self.lang = "km" if lang == "km" else "en"
        self.approx = bool(route.get("approx"))
        self.cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.cum.append(self.cum[-1] + haversine_m(a[0], a[1], b[0], b[1]))
        self.total = max(self.cum[-1], 0.1)

        self.maneuvers: list[dict] = []
        prev = 0.0
        for st in route.get("steps") or []:
            if st.get("type") in SKIP_TYPES:
                continue
            along, _ = self._project(st["lat"], st["lon"], min_along=prev)
            if along <= prev + 1.0 or along >= self.total - 2.0:
                continue   # a turn at the very start or end means nothing to the walker
            self.maneuvers.append({"along": along, "type": st["type"], "name": (st.get("name") or "").strip()})
            prev = along

        self.progress = 0.0
        self.off_count = 0
        self.cur_idx: int | None = -1
        self.announced: set[tuple[int, str]] = set()
        self.last_speak_t: float | None = None
        self.last_fix: tuple[float, float] | None = None
        self.course: float | None = None
        self.steer_ear: str = "none"
        self._peak_turn_err: float = 0.0
        self._reverse_cand: str | None = None
        self.turn_around_t = -999.0
        self.weak_said = False
        self.arrived = False

    # --- geometry on the route line ---
    @staticmethod
    def _xy(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
        k = math.pi / 180.0 * EARTH_R
        return (lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k

    def _project(self, lat: float, lon: float, min_along: float = 0.0,
                 prefer_near: float | None = None) -> tuple[float, float]:
        """-> (meters along the route, meters off the route line)."""
        best_score, best_cross, best_along = float("inf"), float("inf"), 0.0
        for i in range(len(self.pts) - 1):
            if self.cum[i + 1] < min_along:
                continue
            a, b = self.pts[i], self.pts[i + 1]
            bx, by = self._xy(b[0], b[1], a[0], a[1])
            px, py = self._xy(lat, lon, a[0], a[1])
            seg2 = bx * bx + by * by
            t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, (px * bx + py * by) / seg2))
            cross = math.hypot(px - t * bx, py - t * by)
            cand_along = self.cum[i] + t * (self.cum[i + 1] - self.cum[i])
            jump_penalty = 0.12 * max(0.0, cand_along - (prefer_near + 18.0)) if prefer_near is not None else 0.0
            score = cross + jump_penalty
            if score < best_score:
                best_score, best_cross, best_along = score, cross, cand_along
        if best_cross == float("inf"):
            return self.total, haversine_m(lat, lon, *self.pts[-1])
        return best_along, best_cross

    def point_at(self, along: float) -> tuple[float, float]:
        along = max(0.0, min(self.total, along))
        for i in range(len(self.cum) - 1):
            if self.cum[i + 1] >= along:
                seg = self.cum[i + 1] - self.cum[i]
                t = 0.0 if seg <= 0 else (along - self.cum[i]) / seg
                a, b = self.pts[i], self.pts[i + 1]
                return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        return self.pts[-1]

    def _turn(self, mtype: str) -> str:
        return (TURN_KM if self.lang == "km" else TURN_EN).get(mtype, mtype)

    # --- one GPS fix ---
    def update(self, lat: float, lon: float, heading: float | None = None,
               accuracy: float | None = None, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        if self.last_speak_t is None:
            self.last_speak_t = now
        km = self.lang == "km"
        dw = (lambda m: dist_words(m, self.lang))
        weak = accuracy is None or not math.isfinite(accuracy) or accuracy < 0 or accuracy > WEAK_GPS_M
        if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat) > 90 or abs(lon) > 180:
            weak = True
        if weak:
            message = ("ទីតាំង GPS មិនច្បាស់។ ផ្អាកការណែនាំផ្លូវ រង់ចាំទីតាំងថ្មី។" if km else
                       "Location is uncertain. Walking directions paused until GPS improves.")
            return {"status": "gps_weak", "gps_weak": True, "speak": "", "instruction": message,
                    "remaining_m": round(max(0, self.total - self.progress)),
                    "remaining_text": dw(max(0, self.total - self.progress)),
                    "eta_min": max(1, round((self.total - self.progress) / WALK_MPS / 60)),
                    "progress_m": round(self.progress, 1), "next": None, "heading": None,
                    "steer": {"ear": "none", "diff_deg": None, "rate_hz": 0.0, "aligned": False, "text": ""}}
        if heading is not None and not math.isfinite(heading):
            heading = None

        prev_progress = self.progress
        along, cross = self._project(
            lat, lon, min_along=max(0.0, self.progress - 25.0), prefer_near=self.progress
        )
        limit = OFF_ROUTE_M + min(20.0, (accuracy or 0.0) * 0.5)
        if not weak and cross > limit:
            self.off_count += 1
        else:
            self.off_count = 0
            self.progress = max(self.progress, along)
        off_route = self.off_count >= 2

        # Walking direction: the phone's compass/GPS course, else from movement since the last fix
        if heading is not None:
            self.course = heading % 360.0
        elif self.last_fix and haversine_m(*self.last_fix, lat, lon) >= 4.0:
            self.course = bearing_deg(*self.last_fix, lat, lon)
        if self.last_fix is None or haversine_m(*self.last_fix, lat, lon) >= 4.0:
            self.last_fix = (lat, lon)

        remaining = max(0.0, self.total - self.progress)
        d_dest = haversine_m(lat, lon, *self.dest)
        state = {
            "status": "navigating", "speak": "", "instruction": "",
            "remaining_m": round(remaining), "remaining_text": dw(remaining),
            "eta_min": max(1, round(remaining / WALK_MPS / 60)),
            "progress_m": round(self.progress, 1), "cross_track_m": round(cross, 1),
            "gps_weak": weak, "heading": None if self.course is None else round(self.course),
            "next": None,
            "steer": {"ear": "none", "diff_deg": None, "rate_hz": 0.0, "aligned": False, "text": ""},
        }

        # Arrival
        if self.arrived or remaining <= ARRIVE_M or d_dest <= ARRIVE_M:
            arrive = f"អ្នកបានមកដល់ {self.dest_name} ហើយ។" if km else f"You have arrived at {self.dest_name}."
            if not self.arrived:
                state["speak"] = arrive
            self.arrived = True
            state.update(status="arrived", remaining_m=0, remaining_text=dw(0), instruction=arrive)
            return state

        # Identify upcoming maneuver (or one just crossed this tick so fast steps / GPS jumps never skip "turn now")
        idx = next(
            (
                i for i, m in enumerate(self.maneuvers)
                if m["along"] > self.progress + 2.0
                or ((i, "now") not in self.announced and prev_progress - 2.0 <= m["along"] <= self.progress + 12.0)
            ),
            None,
        )

        # Steering toward the route ahead (looking past the corner once within turn-now zone)
        target_along = along if off_route else (self.progress + LOOKAHEAD_M)
        if not off_route and idx is not None:
            man_along = self.maneuvers[idx]["along"]
            if (man_along - self.progress) <= NOW_TURN_M:
                target_along = max(target_along, man_along + 12.0)
        look = self.point_at(target_along)
        speak = ""
        if self.course is not None and haversine_m(lat, lon, *look) > 2.0:
            diff = angle_diff(self.course, bearing_deg(lat, lon, *look))
            adiff = abs(diff)
            raw_side = "right" if diff > 0 else "left"
            just_aligned = False

            if self.steer_ear == "none":
                self._reverse_cand = None
                if adiff >= ON_COURSE_DEG:
                    self.steer_ear = raw_side
                    self._peak_turn_err = adiff
            else:
                self._peak_turn_err = max(self._peak_turn_err, adiff)
                if adiff <= EXIT_COURSE_DEG:
                    just_aligned = self._peak_turn_err >= 32.0
                    self.steer_ear = "none"
                    self._peak_turn_err = 0.0
                    self._reverse_cand = None
                elif adiff >= UTURN_LOCK_DEG:
                    # Keep consistent turn direction near +-180 deg so left/right never oscillates
                    self._reverse_cand = None
                elif raw_side != self.steer_ear:
                    if adiff < ON_COURSE_DEG:
                        just_aligned = self._peak_turn_err >= 32.0
                        self.steer_ear = "none"
                        self._peak_turn_err = 0.0
                        self._reverse_cand = None
                    elif adiff >= 42.0 or self._reverse_cand == raw_side:
                        self.steer_ear = raw_side
                        self._peak_turn_err = adiff
                        self._reverse_cand = None
                    else:
                        self._reverse_cand = raw_side
                else:
                    self._reverse_cand = None

            ear = self.steer_ear
            rate = 0.0 if ear == "none" else round(1.3 + min(3.2, adiff / 38.0), 2)
            if ear == "left":
                steer_txt = (f"⬅ បង្វិលឆ្វេង ({round(adiff)}°)" if km else f"⬅ Steer left ({round(adiff)}°)")
            elif ear == "right":
                steer_txt = (f"បង្វិលស្តាំ ({round(adiff)}°) ➡" if km else f"Steer right ({round(adiff)}°) ➡")
            else:
                steer_txt = "✓ ត្រង់ទិសដៅ" if km else "✓ On course"

            state["steer"] = {
                "ear": ear,
                "diff_deg": round(diff),
                "rate_hz": rate,
                "aligned": just_aligned,
                "text": steer_txt,
            }
            if adiff > 120 and now - self.turn_around_t > 20.0:
                self.turn_around_t = now
                speak = "សូមបង្វិលខ្លួនត្រឡប់ក្រោយ។" if km else "Turn around."

        if off_route:
            state["status"] = "off_route"
            state["instruction"] = "អ្នកចេញពីផ្លូវ។" if km else "You are off the route."
            return state

        # Turn-by-turn announcements
        if idx is not None:
            man = self.maneuvers[idx]
            dist_next = max(0.0, man["along"] - self.progress)
            turn = self._turn(man["type"])
            instruction = (
                (f"{turn} ឥឡូវនេះ។" if km else f"{turn.capitalize()} now.")
                if dist_next <= NOW_TURN_M
                else (f"{dw(dist_next)}ទៀត {turn}។" if km else f"In {dw(dist_next)}, {turn}.")
            )
            state["next"] = {"type": man["type"], "turn": turn, "dist_m": round(dist_next), "name": man.get("name") or ""}
            if idx + 1 < len(self.maneuvers):
                following = self.maneuvers[idx + 1]
                state["following"] = {
                    "type": following["type"],
                    "turn": self._turn(following["type"]),
                    "name": following.get("name") or "",
                }
            state["upcoming"] = [
                {
                    "type": m["type"],
                    "turn": self._turn(m["type"]),
                    "dist_m": round(max(0.0, m["along"] - self.progress)),
                    "name": m.get("name") or "",
                }
                for m in self.maneuvers[idx : idx + 6]
            ]
            turn_speak = ""
            if idx != self.cur_idx:
                self.cur_idx = idx
                if dist_next > PRE_TURN_M + 15:
                    turn_speak = f"ដើរត្រង់ {dw(dist_next)} រួច{turn}។" if km else f"Go straight {dw(dist_next)}, then {turn}."
            if dist_next <= NOW_TURN_M and (idx, "now") not in self.announced:
                self.announced |= {(idx, "now"), (idx, "pre")}
                turn_speak = f"{turn} ឥឡូវនេះ។" if km else f"{turn.capitalize()} now."
            elif dist_next <= PRE_TURN_M and (idx, "pre") not in self.announced:
                self.announced.add((idx, "pre"))
                turn_speak = instruction
            speak = turn_speak or speak
        else:
            instruction = (f"ដើរត្រង់ {dw(remaining)}ទៀត ដល់ {self.dest_name}។" if km
                           else f"Go straight {dw(remaining)} to {self.dest_name}.")
            if self.cur_idx is not None:
                self.cur_idx = None
                if remaining > PRE_TURN_M + 15:
                    speak = speak or instruction

        if not speak and weak and not self.weak_said:
            self.weak_said = True
            speak = "សញ្ញា GPS ខ្សោយ សូមប្រយ័ត្ន។" if km else "GPS signal is weak, take care."
        if not speak and now - self.last_speak_t >= REASSURE_S:
            speak = (f"អ្នកកំពុងដើរត្រូវផ្លូវ។ {instruction}" if km else f"On route. {instruction}")

        if speak:
            self.last_speak_t = now
        state["speak"] = speak
        state["instruction"] = instruction
        return state
