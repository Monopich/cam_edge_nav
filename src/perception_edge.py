"""On-device Edge Perception, Depth-Pillar Fusion, TTC Pedestrian Filter & Busyness Engine.

Upgrades addressing real hallway/street testing:
  1. Class-Agnostic Pillars & Walls: Fuses monocular depth free-space obstacles ('pillar_pole',
     'wall_obstacle') so white concrete pillars, columns, poles, and walls that COCO YOLO
     misses are detected and steered around toward the deepest open side.
  2. Anti-Annoyance Pedestrian Filtering (TTC + Motion + Crowd Flow Mode):
     - Tracks pedestrian distance & horizontal motion over time to compute Time-to-Collision (TTC).
     - Suppresses voice spam for pedestrians walking away/same-speed or crossing laterally.
     - Guides past mild stationary/slow pedestrians silently using directional ear-taps ('tap_only').
     - Activates 'Crowd Flow Mode' when >= 3 pedestrians are present: announces once, mutes
       repetitive 'person ahead' speech for 15 s, and uses ear-taps while keeping 100% voice
       alerts active for hard hazards (pillars, motos, carts, potholes, open drains).
"""
from __future__ import annotations

from collections import deque

from .distance import GlassesCameraConfig, SURFACE_HAZARDS, estimate_distance_m

SIDES = ("left", "ahead", "right")
PATH_X = (0.30, 0.70)        # Central 40% walking corridor for hard obstacles
PED_PATH_X = (0.37, 0.63)    # Narrower 26% direct-collision cone for self-avoiding pedestrians
STOP_M = 1.2                 # <= 1.2 m: urgent close hazard
ALERT_M = 3.2                # <= 3.2 m: hard-hazard detour threshold
PED_VOICE_M = 1.55           # Pedestrians only trigger voice when <= 1.55 m (or fast head-on TTC)
PED_TTC_ALERT_S = 2.4        # Head-on approaching pedestrian TTC threshold (seconds)
SIDE_FREE_M = 1.6            # Minimum clearance required on left/right to escape safely
SIDE_KEEP_M = 1.42           # Hysteresis clearance to stay on an already-committed escape side
ESCAPE_SWITCH_MARGIN = 0.28  # Advantage score required to flip left <-> right when both sides are open
ESCAPE_SWITCH_FRAMES = 2     # Consecutive frames required before flipping escape direction
ESCAPE_MEMORY_S = 2.5        # How long a committed escape side stays sticky during active avoidance
HOLD_DROPOUT_S = 0.32        # Hold active bear_left/right across 1-2 dropped webcam frames to prevent flicker
CLEAR_RESET_S = 1.8          # Continuous clear-path duration before resetting spoken alert memory
VOICE_SWITCH_MIN_S = 1.6     # Minimum spacing between non-urgent spoken direction changes
REDECIDE_S = 5.5             # Cooldown before repeating the same voice alert
CROWD_HYSTERESIS_S = 15.0    # Duration of Crowd Flow Mode voice suppression for pedestrians

HARD_HAZARDS = {
    "open_drain",
    "pothole",
    "pillar_pole",
    "wall_obstacle",
    "motorbike",
    "vehicle",
    "street_obstruction",
}

OBSTRUCTION_WEIGHT: dict[str, float] = {
    "open_drain": 1.00,
    "wall_obstacle": 1.00,
    "pillar_pole": 0.90,
    "street_obstruction": 0.90,
    "vehicle": 0.95,
    "motorbike": 0.80,
    "pothole": 0.75,
    "pedestrian": 0.30,
    "traffic_light": 0.15,
    "traffic_sign": 0.25,
}

HUMAN_NAMES: dict[str, str] = {
    "pedestrian": "person",
    "motorbike": "parked motorbike",
    "vehicle": "vehicle",
    "street_obstruction": "obstacle",
    "pothole": "pothole",
    "open_drain": "open drain",
    "pillar_pole": "pillar",
    "wall_obstacle": "wall",
    "traffic_light": "traffic light",
    "traffic_sign": "stop sign",
}

HUMAN_NAMES_KM: dict[str, str] = {
    "pedestrian": "មនុស្ស",
    "motorbike": "ម៉ូតូ",
    "vehicle": "រថយន្ត",
    "street_obstruction": "ឧបសគ្គ",
    "pothole": "ជង្ហុក",
    "open_drain": "លូអត់គម្រប",
    "pillar_pole": "សសរ",
    "wall_obstacle": "ជញ្ជាំង",
    "traffic_light": "ភ្លើងស្តុប",
    "traffic_sign": "ស្លាកសញ្ញាឈប់",
}


def side_of(box: list[float], label: str = "") -> str:
    """Assign 'left', 'ahead', or 'right'. Wide boxes overlapping the central corridor count as 'ahead'."""
    x1, _, x2, _ = box
    cx = (x1 + x2) * 0.5
    corridor = PED_PATH_X if label == "pedestrian" else PATH_X
    if corridor[0] <= cx <= corridor[1]:
        return "ahead"
    # A wide pillar, wall, table, or parked motorbike intruding >= 8% into the center path is blocking 'ahead'!
    if label != "pedestrian":
        overlap = min(x2, PATH_X[1]) - max(x1, PATH_X[0])
        if overlap >= 0.08:
            return "ahead"
    return "left" if cx < corridor[0] else "right"


def own_body(label: str, box: list[float]) -> bool:
    """Ignore walker's own hands/torso entering bottom of wide-angle glasses/phone frame."""
    return label == "pedestrian" and ((box[1] > 0.45 and box[3] > 0.98 and (box[2] - box[0]) > 0.75)
                                      or (box[2] - box[0]) > 0.88)


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return (ix * iy / union) if union > 0 else 0.0


def band_of(dist_m: float) -> str:
    if dist_m <= STOP_M:
        return "stop"
    if dist_m <= ALERT_M:
        return "alert"
    return "beyond"


class EdgePerceptionEngine:
    """Stateful real-time filter, depth-pillar fusion, TTC pedestrian filter & busyness evaluator."""

    def __init__(
        self,
        cam: GlassesCameraConfig = GlassesCameraConfig(),
        busyness_window: int = 12,
        reroute_busyness_threshold: float = 0.68,
        smart_pedestrian_filter: bool = True,
    ) -> None:
        self.cam = cam
        self.smart_pedestrian_filter = smart_pedestrian_filter
        self.frame_idx = 0
        self.tracks: dict[str, list[int]] = {}
        self.ped_motion: list[dict] = []   # [{id, t, cx, dist_m, box}]
        self._next_ped_id = 1
        self.busy_history: deque[float] = deque(maxlen=busyness_window)
        self.reroute_threshold = reroute_busyness_threshold
        self.last_key: tuple | None = None
        self.last_alert_t: float = -999.0
        self.last_action: str = "continue"
        self.last_step_t: float = -999.0
        self.last_hazard_t: float = -999.0
        self._smooth_clear: dict[str, float] | None = None
        self.committed_side: str | None = None
        self.committed_t: float = -999.0
        self._flip_cand: str | None = None
        self._flip_frames: int = 0
        self._hold_state: dict | None = None
        self._hold_frames: int = 0
        self._prev_objects: list[dict] = []
        self.crowd_until_s: float = -999.0
        self.crowd_frames: int = 0
        self.suppressed_ped_alerts: int = 0

    def step(
        self,
        detections: list[dict],
        now_s: float,
        user_requested_reroute: bool = False,
        depth_info: dict | None = None,
    ) -> dict:
        """Process one frame of YOLO detections + optional monocular depth free-space analysis."""
        self.frame_idx += 1
        combined = list(detections)
        if depth_info and depth_info.get("obstacles"):
            combined.extend(depth_info["obstacles"])

        objects = self._prepare_and_dedup(combined)
        self._update_tracks(objects)
        self._evaluate_pedestrian_ttc(objects, now_s)

        # Crowd Flow Mode check (>= 3 pedestrians within 4.0 m)
        peds_near = [o for o in objects if o["label"] == "pedestrian" and o["dist_m"] <= 4.0]
        if self.smart_pedestrian_filter and len(peds_near) >= 3:
            self.crowd_frames += 1
        else:
            self.crowd_frames = 0

        entered_crowd_now = False
        if self.crowd_frames >= 2 and now_s >= self.crowd_until_s:
            self.crowd_until_s = now_s + CROWD_HYSTERESIS_S
            entered_crowd_now = True
        crowd_active = self.smart_pedestrian_filter and (now_s < self.crowd_until_s)

        raw_clear = self._side_clearance(objects, depth_info)
        side_clear = self._smooth_side_clearance(raw_clear, now_s)
        busy_frame = self._frame_busyness(objects)
        self.busy_history.append(busy_frame)
        busy_score = round(sum(self.busy_history) / len(self.busy_history), 2)
        busy_level = (
            "congested" if busy_score >= self.reroute_threshold
            else "moderate" if busy_score >= 0.35
            else "clear"
        )

        # Select actionable path hazards ahead (<= 3.0 m), applying smart pedestrian TTC suppression
        in_path: list[dict] = []
        for o in objects:
            if not o["confirmed"] or o["side"] != "ahead" or o["dist_m"] > ALERT_M:
                continue
            if o["label"] == "pedestrian" and self.smart_pedestrian_filter:
                role = o.get("ped_role", "collision")
                if role in ("passing", "receding"):
                    self.suppressed_ped_alerts += 1
                    continue
            in_path.append(o)

        # Priority: 1) open drains/potholes <= 2m, 2) hard obstacles (pillars/motos/carts), 3) pedestrians
        in_path.sort(
            key=lambda o: (
                0 if o["label"] in SURFACE_HAZARDS and o["dist_m"] <= 2.0
                else 1 if o["label"] in HARD_HAZARDS
                else 2,
                o["dist_m"],
            )
        )
        primary = in_path[0] if in_path else None

        sticky_active = (now_s - self.committed_t) <= ESCAPE_MEMORY_S
        room_left = side_clear["left"] >= (
            SIDE_KEEP_M if sticky_active and self.committed_side == "left" else SIDE_FREE_M
        )
        room_right = side_clear["right"] >= (
            SIDE_KEEP_M if sticky_active and self.committed_side == "right" else SIDE_FREE_M
        )

        escape_side = self._choose_escape_side(primary, side_clear, room_left, room_right, now_s)
        action = self._decide_action(primary, escape_side, room_left, room_right, busy_level, user_requested_reroute)

        # Hold active directional guidance across a 1-2 frame detector dropout so HUD/taps don't strobe
        dt_prev = max(0.0, now_s - self.last_step_t) if self.last_step_t > -100.0 else 0.1
        hold_window_s = max(HOLD_DROPOUT_S, min(0.85, dt_prev * 1.65))
        if (
            action == "continue"
            and not user_requested_reroute
            and self._hold_state is not None
            and self._hold_frames < 2
            and 0.0 < (now_s - self.last_hazard_t) <= hold_window_s
        ):
            self._hold_frames += 1
            action = self._hold_state["action"]
            escape_side = self._hold_state["escape_side"]
            primary = self._hold_state["primary"]
        elif action != "continue" and primary is not None:
            self.last_hazard_t = now_s
            self._hold_frames = 0
            if action in ("bear_left", "bear_right"):
                self._hold_state = {
                    "action": action,
                    "escape_side": escape_side,
                    "primary": primary,
                }
            else:
                self._hold_state = None
        else:
            self._hold_state = None
            self._hold_frames = 0

        # Determine feedback tier: 'none' | 'tap_only' | 'voice' | 'crowd_notice'
        feedback_mode = "none"
        should_speak = False

        if entered_crowd_now and (not primary or primary["label"] == "pedestrian"):
            feedback_mode = "crowd_notice"
            should_speak = True
            self.last_alert_t = now_s
        elif action != "continue":
            ped_tap_only = (
                primary is not None
                and primary["label"] == "pedestrian"
                and self.smart_pedestrian_filter
                and (primary.get("ped_role") == "tap_only" or (crowd_active and primary["dist_m"] > 0.95))
            )
            if ped_tap_only:
                feedback_mode = "tap_only"
                if self._hold_frames == 0:
                    self.suppressed_ped_alerts += 1
                should_speak = False
            elif self._hold_frames > 0:
                feedback_mode = "voice"
                should_speak = False
            else:
                feedback_mode = "voice"
                sit_key = (
                    action,
                    escape_side,
                    primary["label"] if primary else None,
                    band_of(primary["dist_m"]) if primary else None,
                )
                is_urgent_change = (action in ("stop", "reroute") and action != self.last_action)
                voice_ready = (now_s - self.last_alert_t) >= VOICE_SWITCH_MIN_S
                if (
                    user_requested_reroute
                    or is_urgent_change
                    or (sit_key != self.last_key and voice_ready)
                    or (now_s - self.last_alert_t) >= REDECIDE_S
                ):
                    should_speak = True
                    self.last_key = sit_key
                    self.last_alert_t = now_s
        else:
            if (now_s - self.last_hazard_t) >= CLEAR_RESET_S:
                self.last_key = None
                self.committed_side = None
                self._flip_cand = None
                self._flip_frames = 0

        self.last_action = action
        self.last_step_t = now_s
        return {
            "frame": self.frame_idx,
            "action": action,
            "escape_side": escape_side,
            "primary": primary,
            "primary_hazard": primary,
            "speak_now": should_speak,
            "feedback_mode": feedback_mode,
            "crowd_mode": crowd_active,
            "suppressed_ped_alerts": self.suppressed_ped_alerts,
            "objects": objects,
            "side_clearance_m": side_clear,
            "busyness_score": busy_score,
            "busyness_level": busy_level,
        }

    def _prepare_and_dedup(self, detections: list[dict]) -> list[dict]:
        ranked = sorted(detections, key=lambda d: -float(d["conf"]))
        kept: list[dict] = []
        for d in ranked:
            label = str(d["label"])
            box = [float(v) for v in d["box"]]
            conf = round(float(d["conf"]), 2)
            if own_body(label, box):
                continue
            if any(iou(o["box"], box) > (0.35 if o["label"] == label else 0.55) for o in kept):
                continue
            dist_m = (
                round(float(d["dist_m"]), 2)
                if d.get("dist_m") is not None
                else estimate_distance_m(label, box, self.cam, d.get("depth_est_m"))
            )
            kept.append({
                "label": label,
                "name": d.get("name") or HUMAN_NAMES.get(label, label),
                "name_km": d.get("name_km") or HUMAN_NAMES_KM.get(label, "ឧបសគ្គ"),
                "signal_color": d.get("signal_color"),
                "src": "depth" if d.get("raw_label") == "depth_vertical_surface" else "yolo",
                "conf": conf,
                "box": box,
                "side": side_of(box, label),
                "dist_m": dist_m,
                "band": band_of(dist_m),
            })
        return kept

    def _update_tracks(self, objects: list[dict]) -> None:
        n = self.frame_idx
        for o in objects:
            key = f"{o['label']}|{o['side']}"
            recent = [f for f in self.tracks.get(key, []) if f >= n - 2]
            # Preserve track continuity when a moving obstacle crosses from left/right into ahead corridor
            if not recent and any(
                p["label"] == o["label"] and iou(p["box"], o["box"]) >= 0.25
                for p in self._prev_objects
            ):
                recent = [n - 1]
            recent.append(n)
            self.tracks[key] = recent
            o["frames_seen"] = len(recent)
            urgent_surface = o["label"] in SURFACE_HAZARDS and o["dist_m"] <= 1.9 and o["conf"] >= 0.55
            immediate_hard = o["label"] in HARD_HAZARDS and o["dist_m"] <= STOP_M and o["conf"] >= 0.52
            o["confirmed"] = len(recent) >= 2 or urgent_surface or immediate_hard

        self._prev_objects = list(objects)
        stale = [k for k, frames in self.tracks.items() if frames[-1] < n - 2]
        for k in stale:
            del self.tracks[k]

    def _evaluate_pedestrian_ttc(self, objects: list[dict], now_s: float) -> None:
        """Track individual pedestrians across frames to classify collision risk vs harmless passersby."""
        active_tracks: list[dict] = []
        for o in objects:
            if o["label"] != "pedestrian":
                continue
            cx = (o["box"][0] + o["box"][2]) * 0.5
            # Match closest recent pedestrian track within 1.5 s
            best_tr = None
            best_score = 999.0
            for tr in self.ped_motion:
                if now_s - tr["t"] > 1.5:
                    continue
                dx = abs(cx - tr["cx"])
                if dx < 0.22 and dx < best_score:
                    best_score = dx
                    best_tr = tr

            if best_tr is None:
                tr_entry = {
                    "id": self._next_ped_id,
                    "t0": now_s,
                    "d0": o["dist_m"],
                    "cx0": cx,
                    "t": now_s,
                    "dist_m": o["dist_m"],
                    "cx": cx,
                }
                self._next_ped_id += 1
                o["ttc_s"] = None
                o["ped_role"] = "collision" if o["dist_m"] <= PED_VOICE_M else "tap_only"
            else:
                dt = max(0.05, now_s - best_tr["t0"])
                v_close = (best_tr["d0"] - o["dist_m"]) / dt   # +m/s = approaching walker
                v_lat = (cx - best_tr["cx0"]) / dt             # screen-fraction/s
                ttc = round(o["dist_m"] / v_close, 2) if v_close > 0.15 else None
                pred_cx = cx + v_lat * 0.9

                o["ttc_s"] = ttc
                if abs(v_lat) >= 0.18 and (pred_cx < PED_PATH_X[0] - 0.04 or pred_cx > PED_PATH_X[1] + 0.04):
                    o["ped_role"] = "passing"      # Crossing laterally out of corridor -> ignore!
                elif o["dist_m"] > PED_VOICE_M and (v_close <= 0.12):
                    o["ped_role"] = "receding"     # Walking ahead at same speed or receding -> ignore!
                elif o["dist_m"] <= STOP_M or (ttc is not None and ttc <= PED_TTC_ALERT_S and o["dist_m"] <= 2.4):
                    o["ped_role"] = "collision"    # Direct collision threat -> voice + tap
                elif o["dist_m"] <= PED_VOICE_M:
                    o["ped_role"] = "collision"    # Standing very close blocking path -> voice + tap
                else:
                    o["ped_role"] = "tap_only"     # Moderate range -> quiet stereo ear-tap only!

                tr_entry = {
                    "id": best_tr["id"],
                    "t0": best_tr["t0"] if (now_s - best_tr["t0"]) < 1.0 else best_tr["t"],
                    "d0": best_tr["d0"] if (now_s - best_tr["t0"]) < 1.0 else best_tr["dist_m"],
                    "cx0": best_tr["cx0"] if (now_s - best_tr["t0"]) < 1.0 else best_tr["cx"],
                    "t": now_s,
                    "dist_m": o["dist_m"],
                    "cx": cx,
                }
            active_tracks.append(tr_entry)

        # Keep recent unmatched tracks briefly for occlusion continuity
        matched_ids = {t["id"] for t in active_tracks}
        for tr in self.ped_motion:
            if tr["id"] not in matched_ids and (now_s - tr["t"]) <= 0.8:
                active_tracks.append(tr)
        self.ped_motion = active_tracks

    def _side_clearance(self, objects: list[dict], depth_info: dict | None = None) -> dict[str, float]:
        clearance = {s: 10.0 for s in SIDES}
        if depth_info and depth_info.get("side_free_m"):
            for s in ("left", "right"):
                clearance[s] = min(clearance[s], float(depth_info["side_free_m"].get(s, 10.0)))
        for o in objects:
            if not o["confirmed"]:
                continue
            if o["label"] == "pedestrian" and o.get("ped_role") in ("passing", "receding"):
                continue
            clearance[o["side"]] = min(clearance[o["side"]], o["dist_m"])
        return clearance

    def _frame_busyness(self, objects: list[dict]) -> float:
        nearby = [o for o in objects if o["dist_m"] <= 4.5]
        if not nearby:
            return 0.0
        weighted = 0.0
        for o in nearby:
            w = OBSTRUCTION_WEIGHT.get(o["label"], 0.5)
            prox_factor = max(0.25, 1.0 - (o["dist_m"] / 5.0))
            corridor_bonus = 1.25 if o["side"] == "ahead" else 0.75
            weighted += w * prox_factor * corridor_bonus
        return min(1.0, weighted / 1.8)

    def _smooth_side_clearance(self, raw_clear: dict[str, float], now_s: float) -> dict[str, float]:
        """Asymmetric EMA: fast attack when space shrinks (safety), gentle release when space opens (anti-flicker)."""
        if self._smooth_clear is None or (now_s - self.last_step_t) > 1.5:
            self._smooth_clear = {s: round(raw_clear[s], 2) for s in SIDES}
            return dict(self._smooth_clear)
        out: dict[str, float] = {}
        for s in SIDES:
            prev = self._smooth_clear[s]
            cur = raw_clear[s]
            alpha = 0.72 if cur < prev else 0.35
            val = round(prev + alpha * (cur - prev), 2)
            self._smooth_clear[s] = val
            out[s] = val
        return out

    def _choose_escape_side(
        self,
        primary: dict | None,
        side_clear: dict[str, float],
        room_left: bool,
        room_right: bool,
        now_s: float = 0.0,
    ) -> str | None:
        if not primary:
            return None
        if room_left and not room_right:
            self.committed_side = "left"
            self.committed_t = now_s
            self._flip_cand = None
            self._flip_frames = 0
            return "left"
        if room_right and not room_left:
            self.committed_side = "right"
            self.committed_t = now_s
            self._flip_cand = None
            self._flip_frames = 0
            return "right"
        if not room_left and not room_right:
            return None

        # Unified continuous score (+ = right is better, - = left is better) so small depth/box noise
        # never jumps across a discontinuous branch threshold.
        left_gap = primary["box"][0]
        right_gap = 1.0 - primary["box"][2]
        gap_adv = (right_gap - left_gap) * 1.8
        clr_adv = (min(4.5, side_clear["right"]) - min(4.5, side_clear["left"])) / 2.2
        adv_right = gap_adv + clr_adv
        preferred = "right" if adv_right >= 0.0 else "left"
        margin = abs(adv_right)

        if self.committed_side in ("left", "right") and (now_s - self.committed_t) <= ESCAPE_MEMORY_S:
            if preferred == self.committed_side:
                self._flip_cand = None
                self._flip_frames = 0
                self.committed_t = now_s
                return self.committed_side

            # Opposite side must be decisively clearer for >= ESCAPE_SWITCH_FRAMES (or overwhelmingly clearer)
            if margin >= ESCAPE_SWITCH_MARGIN:
                self._flip_frames = (self._flip_frames + 1) if self._flip_cand == preferred else 1
                self._flip_cand = preferred
                if self._flip_frames >= ESCAPE_SWITCH_FRAMES or margin >= 0.68:
                    self.committed_side = preferred
                    self.committed_t = now_s
                    self._flip_cand = None
                    self._flip_frames = 0
                    return preferred
            else:
                self._flip_cand = None
                self._flip_frames = 0
            self.committed_t = now_s
            return self.committed_side

        self.committed_side = preferred
        self.committed_t = now_s
        self._flip_cand = None
        self._flip_frames = 0
        return preferred

    def _decide_action(
        self,
        primary: dict | None,
        escape_side: str | None,
        room_left: bool,
        room_right: bool,
        busy_level: str,
        user_requested_reroute: bool,
    ) -> str:
        if user_requested_reroute:
            return "reroute"
        if not primary:
            return "reroute" if busy_level == "congested" and not (room_left or room_right) else "continue"

        if not room_left and not room_right:
            if busy_level == "congested" or primary["band"] == "stop":
                return "reroute"
            return "stop"

        if primary["band"] == "stop":
            return "stop"

        if escape_side == "left":
            return "bear_left"
        if escape_side == "right":
            return "bear_right"
        return "slow"
