"""Camera-to-GPS Hazard Geo-Projection, Confirmation Gate & Temporal-Decay Spatial Memory.

Implements Section 6.3 / 8.1 of the Master's Thesis methodology:
  1. Projects camera-detected hazards (distance z_hat, normalized image x-center cx) from
     live pedestrian GPS pose (lat, lon, compass heading) into world coordinates (lat_h, lon_h).
  2. Applies a multi-frame temporal confirmation gate so transient single-person detections
     never cause false street reroutes, while sustained sidewalk blockages or severe surface
     hazards (open_drain / pothole / congested motorbike wall) geo-tag the forward street segment.
  3. Maintains class-specific exponential time decay H_vision(e, t) = sum s_k * exp(-lambda_c * dt).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
import time

from .navigation import EARTH_R, haversine_m
from .perception_edge import HUMAN_NAMES, HUMAN_NAMES_KM

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAZARD_DB_PATH = ROOT / "data" / "spatial_hazards.json"
CAMERA_HFOV_DEG = 62.0

# Half-life tau_{1/2} in seconds for exponential decay lambda_c = ln(2) / tau_{1/2}
HAZARD_HALF_LIFE_S: dict[str, float] = {
    "pedestrian": 20.0 * 60.0,            # 20 min (transient crowd)
    "motorbike": 45.0 * 60.0,             # 45 min (parked motorbikes on sidewalk)
    "vehicle": 45.0 * 60.0,               # 45 min (parked car / tuk-tuk blocking path)
    "street_obstruction": 8.0 * 3600.0,   # 8 hours (vendor stall / barrier)
    "pillar_pole": 12.0 * 3600.0,         # 12 hours (structural encroachment)
    "wall_obstacle": 12.0 * 3600.0,       # 12 hours (closed walkway / barrier wall)
    "pothole": 14.0 * 86400.0,            # 14 days (damaged surface)
    "open_drain": 30.0 * 86400.0,         # 30 days (uncovered manhole / drain)
}

HAZARD_BASE_SEVERITY: dict[str, float] = {
    "open_drain": 1.00,
    "wall_obstacle": 0.95,
    "street_obstruction": 0.88,
    "vehicle": 0.88,
    "motorbike": 0.82,
    "pillar_pole": 0.78,
    "pothole": 0.76,
    "pedestrian": 0.45,
}


def project_gps_point(lat: float, lon: float, bearing_deg_val: float, dist_m: float) -> tuple[float, float]:
    """Forward spherical projection from (lat, lon) along bearing (deg clockwise from North) by dist_m."""
    d_ang = max(0.0, float(dist_m)) / EARTH_R
    brg = math.radians(bearing_deg_val % 360.0)
    p1 = math.radians(lat)
    l1 = math.radians(lon)

    sin_p2 = math.sin(p1) * math.cos(d_ang) + math.cos(p1) * math.sin(d_ang) * math.cos(brg)
    p2 = math.asin(max(-1.0, min(1.0, sin_p2)))
    y = math.sin(brg) * math.sin(d_ang) * math.cos(p1)
    x = math.cos(d_ang) - math.sin(p1) * math.sin(p2)
    l2 = l1 + math.atan2(y, x)
    return round(math.degrees(p2), 7), round(((math.degrees(l2) + 540.0) % 360.0) - 180.0, 7)


def camera_box_azimuth_offset_deg(box: list[float], hfov_deg: float = CAMERA_HFOV_DEG) -> float:
    """Horizontal bearing offset (deg, + = right of camera optical axis) from normalized [x1, y1, x2, y2]."""
    cx = (float(box[0]) + float(box[2])) * 0.5
    return (cx - 0.5) * hfov_deg


def point_to_segment_distance_m(
    plat: float,
    plon: float,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Cross-track distance in meters from point (plat, plon) to line segment (lat1,lon1)->(lat2,lon2)."""
    k = math.pi / 180.0 * EARTH_R
    kx = k * math.cos(math.radians(plat))
    bx = (lon2 - lon1) * kx
    by = (lat2 - lat1) * k
    px = (plon - lon1) * kx
    py = (plat - lat1) * k
    seg2 = bx * bx + by * by
    t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, (px * bx + py * by) / seg2))
    return math.hypot(px - t * bx, py - t * by)


@dataclass
class GeoHazardRecord:
    hazard_id: str
    label: str
    lat: float
    lon: float
    severity: float
    blocked: bool
    timestamp: float
    dist_ahead_m: float = 2.5
    heading_deg: float | None = None
    source: str = "camera"

    def effective_severity(self, now_ts: float | None = None) -> float:
        now = time.time() if now_ts is None else now_ts
        dt = max(0.0, now - self.timestamp)
        half_life = HAZARD_HALF_LIFE_S.get(self.label, 3600.0)
        lam = math.log(2.0) / max(1.0, half_life)
        return self.severity * math.exp(-lam * dt)

    def to_public_dict(self, now_ts: float | None = None) -> dict:
        eff = round(self.effective_severity(now_ts), 3)
        return {
            "hazard_id": self.hazard_id,
            "label": self.label,
            "name_en": HUMAN_NAMES.get(self.label, self.label),
            "name_km": HUMAN_NAMES_KM.get(self.label, self.label),
            "lat": self.lat,
            "lon": self.lon,
            "severity": round(self.severity, 3),
            "effective_severity": eff,
            "blocked": self.blocked and eff >= 0.35,
            "timestamp": round(self.timestamp, 1),
            "dist_ahead_m": round(self.dist_ahead_m, 2),
            "source": self.source,
        }


class SpatialHazardMemory:
    """Thread-safe geo-tagged street hazard store with exponential time decay and spatial merging."""

    def __init__(self, persist_path: Path | None = None, merge_radius_m: float = 12.0) -> None:
        self.persist_path = persist_path
        self.merge_radius_m = merge_radius_m
        self._lock = threading.Lock()
        self._records: list[GeoHazardRecord] = []
        if persist_path and persist_path.exists():
            self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            now = time.time()
            for item in raw if isinstance(raw, list) else []:
                rec = GeoHazardRecord(**item)
                if rec.effective_severity(now) >= 0.08:
                    self._records.append(rec)
        except Exception:
            self._records = []

    def _save_unlocked(self) -> None:
        if not self.persist_path:
            return
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text(
                json.dumps([asdict(r) for r in self._records], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _prune_unlocked(self, now_ts: float) -> None:
        self._records = [r for r in self._records if r.effective_severity(now_ts) >= 0.08]

    def record_camera_hazard(
        self,
        walker_lat: float,
        walker_lon: float,
        heading_deg: float | None,
        label: str,
        dist_m: float = 2.4,
        box: list[float] | None = None,
        severity: float | None = None,
        blocked: bool = True,
        source: str = "camera",
        now_ts: float | None = None,
    ) -> GeoHazardRecord:
        """Project a confirmed camera hazard onto world GPS coordinates and merge nearby duplicates."""
        now = time.time() if now_ts is None else now_ts
        hdg = 0.0 if heading_deg is None else float(heading_deg)
        offset_deg = camera_box_azimuth_offset_deg(box) if box and len(box) == 4 else 0.0
        proj_dist = max(0.8, min(15.0, float(dist_m))) if heading_deg is not None else 0.0
        h_lat, h_lon = project_gps_point(walker_lat, walker_lon, hdg + offset_deg, proj_dist)

        base_sev = HAZARD_BASE_SEVERITY.get(label, 0.75)
        sev = max(0.15, min(1.5, float(severity) if severity is not None else base_sev))

        with self._lock:
            self._prune_unlocked(now)
            # Merge into an existing nearby hazard of the same/higher blockage nature to avoid duplicate pins
            for existing in self._records:
                if haversine_m(h_lat, h_lon, existing.lat, existing.lon) <= self.merge_radius_m:
                    if existing.label == label or (blocked and existing.blocked):
                        existing.lat = round((existing.lat + h_lat) * 0.5, 7)
                        existing.lon = round((existing.lon + h_lon) * 0.5, 7)
                        existing.severity = max(existing.effective_severity(now), sev)
                        existing.blocked = existing.blocked or blocked
                        existing.timestamp = now
                        existing.dist_ahead_m = proj_dist
                        existing.heading_deg = heading_deg
                        if sev >= HAZARD_BASE_SEVERITY.get(existing.label, 0.5):
                            existing.label = label
                        self._save_unlocked()
                        return existing

            rec = GeoHazardRecord(
                hazard_id=f"hz-{int(now * 1000) % 10000000}-{len(self._records) + 1}",
                label=label,
                lat=h_lat,
                lon=h_lon,
                severity=sev,
                blocked=blocked,
                timestamp=now,
                dist_ahead_m=proj_dist,
                heading_deg=heading_deg,
                source=source,
            )
            self._records.append(rec)
            if len(self._records) > 250:
                self._records = self._records[-250:]
            self._save_unlocked()
            return rec

    def active_hazards(
        self,
        center_lat: float | None = None,
        center_lon: float | None = None,
        radius_m: float = 3500.0,
        now_ts: float | None = None,
    ) -> list[dict]:
        now = time.time() if now_ts is None else now_ts
        with self._lock:
            self._prune_unlocked(now)
            out: list[dict] = []
            for r in self._records:
                if center_lat is not None and center_lon is not None:
                    if haversine_m(center_lat, center_lon, r.lat, r.lon) > radius_m:
                        continue
                out.append(r.to_public_dict(now))
            return out

    def clear(self) -> int:
        with self._lock:
            n = len(self._records)
            self._records.clear()
            self._save_unlocked()
            return n

    def edge_hazard_cost(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        corridor_m: float = 18.0,
        now_ts: float | None = None,
    ) -> tuple[float, bool, int]:
        """Compute (H_vision(e, t), is_hard_blocked, matched_count) for graph segment (lat1,lon1)->(lat2,lon2)."""
        now = time.time() if now_ts is None else now_ts
        mid_lat = (lat1 + lat2) * 0.5
        mid_lon = (lon1 + lon2) * 0.5
        seg_half = haversine_m(lat1, lon1, lat2, lon2) * 0.5 + corridor_m + 15.0

        total_pen = 0.0
        hard_blocked = False
        matched = 0

        with self._lock:
            for r in self._records:
                eff = r.effective_severity(now)
                if eff < 0.08:
                    continue
                if haversine_m(mid_lat, mid_lon, r.lat, r.lon) > seg_half:
                    continue
                d_seg = point_to_segment_distance_m(r.lat, r.lon, lat1, lon1, lat2, lon2)
                if d_seg <= corridor_m:
                    matched += 1
                    prox_w = max(0.35, 1.0 - (d_seg / (corridor_m * 1.25)))
                    total_pen += eff * prox_w
                    if r.blocked and eff >= 0.45 and d_seg <= 14.0:
                        hard_blocked = True

        return round(total_pen, 4), hard_blocked, matched


class CameraBlockageConfirmationGate:
    """Multi-frame temporal filter ensuring single passing pedestrians do NOT trigger GPS street reroutes."""

    def __init__(
        self,
        min_frames: int = 3,
        min_duration_s: float = 2.0,
        cooldown_s: float = 12.0,
    ) -> None:
        self.min_frames = min_frames
        self.min_duration_s = min_duration_s
        self.cooldown_s = cooldown_s
        self._streak_frames = 0
        self._streak_start_t: float | None = None
        self._last_trigger_t: float = -999.0

    def evaluate(
        self,
        step_out: dict,
        manual_trigger: bool = False,
        now_s: float | None = None,
    ) -> dict | None:
        """Inspect EdgePerceptionEngine output; return hazard metadata dict only when street reroute is warranted."""
        now = time.monotonic() if now_s is None else now_s

        primary = step_out.get("primary")
        action = step_out.get("action", "continue")
        busy_score = float(step_out.get("busyness_score") or 0.0)
        clr = step_out.get("side_clearance_m") or {}
        no_escape = float(clr.get("left", 4.0)) < 1.55 and float(clr.get("right", 4.0)) < 1.55

        # Determine dominant non-transient hazard if present
        objs = [o for o in (step_out.get("objects") or []) if o.get("confirmed")]
        hard_objs = [o for o in objs if o.get("label") != "pedestrian" and float(o.get("dist_m", 9.0)) <= 3.5]
        severe_surface = next((o for o in hard_objs if o.get("label") in {"open_drain", "pothole"}), None)

        chosen = severe_surface or (primary if primary and primary.get("label") != "pedestrian" else None)
        if chosen is None and hard_objs:
            chosen = min(hard_objs, key=lambda o: float(o.get("dist_m", 9.0)))

        if manual_trigger:
            self._streak_frames = 0
            self._streak_start_t = None
            self._last_trigger_t = now
            lbl = (chosen or primary or {}).get("label") or "street_obstruction"
            if lbl == "pedestrian" and busy_score < 0.70:
                lbl = "street_obstruction"
            return {
                "label": lbl,
                "dist_m": float((chosen or primary or {}).get("dist_m") or 2.5),
                "box": (chosen or primary or {}).get("box"),
                "severity": max(0.85, busy_score),
                "blocked": True,
                "source": "manual_or_camera_demo",
            }

        # Automatic camera blockage criteria:
        # 1) Engine explicitly decided 'reroute' (impassable congestion with neither left nor right escape)
        # 2) Confirmed open_drain blocking central path within <= 2.6 m
        # 3) Sustained heavy sidewalk congestion (busyness >= 0.72) with hard obstacles and no lateral escape
        is_impassable = (
            action == "reroute"
            or (severe_surface is not None and severe_surface.get("label") == "open_drain"
                and severe_surface.get("side") == "ahead" and float(severe_surface.get("dist_m", 9.0)) <= 2.6)
            or (busy_score >= 0.72 and bool(hard_objs) and no_escape)
        )

        # Pure single/few pedestrians without full corridor blockage must NEVER trigger street rerouting
        if is_impassable and chosen is None and len(objs) < 4:
            is_impassable = False

        if not is_impassable:
            self._streak_frames = 0
            self._streak_start_t = None
            return None

        if self._streak_start_t is None:
            self._streak_start_t = now
        self._streak_frames += 1

        if (
            self._streak_frames >= self.min_frames
            and (now - self._streak_start_t) >= self.min_duration_s
            and (now - self._last_trigger_t) >= self.cooldown_s
        ):
            self._streak_frames = 0
            self._streak_start_t = None
            self._last_trigger_t = now
            target = chosen or primary or {"label": "street_obstruction", "dist_m": 2.4, "box": [0.35, 0.4, 0.65, 0.9]}
            return {
                "label": target.get("label", "street_obstruction"),
                "dist_m": float(target.get("dist_m", 2.4)),
                "box": target.get("box"),
                "severity": max(0.82, busy_score),
                "blocked": True,
                "source": "camera_auto",
            }

        return None
