"""Smart-Glasses Monocular Distance Estimation (< 3 m Proximity Filter).

Low-cost smart glasses lack iPhone Pro LiDAR. We estimate metric distance to street
hazards in 0.01 ms using wearable pinhole ground-plane geometry combined with
canonical class-width priors (and optional depth-map fusion when available).
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GlassesCameraConfig:
    height_m: float = 1.55       # Average eye/glasses height above sidewalk (meters)
    pitch_deg: float = 10.0      # Slight natural downward head/glasses pitch while walking
    vfov_deg: float = 52.0       # Typical smart-glasses / mobile wide camera vertical FOV
    hfov_deg: float = 68.0       # Typical horizontal FOV


# Typical physical widths & heights (meters) of Cambodian sidewalk hazards for fallback / blending
CLASS_WIDTH_M: dict[str, float] = {
    "pedestrian": 0.50,
    "motorbike": 0.72,
    "vehicle": 1.65,             # Tuk-tuk (~1.4m) to car (~1.8m)
    "street_obstruction": 0.78,  # Chair / cart / stall / plastic table / cooler
    "pillar_pole": 0.45,
    "wall_obstacle": 1.80,
    "pothole": 0.55,
    "open_drain": 0.60,
}

CLASS_HEIGHT_M: dict[str, float] = {
    "pedestrian": 1.65,
    "motorbike": 1.12,
    "vehicle": 1.52,
    "street_obstruction": 0.88,
    "pillar_pole": 2.10,
    "wall_obstacle": 2.30,
    "pothole": 0.25,
    "open_drain": 0.30,
}

SURFACE_HAZARDS = {"pothole", "open_drain"}


def estimate_distance_m(
    label: str,
    box_norm: list[float] | tuple[float, float, float, float],
    cam: GlassesCameraConfig = GlassesCameraConfig(),
    depth_est_m: float | None = None,
) -> float:
    """Estimate horizontal distance in meters from normalized [x1, y1, x2, y2] in 0..1."""
    x1, y1, x2, y2 = box_norm
    bw = max(0.01, min(1.0, x2 - x1))
    bh = max(0.01, min(1.0, y2 - y1))
    y_contact = max(0.0, min(1.0, y2))

    # 1. Ground-plane ray intersection using bottom of bounding box (y2)
    angle_deg = cam.pitch_deg + (y_contact - 0.5) * cam.vfov_deg
    ground_m: float | None = None
    if angle_deg > 2.5:
        ground_m = cam.height_m / math.tan(math.radians(angle_deg))

    # 2. Apparent width & height priors (vital when bottom edge is occluded or clipped at frame bottom)
    focal_h = 0.5 / math.tan(math.radians(cam.hfov_deg * 0.5))
    focal_v = 0.5 / math.tan(math.radians(cam.vfov_deg * 0.5))
    ref_w = CLASS_WIDTH_M.get(label, 0.70)
    ref_h = CLASS_HEIGHT_M.get(label, 1.00)
    width_m = (ref_w * focal_h) / bw
    height_m = (ref_h * focal_v) / bh
    # Blend width & height size prior, trusting the nearer cue when a narrow object fills vertical FOV
    size_m = min(width_m, 0.55 * height_m + 0.45 * width_m) if bh >= 0.42 else (0.65 * width_m + 0.35 * height_m)

    if label in SURFACE_HAZARDS and ground_m is not None:
        # Potholes and open drains lie flat on the ground plane, so ground-ray geometry is primary
        geom_m = ground_m
    elif ground_m is not None and y_contact < 0.96:
        # Blend 68% ground-contact ray + 32% apparent size prior for standing obstacles
        geom_m = 0.68 * ground_m + 0.32 * size_m
    else:
        # Bottom clipped near frame bottom (very close or desk-level obstacle): trust the nearer estimate
        geom_m = min(ground_m, size_m, height_m) if ground_m is not None else min(size_m, height_m)

    if depth_est_m is not None and depth_est_m > 0.2:
        dist_m = 0.65 * depth_est_m + 0.35 * geom_m
    else:
        dist_m = geom_m

    return round(max(0.4, min(15.0, dist_m)), 2)
