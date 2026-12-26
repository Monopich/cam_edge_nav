"""Class-Agnostic Pillar, Pole & Wall Detection from Monocular Depth Maps.

Why this exists:
  Closed-set detectors (COCO YOLO) have no class for concrete pillars, walls, columns,
  doors, or blank barriers (like the white hallway pillar in real webcam testing).
  This module analyzes a 2D metric depth map across horizontal strips in the torso/head
  band (y in 0.22..0.72) to:
    1) Measure true free-space clearance (meters) on Left, Ahead, and Right.
    2) Detect vertical surfaces (upper_depth ~= lower_depth) within <= 2.8 m that YOLO
       did not explain, emitting 'pillar_wall' ('សសរ ឬ ជញ្ជាំង') bounding boxes so the
       escape planner steers toward the deepest open side.
"""
from __future__ import annotations

import numpy as np

N_COLS = 16
MAX_PILLAR_DIST_M = 3.05     # Alert on pillars/walls within ~3.05 m
MAX_LOW_OBS_DIST_M = 2.40    # Alert on waist/knee-high unlabeled obstacles (tables, boxes, bollards) <= 2.4 m
VERTICAL_RATIO_MIN = 0.55    # Rejects high ceiling/balcony overhangs where d_up << d_low
VERTICAL_RATIO_MAX = 2.15    # Rejects sloping floor where d_up >> d_low
LOW_FACE_RATIO_MIN = 0.58    # Vertical front-face consistency for waist-high obstacles
LOW_FACE_RATIO_MAX = 1.36    # Rejects flat floor where upper-lower strip is much farther than lower strip


def sample_box_depth_m(depth_m: np.ndarray | None, box_norm: list[float]) -> float | None:
    """Extract robust foreground distance (30th percentile of inner box core) from metric depth map."""
    if depth_m is None or depth_m.ndim != 2 or depth_m.size == 0 or len(box_norm) != 4:
        return None
    h, w = depth_m.shape
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box_norm]
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.02 or bh < 0.02:
        return None
    # Sample inner 60% core so background depth bleeding around box edges does not inflate distance
    cx0 = int(max(0, min(w - 1, round((x1 + bw * 0.20) * w))))
    cx1 = int(max(cx0 + 1, min(w, round((x2 - bw * 0.20) * w))))
    cy0 = int(max(0, min(h - 1, round((y1 + bh * 0.20) * h))))
    cy1 = int(max(cy0 + 1, min(h, round((y2 - bh * 0.20) * h))))
    patch = depth_m[cy0:cy1, cx0:cx1]
    if patch.size == 0:
        return None
    val = float(np.percentile(patch, 30))
    return round(val, 2) if 0.25 <= val <= 15.0 else None


def analyze_depth_freespace(
    depth_m: np.ndarray,
    yolo_boxes: list[list[float]] | None = None,
    max_dist_m: float = MAX_PILLAR_DIST_M,
) -> dict:
    """Analyze an (H, W) metric depth array (in meters, larger = farther).

    Returns:
      {
        "side_free_m": {"left": float, "ahead": float, "right": float},
        "col_dist_m": list[float],   # length N_COLS
        "obstacles": [               # unexplained vertical pillars / walls / waist-high obstacles
          {"label": "pillar_pole"|"wall_obstacle"|"street_obstruction", "conf": float, "box": [...], "dist_m": float}
        ]
      }
    """
    if depth_m.ndim != 2 or depth_m.size == 0:
        return {
            "side_free_m": {"left": 10.0, "ahead": 10.0, "right": 10.0},
            "col_dist_m": [10.0] * N_COLS,
            "obstacles": [],
        }

    h, w = depth_m.shape
    y_top, y_mid, y_bot = int(h * 0.26), int(h * 0.52), int(h * 0.80)
    y_l1_0, y_l1_1, y_l2_1 = int(h * 0.50), int(h * 0.67), int(h * 0.84)
    low_limit_m = min(MAX_LOW_OBS_DIST_M, max_dist_m * 0.82)
    yolo_boxes = yolo_boxes or []

    col_dist: list[float] = []
    col_obs_kind: list[str] = []  # "" | "tall" | "low"

    for c in range(N_COLS):
        x0 = int(c * w / N_COLS)
        x1 = max(x0 + 1, int((c + 1) * w / N_COLS))

        band_upper = depth_m[y_top:y_mid, x0:x1]
        band_lower = depth_m[y_mid:y_bot, x0:x1]
        band_full = depth_m[y_top:y_bot, x0:x1]

        d_full = float(np.percentile(band_full, 30))
        d_up = float(np.percentile(band_upper, 35))
        d_low = float(np.percentile(band_lower, 35))

        col_d = round(d_full, 2)
        ratio = d_up / max(0.25, d_low)
        # If upper band is close ONLY because of an overhead balcony/awning (ratio < 0.55), walkable floor clearance is d_low
        if ratio < VERTICAL_RATIO_MIN and d_low > d_full:
            col_d = round(d_low, 2)

        is_vert = (
            (d_up <= max_dist_m)
            and (d_low <= max_dist_m)
            and (VERTICAL_RATIO_MIN <= ratio <= VERTICAL_RATIO_MAX)
        )
        kind = "tall" if is_vert else ""

        # Check for waist/knee-high vertical obstacles (bollards, tables, boxes, low barriers, counters)
        if not is_vert and y_l2_1 > y_l1_1 > y_l1_0:
            d_l1 = float(np.percentile(depth_m[y_l1_0:y_l1_1, x0:x1], 32))
            d_l2 = float(np.percentile(depth_m[y_l1_1:y_l2_1, x0:x1], 32))
            low_ratio = d_l1 / max(0.25, d_l2)
            if (
                d_l1 <= low_limit_m
                and d_l2 <= low_limit_m
                and LOW_FACE_RATIO_MIN <= low_ratio <= LOW_FACE_RATIO_MAX
            ):
                kind = "low"
                col_d = round(min(col_d, d_l1, d_l2), 2)

        col_dist.append(col_d)
        col_obs_kind.append(kind)

    # Side clearance from depth columns: Left [0..4], Ahead [5..10], Right [11..15]
    left_cols = sorted(col_dist[:5])
    ahead_cols = sorted(col_dist[5:11])
    right_cols = sorted(col_dist[11:])

    side_free_m = {
        "left": round(left_cols[1] if len(left_cols) > 1 else left_cols[0], 2),
        "ahead": round(ahead_cols[0], 2),
        "right": round(right_cols[1] if len(right_cols) > 1 else right_cols[0], 2),
    }

    # Group contiguous blocked columns of compatible type, splitting on sharp depth jumps (> 0.85 m)
    # so a foreground pillar (0.5 m) does not merge with a background wall (2.0 m) beside it!
    obstacles: list[dict] = []
    c = 0
    while c < N_COLS:
        kind = col_obs_kind[c]
        if not kind:
            c += 1
            continue
        start = c
        has_tall = kind == "tall"
        c += 1
        while (
            c < N_COLS
            and col_obs_kind[c]
            and abs(col_dist[c] - col_dist[c - 1]) <= 0.85
        ):
            if col_obs_kind[c] == "tall":
                has_tall = True
            c += 1
        end = c  # exclusive

        # Require >= 2 columns (~12.5% width) for low obstacles unless extremely close (<= 1.35 m)
        seg_d = min(col_dist[start:end])
        if not has_tall and (end - start) < 2 and seg_d > 1.35:
            continue

        bx1 = round(start / N_COLS, 4)
        bx2 = round(end / N_COLS, 4)

        # Skip if an existing YOLO detection already explains >= 50% of this horizontal span
        if _explained_by_yolo(bx1, bx2, yolo_boxes):
            continue

        span_frac = (end - start) / N_COLS
        if not has_tall:
            sub_label = "street_obstruction"
            box = [bx1, 0.44, bx2, 0.92]
        else:
            # Narrower vertical structure (< 58% width) = pillar/pole; full-width (>= 58%) = wall/door
            sub_label = "wall_obstacle" if span_frac >= 0.58 else "pillar_pole"
            box = [bx1, 0.10, bx2, 0.92]

        conf = round(min(0.95, max(0.62, 1.0 - (seg_d / (max_dist_m + 1.2)))), 2)
        obstacles.append({
            "label": sub_label,
            "raw_label": "depth_vertical_surface",
            "conf": conf,
            "box": box,
            "dist_m": round(seg_d, 2),
        })

    return {
        "side_free_m": side_free_m,
        "col_dist_m": col_dist,
        "obstacles": obstacles,
    }


def calibrate_relative_disparity_to_meters(
    inv_depth: np.ndarray,
    cam_height_m: float = 1.45,
) -> np.ndarray:
    """Convert relative inverse-depth (disparity, larger = closer) into approximate meters.

    Uses the visible open floor near the bottom of the frame as a live scale anchor,
    and detects uniform low-gradient flat walls/doors filling the camera view so close
    full-frame barriers read <= 1.0 m instead of anchoring to open-floor distance.
    """
    disp = np.asarray(inv_depth, dtype=np.float32)
    disp = np.maximum(disp, 1e-4)

    h = disp.shape[0]
    bottom = disp[int(h * 0.84):int(h * 0.97), :]
    top = disp[int(h * 0.16):int(h * 0.46), :]
    # 30th percentile of disparity in bottom strip = open floor (ignores a very close pillar base at 90th pct)
    floor_disp = float(np.percentile(bottom, 30)) if bottom.size else float(np.median(disp))
    global_med = float(np.percentile(disp, 35))

    # Expected floor distance at bottom of ~52 deg VFOV camera at 1.45m height is ~1.85 m
    expected_floor_m = max(1.3, cam_height_m * 1.28)

    # Flat close-wall / closed-door detector: open scenes have strong vertical disparity gradient (floor >> horizon).
    # A close flat wall filling the frame has nearly uniform disparity top-to-bottom and tight global spread.
    if bottom.size and top.size:
        bot_p50 = float(np.percentile(bottom, 50))
        top_p35 = float(np.percentile(top, 35))
        p15, p50, p85 = [float(v) for v in np.percentile(disp, [15, 50, 85])]
        vert_grad = bot_p50 / max(1e-4, top_p35)
        rel_spread = (p85 - p15) / max(1e-4, p50)
        if vert_grad < 1.28 and rel_spread < 0.36:
            flatness = max(0.0, min(1.0, max((vert_grad - 1.02) / 0.26, rel_spread / 0.36)))
            expected_floor_m *= (0.48 + 0.52 * flatness)

    anchor_disp = max(floor_disp, global_med * 1.15, 1e-3)
    scale = anchor_disp * expected_floor_m

    meters = scale / disp
    return np.clip(meters, 0.4, 15.0)


def _explained_by_yolo(bx1: float, bx2: float, yolo_boxes: list[list[float]]) -> bool:
    span = max(1e-4, bx2 - bx1)
    for yb in yolo_boxes:
        overlap = max(0.0, min(bx2, yb[2]) - max(bx1, yb[0]))
        if overlap / span >= 0.50:
            return True
    return False
