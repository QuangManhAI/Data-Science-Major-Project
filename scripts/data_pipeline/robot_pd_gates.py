#!/usr/bin/env python3
"""Robot-Aligned 7-Gate Data Quality Filters for Real Hospital `patient + doctor` Dataset.

Designed specifically from the target domains of this project:
  - Sim Robot POV (640x480 landscape corridors/waiting rooms, full/upper-body ambulatory people)
  - Real Hospital Test_V1 & Vietnamese Hospital CCTV (corridors, clinics, waiting rooms)
  - ReID compatibility (OSNet full/upper body + YuNet face -> no close-up hands/gore/headshots)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image


def compute_box_iou_yolo(b1: list[float], b2: list[float]) -> float:
    """Compute IoU between two normalized YOLO `[xc, yc, w, h]` boxes."""
    x1a, y1a = b1[0] - b1[2] / 2.0, b1[1] - b1[3] / 2.0
    x2a, y2a = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    x1b, y1b = b2[0] - b2[2] / 2.0, b2[1] - b2[3] / 2.0
    x2b, y2b = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0

    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, x2a - x1a) * max(0.0, y2a - y1a)
    area_b = max(0.0, x2b - x1b) * max(0.0, y2b - y1b)
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-9))


def compute_box_iomin_yolo(b1: list[float], b2: list[float]) -> float:
    """Compute intersection / min(area1, area2) to detect nested double-boxes on the same person."""
    x1a, y1a = b1[0] - b1[2] / 2.0, b1[1] - b1[3] / 2.0
    x2a, y2a = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    x1b, y1b = b2[0] - b2[2] / 2.0, b2[1] - b2[3] / 2.0
    x2b, y2b = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0

    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, x2a - x1a) * max(0.0, y2a - y1a)
    area_b = max(0.0, x2b - x1b) * max(0.0, y2b - y1b)
    return float(inter / max(min(area_a, area_b), 1e-9))


def class_agnostic_nms_boxes(
    boxes: list[dict[str, Any]],
    iou_thresh: float = 0.65,
    same_class_iomin_thresh: float | None = 0.78,
    same_class_min_area_ratio: float = 0.10,
    score_key: str | None = None,
) -> list[dict[str, Any]]:
    """Eliminate duplicate/double boxes AND (optionally) nested partial-body boxes of the same class."""
    if len(boxes) <= 1:
        return list(boxes)

    def _score(b: dict[str, Any]) -> float:
        if score_key and score_key in b:
            return float(b[score_key])
        for k in ("consensus_conf", "qwen_conf", "proposal_conf", "yolo_conf", "conf"):
            if k in b and b[k] is not None:
                return float(b[k])
        return 0.5

    ranked = sorted(boxes, key=_score, reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ranked:
        bb = cand.get("bbox_yolo")
        if not bb or len(bb) != 4:
            continue
        is_dup = False
        for k in kept:
            if compute_box_iou_yolo(bb, k["bbox_yolo"]) >= iou_thresh:
                is_dup = True
                break
            # Suppress nested partial-body/head box inside full body of the SAME class (post-classification only!)
            if same_class_iomin_thresh is not None and cand.get("class_id") == k.get("class_id"):
                iomin = compute_box_iomin_yolo(bb, k["bbox_yolo"])
                a_c = bb[2] * bb[3]
                a_k = k["bbox_yolo"][2] * k["bbox_yolo"][3]
                ratio = min(a_c, a_k) / max(a_c, a_k, 1e-9)
                if iomin >= same_class_iomin_thresh and ratio >= same_class_min_area_ratio:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(cand)
    return kept


def _has_vintage_border(arr_rgb: np.ndarray) -> bool:
    """Detect scanned historical photo frames (uniform white/black/cream borders on opposite sides)."""
    h, w, _ = arr_rgb.shape
    band_h = max(4, int(h * 0.04))
    band_w = max(4, int(w * 0.04))
    top = arr_rgb[:band_h, :, :]
    bot = arr_rgb[-band_h:, :, :]
    left = arr_rgb[:, :band_w, :]
    right = arr_rgb[:, -band_w:, :]

    def _is_flat_border(strip: np.ndarray) -> bool:
        std_val = float(strip.std())
        mean_val = float(strip.mean())
        return std_val < 9.5 and (mean_val > 232.0 or mean_val < 18.0)

    flat_sides = sum(_is_flat_border(s) for s in (top, bot, left, right))
    # All 4 sides flat OR both left & right flat AND top or bottom flat -> classic archival/framed photo
    if flat_sides >= 3:
        return True
    # Framed portrait with strong dark/white mat on left+right where center is much richer
    if _is_flat_border(left) and _is_flat_border(right):
        center_std = float(arr_rgb[band_h:-band_h, band_w:-band_w, :].std())
        if center_std > 35.0:
            # Allow letterboxed 16:9 CCTV ONLY if top/bot black bars, NOT left+right mat with cream border
            if float(left.mean()) > 220.0 and float(right.mean()) > 220.0:
                return True
    return False


def _has_blurred_pillarbox(arr_rgb: np.ndarray) -> bool:
    """Detect vertical phone videos re-encoded as 16:9 with blurred/black sidebars."""
    h, w, _ = arr_rgb.shape
    if w < h:
        return False
    gray = 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]
    # Simple high-frequency edge energy via finite differences
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    energy = gx[:-1, :] + gy[:, :-1]
    side_w = max(8, int(w * 0.18))
    left_e = float(energy[:, :side_w].mean())
    right_e = float(energy[:, -side_w:].mean())
    mid_e = float(energy[:, side_w:-side_w].mean())
    # Both side bars dramatically smoother/blurrier than center -> classic blurred/black pillarbox!
    if mid_e > 6.5 and left_e < mid_e * 0.28 and right_e < mid_e * 0.28:
        return True
    return False


def _has_solid_title_bar(arr_rgb: np.ndarray) -> bool:
    """Detect YouTube video frames with a solid colored bottom/top title banner (e.g., blue caption bar)."""
    h, w, _ = arr_rgb.shape
    band_h = max(6, int(h * 0.085))
    mid = arr_rgb[band_h:-band_h, :, :]
    mid_std = float(mid.std())
    if mid_std < 18.0:
        return False
    for strip in (arr_rgb[-band_h:, :, :], arr_rgb[:band_h, :, :]):
        # Check outer 20% left + 20% right of the strip (pure banner wings outside centered title text)
        q = max(4, w // 5)
        edges = np.concatenate([strip[:, :q, :], strip[:, -q:, :]], axis=1)
        e_std = float(edges.std(axis=(0, 1)).max())
        e_mean = edges.mean(axis=(0, 1))
        e_chroma = float(e_mean.max() - e_mean.min())
        # Solid colored banner (high chroma + super flat uniform color per RGB channel on left & right wings)
        if e_std < 8.5 and e_chroma > 35.0:
            return True
    return False


def check_modern_color_gate(img: Image.Image) -> tuple[bool, str, dict[str, float]]:
    """Gate 1: Reject grayscale/B&W, sepia/monochrome vintage tints, and archival framed photos."""
    small = img.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = mx - mn
    mean_chroma = float(chroma.mean())
    p90_chroma = float(np.percentile(chroma, 90))
    frac_colorful = float((chroma > 28.0).mean())

    # 1. Pure B&W / near-grayscale
    if mean_chroma < 8.0 or p90_chroma < 18.0:
        return False, "grayscale_bw", {"mean_chroma": round(mean_chroma, 2), "p90_chroma": round(p90_chroma, 2)}

    # 2. Sepia / single-hue monochrome tint detection via HSV hue circular concentration + RGB correlation
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    h_deg = hsv[:, :, 0] * (360.0 / 255.0)
    s_val = hsv[:, :, 1]
    mask = (chroma > 18.0) & (s_val > 25.0)
    if int(mask.sum()) < 140:
        return False, "low_color_pixels", {"mean_chroma": round(mean_chroma, 2), "colored_px": float(mask.sum())}

    ang = np.deg2rad(h_deg[mask])
    r_bar = float(math.hypot(float(np.cos(ang).mean()), float(np.sin(ang).mean())))

    rf, gf, bf = r.ravel(), g.ravel(), b.ravel()
    if rf.std() > 1.0 and gf.std() > 1.0 and bf.std() > 1.0:
        c_rg = float(np.corrcoef(rf, gf)[0, 1])
        c_rb = float(np.corrcoef(rf, bf)[0, 1])
        c_gb = float(np.corrcoef(gf, bf)[0, 1])
        min_corr = min(c_rg, c_rb, c_gb)
    else:
        min_corr = 1.0

    if r_bar > 0.88 and min_corr > 0.93:
        return False, "sepia_or_tinted_mono", {"r_bar": round(r_bar, 3), "min_corr": round(min_corr, 3), "mean_chroma": round(mean_chroma, 2)}
    if frac_colorful < 0.08 and min_corr > 0.94:
        return False, "washed_vintage", {"frac_colorful": round(frac_colorful, 3), "min_corr": round(min_corr, 3)}

    # 3. Scanned archival white/black border frame, blurred 16:9 pillarbox, or solid video title banner
    if _has_vintage_border(arr):
        return False, "archival_border_frame", {"mean_chroma": round(mean_chroma, 2)}
    if img.width > img.height * 1.25 and _has_blurred_pillarbox(arr):
        return False, "blurred_pillarbox_video", {"mean_chroma": round(mean_chroma, 2)}
    if _has_solid_title_bar(arr):
        return False, "solid_video_title_bar", {"mean_chroma": round(mean_chroma, 2)}

    return True, "modern_color", {"mean_chroma": round(mean_chroma, 2), "r_bar": round(r_bar, 3), "min_corr": round(min_corr, 3)}


def filter_robot_geometry_boxes(
    boxes: list[dict[str, Any]],
    min_box_w: float = 0.02,
    min_box_h: float = 0.055,
    min_aspect_hw: float = 0.42,
    max_single_area: float = 0.72,
    apply_same_class_nested_nms: bool = True,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Gate 5: Robot-aligned geometry & anti-close-up filter.

    - Removes tiny slivers or small horizontal hand/arm-only boxes (`bw < 0.22 and h/w < 0.42`)
      while PRESERVING horizontal patients lying on hospital/exam beds (`bw >= 0.22`)!
    - Runs class-agnostic NMS (`IoU >= 0.65`) to eliminate double-boxes
    - Optionally suppresses nested same-class head/torso boxes (post-classification Stage C only!)
    - Rejects extreme close-up/selfie/talking-head frames where a single person fills >72% of the frame.
    """
    deduped = class_agnostic_nms_boxes(
        boxes,
        iou_thresh=0.65,
        same_class_iomin_thresh=0.78 if apply_same_class_nested_nms else None,
        same_class_min_area_ratio=0.10,
    )
    cleaned: list[dict[str, Any]] = []
    for b in deduped:
        bb = b.get("bbox_yolo")
        if not bb or len(bb) != 4:
            continue
        xc, yc, bw, bh = [float(v) for v in bb]
        if bw < min_box_w or bh < min_box_h:
            continue
        # Only drop flat horizontal slivers if small (hands/arms); keep lying bed patients (bw >= 0.22)!
        if bw < 0.22 and (bh / max(bw, 1e-6)) < min_aspect_hw:
            continue
        cleaned.append(b)

    if not cleaned:
        return True, "zero_boxes", []

    # Reject extreme close-up/talking-head/headshot frames (single giant person filling frame)
    if len(cleaned) == 1:
        xc, yc, bw, bh = [float(v) for v in cleaned[0]["bbox_yolo"]]
        area = bw * bh
        x1, y1, x2, y2 = xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0
        touches_all_4 = (x1 <= 0.03 and y1 <= 0.03 and x2 >= 0.97 and y2 >= 0.97)
        if area > max_single_area or (touches_all_4 and area > 0.65):
            return False, "extreme_closeup_headshot", []

    return True, "geometry_ok", cleaned


def check_frame_aspect_for_robot(width: int, height: int, landscape_only: bool = False) -> tuple[bool, str]:
    """Reject pathological banners/strips; optionally enforce landscape (16:9/4:3) for video frames."""
    if width < 320 or height < 240:
        return False, "too_small_resolution"
    ar = float(width) / max(float(height), 1.0)
    if landscape_only and ar < 1.20:
        return False, f"non_landscape_video_{ar:.2f}"
    if ar < 0.60 or ar > 2.40:
        return False, f"extreme_aspect_ratio_{ar:.2f}"
    return True, "aspect_ok"
