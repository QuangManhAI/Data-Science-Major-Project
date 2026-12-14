#!/usr/bin/env python3
"""Shared schema, 17-class metadata, floor quotas, and hashing/geometry helpers for Dataset v4_gold."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

CLASS_NAMES: list[str] = [
    "patient",            # 0
    "doctor",             # 1
    "wheelchair",         # 2
    "queue_kiosk",        # 3
    "reception_counter",  # 4
    "sanitizer_stand",    # 5
    "pccc_station",       # 6
    "medical_waste_bin",  # 7
    "water_dispenser",    # 8
    "wc_station",         # 9
    "elevator_doors",     # 10
    "hospital_bed",       # 11
    "stretcher_cart",     # 12
    "iv_stand",           # 13
    "medical_trolley",    # 14
    "vital_monitor",      # 15
    "hospital_chair",     # 16
]

NUM_CLASSES: int = len(CLASS_NAMES)
ALL_CLASS_IDS: list[int] = list(range(NUM_CLASSES))
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

HARD_NEGATIVE_CLASS_ID: int = -1
HARD_NEGATIVE_FOLDER: str = "99_hard_negatives"

CLASS_FOLDER_MAP: dict[int, str] = {
    idx: f"{idx:02d}_{name}" for idx, name in enumerate(CLASS_NAMES)
}
CLASS_FOLDER_MAP[HARD_NEGATIVE_CLASS_ID] = HARD_NEGATIVE_FOLDER

# 7 under-represented Sim classes targeted by Batch 3 Godot capture
RARE_SIM_CLASS_IDS: list[int] = [8, 9, 10, 12, 13, 14, 15]

# Section 4 of docs/specs/2026-12-14-dataset-v4-gold-rebuild.md
HIGH_AVAIL_EQUIP_IDS: set[int] = {2, 11, 16}
PERSON_CLASS_IDS: set[int] = {0, 1}
SPECIALIZED_EQUIP_IDS: set[int] = set(range(2, NUM_CLASSES)) - HIGH_AVAIL_EQUIP_IDS

TRAIN_REAL_FLOORS: dict[int, int] = {
    cid: (1200 if cid in PERSON_CLASS_IDS else (300 if cid in HIGH_AVAIL_EQUIP_IDS else 200))
    for cid in range(NUM_CLASSES)
}
VAL_REAL_FLOORS: dict[int, int] = {
    cid: (150 if cid in PERSON_CLASS_IDS else (40 if cid in HIGH_AVAIL_EQUIP_IDS else 30))
    for cid in range(NUM_CLASSES)
}
TEST_REAL_FLOORS: dict[int, int] = {
    cid: (220 if cid in PERSON_CLASS_IDS else (55 if cid in HIGH_AVAIL_EQUIP_IDS else 45))
    for cid in range(NUM_CLASSES)
}
TRAIN_SIM_FLOORS: dict[int, int] = {cid: 300 for cid in range(NUM_CLASSES)}
VAL_SIM_FLOORS: dict[int, int] = {
    cid: (80 if cid in PERSON_CLASS_IDS else 60) for cid in range(NUM_CLASSES)
}

IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def folder_for_class(class_id: int) -> str:
    """Return Tier-1 folder name for a class ID (0..16 or -1 for hard negatives)."""
    if class_id not in CLASS_FOLDER_MAP:
        raise ValueError(f"Unsupported class_id={class_id}; expected 0..16 or -1")
    return CLASS_FOLDER_MAP[class_id]


def is_roboflow_artifact(name_or_path: str | Path) -> bool:
    """Return True if filename carries Roboflow augmentation suffix `.rf.`."""
    name = Path(name_or_path).name.lower()
    return ".rf." in name


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(image_or_path: Path | Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale -> 64 bits)."""
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            im = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.int16)
    else:
        im = ImageOps.exif_transpose(image_or_path).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def dhash_to_hex(dhash: int) -> str:
    return f"{int(dhash) & ((1 << 64) - 1):016x}"


def hex_to_dhash(hex_str: str) -> int:
    return int(hex_str, 16)


def hamming_distance(a: int | str, b: int | str) -> int:
    """Compute Hamming distance between two 64-bit dHash integers or hex strings."""
    ia = int(a, 16) if isinstance(a, str) else int(a)
    ib = int(b, 16) if isinstance(b, str) else int(b)
    return (ia ^ ib).bit_count()


def iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two normalized or pixel (x1, y1, x2, y2) boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = ua + ub - inter
    return inter / denom if denom > 0.0 else 0.0


def containment_ratio(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    """Fraction of `inner` area contained inside `outer`."""
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area_inner = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if area_inner <= 0.0:
        return 0.0
    return (iw * ih) / area_inner


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """Convert normalized (x1, y1, x2, y2) into clamped (xc, yc, bw, bh)."""
    x1c = max(0.0, min(1.0, float(x1)))
    y1c = max(0.0, min(1.0, float(y1)))
    x2c = max(0.0, min(1.0, float(x2)))
    y2c = max(0.0, min(1.0, float(y2)))
    if x2c < x1c:
        x1c, x2c = x2c, x1c
    if y2c < y1c:
        y1c, y2c = y2c, y1c
    bw = max(0.0, x2c - x1c)
    bh = max(0.0, y2c - y1c)
    xc = x1c + bw * 0.5
    yc = y1c + bh * 0.5
    return (xc, yc, bw, bh)


def yolo_to_xyxy(xc: float, yc: float, bw: float, bh: float) -> tuple[float, float, float, float]:
    """Convert normalized (xc, yc, bw, bh) into clamped (x1, y1, x2, y2)."""
    x1 = max(0.0, min(1.0, float(xc) - float(bw) * 0.5))
    y1 = max(0.0, min(1.0, float(yc) - float(bh) * 0.5))
    x2 = max(0.0, min(1.0, float(xc) + float(bw) * 0.5))
    y2 = max(0.0, min(1.0, float(yc) + float(bh) * 0.5))
    return (x1, y1, x2, y2)


def ensure_tier1_dirs(out_dir: Path) -> dict[int, Path]:
    """Create Tier-1 class folders (`00_patient`..`16_hospital_chair`, `99_hard_negatives`, `manifests`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifests").mkdir(parents=True, exist_ok=True)
    mapping: dict[int, Path] = {}
    for cid, folder in CLASS_FOLDER_MAP.items():
        p = out_dir / folder
        p.mkdir(parents=True, exist_ok=True)
        mapping[cid] = p
    return mapping


def iter_images(root: Path) -> Iterable[Path]:
    """Yield all image files sorted deterministically under `root`."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
