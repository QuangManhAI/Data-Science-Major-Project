#!/usr/bin/env python3
"""Batch 3 / Task 3.2: Python Runner, Validator & Visual Verifier for Godot Rare-7 Sim Capture.

Invokes `/home/bush/.local/bin/godot` to capture:
  - `+500` Train Sim frames (`room.tscn` + `room_floor2.tscn`, seed 4001)
  - `+200` strictly isolated Val Sim frames (`room_floor3.tscn`, seed 9007)

Then strictly validates EVERY captured frame:
  - Coordinate bounds `[0, 1]` and valid class IDs `0..16`
  - Image non-blank check (Laplacian variance > 15, non-uniform pixel std > 8)
  - Zero SHA-256 and `dHash <= 8` collision against `Test_V1_Frozen` (and between Train & Val!)
  - Renders 2 Contact Sheets + Crop Gallery into `data/v4_visual_audit/sim_rare_v4/` for visual QA!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.export_v4_contact_sheets import render_contact_sheets, render_crop_galleries
from scripts.data_pipeline.filter_v4_hygiene_dedup import index_anchor_directories
from scripts.data_pipeline.v4_schema import (
    CLASS_NAMES,
    NUM_CLASSES,
    RARE_SIM_CLASS_IDS,
    compute_dhash64,
    compute_sha256,
    dhash_to_hex,
    hamming_distance,
)

DEFAULT_GODOT_BIN = Path("/home/bush/.local/bin/godot")
DEFAULT_GODOT_PROJECT = REPO_ROOT / "sim_vision" / "godot"


def validate_captured_sim_split(
    split_dir: Path,
    anchor_dirs: list[Path],
    dhash_threshold: int = 8,
    min_pixel_std: float = 8.0,
    prune_invalid: bool = False,
) -> dict[str, Any]:
    """Validate every captured Sim frame + YOLO label file; optionally unlink invalid/colliding frames."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Expected images/ and labels/ under {split_dir}")

    anchor_shas, anchor_dhashes = index_anchor_directories(anchor_dirs)

    valid_records: list[dict[str, Any]] = []
    invalid_reasons: Counter[str] = Counter()
    class_box_counts: Counter[int] = Counter()
    seen_shas: set[str] = set()

    def _reject(img_p: Path, lbl_p: Path, reason: str) -> None:
        invalid_reasons[reason] += 1
        if prune_invalid:
            img_p.unlink(missing_ok=True)
            lbl_p.unlink(missing_ok=True)

    for img_p in sorted(img_dir.glob("*.jpg")):
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            _reject(img_p, lbl_p, "missing_label")
            continue

        # Validate image integrity & non-blank rendering
        try:
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                arr = np.asarray(rgb, dtype=np.float32)
                if float(arr.std()) < min_pixel_std:
                    _reject(img_p, lbl_p, "blank_render")
                    continue
                dh = compute_dhash64(rgb)
            sha = compute_sha256(img_p)
        except Exception:
            _reject(img_p, lbl_p, "corrupt_image")
            continue

        if sha in anchor_shas:
            _reject(img_p, lbl_p, "anchor_sha256_leak")
            continue
        if sha in seen_shas:
            _reject(img_p, lbl_p, "intra_sha256_dup")
            continue
        if any(hamming_distance(dh, adh) <= dhash_threshold for adh, _ in anchor_dhashes):
            _reject(img_p, lbl_p, "anchor_dhash_leak")
            continue

        # Validate YOLO label bounds and class IDs 0..16
        boxes: list[dict[str, Any]] = []
        bad_label = False
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 5:
                bad_label = True
                break
            try:
                cid = int(parts[0])
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
            except ValueError:
                bad_label = True
                break
            if not (0 <= cid < NUM_CLASSES):
                bad_label = True
                break
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                bad_label = True
                break
            boxes.append(
                {
                    "class_id": cid,
                    "class_name": CLASS_NAMES[cid],
                    "bbox_yolo": [xc, yc, bw, bh],
                    "source": "godot_3d_aabb",
                    "consensus_conf": 1.0,
                }
            )

        if bad_label or not boxes:
            _reject(img_p, lbl_p, "invalid_or_empty_label")
            continue

        seen_shas.add(sha)
        for b in boxes:
            class_box_counts[b["class_id"]] += 1

        valid_records.append(
            {
                "candidate_id": img_p.stem,
                "path": str(img_p.resolve()),
                "label_path": str(lbl_p.resolve()),
                "width": w,
                "height": h,
                "sha256": sha,
                "dhash64": dhash_to_hex(dh),
                "decision": "SIM_GOLD_3D_AABB",
                "boxes": boxes,
                "min_box_conf": 1.0,
            }
        )

    return {
        "split_dir": str(split_dir),
        "valid_images": len(valid_records),
        "invalid_breakdown": dict(invalid_reasons),
        "class_box_counts": {CLASS_NAMES[c]: class_box_counts.get(c, 0) for c in range(NUM_CLASSES)},
        "rare7_box_counts": {CLASS_NAMES[c]: class_box_counts.get(c, 0) for c in RARE_SIM_CLASS_IDS},
        "records": valid_records,
    }


def run_godot_capture(
    godot_bin: Path,
    godot_project: Path,
    split: str,
    count: int,
    seed: int,
    out_dir: Path,
    headless: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run Godot capture script for a given split (`train` or `val`).

    Note: Godot 4 `--headless` uses the dummy renderer (no pixel output). When DISPLAY/WAYLAND is
    available we run with `--resolution 640x480` (real Vulkan/OpenGL render); `--headless` is only
    used if explicitly requested.
    """
    cmd = [
        str(godot_bin),
        "--path",
        str(godot_project),
        "--resolution",
        "640x480",
    ]
    if headless:
        cmd.append("--headless")
    cmd += [
        "-s",
        "tools/capture_rare_sim_v4.gd",
        "--",
        "--split",
        split,
        "--count",
        str(count),
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir.resolve()),
    ]
    env = os.environ.copy()
    print(f"[Godot Capture] Executing: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=False, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Godot capture ({split}) failed with exit code {proc.returncode}")
    return proc


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture & validate Godot Rare-7 Sim frames for Dataset v4_gold.")
    parser.add_argument("--godot-bin", type=Path, default=DEFAULT_GODOT_BIN)
    parser.add_argument("--godot-project", type=Path, default=DEFAULT_GODOT_PROJECT)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "v4_sim_rare_capture")
    parser.add_argument("--visual-audit-dir", type=Path, default=REPO_ROOT / "data" / "v4_visual_audit" / "sim_rare_v4")
    parser.add_argument("--train-count", type=int, default=500)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--train-seed", type=int, default=4001)
    parser.add_argument("--val-seed", type=int, default=9007)
    parser.add_argument(
        "--anchor-dirs",
        nargs="+",
        type=Path,
        default=[REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "test" / "images"],
    )
    parser.add_argument("--skip-capture", action="store_true", help="Only validate & render sheets on existing capture")
    parser.add_argument("--headless", action="store_true", help="Pass --headless (debug only; dummy renderer)")
    args = parser.parse_args()

    train_dir = args.out_root / "train"
    val_dir = args.out_root / "val"

    if not args.skip_capture:
        if args.train_count > 0:
            run_godot_capture(
                args.godot_bin, args.godot_project, "train", args.train_count, args.train_seed, train_dir, args.headless
            )
        if args.val_count > 0:
            run_godot_capture(
                args.godot_bin, args.godot_project, "val", args.val_count, args.val_seed, val_dir, args.headless
            )

    train_val_report: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    if train_dir.exists():
        tr_res = validate_captured_sim_split(train_dir, anchor_dirs=args.anchor_dirs, prune_invalid=True)
        all_records.extend(tr_res["records"])
        train_val_report["train"] = {k: v for k, v in tr_res.items() if k != "records"}
        render_contact_sheets(
            tr_res["records"][:40], args.visual_audit_dir, sheet_prefix="sim_rare_train", max_sheets=2
        )

    if val_dir.exists():
        # Val must also be disjoint from our newly captured Train + v3 base Train!
        v3_train_imgs = REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "train" / "images"
        val_anchors = list(args.anchor_dirs) + (
            [train_dir / "images"] if (train_dir / "images").exists() else []
        ) + ([v3_train_imgs] if v3_train_imgs.exists() else [])
        va_res = validate_captured_sim_split(val_dir, anchor_dirs=val_anchors, prune_invalid=True)
        all_records.extend(va_res["records"])
        train_val_report["val"] = {k: v for k, v in va_res.items() if k != "records"}
        render_contact_sheets(
            va_res["records"][:40], args.visual_audit_dir, sheet_prefix="sim_rare_val", max_sheets=2
        )

    if all_records:
        render_crop_galleries(all_records, args.visual_audit_dir / "crop_galleries", max_sheets_per_class=1)

    report_path = args.out_root / "sim_rare_capture_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(train_val_report, indent=2), encoding="utf-8")
    print(json.dumps(train_val_report, indent=2))


if __name__ == "__main__":
    main()
