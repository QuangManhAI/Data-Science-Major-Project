#!/usr/bin/env python3
"""Batch 1 / Task 1.2: Stage-1 Image Hygiene & Zero-Leak Deduplication Engine for Dataset v4_gold.

Checks every candidate in `data/v4_staging_by_class/manifests/candidates_manifest.jsonl`:
  - Rejects `.rf.` Roboflow artifacts
  - Resolution: `min(width, height) >= 320`
  - Sharpness: Laplacian variance `>= 25.0`
  - Aspect ratio: `max(w/h, h/w) <= 3.0`
  - Black border / letterbox fraction `<= 0.15`
  - Exact `SHA-256` & perceptual near-duplicate `dHash <= 8` check against:
      * `Test_V1_Frozen` (926 imgs)
      * `test_hospital_person_cctv_external` (207 imgs)
      * `test_giam_sat_cctv_external` (122 imgs)
      * Intra-pool deduplication (keeps highest-resolution / prior-box candidate first)

Outputs:
  - `manifests/hygiene_passed_manifest.jsonl`
  - `manifests/hygiene_report.json`
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.v4_schema import (
    CLASS_FOLDER_MAP,
    CLASS_NAMES,
    compute_dhash64,
    compute_sha256,
    dhash_to_hex,
    hamming_distance,
    hex_to_dhash,
    is_roboflow_artifact,
    iter_images,
)


def compute_laplacian_variance(gray_u8: np.ndarray) -> float:
    """Compute focus/sharpness metric via OpenCV 64-bit Laplacian variance."""
    return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())


def compute_black_border_fraction(rgb_u8: np.ndarray, dark_thresh: int = 12) -> float:
    """Estimate fraction of image area occupied by solid near-black letterbox/pillarbox borders."""
    h, w = rgb_u8.shape[:2]
    if h == 0 or w == 0:
        return 1.0
    gray = rgb_u8.mean(axis=2)
    row_dark = (gray <= dark_thresh).mean(axis=1) >= 0.96
    col_dark = (gray <= dark_thresh).mean(axis=0) >= 0.96

    # Count contiguous dark rows from top & bottom
    top = 0
    while top < h and row_dark[top]:
        top += 1
    bottom = 0
    while bottom < (h - top) and row_dark[h - 1 - bottom]:
        bottom += 1

    # Count contiguous dark cols from left & right
    left = 0
    while left < w and col_dark[left]:
        left += 1
    right = 0
    while right < (w - left) and col_dark[w - 1 - right]:
        right += 1

    inner_h = max(0, h - top - bottom)
    inner_w = max(0, w - left - right)
    border_pixels = (h * w) - (inner_h * inner_w)
    return float(border_pixels) / float(h * w)


def check_image_hygiene(
    img_path: Path,
    min_side: int = 320,
    min_laplacian_var: float = 25.0,
    max_aspect: float = 3.0,
    max_black_border: float = 0.15,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Evaluate image hygiene rules; returns (passed, failure_reasons, metrics)."""
    reasons: list[str] = []
    metrics: dict[str, Any] = {}

    if is_roboflow_artifact(img_path):
        reasons.append("roboflow_rf_artifact")

    if not img_path.is_file():
        return (False, reasons + ["missing_file"], metrics)

    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            rgb = np.asarray(im, dtype=np.uint8)
            dhash_val = compute_dhash64(im)
    except Exception as exc:
        return (False, reasons + [f"corrupt_image:{type(exc).__name__}"], metrics)

    min_dim = min(w, h)
    aspect = max(w / max(1, h), h / max(1, w))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = compute_laplacian_variance(gray)
    border_frac = compute_black_border_fraction(rgb)

    metrics = {
        "width": w,
        "height": h,
        "min_side": min_dim,
        "aspect": round(aspect, 4),
        "laplacian_var": round(lap_var, 2),
        "black_border": round(border_frac, 4),
        "dhash64": dhash_to_hex(dhash_val),
    }

    if min_dim < min_side:
        reasons.append(f"low_resolution:{min_dim}<{min_side}")
    if lap_var < min_laplacian_var:
        reasons.append(f"blurry:{lap_var:.1f}<{min_laplacian_var}")
    if aspect > max_aspect:
        reasons.append(f"extreme_aspect:{aspect:.2f}>{max_aspect}")
    if border_frac > max_black_border:
        reasons.append(f"black_border:{border_frac:.3f}>{max_black_border}")

    return (len(reasons) == 0, reasons, metrics)


def index_anchor_directories(anchor_dirs: list[Path]) -> tuple[set[str], list[tuple[int, str]]]:
    """Compute exact SHA-256 set and 64-bit dHash list for all frozen/external anchor images."""
    anchor_shas: set[str] = set()
    anchor_dhashes: list[tuple[int, str]] = []
    for adir in anchor_dirs:
        if not adir.exists():
            continue
        for img_p in iter_images(adir):
            try:
                sha = compute_sha256(img_p)
                dh = compute_dhash64(img_p)
                anchor_shas.add(sha)
                anchor_dhashes.append((dh, str(img_p)))
            except Exception:
                continue
    return anchor_shas, anchor_dhashes


def deduplicate_against_anchors(
    candidates: list[dict[str, Any]],
    anchor_dirs: list[Path],
    dhash_threshold: int = 8,
    precomputed_anchor_hashes: tuple[set[str], list[tuple[int, str]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove any candidate matching an anchor or earlier candidate by SHA-256 or dHash <= threshold.

    Deterministic priority: candidates with human OpenImages prior boxes, then larger pixel area,
    then candidate_id lexicographically.
    """
    if precomputed_anchor_hashes is not None:
        anchor_shas, anchor_dhashes = precomputed_anchor_hashes
    else:
        anchor_shas, anchor_dhashes = index_anchor_directories(anchor_dirs)

    # Sort deterministically so higher-quality / prior-box items win intra-pool collisions
    ordered = sorted(
        candidates,
        key=lambda c: (
            0 if c.get("openimages_prior_boxes") else 1,
            -(int(c.get("width", 0)) * int(c.get("height", 0))),
            str(c.get("candidate_id", "")),
        ),
    )

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_shas: set[str] = set(anchor_shas)
    kept_dhashes: list[tuple[int, str]] = []

    for rec in ordered:
        sha = str(rec.get("sha256") or "")
        if not sha and rec.get("path"):
            sha = compute_sha256(Path(rec["path"]))
            rec["sha256"] = sha

        dh_raw = rec.get("dhash64")
        if isinstance(dh_raw, int):
            dh_int = dh_raw
            rec["dhash64"] = dhash_to_hex(dh_int)
        elif isinstance(dh_raw, str) and dh_raw:
            dh_int = hex_to_dhash(dh_raw)
        else:
            dh_int = compute_dhash64(Path(rec["path"]))
            rec["dhash64"] = dhash_to_hex(dh_int)

        if sha in anchor_shas:
            rejected.append({**rec, "reject_reason": "anchor_sha256_collision"})
            continue

        if sha in seen_shas:
            rejected.append({**rec, "reject_reason": "intra_sha256_duplicate"})
            continue

        # Check perceptual dHash against anchors first
        anchor_hit = None
        for adh, apath in anchor_dhashes:
            dist = hamming_distance(dh_int, adh)
            if dist <= dhash_threshold:
                anchor_hit = (dist, apath)
                break
        if anchor_hit is not None:
            rejected.append(
                {
                    **rec,
                    "reject_reason": f"anchor_dhash_collision:dist={anchor_hit[0]}",
                    "matched_anchor": anchor_hit[1],
                }
            )
            continue

        # Check perceptual dHash against kept pool
        pool_hit = None
        for kdh, kcid in kept_dhashes:
            dist = hamming_distance(dh_int, kdh)
            if dist <= dhash_threshold:
                pool_hit = (dist, kcid)
                break
        if pool_hit is not None:
            rejected.append(
                {
                    **rec,
                    "reject_reason": f"intra_dhash_duplicate:dist={pool_hit[0]}",
                    "matched_candidate": pool_hit[1],
                }
            )
            continue

        seen_shas.add(sha)
        kept_dhashes.append((dh_int, str(rec.get("candidate_id", ""))))
        kept.append(rec)

    return kept, rejected


def run_hygiene_and_dedup(
    staging_dir: Path,
    anchor_dirs: list[Path],
    min_side: int = 320,
    min_laplacian_var: float = 25.0,
    max_aspect: float = 3.0,
    max_black_border: float = 0.15,
    dhash_threshold: int = 8,
    anchor_hashes_json: Path | None = None,
) -> dict[str, Any]:
    """Run full Stage-1 hygiene + zero-leak deduplication on a Tier-1 staging directory."""
    manifest_in = staging_dir / "manifests" / "candidates_manifest.jsonl"
    if not manifest_in.exists():
        raise FileNotFoundError(f"Candidates manifest not found: {manifest_in}")

    raw_records: list[dict[str, Any]] = []
    with manifest_in.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))

    hygiene_passed: list[dict[str, Any]] = []
    hygiene_reject_counts: Counter[str] = Counter()

    for rec in raw_records:
        img_p = Path(rec["path"])
        ok, reasons, metrics = check_image_hygiene(
            img_p,
            min_side=min_side,
            min_laplacian_var=min_laplacian_var,
            max_aspect=max_aspect,
            max_black_border=max_black_border,
        )
        if not ok:
            for r in reasons:
                hygiene_reject_counts[r.split(":")[0]] += 1
            continue
        rec_enriched = dict(rec)
        rec_enriched["width"] = metrics["width"]
        rec_enriched["height"] = metrics["height"]
        rec_enriched["laplacian_var"] = metrics["laplacian_var"]
        rec_enriched["black_border"] = metrics["black_border"]
        rec_enriched["dhash64"] = metrics["dhash64"]
        if not rec_enriched.get("sha256"):
            rec_enriched["sha256"] = compute_sha256(img_p)
        hygiene_passed.append(rec_enriched)

    precomp = None
    if anchor_hashes_json is not None and anchor_hashes_json.is_file():
        raw_ah = json.loads(anchor_hashes_json.read_text(encoding="utf-8"))
        precomp = (
            set(raw_ah.get("shas") or []),
            [(hex_to_dhash(h), str(n)) for h, n in (raw_ah.get("dhashes") or [])],
        )

    kept, dedup_rejected = deduplicate_against_anchors(
        hygiene_passed,
        anchor_dirs=anchor_dirs,
        dhash_threshold=dhash_threshold,
        precomputed_anchor_hashes=precomp,
    )

    dedup_reject_counts: Counter[str] = Counter()
    for r in dedup_rejected:
        dedup_reject_counts[str(r.get("reject_reason", "unknown")).split(":")[0]] += 1

    out_manifest = staging_dir / "manifests" / "hygiene_passed_manifest.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    per_class_counts: Counter[str] = Counter()
    per_source_counts: Counter[str] = Counter()
    with_prior_boxes = 0
    for rec in kept:
        cid = int(rec.get("target_class_id", -1))
        per_class_counts[CLASS_FOLDER_MAP.get(cid, str(cid))] += 1
        per_source_counts[str(rec.get("source", "unknown"))] += 1
        if rec.get("openimages_prior_boxes"):
            with_prior_boxes += 1

    report = {
        "input_candidates": len(raw_records),
        "hygiene_passed": len(hygiene_passed),
        "hygiene_rejected": len(raw_records) - len(hygiene_passed),
        "hygiene_reject_breakdown": dict(hygiene_reject_counts),
        "dedup_kept": len(kept),
        "dedup_rejected": len(dedup_rejected),
        "dedup_reject_breakdown": dict(dedup_reject_counts),
        "anchor_dirs_checked": [str(p) for p in anchor_dirs],
        "dhash_threshold": dhash_threshold,
        "candidates_with_openimages_prior_boxes": with_prior_boxes,
        "per_class_inventory": dict(sorted(per_class_counts.items())),
        "per_source_inventory": dict(sorted(per_source_counts.items())),
        "output_manifest": str(out_manifest),
    }
    report_path = staging_dir / "manifests" / "hygiene_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Hygiene & Zero-Leak Deduplication for Dataset v4_gold.")
    parser.add_argument("--staging-dir", type=Path, default=REPO_ROOT / "data" / "v4_staging_by_class")
    parser.add_argument(
        "--anchor-dirs",
        nargs="+",
        type=Path,
        default=[
            REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "test" / "images",
            REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "test_hospital_person_cctv_external" / "images",
            REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "test_giam_sat_cctv_external" / "images",
        ],
    )
    parser.add_argument("--min-side", type=int, default=320)
    parser.add_argument("--min-laplacian-var", type=float, default=25.0)
    parser.add_argument("--max-aspect", type=float, default=3.0)
    parser.add_argument("--max-black-border", type=float, default=0.15)
    parser.add_argument("--dhash-threshold", type=int, default=8)
    parser.add_argument("--anchor-hashes-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_hygiene_and_dedup(
        staging_dir=args.staging_dir,
        anchor_dirs=args.anchor_dirs,
        min_side=args.min_side,
        min_laplacian_var=args.min_laplacian_var,
        max_aspect=args.max_aspect,
        max_black_border=args.max_black_border,
        dhash_threshold=args.dhash_threshold,
        anchor_hashes_json=args.anchor_hashes_json,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
