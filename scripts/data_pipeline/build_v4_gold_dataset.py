#!/usr/bin/env python3
"""Batch 4 / Task 4.1: `v4_gold` Stratified Release Assembler & Fail-Closed 17-Class Auditor.

Builds Tier-3 flat Ultralytics dataset `data/hospital_merged_yolo26_v4/`:
  - `train/{images,labels}`: Train_V4_Real (3,500–4,500) + Train_V4_Sim (~4,215 = 3,715 base + 500 Godot rare-7)
  - `val/{images,labels}`:   Val_V4_Real (500, EXHAUSTIVE 17-cls ONLY) + Val_V4_Sim (~855 = 655 base + 200 Godot rare-7)
  - `test/{images,labels}`:  Test_V1_Frozen (926 imgs, 100% BIT-IDENTICAL SHA-256)
  - `test_v4_gold_real/{images,labels}`: NEW 700-img EXHAUSTIVE 17-class Real benchmark
  - `test_hospital_person_cctv_external/{images,labels}`: 207-img quarantined CCTV anchor (bit-identical)
  - `test_giam_sat_cctv_external/{images,labels}`: 122-img quarantined CCTV anchor (bit-identical)
  - `lists/train_v4_balanced.txt`, `lists/by_class/00_patient.txt .. 16_hospital_chair.txt`
  - `v4_image_masks.json`: per-image annotated_classes mask for Train Real (`DomainMaskedDetectionLoss`)
  - `configs/hospital_merged_v4_{balanced_17class,eval_sim,eval_real17}.yaml`
  - `dataset_audit_report.json`: FAIL-CLOSED 17-class floor + zero-leak SHA-256/dHash + Test_V1_Frozen integrity proof
  - `data/hf_release_v4_gold/hospital_merged_yolo26_v4_gold.tar.gz` + `sha256sums.txt` + `README.md`
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.export_v4_contact_sheets import apply_human_audit_overrides
from scripts.data_pipeline.v4_schema import (
    ALL_CLASS_IDS,
    CLASS_FOLDER_MAP,
    CLASS_NAMES,
    NUM_CLASSES,
    TEST_REAL_FLOORS,
    TRAIN_REAL_FLOORS,
    TRAIN_SIM_FLOORS,
    VAL_REAL_FLOORS,
    VAL_SIM_FLOORS,
    compute_dhash64,
    compute_sha256,
    dhash_to_hex,
    hamming_distance,
    hex_to_dhash,
    iter_images,
)


def _source_short_tag(source: str) -> str:
    s = source.lower()
    if s.startswith("openimages"):
        return "oi"
    if s.startswith("wikimedia"):
        return "wm"
    if s.startswith("hf_"):
        return "hf"
    if s.startswith("local"):
        return "loc"
    return "ext"


def _canonical_real_filename(rec: dict[str, Any]) -> str:
    """Create source+class-prefixed flat filename (`real_oi_02_...jpg`, `real_hn_...jpg`)."""
    cid = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(rec["candidate_id"])).strip("_")
    src_tag = _source_short_tag(str(rec.get("source", "")))
    boxes = rec.get("boxes") or []
    if rec.get("decision") == "HARD_NEGATIVE" or not boxes:
        return f"real_{src_tag}_hn_{cid}.jpg"
    # Primary class = rarest class present in boxes (helps visual inspection in flat dir)
    primary_cls = min(int(b["class_id"]) for b in boxes)
    return f"real_{src_tag}_{primary_cls:02d}_{cid}.jpg"


def allocate_v4_real_splits(
    records: list[dict[str, Any]],
    val_target: int = 500,
    test_target: int = 700,
    val_hn_target: int = 50,
    test_hn_target: int = 70,
    train_real_max: int = 4500,
    val_floors: dict[int, int] | None = None,
    test_floors: dict[int, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Stratified greedy rarest-class-first split allocator for Real v4_gold.

    Strict invariants:
      - `val_v4_real` and `test_v4_gold_real` contain ONLY `AUTO_ACCEPT_EXHAUSTIVE` and `HARD_NEGATIVE` records.
      - `AUTO_ACCEPT_PARTIAL` records go strictly into `train_v4_real` ONLY.
      - Every candidate_id appears in at most ONE split.
    """
    v_floors = val_floors if val_floors is not None else dict(VAL_REAL_FLOORS)
    t_floors = test_floors if test_floors is not None else dict(TEST_REAL_FLOORS)

    exhaustive: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []

    for rec in sorted(records, key=lambda r: (-float(r.get("min_box_conf", 0.0)), str(r.get("candidate_id", "")))):
        dec = str(rec.get("decision", ""))
        if dec == "AUTO_ACCEPT_EXHAUSTIVE" and (rec.get("boxes") or []):
            exhaustive.append(rec)
        elif dec == "HARD_NEGATIVE" and not (rec.get("boxes") or []):
            hard_negs.append(rec)
        elif dec == "AUTO_ACCEPT_PARTIAL" and (rec.get("boxes") or []):
            partial.append(rec)

    used_ids: set[str] = set()
    test_split: list[dict[str, Any]] = []
    val_split: list[dict[str, Any]] = []
    train_split: list[dict[str, Any]] = []

    test_cls_counts: Counter[int] = Counter()
    val_cls_counts: Counter[int] = Counter()

    def _box_cls_counter(rec: dict[str, Any]) -> Counter[int]:
        c: Counter[int] = Counter()
        for b in rec.get("boxes") or []:
            c[int(b["class_id"])] += 1
        return c

    def _fill_floors(
        target_list: list[dict[str, Any]],
        cls_counts: Counter[int],
        floors: dict[int, int],
        max_total_non_hn: int,
    ) -> None:
        # Greedily satisfy the rarest unmet class first using highest-confidence unused exhaustive images
        while len(target_list) < max_total_non_hn:
            unmet = [(floors[c] - cls_counts[c], c) for c in range(NUM_CLASSES) if cls_counts[c] < floors.get(c, 0)]
            if not unmet:
                break
            # Pick class with fewest remaining available candidates first
            best_cls = None
            best_avail = 10**9
            for _, c in unmet:
                avail = sum(
                    1
                    for r in exhaustive
                    if r["candidate_id"] not in used_ids
                    and any(int(b["class_id"]) == c for b in (r.get("boxes") or []))
                )
                if avail > 0 and avail < best_avail:
                    best_avail = avail
                    best_cls = c
            if best_cls is None:
                break

            # Choose the unused exhaustive image with highest count of `best_cls` + highest min_box_conf
            best_rec = None
            best_score = (-1, -1.0, "")
            for r in exhaustive:
                cid = r["candidate_id"]
                if cid in used_ids:
                    continue
                cnt = sum(1 for b in (r.get("boxes") or []) if int(b["class_id"]) == best_cls)
                if cnt <= 0:
                    continue
                # Bonus for also helping other unmet classes
                other_help = sum(
                    1
                    for _, oc in unmet
                    if oc != best_cls and any(int(b["class_id"]) == oc for b in (r.get("boxes") or []))
                )
                sc = (cnt + other_help, float(r.get("min_box_conf", 0.0)), cid)
                if sc > best_score:
                    best_score = sc
                    best_rec = r
            if best_rec is None:
                break
            used_ids.add(best_rec["candidate_id"])
            target_list.append(best_rec)
            cls_counts.update(_box_cls_counter(best_rec))

    # 1) Satisfy Test_V4_Gold_Real & Val_V4_Real floors alternately so neither starves the other
    test_non_hn_cap = max(0, test_target - test_hn_target)
    val_non_hn_cap = max(0, val_target - val_hn_target)
    _fill_floors(test_split, test_cls_counts, t_floors, test_non_hn_cap)
    _fill_floors(val_split, val_cls_counts, v_floors, val_non_hn_cap)

    # 2) Top up Test and Val to exact target non-HN counts (preferring high-confidence diverse scenes)
    for r in exhaustive:
        if r["candidate_id"] in used_ids:
            continue
        if len(test_split) < test_non_hn_cap:
            used_ids.add(r["candidate_id"])
            test_split.append(r)
            test_cls_counts.update(_box_cls_counter(r))
        elif len(val_split) < val_non_hn_cap:
            used_ids.add(r["candidate_id"])
            val_split.append(r)
            val_cls_counts.update(_box_cls_counter(r))
        else:
            break

    # 3) Allocate Hard Negatives across Test, Val, and Train
    hn_idx = 0
    while len(test_split) < test_target and hn_idx < len(hard_negs) and sum(1 for x in test_split if not x.get("boxes")) < test_hn_target:
        r = hard_negs[hn_idx]
        hn_idx += 1
        used_ids.add(r["candidate_id"])
        test_split.append(r)

    while len(val_split) < val_target and hn_idx < len(hard_negs) and sum(1 for x in val_split if not x.get("boxes")) < val_hn_target:
        r = hard_negs[hn_idx]
        hn_idx += 1
        used_ids.add(r["candidate_id"])
        val_split.append(r)

    # 4) All remaining exhaustive + ALL partial + remaining hard negatives (capped at ~400 HN) -> Train_V4_Real
    for r in exhaustive:
        if r["candidate_id"] not in used_ids and len(train_split) < train_real_max:
            used_ids.add(r["candidate_id"])
            train_split.append(r)
    for r in partial:
        if r["candidate_id"] not in used_ids and len(train_split) < train_real_max:
            used_ids.add(r["candidate_id"])
            train_split.append(r)
    train_hn_added = 0
    while hn_idx < len(hard_negs) and train_hn_added < 450 and len(train_split) < train_real_max:
        r = hard_negs[hn_idx]
        hn_idx += 1
        used_ids.add(r["candidate_id"])
        train_split.append(r)
        train_hn_added += 1

    return {
        "train_v4_real": train_split,
        "val_v4_real": val_split,
        "test_v4_gold_real": test_split,
    }


def _write_yolo_label_file(lbl_path: Path, boxes: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for b in boxes:
        cid = int(b["class_id"])
        xc, yc, bw, bh = [float(v) for v in b["bbox_yolo"]]
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _count_boxes_in_label_dir(lbl_dir: Path, filter_prefix: tuple[str, ...] | None = None) -> tuple[int, Counter[int], int, int]:
    """Return (num_images, class_box_counts, hard_neg_images, invalid_lines)."""
    img_cnt = 0
    hn_cnt = 0
    invalid = 0
    counts: Counter[int] = Counter()
    if not lbl_dir.exists():
        return (0, counts, 0, 0)
    for lp in sorted(lbl_dir.glob("*.txt")):
        if filter_prefix and not lp.name.startswith(filter_prefix):
            continue
        img_cnt += 1
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            hn_cnt += 1
            continue
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                invalid += 1
                continue
            try:
                cid = int(parts[0])
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
            except ValueError:
                invalid += 1
                continue
            if not (0 <= cid < NUM_CLASSES and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                invalid += 1
                continue
            counts[cid] += 1
    return (img_cnt, counts, hn_cnt, invalid)


def _write_data_yaml(path: Path, dataset_root_rel: str, train_rel: str, val_rel: str, test_rel: str) -> None:
    lines = [
        f"path: {dataset_root_rel}",
        f"train: {train_rel}",
        f"val: {val_rel}",
        f"test: {test_rel}",
        "",
        f"nc: {NUM_CLASSES}",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_v4_dataset(
    out_dir: Path,
    v3_test_manifest_path: Path | None = None,
    train_real_floors: dict[int, int] | None = None,
    val_real_floors: dict[int, int] | None = None,
    test_real_floors: dict[int, int] | None = None,
    train_sim_floors: dict[int, int] | None = None,
    val_sim_floors: dict[int, int] | None = None,
    dhash_threshold: int = 8,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Run strict fail-closed 17-class floor + zero-leak SHA-256/dHash + Test_V1_Frozen integrity audit."""
    tr_real_fl = train_real_floors if train_real_floors is not None else dict(TRAIN_REAL_FLOORS)
    va_real_fl = val_real_floors if val_real_floors is not None else dict(VAL_REAL_FLOORS)
    te_real_fl = test_real_floors if test_real_floors is not None else dict(TEST_REAL_FLOORS)
    tr_sim_fl = train_sim_floors if train_sim_floors is not None else dict(TRAIN_SIM_FLOORS)
    va_sim_fl = val_sim_floors if val_sim_floors is not None else dict(VAL_SIM_FLOORS)

    violations: list[str] = []

    # 1) Label & per-class box floor verification
    tr_r_n, tr_r_cnt, tr_r_hn, tr_r_inv = _count_boxes_in_label_dir(out_dir / "train" / "labels", ("real_", "pub_"))
    tr_s_n, tr_s_cnt, _, tr_s_inv = _count_boxes_in_label_dir(out_dir / "train" / "labels", ("sim_",))
    va_r_n, va_r_cnt, va_r_hn, va_r_inv = _count_boxes_in_label_dir(out_dir / "val" / "labels", ("real_", "pub_"))
    va_s_n, va_s_cnt, _, va_s_inv = _count_boxes_in_label_dir(out_dir / "val" / "labels", ("sim_",))
    te_r_n, te_r_cnt, te_r_hn, te_r_inv = _count_boxes_in_label_dir(out_dir / "test_v4_gold_real" / "labels")
    te_v1_n, te_v1_cnt, _, te_v1_inv = _count_boxes_in_label_dir(out_dir / "test" / "labels")

    total_invalid_lines = tr_r_inv + tr_s_inv + va_r_inv + va_s_inv + te_r_inv + te_v1_inv
    if total_invalid_lines > 0:
        violations.append(f"invalid_yolo_label_lines={total_invalid_lines}")

    for split_lbl, cnt_map, fl_map in [
        ("train_real", tr_r_cnt, tr_real_fl),
        ("val_real", va_r_cnt, va_real_fl),
        ("test_v4_gold_real", te_r_cnt, te_real_fl),
        ("train_sim", tr_s_cnt, tr_sim_fl),
        ("val_sim", va_s_cnt, va_sim_fl),
    ]:
        for cid, floor_v in fl_map.items():
            got = cnt_map.get(cid, 0)
            if got < floor_v:
                violations.append(f"floor_violation:{split_lbl}:{cid:02d}_{CLASS_NAMES[cid]}:{got}<{floor_v}")

    # 2) Verify Val_V4_Real & Test_V4_Gold_Real are 100% exhaustive (zero partial masks)
    masks_path = out_dir / "v4_image_masks.json"
    if masks_path.exists():
        masks = json.loads(masks_path.read_text(encoding="utf-8"))
        for split_dir_name in ("val", "test_v4_gold_real"):
            img_dir = out_dir / split_dir_name / "images"
            if img_dir.exists():
                for p in img_dir.iterdir():
                    if p.name in masks and sorted(masks[p.name]) != ALL_CLASS_IDS:
                        violations.append(f"partial_mask_in_eval_split:{split_dir_name}/{p.name}")

    # 3) Zero-Leak SHA-256 & dHash <= threshold audit across splits
    split_dirs = {
        "train": out_dir / "train" / "images",
        "val": out_dir / "val" / "images",
        "test_v1_frozen": out_dir / "test" / "images",
        "test_v4_gold_real": out_dir / "test_v4_gold_real" / "images",
        "ext_hospital_person": out_dir / "test_hospital_person_cctv_external" / "images",
        "ext_giam_sat": out_dir / "test_giam_sat_cctv_external" / "images",
    }
    split_hashes: dict[str, list[tuple[str, int, str]]] = {}
    for sname, sdir in split_dirs.items():
        entries: list[tuple[str, int, str]] = []
        if sdir.exists():
            for p in iter_images(sdir):
                entries.append((compute_sha256(p), compute_dhash64(p), p.name))
        split_hashes[sname] = entries

    sha_leaks: list[str] = []
    dhash_leaks: list[str] = []

    def _check_pair(a_name: str, b_name: str) -> None:
        a_shas = {e[0]: e[2] for e in split_hashes.get(a_name, [])}
        for sha_b, dh_b, name_b in split_hashes.get(b_name, []):
            if sha_b in a_shas:
                sha_leaks.append(f"{a_name}/{a_shas[sha_b]} == {b_name}/{name_b}")
        # Fast dHash check (check Real vs Real and Sim vs Sim separately to avoid unnecessary O(N^2) on Sim)
        a_entries = split_hashes.get(a_name, [])
        b_entries = split_hashes.get(b_name, [])
        for _, dh_b, name_b in b_entries:
            is_sim_b = name_b.startswith("sim_")
            for _, dh_a, name_a in a_entries:
                if name_a.startswith("sim_") != is_sim_b:
                    continue
                dist = hamming_distance(dh_a, dh_b)
                if dist <= dhash_threshold:
                    dhash_leaks.append(f"{a_name}/{name_a} <-> {b_name}/{name_b} (dist={dist})")
                    if len(dhash_leaks) >= 20:
                        return

    for eval_s in ("val", "test_v1_frozen", "test_v4_gold_real", "ext_hospital_person", "ext_giam_sat"):
        _check_pair("train", eval_s)
    for test_s in ("test_v1_frozen", "test_v4_gold_real", "ext_hospital_person", "ext_giam_sat"):
        _check_pair("val", test_s)
    _check_pair("test_v4_gold_real", "test_v1_frozen")

    if sha_leaks:
        violations.append(f"sha256_cross_split_leaks={len(sha_leaks)}")
    if dhash_leaks:
        violations.append(f"dhash_cross_split_leaks={len(dhash_leaks)}")

    # 4) Verify Test_V1_Frozen bit-identical SHA-256 against v3 test_manifest_sha256.json
    test_v1_verified = True
    if v3_test_manifest_path and v3_test_manifest_path.exists():
        ref = json.loads(v3_test_manifest_path.read_text(encoding="utf-8"))
        ref_files = ref.get("files", ref) if isinstance(ref, dict) else {}
        for rel_p, expected_sha in ref_files.items():
            if not isinstance(expected_sha, str):
                continue
            cand_p = out_dir / rel_p
            if not cand_p.is_file():
                test_v1_verified = False
                violations.append(f"test_v1_missing:{rel_p}")
                break
            if compute_sha256(cand_p) != expected_sha:
                test_v1_verified = False
                violations.append(f"test_v1_sha_drift:{rel_p}")
                break

    audit_passed = len(violations) == 0
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "v4_gold",
        "audit_passed": audit_passed,
        "violations": violations,
        "splits": {
            "train_real": {"images": tr_r_n, "hard_negatives": tr_r_hn, "boxes_per_class": {CLASS_NAMES[c]: tr_r_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "train_sim": {"images": tr_s_n, "boxes_per_class": {CLASS_NAMES[c]: tr_s_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "val_real": {"images": va_r_n, "hard_negatives": va_r_hn, "boxes_per_class": {CLASS_NAMES[c]: va_r_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "val_sim": {"images": va_s_n, "boxes_per_class": {CLASS_NAMES[c]: va_s_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "test_v4_gold_real": {"images": te_r_n, "hard_negatives": te_r_hn, "boxes_per_class": {CLASS_NAMES[c]: te_r_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "test_v1_frozen": {"images": te_v1_n, "bit_identical_sha256": test_v1_verified, "boxes_per_class": {CLASS_NAMES[c]: te_v1_cnt.get(c, 0) for c in range(NUM_CLASSES)}},
            "ext_hospital_person": {"images": len(split_hashes["ext_hospital_person"])},
            "ext_giam_sat": {"images": len(split_hashes["ext_giam_sat"])},
        },
        "leakage_audit": {
            "dhash_threshold": dhash_threshold,
            "sha256_leaks_count": len(sha_leaks),
            "sha256_leaks_sample": sha_leaks[:10],
            "dhash_leaks_count": len(dhash_leaks),
            "dhash_leaks_sample": dhash_leaks[:10],
        },
        "invalid_yolo_lines": total_invalid_lines,
    }

    (out_dir / "dataset_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if fail_closed and not audit_passed:
        raise RuntimeError(f"v4_gold FAIL-CLOSED AUDIT FAILED ({len(violations)} violations): {violations[:10]}")
    return report


def build_v4_gold_dataset(
    autolabel_records: list[dict[str, Any]],
    out_dir: Path,
    v3_base_dir: Path | None = None,
    sim_rare_dir: Path | None = None,
    overrides_path: Path | None = None,
    configs_dir: Path | None = None,
    release_dir: Path | None = None,
    val_target: int = 500,
    test_target: int = 700,
    val_hn_target: int = 50,
    test_hn_target: int = 70,
    train_real_max: int = 4500,
    train_real_floors: dict[int, int] | None = None,
    val_real_floors: dict[int, int] | None = None,
    test_real_floors: dict[int, int] | None = None,
    train_sim_floors: dict[int, int] | None = None,
    val_sim_floors: dict[int, int] | None = None,
    package_archive: bool = True,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Assemble full Tier-3 `hospital_merged_yolo26_v4/`, run fail-closed audit, and optionally package archive."""
    patched = apply_human_audit_overrides(autolabel_records, overrides_path)
    splits = allocate_v4_real_splits(
        patched,
        val_target=val_target,
        test_target=test_target,
        val_hn_target=val_hn_target,
        test_hn_target=test_hn_target,
        train_real_max=train_real_max,
        val_floors=val_real_floors,
        test_floors=test_real_floors,
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in (
        "train/images", "train/labels",
        "val/images", "val/labels",
        "test/images", "test/labels",
        "test_v4_gold_real/images", "test_v4_gold_real/labels",
        "lists/by_class",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    image_masks: dict[str, list[int]] = {}
    split_assignments: dict[str, str] = {}
    by_class_lists: dict[int, list[str]] = defaultdict(list)

    # 1) Write Real splits (train_v4_real -> train, val_v4_real -> val, test_v4_gold_real -> test_v4_gold_real)
    real_dest_map = {
        "train_v4_real": ("train", True),
        "val_v4_real": ("val", False),
        "test_v4_gold_real": ("test_v4_gold_real", False),
    }
    for s_key, (folder_name, record_mask) in real_dest_map.items():
        for rec in splits[s_key]:
            fname = _canonical_real_filename(rec)
            src_p = Path(rec["path"])
            dst_img = out_dir / folder_name / "images" / fname
            dst_lbl = out_dir / folder_name / "labels" / f"{Path(fname).stem}.txt"
            shutil.copy2(src_p, dst_img)
            _write_yolo_label_file(dst_lbl, rec.get("boxes") or [])
            split_assignments[rec["candidate_id"]] = s_key
            if record_mask:
                ann = sorted({int(c) for c in (rec.get("annotated_classes") or ALL_CLASS_IDS)})
                image_masks[fname] = ann
            else:
                image_masks[fname] = list(ALL_CLASS_IDS)
            if folder_name == "train":
                for cid in sorted({int(b["class_id"]) for b in (rec.get("boxes") or [])}):
                    by_class_lists[cid].append(f"./../train/images/{fname}")

    # 2) Copy base Sim train (3,715) & val (655) + bit-identical Test_V1_Frozen & 2 CCTV anchors from v3_base_dir
    if v3_base_dir and v3_base_dir.exists():
        for sp in ("train", "val"):
            src_im_dir = v3_base_dir / sp / "images"
            src_lb_dir = v3_base_dir / sp / "labels"
            if src_im_dir.exists():
                for p in sorted(src_im_dir.iterdir()):
                    if p.is_file() and p.name.startswith("sim_"):
                        shutil.copy2(p, out_dir / sp / "images" / p.name)
                        lp = src_lb_dir / f"{p.stem}.txt"
                        if lp.exists():
                            shutil.copy2(lp, out_dir / sp / "labels" / lp.name)
                            if sp == "train":
                                cids = {
                                    int(ln.split()[0])
                                    for ln in lp.read_text(encoding="utf-8").splitlines()
                                    if ln.strip()
                                }
                                for cid in sorted(cids):
                                    by_class_lists[cid].append(f"./../train/images/{p.name}")

        # Bit-identical regression anchors
        for anchor_folder in ("test", "test_hospital_person_cctv_external", "test_giam_sat_cctv_external"):
            src_a = v3_base_dir / anchor_folder
            if src_a.exists():
                dst_a = out_dir / anchor_folder
                if dst_a.exists():
                    shutil.rmtree(dst_a)
                shutil.copytree(src_a, dst_a, copy_function=shutil.copy2)

        v3_manifest = v3_base_dir / "test_manifest_sha256.json"
        if v3_manifest.exists():
            shutil.copy2(v3_manifest, out_dir / "test_manifest_sha256.json")

    # 3) Copy Godot Rare-7 Sim capture (+500 train, +200 val)
    if sim_rare_dir and sim_rare_dir.exists():
        for sp in ("train", "val"):
            src_im_dir = sim_rare_dir / sp / "images"
            src_lb_dir = sim_rare_dir / sp / "labels"
            if src_im_dir.exists():
                for p in sorted(src_im_dir.glob("*.jpg")):
                    lp = src_lb_dir / f"{p.stem}.txt"
                    if not lp.exists():
                        continue
                    shutil.copy2(p, out_dir / sp / "images" / p.name)
                    shutil.copy2(lp, out_dir / sp / "labels" / lp.name)
                    if sp == "train":
                        cids = {
                            int(ln.split()[0])
                            for ln in lp.read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        }
                        for cid in sorted(cids):
                            by_class_lists[cid].append(f"./../train/images/{p.name}")

    # 4) Write v4_image_masks.json + lists/*.txt + lists/by_class/*.txt + YAML configs
    (out_dir / "v4_image_masks.json").write_text(json.dumps(image_masks, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "split_assignments.json").write_text(json.dumps(split_assignments, indent=2, sort_keys=True), encoding="utf-8")

    train_all = sorted(p.name for p in (out_dir / "train" / "images").iterdir() if p.is_file())
    train_real = [n for n in train_all if not n.startswith("sim_")]
    train_sim = [n for n in train_all if n.startswith("sim_")]
    val_all = sorted(p.name for p in (out_dir / "val" / "images").iterdir() if p.is_file())
    val_real = [n for n in val_all if not n.startswith("sim_")]
    val_sim = [n for n in val_all if n.startswith("sim_")]
    test_v4_real = sorted(p.name for p in (out_dir / "test_v4_gold_real" / "images").iterdir() if p.is_file())

    def _write_list(rel_path: str, prefix: str, names: list[str]) -> None:
        (out_dir / rel_path).write_text("\n".join(f"{prefix}{n}" for n in names) + ("\n" if names else ""), encoding="utf-8")

    _write_list("lists/train_v4_balanced.txt", "./../train/images/", train_all)
    _write_list("lists/train_real.txt", "./../train/images/", train_real)
    _write_list("lists/train_sim.txt", "./../train/images/", train_sim)
    _write_list("lists/val_1x.txt", "./../val/images/", val_all)
    _write_list("lists/val_real.txt", "./../val/images/", val_real)
    _write_list("lists/val_sim.txt", "./../val/images/", val_sim)
    _write_list("lists/test_v4_gold_real.txt", "./../test_v4_gold_real/images/", test_v4_real)

    for cid in range(NUM_CLASSES):
        folder = CLASS_FOLDER_MAP[cid]
        entries = sorted(set(by_class_lists.get(cid, [])))
        (out_dir / "lists" / "by_class" / f"{folder}.txt").write_text(
            "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8"
        )

    # Local + repo YAML configs
    _write_data_yaml(out_dir / "data_balanced.yaml", ".", "lists/train_v4_balanced.txt", "val/images", "test/images")
    _write_data_yaml(out_dir / "data_eval_sim.yaml", ".", "lists/train_v4_balanced.txt", "lists/val_sim.txt", "test/images")
    _write_data_yaml(out_dir / "data_eval_real17.yaml", ".", "lists/train_v4_balanced.txt", "lists/val_real.txt", "test_v4_gold_real/images")

    if configs_dir is not None:
        rel_root = "data/hospital_merged_yolo26_v4"
        _write_data_yaml(configs_dir / "hospital_merged_v4_balanced_17class.yaml", rel_root, "lists/train_v4_balanced.txt", "val/images", "test/images")
        _write_data_yaml(configs_dir / "hospital_merged_v4_eval_sim.yaml", rel_root, "lists/train_v4_balanced.txt", "lists/val_sim.txt", "test/images")
        _write_data_yaml(configs_dir / "hospital_merged_v4_eval_real17.yaml", rel_root, "lists/train_v4_balanced.txt", "lists/val_real.txt", "test_v4_gold_real/images")

    # 5) Fail-Closed Audit Gate
    v3_ref_manifest = (v3_base_dir / "test_manifest_sha256.json") if v3_base_dir else None
    report = audit_v4_dataset(
        out_dir=out_dir,
        v3_test_manifest_path=v3_ref_manifest,
        train_real_floors=train_real_floors,
        val_real_floors=val_real_floors,
        test_real_floors=test_real_floors,
        train_sim_floors=train_sim_floors,
        val_sim_floors=val_sim_floors,
        fail_closed=fail_closed,
    )

    # 6) Package single-file release archive + SHA-256 checksums
    if package_archive and release_dir is not None:
        release_dir.mkdir(parents=True, exist_ok=True)
        tar_path = release_dir / "hospital_merged_yolo26_v4_gold.tar.gz"
        print(f"[v4_gold] Packaging {out_dir} -> {tar_path} ...")
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir, arcname="hospital_merged_yolo26_v4")

        shutil.copy2(out_dir / "dataset_audit_report.json", release_dir / "dataset_audit_report.json")
        if (out_dir / "test_manifest_sha256.json").exists():
            shutil.copy2(out_dir / "test_manifest_sha256.json", release_dir / "test_manifest_sha256.json")
        else:
            (release_dir / "test_manifest_sha256.json").write_text("{}", encoding="utf-8")

        readme = (
            "# Hospital Vision 17-Class Real + Sim Dataset (`v4_gold`)\n\n"
            f"- Generated UTC: `{report['generated_at_utc']}`\n"
            f"- Audit Passed: `{report['audit_passed']}`\n"
            f"- Train Real: `{report['splits']['train_real']['images']}` imgs "
            f"(Hard Negatives: `{report['splits']['train_real']['hard_negatives']}`)\n"
            f"- Train Sim: `{report['splits']['train_sim']['images']}` imgs\n"
            f"- Val Real (Exhaustive 17-cls): `{report['splits']['val_real']['images']}` imgs\n"
            f"- Val Sim: `{report['splits']['val_sim']['images']}` imgs\n"
            f"- Test_V4_Gold_Real (Exhaustive 17-cls): `{report['splits']['test_v4_gold_real']['images']}` imgs\n"
            f"- Test_V1_Frozen (Bit-Identical Anchor): `{report['splits']['test_v1_frozen']['images']}` imgs\n"
            f"- Zero-Leak SHA-256 / dHash<=8 Collisions: `{report['leakage_audit']['sha256_leaks_count']}` / `{report['leakage_audit']['dhash_leaks_count']}`\n"
        )
        (release_dir / "README.md").write_text(readme, encoding="utf-8")

        checksum_files = [
            "hospital_merged_yolo26_v4_gold.tar.gz",
            "README.md",
            "dataset_audit_report.json",
            "test_manifest_sha256.json",
        ]
        sha_lines = [f"{compute_sha256(release_dir / fn)}  {fn}" for fn in checksum_files]
        (release_dir / "sha256sums.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
        print(f"[v4_gold] Packaged release artifacts in {release_dir}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble, audit (fail-closed), and package Dataset v4_gold.")
    parser.add_argument(
        "--autolabel-manifest",
        type=Path,
        default=REPO_ROOT / "data" / "v4_staging_by_class" / "manifests" / "autolabel_results.jsonl",
    )
    parser.add_argument(
        "--overrides-json",
        type=Path,
        default=REPO_ROOT / "data" / "v4_visual_audit" / "v4_human_audit_overrides.json",
    )
    parser.add_argument("--v3-base-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    parser.add_argument("--sim-rare-dir", type=Path, default=REPO_ROOT / "data" / "v4_sim_rare_capture")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v4")
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--release-dir", type=Path, default=REPO_ROOT / "data" / "hf_release_v4_gold")
    parser.add_argument("--val-target", type=int, default=500)
    parser.add_argument("--test-target", type=int, default=700)
    parser.add_argument("--train-real-max", type=int, default=4500)
    parser.add_argument("--no-package", action="store_true")
    parser.add_argument("--allow-audit-fail", action="store_true", help="Write report without raising on floor violation (diagnostics only)")
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    with args.autolabel_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    report = build_v4_gold_dataset(
        autolabel_records=records,
        out_dir=args.out_dir,
        v3_base_dir=args.v3_base_dir,
        sim_rare_dir=args.sim_rare_dir,
        overrides_path=args.overrides_json,
        configs_dir=args.configs_dir,
        release_dir=args.release_dir,
        val_target=args.val_target,
        test_target=args.test_target,
        train_real_max=args.train_real_max,
        package_archive=not args.no_package,
        fail_closed=not args.allow_audit_fail,
    )
    print(json.dumps(report["splits"], indent=2))
    print(f"AUDIT PASSED: {report['audit_passed']}")


if __name__ == "__main__":
    main()
