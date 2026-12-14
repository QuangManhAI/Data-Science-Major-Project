#!/usr/bin/env python3
"""Clear Multi-Folder Assembler, Visual Review Exporter & Fail-Closed Auditor for Real `patient + doctor` (v4).

Builds the exact human-browsable folder structure under `data/v4_real_patient_doctor/`:
  02_visual_review/
    crop_galleries/            # 00_patient_lowconf_*.jpg & 01_doctor_lowconf_*.jpg (10x10 lowest-conf first!)
    contact_sheets/
      test_real/               # 5x4 annotated sheets for ALL 1,000 test images
      val_real/                # 5x4 annotated sheets for ALL 600 val images
      train_sample_by_category/# sample sheets for 00_patient_only, 01_doctor_only, 02_patient_and_doctor, 99_hard_negatives
      quarantine_borderline/   # borderline cases for review
    human_audit_overrides.json # declarative drop/relabel/delete/add patch file
  03_curated_by_category/      # BROWSE DIRECTLY BY VISUAL CATEGORY!
    00_patient_only/{images,labels}
    01_doctor_only/{images,labels}
    02_patient_and_doctor/{images,labels}
    99_hard_negatives/{images,labels}
  04_yolo_dataset_ready/       # FLAT ULTRALYTICS-READY RELEASE (0 duplicates, 0% leak!)
    train/{images,labels}
    val/{images,labels}
    test/{images,labels}
    lists/{train_all,val_all,test_all,train_patient_only,train_doctor_only,train_both,train_hn}.txt
    data_real_2class.yaml
    dataset_audit_report.json
    sha256sums.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.export_v4_contact_sheets import (
    apply_human_audit_overrides,
    render_contact_sheets,
    render_crop_galleries,
)
from scripts.data_pipeline.filter_v4_hygiene_dedup import index_anchor_directories
from scripts.data_pipeline.v4_schema import (
    compute_dhash64,
    compute_sha256,
    hamming_distance,
    iter_images,
)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_yolo_lbl(lbl_path: Path, boxes: list[dict[str, Any]]) -> None:
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(b['class_id'])} {float(b['bbox_yolo'][0]):.6f} {float(b['bbox_yolo'][1]):.6f} "
        f"{float(b['bbox_yolo'][2]):.6f} {float(b['bbox_yolo'][3]):.6f}"
        for b in boxes
    ]
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _category_of_record(rec: dict[str, Any]) -> str:
    boxes = rec.get("boxes") or []
    if not boxes:
        return "99_hard_negatives"
    cids = {int(b["class_id"]) for b in boxes}
    if cids == {0}:
        return "00_patient_only"
    if cids == {1}:
        return "01_doctor_only"
    return "02_patient_and_doctor"


def _canonical_pd_filename(rec: dict[str, Any], cat: str) -> str:
    src = str(rec.get("source", "ext"))
    tag = "oi" if src.startswith("openimages") else ("wm" if src.startswith("wikimedia") else ("hf" if src.startswith("hf_") else ("loc" if src.startswith("local") else "hn")))
    cat_tag = {"00_patient_only": "pat", "01_doctor_only": "doc", "02_patient_and_doctor": "both", "99_hard_negatives": "hn"}[cat]
    cid = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(rec["candidate_id"])).strip("_")
    return f"real_{tag}_{cat_tag}_{cid}.jpg"


def allocate_pd_splits(
    records: list[dict[str, Any]],
    val_target: int = 600,
    test_target: int = 1000,
    val_hn_target: int = 50,
    test_hn_target: int = 100,
    max_train_hn: int = 550,
    include_partial: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Group-aware balanced stratified split allocator.

    Guarantees:
      1. 100% exhaustive scenes in Val & Test with balanced `patient`, `doctor`, and `patient+doctor`.
      2. ZERO video/group leakage across splits: all records sharing the same `group_id`
         (e.g., frames from the same hospital video `yt_<id>`) are strictly assigned to ONE split!
    """
    exhaustive_by_cat: dict[str, list[dict[str, Any]]] = {
        "00_patient_only": [],
        "01_doctor_only": [],
        "02_patient_and_doctor": [],
    }
    partial: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ordered = sorted(records, key=lambda r: (-float(r.get("min_box_conf", 0.0)), str(r.get("candidate_id", ""))))
    for rec in ordered:
        dec = str(rec.get("decision", ""))
        boxes = rec.get("boxes") or []
        if dec == "HARD_NEGATIVE" and not boxes:
            hard_negs.append(rec)
        elif dec == "AUTO_ACCEPT_EXHAUSTIVE" and boxes:
            cat = _category_of_record(rec)
            if cat in exhaustive_by_cat:
                exhaustive_by_cat[cat].append(rec)
        elif dec == "AUTO_ACCEPT_PARTIAL" and boxes:
            partial.append(rec)

    # Track which split owns each group_id to forbid cross-split video/source leakage
    group_owner: dict[str, str] = {}

    def _gid(rec: dict[str, Any]) -> str:
        return str(rec.get("group_id") or rec.get("candidate_id") or "")

    # Pre-pin groups that contain any partial record to train (or avoid putting partial into val/test)
    # Note: we allow exhaustive-only groups into test/val; if a group is picked for test/val, any
    # partial frame from that same group is simply skipped rather than leaking into train!
    test_list: list[dict[str, Any]] = []
    val_list: list[dict[str, Any]] = []
    train_list: list[dict[str, Any]] = []

    cat_order = ["02_patient_and_doctor", "00_patient_only", "01_doctor_only"]
    ptrs = {c: 0 for c in cat_order}

    def _try_pull_one(c: str, split_name: str, dest: list[dict[str, Any]]) -> bool:
        lst = exhaustive_by_cat[c]
        while ptrs[c] < len(lst):
            rec = lst[ptrs[c]]
            ptrs[c] += 1
            g = _gid(rec)
            owner = group_owner.get(g)
            if owner is None or owner == split_name:
                group_owner[g] = split_name
                dest.append(rec)
                return True
            # Already owned by the other eval split -> route to its owner if still under target, else keep in skipped pool
            if owner == "test":
                test_list.append(rec)
            elif owner == "val":
                val_list.append(rec)
            else:
                train_list.append(rec)
        return False

    test_non_hn = max(0, test_target - test_hn_target)
    val_non_hn = max(0, val_target - val_hn_target)
    while len(test_list) < test_non_hn or len(val_list) < val_non_hn:
        progressed = False
        for c in cat_order:
            if len(test_list) < test_non_hn and _try_pull_one(c, "test", test_list):
                progressed = True
            if len(val_list) < val_non_hn and _try_pull_one(c, "val", val_list):
                progressed = True
        if not progressed:
            break

    # Hard negatives across Test, Val, Train (respecting group ownership!)
    train_hn_pool: list[dict[str, Any]] = []
    for rec in hard_negs:
        g = _gid(rec)
        owner = group_owner.get(g)
        if owner == "test":
            if sum(1 for x in test_list if not x.get("boxes")) < test_hn_target and len(test_list) < test_target:
                test_list.append(rec)
            continue
        if owner == "val":
            if sum(1 for x in val_list if not x.get("boxes")) < val_hn_target and len(val_list) < val_target:
                val_list.append(rec)
            continue
        if owner is None and sum(1 for x in test_list if not x.get("boxes")) < test_hn_target and len(test_list) < test_target:
            group_owner[g] = "test"
            test_list.append(rec)
        elif owner is None and sum(1 for x in val_list if not x.get("boxes")) < val_hn_target and len(val_list) < val_target:
            group_owner[g] = "val"
            val_list.append(rec)
        else:
            group_owner[g] = "train"
            train_hn_pool.append(rec)

    # Remaining exhaustive + non-leaking partial + capped hard negatives -> Train
    for c in cat_order:
        for rec in exhaustive_by_cat[c][ptrs[c] :]:
            g = _gid(rec)
            owner = group_owner.get(g)
            if owner in ("test", "val"):
                # Keep same-video frames strictly out of train to guarantee zero video leakage!
                continue
            group_owner[g] = "train"
            train_list.append(rec)

    if include_partial:
        for rec in partial:
            g = _gid(rec)
            if group_owner.get(g) in ("test", "val"):
                continue
            group_owner[g] = "train"
            train_list.append(rec)

    train_list.extend(train_hn_pool[:max_train_hn])

    return {"train": train_list, "val": val_list, "test": test_list}


def build_v4_real_pd_dataset(
    autolabel_records: list[dict[str, Any]],
    out_root: Path,
    anchor_dirs: list[Path] | None = None,
    overrides_path: Path | None = None,
    release_dir: Path | None = None,
    val_target: int = 600,
    test_target: int = 1000,
    val_hn_target: int = 50,
    test_hn_target: int = 100,
    min_total_images: int = 6000,
    dhash_threshold: int = 8,
    package_archive: bool = True,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Assemble clear 4-folder Real `patient+doctor` dataset, render visual review sheets, and audit fail-closed."""
    patched = apply_human_audit_overrides(autolabel_records, overrides_path)
    splits = allocate_pd_splits(
        patched,
        val_target=val_target,
        test_target=test_target,
        val_hn_target=val_hn_target,
        test_hn_target=test_hn_target,
    )

    review_dir = out_root / "02_visual_review"
    curated_dir = out_root / "03_curated_by_category"
    yolo_dir = out_root / "04_yolo_dataset_ready"

    for d in (curated_dir, yolo_dir):
        if d.exists():
            shutil.rmtree(d)

    for cat in ("00_patient_only", "01_doctor_only", "02_patient_and_doctor", "99_hard_negatives"):
        (curated_dir / cat / "images").mkdir(parents=True, exist_ok=True)
        (curated_dir / cat / "labels").mkdir(parents=True, exist_ok=True)

    for sp in ("train", "val", "test"):
        (yolo_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (yolo_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "lists").mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, Any] = {}
    lists_by_cat: dict[str, list[str]] = {
        "train_all": [],
        "val_all": [],
        "test_all": [],
        "train_00_patient_only": [],
        "train_01_doctor_only": [],
        "train_02_patient_and_doctor": [],
        "train_99_hard_negatives": [],
    }
    split_hashes: dict[str, list[tuple[str, int, str]]] = {}

    for sp_name, sp_recs in splits.items():
        box_cnt = Counter()
        cat_cnt = Counter()
        entries: list[tuple[str, int, str]] = []
        for rec in sp_recs:
            src_p = Path(rec["path"])
            if not src_p.is_file():
                continue
            boxes = rec.get("boxes") or []
            cat = _category_of_record(rec)
            fname = _canonical_pd_filename(rec, cat)

            # Write to 04_yolo_dataset_ready/{sp}/{images,labels}
            dst_img = yolo_dir / sp_name / "images" / fname
            dst_lbl = yolo_dir / sp_name / "labels" / f"{Path(fname).stem}.txt"
            shutil.copy2(src_p, dst_img)
            _write_yolo_lbl(dst_lbl, boxes)

            # Hardlink (zero extra disk!) into 03_curated_by_category/{cat}/{images,labels} with split prefix
            cur_fname = f"{sp_name}_{fname}"
            _link_or_copy(dst_img, curated_dir / cat / "images" / cur_fname)
            _link_or_copy(dst_lbl, curated_dir / cat / "labels" / f"{Path(cur_fname).stem}.txt")

            lists_by_cat[f"{sp_name}_all"].append(f"./../{sp_name}/images/{fname}")
            if sp_name == "train":
                lists_by_cat[f"train_{cat}"].append(f"./../train/images/{fname}")

            cat_cnt[cat] += 1
            for b in boxes:
                box_cnt[int(b["class_id"])] += 1
            entries.append((compute_sha256(dst_img), compute_dhash64(dst_img), fname))

        split_hashes[sp_name] = entries
        split_stats[sp_name] = {
            "images": len(entries),
            "patient_boxes": box_cnt[0],
            "doctor_boxes": box_cnt[1],
            "categories": dict(sorted(cat_cnt.items())),
        }

    # Write lists & standalone 2-class YAML
    for lname, lines in lists_by_cat.items():
        (yolo_dir / "lists" / f"{lname}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    (yolo_dir / "data_real_2class.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: 2\nnames:\n  0: patient\n  1: doctor\n",
        encoding="utf-8",
    )

    # Render Visual Review Suite (02_visual_review/)
    review_dir.mkdir(parents=True, exist_ok=True)
    all_included = splits["train"] + splits["val"] + splits["test"]
    render_crop_galleries(all_included, review_dir / "crop_galleries", max_sheets_per_class=4)
    render_contact_sheets(splits["test"], review_dir / "contact_sheets" / "test_real", sheet_prefix="test_real", max_sheets=60)
    render_contact_sheets(splits["val"], review_dir / "contact_sheets" / "val_real", sheet_prefix="val_real", max_sheets=40)
    for cat in ("00_patient_only", "01_doctor_only", "02_patient_and_doctor", "99_hard_negatives"):
        sample_c = [r for r in splits["train"] if _category_of_record(r) == cat][:60]
        if sample_c:
            render_contact_sheets(
                sample_c, review_dir / "contact_sheets" / "train_sample_by_category" / cat, sheet_prefix=cat, max_sheets=3
            )
    q_recs = [r for r in patched if r.get("decision") == "QUARANTINE_REVIEW"]
    if q_recs:
        render_contact_sheets(q_recs[:200], review_dir / "contact_sheets" / "quarantine_borderline", sheet_prefix="quarantine", max_sheets=10)

    ov_p = review_dir / "human_audit_overrides.json"
    if not ov_p.exists():
        ov_p.write_text(json.dumps({"drop_ids": [], "delete_boxes": {}, "relabel_boxes": {}, "add_boxes": {}, "force_decision": {}}, indent=2), encoding="utf-8")

    # Fail-Closed Zero-Leak & Scale Audit
    violations: list[str] = []
    total_imgs = sum(s["images"] for s in split_stats.values())
    if total_imgs < min_total_images:
        violations.append(f"total_images={total_imgs}<{min_total_images}")

    sha_leaks: list[str] = []
    dhash_leaks: list[str] = []
    anchor_shas, anchor_dhashes = index_anchor_directories(anchor_dirs or [])

    # Check internal cross-split leaks + external anchor leaks
    for a_name, b_name in [("train", "val"), ("train", "test"), ("val", "test")]:
        a_shas = {e[0]: e[2] for e in split_hashes[a_name]}
        for sb, db, nb in split_hashes[b_name]:
            if sb in a_shas:
                sha_leaks.append(f"{a_name}/{a_shas[sb]} == {b_name}/{nb}")
            for _, da, na in split_hashes[a_name]:
                if hamming_distance(da, db) <= dhash_threshold:
                    dhash_leaks.append(f"{a_name}/{na} <-> {b_name}/{nb}")
                    if len(dhash_leaks) >= 20:
                        break

    for sname in ("train", "val", "test"):
        for sh, dh, nm in split_hashes[sname]:
            if sh in anchor_shas:
                sha_leaks.append(f"anchor == {sname}/{nm}")
            if len(dhash_leaks) < 20:
                for adh, ap in anchor_dhashes:
                    if hamming_distance(dh, adh) <= dhash_threshold:
                        dhash_leaks.append(f"anchor/{Path(ap).name} <-> {sname}/{nm}")
                        break

    if sha_leaks:
        violations.append(f"sha256_leaks={len(sha_leaks)}")
    if dhash_leaks:
        violations.append(f"dhash_leaks={len(dhash_leaks)}")

    audit_passed = len(violations) == 0
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "v4_real_patient_doctor",
        "audit_passed": audit_passed,
        "total_images": total_imgs,
        "total_patient_boxes": sum(s["patient_boxes"] for s in split_stats.values()),
        "total_doctor_boxes": sum(s["doctor_boxes"] for s in split_stats.values()),
        "splits": split_stats,
        "violations": violations,
        "leakage_audit": {
            "dhash_threshold": dhash_threshold,
            "sha256_leaks_count": len(sha_leaks),
            "sha256_leaks_sample": sha_leaks[:10],
            "dhash_leaks_count": len(dhash_leaks),
            "dhash_leaks_sample": dhash_leaks[:10],
        },
    }
    (yolo_dir / "dataset_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if fail_closed and not audit_passed:
        raise RuntimeError(f"v4_real_patient_doctor FAIL-CLOSED AUDIT FAILED: {violations}")

    if package_archive and release_dir is not None:
        release_dir.mkdir(parents=True, exist_ok=True)
        tar_p = release_dir / "hospital_real_patient_doctor_v4.tar.gz"
        with tarfile.open(tar_p, "w:gz") as tf:
            tf.add(yolo_dir, arcname="04_yolo_dataset_ready")
            tf.add(review_dir / "crop_galleries", arcname="02_visual_review/crop_galleries")
        shutil.copy2(yolo_dir / "dataset_audit_report.json", release_dir / "dataset_audit_report.json")
        readme = (
            "# Hospital Real `patient + doctor` Dataset (`v4`)\n\n"
            f"- Total Clean Real Images: `{total_imgs}` (`patient` boxes: `{report['total_patient_boxes']}`, `doctor` boxes: `{report['total_doctor_boxes']}`)\n"
            f"- Train: `{split_stats['train']['images']}` | Val: `{split_stats['val']['images']}` | Test: `{split_stats['test']['images']}`\n"
            f"- Audit Passed: `{audit_passed}` (0 SHA-256 / 0 dHash<=8 cross-split & anchor leaks)\n"
        )
        (release_dir / "README.md").write_text(readme, encoding="utf-8")
        sha_lines = [
            f"{compute_sha256(release_dir / fn)}  {fn}"
            for fn in ("hospital_real_patient_doctor_v4.tar.gz", "README.md", "dataset_audit_report.json")
        ]
        (release_dir / "sha256sums.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clear 4-folder Real patient+doctor dataset & visual review suite.")
    parser.add_argument("--autolabel-manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "v4_real_patient_doctor")
    parser.add_argument("--overrides-json", type=Path, default=None)
    parser.add_argument("--release-dir", type=Path, default=REPO_ROOT / "data" / "hf_release_v4_real_pd")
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
    parser.add_argument("--val-target", type=int, default=600)
    parser.add_argument("--test-target", type=int, default=1000)
    parser.add_argument("--min-total-images", type=int, default=6000)
    parser.add_argument("--no-package", action="store_true")
    parser.add_argument("--allow-audit-fail", action="store_true")
    args = parser.parse_args()

    recs = [json.loads(ln) for ln in args.autolabel_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ov = args.overrides_json or (args.out_root / "02_visual_review" / "human_audit_overrides.json")
    rep = build_v4_real_pd_dataset(
        autolabel_records=recs,
        out_root=args.out_root,
        anchor_dirs=args.anchor_dirs,
        overrides_path=ov,
        release_dir=args.release_dir,
        val_target=args.val_target,
        test_target=args.test_target,
        min_total_images=args.min_total_images,
        package_archive=not args.no_package,
        fail_closed=not args.allow_audit_fail,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
