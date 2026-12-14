#!/usr/bin/env python3
"""Unit & integration tests for Dataset v4_gold pipeline (Batches 1–4)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image, ImageDraw

import torch

from scripts.data_pipeline import autolabel_v4_dual_consensus as autolabel
from scripts.data_pipeline import build_v4_gold_dataset as builder
from scripts.data_pipeline import capture_v4_rare_sim as sim_capture
from scripts.data_pipeline import export_v4_contact_sheets as visual_audit
from scripts.data_pipeline import fetch_v4_real_candidates as fetcher
from scripts.data_pipeline import filter_v4_hygiene_dedup as hygiene
from scripts.data_pipeline import v4_schema
from scripts.eval import eval_hospital_merged as eval_mod
from scripts.train import finetune_hospital_merged as train_mod


def _make_textured_image(
    path: Path,
    size: tuple[int, int] = (480, 360),
    seed: int = 0,
    black_border_px: int = 0,
    solid: bool = False,
) -> Path:
    """Create a sharp, textured RGB image (or blurry solid image / letterboxed image) for tests."""
    rng = np.random.default_rng(seed)
    w, h = size
    if solid:
        arr = np.full((h, w, 3), 120, dtype=np.uint8)
    else:
        arr = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
        # Add structured geometric blocks so different seeds have distinct dHashes
        im = Image.fromarray(arr, mode="RGB")
        dr = ImageDraw.Draw(im)
        for k in range(6):
            x1 = int(rng.integers(0, w // 2))
            y1 = int(rng.integers(0, h // 2))
            x2 = min(w - 1, x1 + int(rng.integers(w // 6, w // 2)))
            y2 = min(h - 1, y1 + int(rng.integers(h // 6, h // 2)))
            color = tuple(int(c) for c in rng.integers(0, 255, size=3))
            dr.rectangle([x1, y1, x2, y2], fill=color, outline=(255, 255, 255), width=2)
        arr = np.array(im, dtype=np.uint8)

    if black_border_px > 0:
        arr[:black_border_px, :, :] = 0
        arr[-black_border_px:, :, :] = 0
        arr[:, :black_border_px, :] = 0
        arr[:, -black_border_px:, :] = 0

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)
    return path


# ---------------------------------------------------------------------------
# Batch 1 Tests: Tier-1 routing, OpenImages MIDs + prior boxes, Wikimedia 429, Hygiene & Dedup
# ---------------------------------------------------------------------------


def test_tier1_class_folder_routing(tmp_path: Path) -> None:
    dirs = v4_schema.ensure_tier1_dirs(tmp_path)
    assert len(dirs) == 18  # 17 classes + hard negatives
    assert (tmp_path / "00_patient").is_dir()
    assert (tmp_path / "16_hospital_chair").is_dir()
    assert (tmp_path / "99_hard_negatives").is_dir()
    assert (tmp_path / "manifests").is_dir()
    assert v4_schema.folder_for_class(0) == "00_patient"
    assert v4_schema.folder_for_class(15) == "15_vital_monitor"
    assert v4_schema.folder_for_class(-1) == "99_hard_negatives"
    with pytest.raises(ValueError):
        v4_schema.folder_for_class(99)


def test_openimages_include_exclude_and_prior_boxes() -> None:
    labels = {
        # Good wheelchair image with human-drawn box
        "img_wc": {"/m/0qmmr", "/m/0hpnr"},
        # Excluded: X-ray noise MID even though it has Hospital MID
        "img_xray": {"/m/0hpnr", "/m/0gsv4q"},
        # Excluded: Wheelchair racing sports MID
        "img_sport": {"/m/0qmmr", "/m/03gtxz"},
        # Generic bed WITHOUT hospital context -> rejected
        "img_home_bed": {"/m/03ssj5"},
        # Hospital bed WITH hospital context + prior box -> kept with prior box!
        "img_hosp_bed": {"/m/03ssj5", "/m/0hpnr"},
        # Hard negative: empty hospital corridor (no person, no equipment)
        "img_empty_hosp": {"/m/0hpnr"},
        # Hard negative: home living room + TV distractor (no person, no hospital)
        "img_home_tv": {"/m/039l3v", "/m/07c52"},
    }
    bboxes = {
        "img_wc": [
            {"mid": "/m/0qmmr", "xmin": 0.1, "xmax": 0.5, "ymin": 0.2, "ymax": 0.8, "is_depiction": 0},
            # Depiction box must be dropped
            {"mid": "/m/0qmmr", "xmin": 0.6, "xmax": 0.9, "ymin": 0.2, "ymax": 0.8, "is_depiction": 1},
        ],
        "img_hosp_bed": [
            {"mid": "/m/03ssj5", "xmin": 0.05, "xmax": 0.95, "ymin": 0.3, "ymax": 0.9, "is_depiction": 0},
        ],
        "img_home_bed": [
            {"mid": "/m/03ssj5", "xmin": 0.1, "xmax": 0.9, "ymin": 0.2, "ymax": 0.8, "is_depiction": 0},
        ],
    }

    selected = fetcher.filter_openimages_records(labels, bboxes, per_class_cap=50, hard_neg_cap=50)
    by_id = {r["image_id"]: r for r in selected}

    assert "img_xray" not in by_id
    assert "img_sport" not in by_id
    assert "img_home_bed" not in by_id

    assert "img_wc" in by_id
    assert by_id["img_wc"]["target_class_id"] == 2
    assert len(by_id["img_wc"]["openimages_prior_boxes"]) == 1
    assert by_id["img_wc"]["openimages_prior_boxes"][0]["class_id"] == 2

    assert "img_hosp_bed" in by_id
    assert by_id["img_hosp_bed"]["target_class_id"] == 11
    assert len(by_id["img_hosp_bed"]["openimages_prior_boxes"]) == 1

    # Hard negative images routed to -1 (99_hard_negatives)
    assert "img_home_tv" in by_id
    assert by_id["img_home_tv"]["target_class_id"] == -1


def test_wikimedia_429_exponential_backoff() -> None:
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "2"})
    resp_503 = MagicMock(status_code=503, headers={})
    resp_200 = MagicMock(status_code=200, headers={})
    resp_200.json.return_value = {"query": {"categorymembers": [{"title": "File:Hospital_IV.jpg"}]}}

    fake_session = MagicMock()
    fake_session.get.side_effect = [resp_429, resp_503, resp_200]
    sleeps: list[float] = []

    res = fetcher.wikimedia_api_request(
        {"action": "query", "list": "categorymembers"},
        session=fake_session,
        min_delay_s=0.6,
        max_retries=5,
        sleep_fn=lambda s: sleeps.append(s),
        state={"last_ts": 0.0},
    )
    assert res["query"]["categorymembers"][0]["title"] == "File:Hospital_IV.jpg"
    assert len(sleeps) >= 2
    assert sleeps[0] >= 2.0  # respected Retry-After on 429


def test_image_hygiene_checks(tmp_path: Path) -> None:
    good = _make_textured_image(tmp_path / "clean_hosp.jpg", size=(640, 480), seed=1)
    ok, reasons, metrics = hygiene.check_image_hygiene(good)
    assert ok is True and reasons == []
    assert metrics["min_side"] == 480

    # Reject .rf. artifact
    rf_img = _make_textured_image(tmp_path / "img_jpg.rf.abcdef1234.jpg", size=(640, 480), seed=2)
    ok_rf, reasons_rf, _ = hygiene.check_image_hygiene(rf_img)
    assert ok_rf is False and "roboflow_rf_artifact" in reasons_rf

    # Reject tiny image
    tiny = _make_textured_image(tmp_path / "tiny.jpg", size=(200, 200), seed=3)
    ok_tiny, reasons_tiny, _ = hygiene.check_image_hygiene(tiny)
    assert ok_tiny is False and any(r.startswith("low_resolution") for r in reasons_tiny)

    # Reject blurry solid image
    blurry = _make_textured_image(tmp_path / "blurry.jpg", size=(640, 480), solid=True)
    ok_blur, reasons_blur, _ = hygiene.check_image_hygiene(blurry)
    assert ok_blur is False and any(r.startswith("blurry") for r in reasons_blur)

    # Reject extreme aspect ratio
    wide = _make_textured_image(tmp_path / "wide.jpg", size=(1500, 350), seed=4)
    ok_wide, reasons_wide, _ = hygiene.check_image_hygiene(wide)
    assert ok_wide is False and any(r.startswith("extreme_aspect") for r in reasons_wide)

    # Reject heavy black border (> 15%)
    bordered = _make_textured_image(tmp_path / "bordered.jpg", size=(640, 480), seed=5, black_border_px=80)
    ok_b, reasons_b, _ = hygiene.check_image_hygiene(bordered)
    assert ok_b is False and any(r.startswith("black_border") for r in reasons_b)


def test_zero_leak_deduplication_against_anchors_and_intra_pool(tmp_path: Path) -> None:
    anchor_dir = tmp_path / "anchor_test"
    pool_dir = tmp_path / "pool"

    anchor_img = _make_textured_image(anchor_dir / "anchor_001.jpg", size=(640, 480), seed=42)
    # 1) Exact copy of anchor -> must be rejected via SHA-256
    exact_copy = pool_dir / "cand_exact.jpg"
    exact_copy.parent.mkdir(parents=True, exist_ok=True)
    exact_copy.write_bytes(anchor_img.read_bytes())

    # 2) Re-encoded near-duplicate of anchor (different bytes/SHA-256, same dHash <= 8) -> rejected via dHash!
    near_copy = pool_dir / "cand_near.jpg"
    with Image.open(anchor_img) as im:
        im.resize((600, 450), Image.Resampling.BILINEAR).save(near_copy, format="JPEG", quality=75)

    # 3) Distinct image A + its re-encoded intra-pool duplicate A_dup
    img_a = _make_textured_image(pool_dir / "cand_a.jpg", size=(800, 600), seed=100)
    img_a_dup = pool_dir / "cand_a_dup.jpg"
    with Image.open(img_a) as im:
        im.resize((400, 300), Image.Resampling.BILINEAR).save(img_a_dup, format="JPEG", quality=80)

    # 4) Distinct image B
    img_b = _make_textured_image(pool_dir / "cand_b.jpg", size=(640, 480), seed=200)

    cands = [
        {"candidate_id": "exact", "path": str(exact_copy), "width": 640, "height": 480},
        {"candidate_id": "near", "path": str(near_copy), "width": 600, "height": 450},
        {"candidate_id": "a_hi", "path": str(img_a), "width": 800, "height": 600},
        {"candidate_id": "a_lo", "path": str(img_a_dup), "width": 400, "height": 300},
        {"candidate_id": "b", "path": str(img_b), "width": 640, "height": 480},
    ]

    kept, rejected = hygiene.deduplicate_against_anchors(cands, anchor_dirs=[anchor_dir], dhash_threshold=8)
    kept_ids = {r["candidate_id"] for r in kept}
    rej_map = {r["candidate_id"]: r["reject_reason"] for r in rejected}

    assert kept_ids == {"a_hi", "b"}
    assert rej_map["exact"] == "anchor_sha256_collision"
    assert rej_map["near"].startswith("anchor_dhash_collision")
    assert rej_map["a_lo"].startswith("intra_dhash_duplicate")


# ---------------------------------------------------------------------------
# Batch 2 Tests: 3-Priority Box Merging, Dual-Consensus Routing, Crop Galleries & Overrides
# ---------------------------------------------------------------------------


def test_merge_three_priority_proposals_prefers_openimages_over_yolo_over_gdino() -> None:
    oi_boxes = [
        {"class_id": 2, "bbox_yolo": [0.5, 0.5, 0.3, 0.4], "source": "openimages_human_gt"},
    ]
    yolo_boxes = [
        # Overlaps Priority-1 wheelchair as chair (same exclusive group {2, 16}) -> must lose to Priority 1!
        {"class_id": 16, "bbox_yolo": [0.51, 0.5, 0.3, 0.4], "proposal_conf": 0.92},
        # Tight person box (Priority 2) -> must win over Priority 3!
        {"class_id": 0, "bbox_yolo": [0.2, 0.5, 0.15, 0.5], "proposal_conf": 0.90},
    ]
    gdino_boxes = [
        # Overlaps Priority-2 person as doctor -> must lose to Priority 2!
        {"class_id": 1, "bbox_yolo": [0.2, 0.5, 0.16, 0.5], "proposal_conf": 0.95},
        # Unique non-COCO IV stand (Priority 3) -> must be kept!
        {"class_id": 13, "bbox_yolo": [0.8, 0.5, 0.1, 0.6], "proposal_conf": 0.60},
        # Stacked vital_monitor on medical_trolley -> DIFFERENT groups, BOTH must be kept!
        {"class_id": 14, "bbox_yolo": [0.75, 0.65, 0.2, 0.4], "proposal_conf": 0.70},
        {"class_id": 15, "bbox_yolo": [0.75, 0.50, 0.15, 0.2], "proposal_conf": 0.65},
    ]

    merged = autolabel.merge_three_priority_proposals(oi_boxes, yolo_boxes, gdino_boxes, iou_thresh=0.55)
    by_cls = {b["class_id"]: b for b in merged}
    assert set(by_cls.keys()) == {2, 0, 13, 14, 15}
    assert by_cls[2]["source_priority"] == 1
    assert by_cls[0]["source_priority"] == 2
    assert by_cls[13]["source_priority"] == 3


def test_classify_consensus_decision_17cls_routing() -> None:
    # 1) Non-photo -> AUTO_REJECT
    r_rej = autolabel.classify_consensus_decision_17cls(
        scene_info={"is_real_photo": False, "exhaustive_17cls": True},
        verified_boxes=[],
    )
    assert r_rej["decision"] == "AUTO_REJECT"

    # 2) Clean zero-object corridor -> HARD_NEGATIVE with full 0..16 mask
    r_hn = autolabel.classify_consensus_decision_17cls(
        scene_info={"is_real_photo": True, "exhaustive_17cls": True, "unlabeled_person_present": False},
        verified_boxes=[],
        target_class_id=-1,
    )
    assert r_hn["decision"] == "HARD_NEGATIVE"
    assert r_hn["annotated_classes"] == list(range(17))

    # 3) Exhaustive dual-consensus -> AUTO_ACCEPT_EXHAUSTIVE
    good_boxes = [
        {"class_id": 1, "bbox_yolo": [0.3, 0.5, 0.2, 0.6], "qwen_label": "doctor", "qwen_conf": 0.95, "siglip_conf": 0.85, "source_priority": 2},
        {"class_id": 11, "bbox_yolo": [0.7, 0.6, 0.4, 0.3], "qwen_label": "hospital_bed", "qwen_conf": 0.90, "siglip_conf": 0.80, "source_priority": 1},
    ]
    r_ex = autolabel.classify_consensus_decision_17cls(
        scene_info={"is_real_photo": True, "exhaustive_17cls": True, "unlabeled_person_present": False},
        verified_boxes=good_boxes,
    )
    assert r_ex["decision"] == "AUTO_ACCEPT_EXHAUSTIVE"
    assert r_ex["annotated_classes"] == list(range(17))
    assert len(r_ex["accepted_boxes"]) == 2

    # 4) Partial scene (exhaustive=False) -> AUTO_ACCEPT_PARTIAL with explicit class subset
    r_part = autolabel.classify_consensus_decision_17cls(
        scene_info={"is_real_photo": True, "exhaustive_17cls": False, "unlabeled_person_present": False},
        verified_boxes=good_boxes,
    )
    assert r_part["decision"] == "AUTO_ACCEPT_PARTIAL"
    assert r_part["annotated_classes"] == [1, 11]

    # 5) Borderline box -> QUARANTINE_REVIEW
    borderline = [
        {"class_id": 6, "bbox_yolo": [0.5, 0.5, 0.1, 0.2], "qwen_label": "pccc_station", "qwen_conf": 0.50, "siglip_conf": 0.40, "source_priority": 3},
    ]
    r_q = autolabel.classify_consensus_decision_17cls(
        scene_info={"is_real_photo": True, "exhaustive_17cls": True},
        verified_boxes=borderline,
    )
    assert r_q["decision"] == "QUARANTINE_REVIEW"


def test_crop_galleries_contact_sheets_and_overrides(tmp_path: Path) -> None:
    img1 = _make_textured_image(tmp_path / "img1.jpg", size=(640, 480), seed=11)
    img2 = _make_textured_image(tmp_path / "img2.jpg", size=(640, 480), seed=12)

    records = [
        {
            "candidate_id": "cand_001",
            "path": str(img1),
            "decision": "AUTO_ACCEPT_EXHAUSTIVE",
            "annotated_classes": list(range(17)),
            "min_box_conf": 0.62,
            "boxes": [
                {"class_id": 0, "class_name": "patient", "bbox_yolo": [0.3, 0.5, 0.2, 0.4], "consensus_conf": 0.62, "source": "yolo26x"},
                {"class_id": 11, "class_name": "hospital_bed", "bbox_yolo": [0.6, 0.6, 0.4, 0.3], "consensus_conf": 0.91, "source": "openimages_human_gt"},
            ],
        },
        {
            "candidate_id": "cand_002",
            "path": str(img2),
            "decision": "QUARANTINE_REVIEW",
            "annotated_classes": [0],
            "min_box_conf": 0.41,
            "boxes": [
                {"class_id": 0, "class_name": "patient", "bbox_yolo": [0.5, 0.5, 0.3, 0.5], "consensus_conf": 0.41, "source": "yolo26x"},
            ],
        },
    ]

    # Verify declarative human audit overrides (relabel, delete, add, force_decision, drop)
    overrides = {
        "drop_ids": [],
        "relabel_boxes": {"cand_002": {"0": "doctor"}},
        "delete_boxes": {"cand_001": [1]},
        "add_boxes": {"cand_001": [{"class_id": 13, "bbox_yolo": [0.8, 0.5, 0.1, 0.5]}]},
        "force_decision": {"cand_002": "AUTO_ACCEPT_EXHAUSTIVE"},
    }
    patched = visual_audit.apply_human_audit_overrides(records, overrides)
    by_id = {r["candidate_id"]: r for r in patched}
    assert [b["class_id"] for b in by_id["cand_001"]["boxes"]] == [0, 13]
    assert by_id["cand_002"]["boxes"][0]["class_id"] == 1
    assert by_id["cand_002"]["decision"] == "AUTO_ACCEPT_EXHAUSTIVE"

    # Render Crop Galleries & Contact Sheets
    audit_dir = tmp_path / "visual_audit"
    summary = visual_audit.export_all_visual_audit(
        records=records,
        audit_dir=audit_dir,
        overrides_path=None,
        split_assignments={"cand_001": "val_v4_real"},
    )
    assert (audit_dir / "crop_galleries" / "00_patient_lowconf_001.jpg").is_file()
    assert (audit_dir / "contact_sheets" / "val_v4_real" / "val_v4_real_001.jpg").is_file()
    assert (audit_dir / "contact_sheets" / "quarantine" / "quarantine_001.jpg").is_file()
    assert (audit_dir / "v4_human_audit_overrides.json").is_file()
    assert summary["crop_galleries"]["00_patient"] == 1


# ---------------------------------------------------------------------------
# Batch 3 Tests: Godot Rare-7 Sim Capture Validator
# ---------------------------------------------------------------------------


def test_validate_captured_sim_split_rejects_bad_coords_blank_and_anchor_leaks(tmp_path: Path) -> None:
    anchor_dir = tmp_path / "anchor"
    sim_dir = tmp_path / "sim_split"
    (sim_dir / "images").mkdir(parents=True)
    (sim_dir / "labels").mkdir(parents=True)

    anchor_img = _make_textured_image(anchor_dir / "test_sim_01.jpg", size=(640, 480), seed=55)

    # 1) Clean valid frame with rare classes 9 and 12
    _make_textured_image(sim_dir / "images" / "sim_good.jpg", size=(640, 480), seed=56)
    (sim_dir / "labels" / "sim_good.txt").write_text("9 0.5 0.5 0.2 0.3\n12 0.2 0.6 0.25 0.2\n", encoding="utf-8")

    # 2) Blank render frame -> rejected
    _make_textured_image(sim_dir / "images" / "sim_blank.jpg", size=(640, 480), solid=True)
    (sim_dir / "labels" / "sim_blank.txt").write_text("10 0.5 0.5 0.3 0.4\n", encoding="utf-8")

    # 3) Out-of-range class ID 19 -> rejected
    _make_textured_image(sim_dir / "images" / "sim_badcls.jpg", size=(640, 480), seed=57)
    (sim_dir / "labels" / "sim_badcls.txt").write_text("19 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 4) Anchor SHA-256 leak -> rejected
    (sim_dir / "images" / "sim_leak.jpg").write_bytes(anchor_img.read_bytes())
    (sim_dir / "labels" / "sim_leak.txt").write_text("8 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = sim_capture.validate_captured_sim_split(sim_dir, anchor_dirs=[anchor_dir], dhash_threshold=8)
    assert res["valid_images"] == 1
    assert res["rare7_box_counts"]["wc_station"] == 1
    assert res["rare7_box_counts"]["stretcher_cart"] == 1
    assert res["invalid_breakdown"]["blank_render"] == 1
    assert res["invalid_breakdown"]["invalid_or_empty_label"] == 1
    assert res["invalid_breakdown"]["anchor_sha256_leak"] == 1


# ---------------------------------------------------------------------------
# Batch 4 Tests: v4_gold Assembler, Fail-Closed Audit, Per-Image Masks & Real-17 Eval
# ---------------------------------------------------------------------------


def test_build_v4_gold_dataset_end_to_end_and_fail_closed(tmp_path: Path) -> None:
    # Create synthetic staging real images covering all 17 classes across train, val, test + partial + hard negatives
    stage_dir = tmp_path / "staging"
    records: list[dict] = []
    seed_counter = 500

    # Create 3 exhaustive images per class (1 for test, 1 for val, 1 for train) -> 51 exhaustive images
    for cid in range(17):
        for copy_i in range(3):
            seed_counter += 1
            p = _make_textured_image(stage_dir / f"ex_c{cid:02d}_{copy_i}.jpg", size=(480, 360), seed=seed_counter)
            records.append(
                {
                    "candidate_id": f"oi_c{cid:02d}_{copy_i}",
                    "source": "openimages_train",
                    "target_class_id": cid,
                    "path": str(p),
                    "decision": "AUTO_ACCEPT_EXHAUSTIVE",
                    "annotated_classes": list(range(17)),
                    "min_box_conf": 0.92 - 0.01 * copy_i,
                    "boxes": [
                        {"class_id": cid, "class_name": v4_schema.CLASS_NAMES[cid], "bbox_yolo": [0.5, 0.5, 0.3, 0.3], "consensus_conf": 0.90},
                    ],
                }
            )

    # Create 3 hard negative images (1 test, 1 val, 1 train)
    for hn_i in range(3):
        seed_counter += 1
        p = _make_textured_image(stage_dir / f"hn_{hn_i}.jpg", size=(480, 360), seed=seed_counter)
        records.append(
            {
                "candidate_id": f"oi_hn_{hn_i}",
                "source": "openimages_val",
                "target_class_id": -1,
                "path": str(p),
                "decision": "HARD_NEGATIVE",
                "annotated_classes": list(range(17)),
                "min_box_conf": 1.0,
                "boxes": [],
            }
        )

    # Create 2 partial images -> MUST land in train_v4_real ONLY!
    for part_i in range(2):
        seed_counter += 1
        p = _make_textured_image(stage_dir / f"part_{part_i}.jpg", size=(480, 360), seed=seed_counter)
        records.append(
            {
                "candidate_id": f"wm_part_{part_i}",
                "source": "wikimedia_commons",
                "target_class_id": 13,
                "path": str(p),
                "decision": "AUTO_ACCEPT_PARTIAL",
                "annotated_classes": [0, 13],
                "min_box_conf": 0.78,
                "boxes": [
                    {"class_id": 13, "class_name": "iv_stand", "bbox_yolo": [0.4, 0.5, 0.15, 0.6], "consensus_conf": 0.78},
                ],
            }
        )

    # Create tiny mock v3_base_dir (Sim train/val + Test_V1_Frozen)
    v3_dir = tmp_path / "v3_base"
    for sp in ("train", "val", "test"):
        (v3_dir / sp / "images").mkdir(parents=True)
        (v3_dir / sp / "labels").mkdir(parents=True)
    seed_counter += 1
    _make_textured_image(v3_dir / "train" / "images" / "sim_tr_01.jpg", size=(480, 360), seed=seed_counter)
    (v3_dir / "train" / "labels" / "sim_tr_01.txt").write_text(
        "\n".join(f"{c} 0.5 0.5 0.1 0.1" for c in range(17)) + "\n", encoding="utf-8"
    )
    seed_counter += 1
    _make_textured_image(v3_dir / "val" / "images" / "sim_va_01.jpg", size=(480, 360), seed=seed_counter)
    (v3_dir / "val" / "labels" / "sim_va_01.txt").write_text(
        "\n".join(f"{c} 0.5 0.5 0.1 0.1" for c in range(17)) + "\n", encoding="utf-8"
    )
    seed_counter += 1
    t_img = _make_textured_image(v3_dir / "test" / "images" / "sim_te_01.jpg", size=(480, 360), seed=seed_counter)
    t_lbl = v3_dir / "test" / "labels" / "sim_te_01.txt"
    t_lbl.write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    (v3_dir / "test_manifest_sha256.json").write_text(
        json.dumps(
            {
                "files": {
                    "test/images/sim_te_01.jpg": v4_schema.compute_sha256(t_img),
                    "test/labels/sim_te_01.txt": v4_schema.compute_sha256(t_lbl),
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "v4_out"
    cfg_dir = tmp_path / "configs"
    rel_dir = tmp_path / "release"
    unit_floors = {c: 1 for c in range(17)}

    report = builder.build_v4_gold_dataset(
        autolabel_records=records,
        out_dir=out_dir,
        v3_base_dir=v3_dir,
        configs_dir=cfg_dir,
        release_dir=rel_dir,
        val_target=18,
        test_target=18,
        val_hn_target=1,
        test_hn_target=1,
        train_real_floors=unit_floors,
        val_real_floors=unit_floors,
        test_real_floors=unit_floors,
        train_sim_floors=unit_floors,
        val_sim_floors=unit_floors,
        package_archive=True,
        fail_closed=True,
    )
    assert report["audit_passed"] is True
    assert report["splits"]["test_v1_frozen"]["bit_identical_sha256"] is True
    assert report["leakage_audit"]["sha256_leaks_count"] == 0
    assert report["leakage_audit"]["dhash_leaks_count"] == 0
    assert (out_dir / "lists" / "by_class" / "13_iv_stand.txt").is_file()
    assert (cfg_dir / "hospital_merged_v4_balanced_17class.yaml").is_file()
    assert (rel_dir / "hospital_merged_yolo26_v4_gold.tar.gz").is_file()
    assert (rel_dir / "sha256sums.txt").is_file()

    # Verify partial records landed strictly in train and have subset masks [0, 13]
    masks = json.loads((out_dir / "v4_image_masks.json").read_text(encoding="utf-8"))
    partial_keys = [k for k, v in masks.items() if v == [0, 13]]
    assert len(partial_keys) == 2
    for pk in partial_keys:
        assert (out_dir / "train" / "images" / pk).is_file()
        assert not (out_dir / "val" / "images" / pk).exists()
        assert not (out_dir / "test_v4_gold_real" / "images" / pk).exists()

    # Verify fail-closed rejects a floor violation!
    too_high = {c: 999 for c in range(17)}
    with pytest.raises(RuntimeError, match="FAIL-CLOSED AUDIT FAILED"):
        builder.audit_v4_dataset(
            out_dir=out_dir,
            train_real_floors=too_high,
            val_real_floors=unit_floors,
            test_real_floors=unit_floors,
            train_sim_floors=unit_floors,
            val_sim_floors=unit_floors,
            fail_closed=True,
        )


def test_trainer_per_image_masks_and_domain_pure_tiers() -> None:
    image_masks = {
        "real_wm_13_001.jpg": [0, 13],
        "real_oi_02_002.jpg": list(range(17)),
    }
    im_files = [
        "/tmp/sim_train_001.jpg",
        "/tmp/pub_h2_train_001.jpg",
        "/tmp/real_wm_13_001.jpg",
        "/tmp/real_oi_02_002.jpg",
    ]
    mask = train_mod.build_domain_mask(
        im_files, nc=17, device=torch.device("cpu"), dtype=torch.float32, image_masks=image_masks
    )
    # 0: sim -> all 17 active
    assert mask[0, 0].sum().item() == 17.0
    # 1: legacy pub_h2 -> classes 0, 1 active (backward compatible!)
    assert mask[1, 0, :2].sum().item() == 2.0
    assert mask[1, 0, 2:].sum().item() == 0.0
    # 2: partial v4 real -> ONLY classes 0 and 13 active!
    assert mask[2, 0, 0].item() == 1.0
    assert mask[2, 0, 13].item() == 1.0
    assert mask[2, 0].sum().item() == 2.0
    # 3: exhaustive v4 real -> all 17 active!
    assert mask[3, 0].sum().item() == 17.0

    # DomainPureMosaic tier signatures isolate partial masks cleanly from exhaustive masks
    assert train_mod.domain_tier_of_path(im_files[0], image_masks) == "sim"
    assert train_mod.domain_tier_of_path(im_files[1], image_masks) == "pub_2cls"
    assert train_mod.domain_tier_of_path(im_files[2], image_masks) == "mask_0,13"
    assert train_mod.domain_tier_of_path(im_files[3], image_masks) == "mask_0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"


def test_eval_hard_negative_fp_rate(tmp_path: Path) -> None:
    lbl_hn_clean = tmp_path / "hn1.txt"
    lbl_hn_clean.write_text("", encoding="utf-8")
    lbl_hn_fp = tmp_path / "hn2.txt"
    lbl_hn_fp.write_text("", encoding="utf-8")
    lbl_pos = tmp_path / "pos.txt"
    lbl_pos.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    samples = [
        {"lbl_path": lbl_hn_clean, "width": 640, "height": 480, "pred_cls": np.array([15]), "pred_confs": np.array([0.10])},
        {"lbl_path": lbl_hn_fp, "width": 640, "height": 480, "pred_cls": np.array([15, 0]), "pred_confs": np.array([0.60, 0.30])},
        {"lbl_path": lbl_pos, "width": 640, "height": 480, "pred_cls": np.array([0]), "pred_confs": np.array([0.90])},
    ]
    res = eval_mod.evaluate_hard_negative_fp_rate(samples, op_conf=0.25, equip_conf_override={15: 0.45})
    assert res["hard_negative_images"] == 2
    assert res["images_with_fp"] == 1
    assert res["fp_image_rate_pct"] == 50.0
    assert res["total_fp_boxes"] == 2
    assert res["per_class_fp_boxes"]["vital_monitor"] == 1
    assert res["per_class_fp_boxes"]["patient"] == 1


def test_transformers_v5_feature_tensor_extraction_and_gdino_kiosk_mapping() -> None:
    class _FakePoolOut:
        def __init__(self, t: torch.Tensor):
            self.pooler_output = t

    raw = torch.randn(3, 16)
    assert torch.equal(autolabel._extract_feature_tensor(raw), raw)
    assert torch.equal(autolabel._extract_feature_tensor(_FakePoolOut(raw)), raw)
    assert autolabel._map_gdino_label_to_class("kiosk") == 3
    assert autolabel._map_gdino_label_to_class("water dispenser") == 8
    assert autolabel._map_gdino_label_to_class("sanitizer dispenser") == 5
    assert autolabel._map_gdino_label_to_class("medical trolley") == 14
    assert autolabel._map_gdino_label_to_class("patient monitor") == 15


def test_parse_qwen_json_compact_and_verbose() -> None:
    compact = '```json\n{"real_photo":true,"exhaustive":true,"missing_person":false,"b":[[0,"doctor",0.95],[2,"wheelchair",0.88]]}\n```'
    res_c = autolabel._parse_qwen_json(compact)
    assert res_c["is_real_photo"] is True
    assert res_c["exhaustive_17cls"] is True
    assert res_c["unlabeled_person_present"] is False
    assert len(res_c["boxes"]) == 2
    assert res_c["boxes"][0] == {"id": 0, "label": "doctor", "conf": 0.95}
    assert res_c["boxes"][1] == {"id": 2, "label": "wheelchair", "conf": 0.88}

    verbose = '{"is_real_photo": false, "exhaustive_17cls": false, "boxes": [{"id": 1, "label": "patient", "conf": 0.9}]}'
    res_v = autolabel._parse_qwen_json(verbose)
    assert res_v["is_real_photo"] is False
    assert res_v["boxes"][0]["label"] == "patient"
