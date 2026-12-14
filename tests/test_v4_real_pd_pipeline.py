#!/usr/bin/env python3
"""Unit tests for the focused 6k+ Real `patient + doctor` dataset pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.data_pipeline import autolabel_v4_real_pd as pd_label
from scripts.data_pipeline import build_v4_real_pd_dataset as pd_build
from scripts.data_pipeline import fetch_v4_real_pd as pd_fetch


def _make_img(path: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(360, 480, 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    dr = ImageDraw.Draw(im)
    for _ in range(5):
        x1, y1 = int(rng.integers(0, 240)), int(rng.integers(0, 180))
        x2, y2 = min(479, x1 + int(rng.integers(60, 200))), min(359, y1 + int(rng.integers(60, 150)))
        dr.rectangle([x1, y1, x2, y2], fill=tuple(int(c) for c in rng.integers(0, 255, size=3)), outline=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="JPEG", quality=90)
    return path


def test_select_openimages_pd_candidates_filters_noise_and_ranks_roles() -> None:
    labels = {
        "img_doc": {"/m/05t4q", "/m/01g317"},           # Physician + Person -> clinical rank 0
        "img_hosp_p": {"/m/0hpnr", "/m/01g317"},        # Hospital + Person -> clinical rank 1
        "img_xray": {"/m/05t4q", "/m/0gsv4q"},          # Excluded X-ray noise!
        "img_empty_hosp": {"/m/0hpnr"},                 # Empty hospital -> hard negative
        "img_empty_office": {"/m/021sdg"},              # Empty office -> hard negative
    }
    clin, hn = pd_fetch.select_openimages_pd_candidates(labels)
    assert [i for i, _ in clin] == ["img_doc", "img_hosp_p"]
    assert [i for i, _ in hn] == ["img_empty_hosp", "img_empty_office"]


def test_calibrated_siglip_role_probs_and_consensus_routing() -> None:
    probs = pd_label.compute_calibrated_siglip_role_probs(
        patient_logits=[-11.2, -11.8],
        doctor_logits=[-9.0, -9.5],
        bad_logits=[-14.0],
    )
    assert probs["doctor_prob"] > 0.90
    assert probs["patient_prob"] < 0.10
    assert probs["bad_prob"] < 0.01

    parsed = pd_label.parse_qwen_pd_json('{"real_photo":true,"indoor_clinical":true,"scene_type":"clinic_exam","exhaustive":true,"b":[[0,"doctor",0.95,1,1],[1,"patient",0.90,0,1]]}')
    assert parsed["real_photo"] is True and len(parsed["boxes"]) == 2

    res = pd_label.classify_pd_consensus(
        scene_info=parsed,
        verified_boxes=[
            {"bbox_yolo": [0.3, 0.5, 0.2, 0.5], "qwen_label": "doctor", "qwen_conf": 0.95, "siglip_role_prob": 0.92, "siglip_bad_prob": 0.01},
            {"bbox_yolo": [0.7, 0.5, 0.2, 0.5], "qwen_label": "patient", "qwen_conf": 0.90, "siglip_role_prob": 0.85, "siglip_bad_prob": 0.01},
        ],
    )
    assert res["decision"] == "AUTO_ACCEPT_EXHAUSTIVE"
    assert res["category"] == "02_patient_and_doctor"
    assert len(res["boxes"]) == 2

    # Non-photo rejected
    res_rej = pd_label.classify_pd_consensus(scene_info={"real_photo": False}, verified_boxes=[])
    assert res_rej["decision"] == "AUTO_REJECT"

    # Hard negative accepted ONLY for verified indoor hospital/corridor scenes
    res_hn = pd_label.classify_pd_consensus(
        scene_info={
            "parse_ok": True,
            "real_photo": True,
            "indoor_clinical": True,
            "no_gore_or_closeup": True,
            "no_text_overlay": True,
            "scene_type": "corridor_waiting",
            "exhaustive": True,
        },
        verified_boxes=[],
        is_hard_neg_candidate=True,
    )
    assert res_hn["decision"] == "HARD_NEGATIVE"
    assert res_hn["category"] == "99_hard_negatives"

    # Non-hospital empty scene (TV / arcade / airport screen -> scene_type="other") MUST be rejected!
    res_tv = pd_label.classify_pd_consensus(
        scene_info={
            "parse_ok": True,
            "real_photo": True,
            "indoor_clinical": True,
            "scene_type": "other",
            "exhaustive": False,
        },
        verified_boxes=[],
        is_hard_neg_candidate=True,
    )
    assert res_tv["decision"] == "AUTO_REJECT"

    # SigLIP Hard Veto MUST reject Qwen box-ID swap errors (`siglip_role_prob ~= 0.0`)!
    res_swap = pd_label.classify_pd_consensus(
        scene_info={"parse_ok": True, "real_photo": True, "indoor_clinical": True, "exhaustive": True},
        verified_boxes=[
            {"bbox_yolo": [0.3, 0.5, 0.2, 0.5], "qwen_label": "doctor", "qwen_conf": 0.95, "has_medical_attire": True, "is_real_human": True, "siglip_role_prob": 0.0, "siglip_bad_prob": 0.01},
            {"bbox_yolo": [0.7, 0.5, 0.2, 0.5], "qwen_label": "patient", "qwen_conf": 0.92, "has_medical_attire": False, "is_real_human": True, "siglip_role_prob": 0.004, "siglip_bad_prob": 0.01},
        ],
    )
    assert res_swap["decision"] == "AUTO_REJECT"
    assert "siglip_role_veto_conflict" in res_swap["reason"]

    # Truncated / invalid JSON MUST fail-closed (never default indoor_clinical=True!)
    bad_parsed = pd_label.parse_qwen_pd_json('{"real_photo": true, "b": [[0, "doctor"')
    assert bad_parsed["parse_ok"] is False and bad_parsed["indoor_clinical"] is False

    # Parser MUST handle "#0" and "[1]" formatted box IDs cleanly
    hash_parsed = pd_label.parse_qwen_pd_json(
        '{"real_photo":true,"indoor_clinical":true,"no_gore_or_closeup":true,"no_text_overlay":true,"talking_head_interview":false,"scene_type":"clinic_exam","exhaustive":true,"b":[["#0","doctor",0.95,1,1],["[1]","patient",0.92,0,1]]}'
    )
    assert hash_parsed["parse_ok"] is True and [b["id"] for b in hash_parsed["boxes"]] == [0, 1]

    # v2.3: Talking-head interview AND scene_type="other" MUST be rejected!
    res_th = pd_label.classify_pd_consensus(
        scene_info={"parse_ok": True, "real_photo": True, "indoor_clinical": True, "talking_head_interview": True, "scene_type": "clinic_exam", "exhaustive": True},
        verified_boxes=[{"bbox_yolo": [0.5, 0.5, 0.4, 0.7], "qwen_label": "doctor", "qwen_conf": 0.95, "has_medical_attire": True, "is_real_human": True, "siglip_role_prob": 0.98}],
    )
    assert res_th["decision"] == "AUTO_REJECT" and res_th["reason"] == "talking_head_interview_rejected"

    res_other = pd_label.classify_pd_consensus(
        scene_info={"parse_ok": True, "real_photo": True, "indoor_clinical": True, "talking_head_interview": False, "scene_type": "other", "exhaustive": True},
        verified_boxes=[{"bbox_yolo": [0.5, 0.5, 0.4, 0.7], "qwen_label": "doctor", "qwen_conf": 0.95, "has_medical_attire": True, "is_real_human": True, "siglip_role_prob": 0.98}],
    )
    assert res_other["decision"] == "AUTO_REJECT" and "non_hospital_scene_type" in res_other["reason"]

    # v2.3: Nested same-class partial-body double-box MUST be suppressed!
    from scripts.data_pipeline import robot_pd_gates as gates
    nested = [
        {"class_id": 0, "bbox_yolo": [0.5, 0.55, 0.30, 0.70], "consensus_conf": 0.94},
        {"class_id": 0, "bbox_yolo": [0.5, 0.42, 0.26, 0.36], "consensus_conf": 0.78},  # nested torso inside full body!
    ]
    g_ok, _, cleaned = gates.filter_robot_geometry_boxes(nested)
    assert g_ok and len(cleaned) == 1 and cleaned[0]["consensus_conf"] == 0.94


def test_build_v4_real_pd_dataset_creates_clear_4_folders_and_audits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    records = []
    seed = 10
    for cat_i, boxes in enumerate(
        [
            [{"class_id": 0, "class_name": "patient", "bbox_yolo": [0.5, 0.5, 0.2, 0.5], "consensus_conf": 0.92}],
            [{"class_id": 1, "class_name": "doctor", "bbox_yolo": [0.5, 0.5, 0.2, 0.5], "consensus_conf": 0.91}],
            [
                {"class_id": 0, "class_name": "patient", "bbox_yolo": [0.3, 0.5, 0.2, 0.5], "consensus_conf": 0.90},
                {"class_id": 1, "class_name": "doctor", "bbox_yolo": [0.7, 0.5, 0.2, 0.5], "consensus_conf": 0.93},
            ],
        ]
    ):
        for k in range(6):
            seed += 1
            p = _make_img(raw_dir / f"c{cat_i}_{k}.jpg", seed=seed)
            records.append(
                {
                    "candidate_id": f"oi_c{cat_i}_{k}",
                    "source": "openimages_human",
                    "path": str(p),
                    "decision": "AUTO_ACCEPT_EXHAUSTIVE",
                    "min_box_conf": 0.90,
                    "boxes": boxes,
                }
            )
    for k in range(4):
        seed += 1
        p = _make_img(raw_dir / f"hn_{k}.jpg", seed=seed)
        records.append(
            {
                "candidate_id": f"oi_hn_{k}",
                "source": "hard_negatives",
                "path": str(p),
                "decision": "HARD_NEGATIVE",
                "min_box_conf": 1.0,
                "boxes": [],
            }
        )

    out_root = tmp_path / "v4_real_pd"
    rel_dir = tmp_path / "release"
    rep = pd_build.build_v4_real_pd_dataset(
        autolabel_records=records,
        out_root=out_root,
        anchor_dirs=[],
        release_dir=rel_dir,
        val_target=4,
        test_target=4,
        val_hn_target=1,
        test_hn_target=1,
        min_total_images=20,
        package_archive=True,
        fail_closed=True,
    )
    assert rep["audit_passed"] is True
    assert rep["total_images"] == 22
    assert (out_root / "02_visual_review" / "crop_galleries" / "00_patient_lowconf_001.jpg").is_file()
    assert (out_root / "02_visual_review" / "crop_galleries" / "01_doctor_lowconf_001.jpg").is_file()
    assert (out_root / "02_visual_review" / "contact_sheets" / "test_real" / "test_real_001.jpg").is_file()
    assert (out_root / "03_curated_by_category" / "00_patient_only" / "images").is_dir()
    assert (out_root / "03_curated_by_category" / "01_doctor_only" / "images").is_dir()
    assert (out_root / "03_curated_by_category" / "02_patient_and_doctor" / "images").is_dir()
    assert (out_root / "03_curated_by_category" / "99_hard_negatives" / "images").is_dir()
    assert (out_root / "04_yolo_dataset_ready" / "data_real_2class.yaml").is_file()
    assert (rel_dir / "hospital_real_patient_doctor_v4.tar.gz").is_file()


def test_robot_7_gates_reject_bw_sepia_doublebox_headshot_unattired_doctor_and_group_leak() -> None:
    from scripts.data_pipeline import robot_pd_gates as gates

    # 1. Modern color gate rejects grayscale & sepia, accepts rich color photo
    bw = Image.fromarray(np.full((200, 200, 3), 120, dtype=np.uint8), mode="RGB")
    ok_bw, r_bw, _ = gates.check_modern_color_gate(bw)
    assert not ok_bw and r_bw == "grayscale_bw"

    rng = np.random.default_rng(7)
    base = rng.integers(30, 210, size=(200, 200)).astype(np.float32)
    sepia = np.stack([np.clip(base * 1.1, 0, 255), np.clip(base * 0.92, 0, 255), np.clip(base * 0.70, 0, 255)], axis=-1).astype(np.uint8)
    ok_sep, r_sep, _ = gates.check_modern_color_gate(Image.fromarray(sepia, mode="RGB"))
    assert not ok_sep and r_sep == "sepia_or_tinted_mono"

    color = np.zeros((200, 200, 3), dtype=np.uint8)
    color[:, :100] = (40, 140, 220)   # scrubs blue
    color[:, 100:] = (220, 160, 120)  # skin/warm indoor
    ok_col, r_col, _ = gates.check_modern_color_gate(Image.fromarray(color, mode="RGB"))
    assert ok_col and r_col == "modern_color"

    # 2. Anti-double-box class-agnostic NMS + headshot rejection
    boxes = [
        {"class_id": 0, "bbox_yolo": [0.5, 0.5, 0.3, 0.6], "consensus_conf": 0.92},
        {"class_id": 1, "bbox_yolo": [0.51, 0.5, 0.29, 0.59], "consensus_conf": 0.80},  # duplicate!
    ]
    g_ok, _, cleaned = gates.filter_robot_geometry_boxes(boxes)
    assert g_ok and len(cleaned) == 1 and cleaned[0]["class_id"] == 0

    hs_ok, hs_r, _ = gates.filter_robot_geometry_boxes([{"class_id": 1, "bbox_yolo": [0.5, 0.5, 0.96, 0.96], "consensus_conf": 0.95}])
    assert not hs_ok and hs_r == "extreme_closeup_headshot"

    # 3. Uniform-verified doctor gate & non-human/gore/outdoor rejection
    res_suit_doc = pd_label.classify_pd_consensus(
        scene_info={"real_photo": True, "indoor_clinical": True, "no_gore_or_closeup": True, "exhaustive": True},
        verified_boxes=[
            {"bbox_yolo": [0.5, 0.5, 0.3, 0.6], "qwen_label": "doctor", "qwen_conf": 0.95, "has_medical_attire": False, "is_real_human": True, "siglip_role_prob": 0.9},
        ],
    )
    assert res_suit_doc["decision"] == "AUTO_REJECT"

    res_doll = pd_label.classify_pd_consensus(
        scene_info={"real_photo": True, "indoor_clinical": True, "no_gore_or_closeup": True, "exhaustive": True},
        verified_boxes=[
            {"bbox_yolo": [0.5, 0.5, 0.3, 0.6], "qwen_label": "patient", "qwen_conf": 0.95, "has_medical_attire": False, "is_real_human": False, "siglip_role_prob": 0.9},
        ],
    )
    assert res_doll["decision"] == "AUTO_REJECT"

    res_gore = pd_label.classify_pd_consensus(
        scene_info={"real_photo": True, "indoor_clinical": True, "no_gore_or_closeup": False, "exhaustive": True},
        verified_boxes=[
            {"bbox_yolo": [0.5, 0.5, 0.3, 0.6], "qwen_label": "doctor", "qwen_conf": 0.95, "has_medical_attire": True, "is_real_human": True, "siglip_role_prob": 0.9},
        ],
    )
    assert res_gore["decision"] == "AUTO_REJECT" and res_gore["reason"] == "gore_or_closeup_rejected"

    # 4. Group-aware split prevents same-video leakage across train/val/test
    vid_recs = [
        {"candidate_id": f"yt_v1_f{i}", "group_id": "yt_v1", "decision": "AUTO_ACCEPT_EXHAUSTIVE", "min_box_conf": 0.95, "boxes": [{"class_id": 0, "bbox_yolo": [0.5, 0.5, 0.2, 0.5]}]}
        for i in range(6)
    ] + [
        {"candidate_id": f"yt_v2_f{i}", "group_id": "yt_v2", "decision": "AUTO_ACCEPT_EXHAUSTIVE", "min_box_conf": 0.94, "boxes": [{"class_id": 1, "bbox_yolo": [0.5, 0.5, 0.2, 0.5]}]}
        for i in range(6)
    ] + [
        {"candidate_id": f"yt_v3_f{i}", "group_id": "yt_v3", "decision": "AUTO_ACCEPT_EXHAUSTIVE", "min_box_conf": 0.93, "boxes": [{"class_id": 0, "bbox_yolo": [0.5, 0.5, 0.2, 0.5]}]}
        for i in range(6)
    ]
    sp = pd_build.allocate_pd_splits(vid_recs, val_target=3, test_target=3, val_hn_target=0, test_hn_target=0)
    g_train = {r["group_id"] for r in sp["train"]}
    g_val = {r["group_id"] for r in sp["val"]}
    g_test = {r["group_id"] for r in sp["test"]}
    assert g_train.isdisjoint(g_val) and g_train.isdisjoint(g_test) and g_val.isdisjoint(g_test)
