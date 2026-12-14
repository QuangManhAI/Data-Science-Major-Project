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

    parsed = pd_label.parse_qwen_pd_json('{"real_photo":true,"clinical":true,"exhaustive":true,"b":[[0,"doctor",0.95],[1,"patient",0.90]]}')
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

    # Hard negative accepted
    res_hn = pd_label.classify_pd_consensus(
        scene_info={"real_photo": True, "clinical": True, "exhaustive": True},
        verified_boxes=[],
        is_hard_neg_candidate=True,
    )
    assert res_hn["decision"] == "HARD_NEGATIVE"
    assert res_hn["category"] == "99_hard_negatives"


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
