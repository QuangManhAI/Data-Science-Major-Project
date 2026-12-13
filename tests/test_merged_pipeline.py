#!/usr/bin/env python3
"""Unit tests for the leak-free Public+Hospital dataset pipeline, evaluator, and domain-masked E2ELoss."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.build_merged_hospital_dataset import (
    SampleRecord,
    build_atomic_clusters,
    compute_dhash,
    extract_base_stem,
    extract_group_key,
    select_diverse_keyframes,
    split_public_samples,
)
from scripts.eval.eval_hospital_merged import (
    build_coco_lut,
    evaluate_slice,
    remap_predictions,
)
from scripts.train.finetune_hospital_merged import (
    DomainMaskedDetectionLoss,
    attach_domain_masked_criterion,
    build_domain_mask,
)


def _make_dummy_img(path: Path, pattern_seed: int, size: tuple[int, int] = (64, 64)) -> None:
    rng = np.random.default_rng(pattern_seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


def test_extract_base_stem_and_group_key() -> None:
    assert extract_base_stem("istockphoto-1328092260_jpg.rf.429bd4a8.jpg") == "istockphoto-1328092260_jpg"
    assert extract_group_key("doctor_v2_filtered_doctor", "d4-12-_jpg.rf.abc.jpg") == "doctor_v2_filtered_doctor:video_d4"
    assert extract_group_key("patient_doctor_filtered_doctor", "-2_mp4-5_jpg.rf.xyz.jpg") == (
        "patient_doctor_filtered_doctor:video_-2_mp4"
    )
    assert extract_group_key("patient_doctor_filtered_doctor", "screenshot-20230602-163403_png.rf.111.jpg") == (
        "patient_doctor_filtered_doctor:shot_20230602_1634"
    )


def test_atomic_clustering_groups_augs_and_videos(tmp_path: Path) -> None:
    img_a1 = tmp_path / "a1.jpg"
    img_a2 = tmp_path / "a2.jpg"
    img_b = tmp_path / "b.jpg"
    _make_dummy_img(img_a1, seed := 10)
    _make_dummy_img(img_a2, seed)  # identical visual content -> dHash distance 0
    _make_dummy_img(img_b, 999)

    samples = [
        SampleRecord("hospital2_filtered_doctor_nurse", "train", img_a1, tmp_path / "a1.txt", "base_a", "g_a", compute_dhash(img_a1), "sha1", ((0, 1),)),
        SampleRecord("hospital2_filtered_doctor_nurse", "valid", img_a2, tmp_path / "a2.txt", "base_a", "g_a", compute_dhash(img_a2), "sha2", ((0, 1),)),
        SampleRecord("hospital2_filtered_doctor_nurse", "test", img_b, tmp_path / "b.txt", "base_b", "g_b", compute_dhash(img_b), "sha3", ((1, 1),)),
    ]
    clusters = build_atomic_clusters(samples, dhash_threshold=8)
    assert len(clusters) == 2
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 2]


def test_split_public_samples_no_leakage_and_doctor_v2_excluded_from_test(tmp_path: Path) -> None:
    pub = tmp_path / "public"
    # Create 10 distinct hospital2 clusters (each with 2 .rf. augs in train)
    for idx in range(10):
        base = f"istockphoto-{1000 + idx}-612x612_jpg"
        for copy_i in range(2):
            img_p = pub / "hospital2_filtered_doctor_nurse" / "train" / "images" / f"{base}.rf.{copy_i}abc.jpg"
            lbl_p = pub / "hospital2_filtered_doctor_nurse" / "train" / "labels" / f"{base}.rf.{copy_i}abc.txt"
            _make_dummy_img(img_p, 100 + idx * 10)  # identical base content across aug copies
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            cls_id = 0 if idx % 2 == 0 else 1
            lbl_p.write_text(f"{cls_id} 0.5 0.5 0.3 0.6\n", encoding="utf-8")

    # Create doctor_v2 videos d1 (in train) and d2 (in val)
    for vid in ["d1", "d2"]:
        for frame_i in range(4):
            img_p = pub / "doctor_v2_filtered_doctor" / "train" / "images" / f"{vid}-{frame_i}-_jpg.rf.000{frame_i}.jpg"
            lbl_p = pub / "doctor_v2_filtered_doctor" / "train" / "labels" / f"{vid}-{frame_i}-_jpg.rf.000{frame_i}.txt"
            _make_dummy_img(img_p, 500 + (0 if vid == "d1" else 50) + frame_i)
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            lbl_p.write_text("1 0.5 0.5 0.2 0.5\n", encoding="utf-8")

    splits = split_public_samples(pub, seed=42, doctor_v2_max_per_video=3)
    # 1. doctor_v2 must never appear in test; d2 goes to val, d1 to train
    assert all(r.source != "doctor_v2_filtered_doctor" for r in splits["test"])
    assert any(r.group_key.endswith("video_d2") for r in splits["val"])
    assert any(r.group_key.endswith("video_d1") for r in splits["train"])

    # 2. val and test must have at most 1 image per base_stem (no Roboflow aug duplicates)
    for sp in ["val", "test"]:
        bases = [r.base_stem for r in splits[sp]]
        assert len(bases) == len(set(bases)), f"Duplicate base_stem in {sp}"

    # 3. Zero base_stem overlap across train/val/test
    train_bases = {r.base_stem for r in splits["train"]}
    val_bases = {r.base_stem for r in splits["val"]}
    test_bases = {r.base_stem for r in splits["test"]}
    assert not (train_bases & val_bases)
    assert not (train_bases & test_bases)
    assert not (val_bases & test_bases)


def test_select_diverse_keyframes_respects_max_k(tmp_path: Path) -> None:
    recs = []
    for i in range(6):
        p = tmp_path / f"k{i}.jpg"
        _make_dummy_img(p, 700 + i)
        recs.append(SampleRecord("dv2", "train", p, tmp_path / f"k{i}.txt", f"k{i}", "dv2:video_d1", compute_dhash(p), f"sha{i}", ((1, 1),)))
    picked = select_diverse_keyframes(recs, max_k=3)
    assert len(picked) == 3


def test_coco_mapping_and_evaluate_slice(tmp_path: Path) -> None:
    coco_names = {0: "person", 1: "bicycle", 56: "chair", 59: "bed"}
    lut = build_coco_lut(coco_names)
    assert lut == {0: 0, 56: 16, 59: 11}

    boxes = np.array([[10.0, 10.0, 50.0, 90.0], [0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 40.0]])
    confs = np.array([0.9, 0.8, 0.7])
    clss = np.array([0, 1, 59])

    # Remap to hospital 17-class (bicycle dropped, person->0, bed->11)
    rb, rc, rcls = remap_predictions(boxes, confs, clss, class_lut=lut, allowed_classes=set(range(17)))
    assert rcls.tolist() == [0, 11]

    # Create synthetic GT sample: 1 patient (0) and 1 doctor (1)
    lbl = tmp_path / "sample.txt"
    lbl.write_text("0 0.30 0.50 0.40 0.80\n1 0.80 0.50 0.20 0.60\n", encoding="utf-8")
    # Prediction matches patient (0) perfectly, predicts doctor (1) slightly off GT, plus chair (16)
    pred_b = np.array([[10.0, 10.0, 50.0, 90.0], [70.0, 20.0, 90.0, 80.0], [60.0, 60.0, 80.0, 80.0]])
    pred_c = np.array([0.92, 0.88, 0.85])
    pred_k = np.array([0, 1, 16])

    samples = [{"lbl_path": lbl, "width": 100, "height": 100, "pred_boxes": pred_b, "pred_confs": pred_c, "pred_cls": pred_k}]

    # 2-class person evaluation ignores chair (16) and matches both patient (0) & doctor (1)
    res_2cls = evaluate_slice(samples, {0: "patient", 1: "doctor"}, allowed_gt_classes={0, 1}, allowed_pred_classes={0, 1})
    assert res_2cls["op_tp"] == 2
    assert res_2cls["op_fp"] == 0
    assert res_2cls["op_fn"] == 0
    assert res_2cls["per_class"]["patient"]["mAP50"] == 100.0
    assert res_2cls["per_class"]["doctor"]["mAP50"] == 100.0

    # Person-unified collapses BOTH 0 (patient) and 1 (doctor) into 0 BEFORE filtering allowed_pred_classes={0}
    res_1cls = evaluate_slice(
        samples,
        {0: "person"},
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0},
        collapse_to_zero={0, 1},
    )
    assert res_1cls["total_gt_boxes"] == 2
    assert res_1cls["op_tp"] == 2
    assert res_1cls["op_fp"] == 0


def test_domain_masked_detection_loss_zeros_equipment_gradient_for_pub() -> None:
    v6_path = REPO_ROOT / "models" / "yolo26n_hospital_robot_v6_best" / "yolo26n_hospital_robot_best_map92.6.pt"
    if not v6_path.exists():
        pytest.skip("v6 model not present")

    yolo = YOLO(str(v6_path))
    model = yolo.model.train()
    model.args = yolo.overrides
    from ultralytics.cfg import get_cfg

    model.args = get_cfg()
    attach_domain_masked_criterion(model)

    # Check domain mask tensor explicitly
    mask = build_domain_mask(
        ["/tmp/pub_h2_train_img1.jpg", "/tmp/sim_train_EXP_0001.jpg"],
        nc=17,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask.shape == (2, 1, 17)
    assert torch.all(mask[0, 0, :2] == 1.0)
    assert torch.all(mask[0, 0, 2:] == 0.0)
    assert torch.all(mask[1, 0, :] == 1.0)

    # Verify E2ELoss instantiated DomainMaskedDetectionLoss on both branches
    crit = model.criterion
    assert isinstance(crit.one2many, DomainMaskedDetectionLoss)
    assert isinstance(crit.one2one, DomainMaskedDetectionLoss)

    # Verify model remains pickle-safe after attach_domain_masked_criterion (no closure attached)
    import io
    buf = io.BytesIO()
    model.criterion = None
    torch.save({"model": model}, buf)
    buf.seek(0)
    reloaded = torch.load(buf, map_location="cpu", weights_only=False)
    assert reloaded["model"] is not None
    attach_domain_masked_criterion(model)

    # Run a synthetic forward+loss pass on 2 images (one pub_, one sim_)
    img = torch.randn(2, 3, 128, 128)
    batch = {
        "img": img,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [16.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.5, 0.5, 0.3, 0.3]]),
        "im_file": ["/tmp/pub_h2_001.jpg", "/tmp/sim_train_001.jpg"],
    }
    preds = model(img)
    loss, loss_items = crit(preds, batch)
    assert loss.shape == (3,)
    assert torch.isfinite(loss).all()
    assert loss[1].item() >= 0.0

    # Pure pub_ batch with ONLY equipment prediction (no GT) must produce 0 cls loss on classes 2..16
    det_loss = DomainMaskedDetectionLoss(model)
    dummy_pred_scores = torch.full((1, 10, 17), 5.0)
    dummy_target_scores = torch.zeros((1, 10, 17))
    det_loss._active_mask = build_domain_mask(["/tmp/pub_test.jpg"], 17, torch.device("cpu"), torch.float32)
    masked_bce = det_loss._masked_bce(dummy_pred_scores, dummy_target_scores)
    assert masked_bce[:, :, 2:].abs().sum().item() == 0.0
    assert masked_bce[:, :, :2].sum().item() > 0.0


def test_four_tier_domain_mask_and_v2_isolation(tmp_path: Path) -> None:
    mask = build_domain_mask(
        [
            "/tmp/sim_train_001.jpg",
            "/tmp/pub_h2_train_001.jpg",
            "/tmp/pub_dv2_train_001.jpg",
            "/tmp/pub_hp_train_001.jpg",
            "/tmp/pub_gs_val_001.jpg",
        ],
        nc=17,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask.shape == (5, 1, 17)
    # Tier 1: sim_ -> all 17 classes active
    assert torch.all(mask[0, 0, :] == 1.0)
    # Tier 2: pub_h2_ -> [0, 1] active, [2..] masked
    assert torch.all(mask[1, 0, :2] == 1.0) and torch.all(mask[1, 0, 2:] == 0.0)
    # Tier 3: pub_dv2_ -> only [1] (doctor) active
    assert mask[2, 0, 0].item() == 0.0 and mask[2, 0, 1].item() == 1.0 and torch.all(mask[2, 0, 2:] == 0.0)
    # Tier 4: pub_hp_ & pub_gs_ -> only [0] (patient) active
    for idx in (3, 4):
        assert mask[idx, 0, 0].item() == 1.0 and torch.all(mask[idx, 0, 1:] == 0.0)

    # Also test extract_group_key for hospital_person & giam_sat + v2 split disjointness
    assert (
        extract_group_key("hospital_person_filtered_patient", "vlcsnap-2023-07-24-16h48m12s_jpg.rf.abc.jpg")
        == "hospital_person_filtered_patient:vlc_2023-07-24-16h48"
    )
    assert (
        extract_group_key("giam_sat_benh_vien_filtered_patient", "cam_6_001_jpg.rf.xyz.jpg")
        == "giam_sat_benh_vien_filtered_patient:cam_6"
    )

    pub = tmp_path / "public"
    for minute in ["16h40", "16h41", "16h42", "16h43"]:
        for frame_i in range(3):
            img_p = pub / "hospital_person_filtered_patient" / "train" / "images" / f"vlcsnap-2023-07-24-{minute}m0{frame_i}s_jpg.rf.a{frame_i}.jpg"
            lbl_p = pub / "hospital_person_filtered_patient" / "train" / "labels" / f"vlcsnap-2023-07-24-{minute}m0{frame_i}s_jpg.rf.a{frame_i}.txt"
            _make_dummy_img(img_p, hash(minute) % 10000 + frame_i)
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            lbl_p.write_text("0 0.5 0.5 0.3 0.5\n", encoding="utf-8")

    splits = split_public_samples(pub, seed=42, include_hospital_person=True)
    tr_keys = {r.group_key for r in splits["train"] if r.source == "hospital_person_filtered_patient"}
    va_keys = {r.group_key for r in splits["val"] if r.source == "hospital_person_filtered_patient"}
    te_keys = {r.group_key for r in splits.get("test_patient_cctv", [])}
    assert not (tr_keys & va_keys)
    assert not (tr_keys & te_keys)
    assert not (va_keys & te_keys)
    assert all(r.source != "giam_sat_benh_vien_filtered_patient" for sp in ("train", "val", "test") for r in splits[sp])
