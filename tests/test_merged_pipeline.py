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
    assert res_2cls["per_class"]["patient"]["mAP50"] >= 99.5
    assert res_2cls["per_class"]["doctor"]["mAP50"] >= 99.5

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



# ==============================================================================
# YOLO26 v3 Clean Pipeline, Semantic Init, E2E Telemetry & Eval Guard Tests
# ==============================================================================


def _make_rgb_jpg(path: Path, size: tuple[int, int] = (96, 96), color: tuple[int, int, int] = (140, 150, 160), salt_pepper: float = 0.0, seed: int = 0) -> None:
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    arr = np.clip(arr.astype(np.int16) + rng.integers(-12, 13, size=arr.shape), 0, 255).astype(np.uint8)
    if salt_pepper > 0.0:
        mask = rng.random((size[1], size[0])) < salt_pepper
        vals = rng.integers(0, 2, size=(size[1], size[0])) * 255
        for c in range(3):
            arr[:, :, c] = np.where(mask, vals, arr[:, :, c])
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


def test_clean_and_copy_pair_polygon_conversion_and_box_dedup(tmp_path: Path):
    from collections import Counter
    from scripts.data_pipeline.build_merged_hospital_dataset import _clean_and_copy_pair

    src_img = tmp_path / "src.jpg"
    src_lbl = tmp_path / "src.txt"
    dst_img = tmp_path / "dst.jpg"
    dst_lbl = tmp_path / "dst.txt"
    _make_rgb_jpg(src_img)
    src_lbl.write_text(
        "\n".join(
            [
                "0 0.1 0.1 0.5 0.1 0.5 0.6 0.1 0.6",
                "0 0.300000 0.350000 0.400000 0.500000",
                "1 0.800000 0.800000 0.200000 0.200000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stats: Counter[str] = Counter()
    counts, issues = _clean_and_copy_pair(
        src_img, src_lbl, dst_img, dst_lbl, valid_classes=set(range(17)), use_hardlink=False, stats_out=stats
    )
    assert issues == []
    assert stats["polygons_converted"] == 1
    assert stats["duplicate_boxes_removed"] == 1
    assert counts == {0: 1, 1: 1}
    lines = dst_lbl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parts0 = [float(x) for x in lines[0].split()]
    assert parts0[0] == 0.0
    assert abs(parts0[1] - 0.3) < 1e-4 and abs(parts0[2] - 0.35) < 1e-4
    assert abs(parts0[3] - 0.4) < 1e-4 and abs(parts0[4] - 0.5) < 1e-4


def test_is_noisy_rf_artifact_and_v3_split_excludes_traps(tmp_path: Path):
    from scripts.data_pipeline.build_merged_hospital_dataset import (
        is_noisy_rf_artifact,
        split_public_samples_v3,
    )

    pub = tmp_path / "public"
    for sp in ["train", "valid", "test"]:
        for folder in [
            "hospital2_filtered_doctor_nurse",
            "patient_doctor_filtered_doctor",
            "doctor_v2_filtered_doctor",
            "hospital_person_filtered_patient",
            "giam_sat_benh_vien_filtered_patient",
        ]:
            (pub / folder / sp / "images").mkdir(parents=True, exist_ok=True)
            (pub / folder / sp / "labels").mkdir(parents=True, exist_ok=True)

    # Create clean + heavily salt-and-peppered variants sharing base_stem in train
    clean_p = pub / "patient_doctor_filtered_doctor" / "train" / "images" / "scene_a_jpg.rf.clean1.jpg"
    noisy_p = pub / "patient_doctor_filtered_doctor" / "train" / "images" / "scene_a_jpg.rf.noisy1.jpg"
    _make_rgb_jpg(clean_p, color=(130, 140, 150), salt_pepper=0.0, seed=1)
    _make_rgb_jpg(noisy_p, color=(130, 140, 150), salt_pepper=0.25, seed=2)
    for stem_p in [clean_p, noisy_p]:
        (stem_p.parents[1] / "labels" / f"{stem_p.stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    assert is_noisy_rf_artifact(noisy_p) is True
    assert is_noisy_rf_artifact(clean_p) is False

    # Populate enough distinct clusters across hospital2 & patient_doctor plus trap folders
    for idx in range(6):
        c_col = ((idx * 37) % 200 + 25, (idx * 71) % 200 + 25, (idx * 113) % 200 + 25)
        h2_img = pub / "hospital2_filtered_doctor_nurse" / "train" / "images" / f"h2_{idx}_jpg.rf.aaa.jpg"
        _make_rgb_jpg(h2_img, color=c_col, seed=idx + 10)
        (h2_img.parents[1] / "labels" / f"{h2_img.stem}.txt").write_text("1 0.4 0.4 0.2 0.3\n", encoding="utf-8")

    dv2_img = pub / "doctor_v2_filtered_doctor" / "train" / "images" / "d2-frame01.jpg"
    _make_rgb_jpg(dv2_img, color=(90, 90, 200), seed=55)
    (dv2_img.parents[1] / "labels" / "d2-frame01.txt").write_text("1 0.5 0.5 0.3 0.5\n", encoding="utf-8")

    hp_img = pub / "hospital_person_filtered_patient" / "test" / "images" / "vlcsnap-2025-01-01-01h01m01s.jpg"
    _make_rgb_jpg(hp_img, color=(180, 120, 90), seed=66)
    (hp_img.parents[1] / "labels" / "vlcsnap-2025-01-01-01h01m01s.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    gs_img = pub / "giam_sat_benh_vien_filtered_patient" / "valid" / "images" / "cam_1_001.jpg"
    _make_rgb_jpg(gs_img, color=(70, 160, 110), seed=77)
    (gs_img.parents[1] / "labels" / "cam_1_001.txt").write_text("0 0.4 0.5 0.1 0.3\n", encoding="utf-8")

    splits = split_public_samples_v3(pub, seed=42, filter_noisy_rf=True)
    for sp_name in ["train", "val", "test"]:
        sources = {r.source for r in splits[sp_name]}
        assert "doctor_v2_filtered_doctor" not in sources
        assert "hospital_person_filtered_patient" not in sources
        assert "giam_sat_benh_vien_filtered_patient" not in sources

    assert len(splits["test_hospital_person_cctv_external"]) == 1
    assert len(splits["test_giam_sat_cctv_external"]) == 1
    train_names = {r.img_path.name for r in splits["train"]}
    assert "scene_a_jpg.rf.noisy1.jpg" not in train_names
    assert "scene_a_jpg.rf.clean1.jpg" in train_names


def test_semantic_coco_head_init_transfers_person_bed_chair():
    import torch
    import torch.nn as nn
    from scripts.train.semantic_init import apply_semantic_coco_head_init

    class _Head(nn.Module):
        def __init__(self, nc: int):
            super().__init__()
            self.cv3 = nn.ModuleList([nn.Sequential(nn.Identity(), nn.Conv2d(80, nc, 1)) for _ in range(3)])
            self.one2one_cv3 = nn.ModuleList([nn.Sequential(nn.Identity(), nn.Conv2d(80, nc, 1)) for _ in range(3)])

    class _DummyModel(nn.Module):
        def __init__(self, nc: int, names: dict[int, str]):
            super().__init__()
            self.model = nn.ModuleList([_Head(nc)])
            self.names = names

    coco_names = {i: f"coco_{i}" for i in range(80)}
    coco_names.update({0: "person", 13: "bench", 56: "chair", 57: "couch", 59: "bed"})
    src = _DummyModel(80, coco_names)
    with torch.no_grad():
        for branch in (src.model[-1].cv3, src.model[-1].one2one_cv3):
            for s in branch:
                s[-1].weight.zero_()
                s[-1].bias.zero_()
                s[-1].weight[0].fill_(1.0)
                s[-1].bias[0] = 10.0
                s[-1].weight[59].fill_(2.0)
                s[-1].bias[59] = 20.0
                s[-1].weight[56].fill_(4.0)
                s[-1].weight[57].fill_(8.0)
                s[-1].weight[13].fill_(12.0)

    tgt = _DummyModel(17, {i: f"h_{i}" for i in range(17)})
    with torch.no_grad():
        for branch in (tgt.model[-1].cv3, tgt.model[-1].one2one_cv3):
            for s in branch:
                s[-1].weight.fill_(-99.0)
                s[-1].bias.fill_(-99.0)

    # Default mode (include_furniture=False): ONLY transfers person -> patient(0) & doctor(1),
    # leaving bed(11) & chair(16) untouched to prevent real-world equipment FPs on domain-masked pub_* images.
    report_default = apply_semantic_coco_head_init(tgt, src, verbose=False)
    assert report_default["applied"] is True
    assert report_default["include_furniture"] is False
    assert set(report_default["branches"]) == {"cv3", "one2one_cv3"}
    for branch in (tgt.model[-1].cv3, tgt.model[-1].one2one_cv3):
        conv = branch[0][-1]
        assert torch.allclose(conv.weight[0], torch.ones_like(conv.weight[0]))
        assert torch.allclose(conv.weight[1], torch.ones_like(conv.weight[1]))
        assert torch.allclose(conv.weight[11], torch.full_like(conv.weight[11], -99.0))
        assert torch.allclose(conv.weight[16], torch.full_like(conv.weight[16], -99.0))

    # Optional include_furniture=True: also transfers bed -> hospital_bed(11) & chair blend -> hospital_chair(16)
    report = apply_semantic_coco_head_init(tgt, src, verbose=False, include_furniture=True)
    assert report["applied"] is True
    assert report["include_furniture"] is True
    expected_chair_w = 0.70 * 4.0 + 0.15 * 8.0 + 0.15 * 12.0
    for branch in (tgt.model[-1].cv3, tgt.model[-1].one2one_cv3):
        conv = branch[0][-1]
        assert torch.allclose(conv.weight[0], torch.ones_like(conv.weight[0]))
        assert torch.allclose(conv.weight[1], torch.ones_like(conv.weight[1]))
        assert torch.allclose(conv.weight[11], torch.full_like(conv.weight[11], 2.0))
        assert torch.allclose(conv.weight[16], torch.full_like(conv.weight[16], expected_chair_w))
        assert torch.allclose(conv.weight[2], torch.full_like(conv.weight[2], -99.0))


def test_instrumented_e2e_loss_tracks_o2m_o2o_and_domain_telemetry():
    import torch
    from ultralytics.cfg import DEFAULT_CFG
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import IterableSimpleNamespace
    from scripts.train.finetune_hospital_merged import (
        InstrumentedDomainMaskedE2ELoss,
        attach_domain_masked_criterion,
    )

    model = DetectionModel("yolo26n.yaml", ch=3, nc=17, verbose=False)
    model.args = IterableSimpleNamespace(**vars(DEFAULT_CFG))
    attach_domain_masked_criterion(model)
    assert isinstance(model.criterion, InstrumentedDomainMaskedE2ELoss)

    model.criterion.reset_epoch_stats()
    x = torch.randn(2, 3, 64, 64)
    preds = model(x)
    batch = {
        "im_file": ["/tmp/sim_train_0001.jpg", "/tmp/pub_h2_train_0001.jpg"],
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[11.0], [0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.5, 0.2, 0.4]]),
    }
    loss, loss_items = model.criterion(preds, batch)
    assert torch.isfinite(loss).all()
    assert isinstance(loss_items, dict) and len(loss_items) == 3

    tel = model.criterion.get_epoch_telemetry()
    assert tel["domain_sim_imgs"] == 1
    assert tel["domain_pub_imgs"] == 1
    assert tel["o2m_cls_loss"] >= 0.0
    assert tel["o2o_cls_loss"] >= 0.0


def test_eval_slice_diagnostics_and_single_shot_guard(tmp_path: Path):
    import json
    import numpy as np
    import pytest
    from scripts.eval.eval_hospital_merged import (
        CLASS_NAMES_17,
        compute_extended_diagnostics,
        evaluate_slice,
        resolve_device,
        run_evaluation,
    )

    assert resolve_device("cpu") == "cpu"

    lbl = tmp_path / "pub_h2_test_01.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    samples = [
        {
            "name": "pub_h2_test_01.jpg",
            "domain": "real_public",
            "lbl_path": lbl,
            "width": 100,
            "height": 100,
            "pred_boxes": np.asarray([[40.0, 30.0, 60.0, 70.0], [5.0, 5.0, 25.0, 25.0]], dtype=float),
            "pred_confs": np.asarray([0.92, 0.38], dtype=float),
            "pred_cls": np.asarray([0, 11], dtype=int),
        }
    ]

    unfiltered = evaluate_slice(samples, CLASS_NAMES_17, {0, 1}, set(range(17)), op_conf=0.25, equip_conf_override=None)
    assert unfiltered["equipment_fp_count"] == 1
    assert unfiltered["equipment_fp_by_class"] == {"hospital_bed": 1}

    gated = evaluate_slice(samples, CLASS_NAMES_17, {0, 1}, set(range(17)), op_conf=0.25, equip_conf_override=0.50)
    assert gated["equipment_fp_count"] == 0

    # Regression guard: equip_conf_override MUST NOT truncate PR-curve / mAP50 for Sim equipment classes!
    sim_lbl = tmp_path / "sim_test_01.txt"
    sim_lbl.write_text("11 0.15 0.15 0.20 0.20\n", encoding="utf-8")
    sim_samples = [
        {
            "name": "sim_test_01.jpg",
            "domain": "sim_hospital",
            "lbl_path": sim_lbl,
            "width": 100,
            "height": 100,
            "pred_boxes": np.asarray([[5.0, 5.0, 25.0, 25.0]], dtype=float),
            "pred_confs": np.asarray([0.40], dtype=float),
            "pred_cls": np.asarray([11], dtype=int),
        }
    ]
    sim_raw = evaluate_slice(sim_samples, CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=0.25, equip_conf_override=None)
    sim_gated = evaluate_slice(sim_samples, CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=0.25, equip_conf_override=0.55)
    assert sim_raw["mAP50"] == sim_gated["mAP50"] >= 99.0  # PR-curve stays 100% untruncated!
    assert sim_raw["op_tp"] == 1 and sim_gated["op_tp"] == 0  # Only operating point is gated!

    diag = compute_extended_diagnostics(samples, CLASS_NAMES_17, {0, 1}, set(range(17)), op_conf=0.25)
    assert len(diag["confusion_matrix"]) == 18
    assert diag["error_taxonomy"]["tp"] == 1
    assert diag["error_taxonomy"]["equipment_hallucination_fp"] == 1
    assert "size_buckets" in diag and "calibration" in diag

    incomplete = tmp_path / "val_selection_summary.json"
    incomplete.write_text(json.dumps({"train_finished": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Single-shot test guard"):
        run_evaluation(
            model_path=tmp_path / "dummy.pt",
            split="test",
            merged_dir=tmp_path,
            require_train_finished=True,
            train_summary_path=incomplete,
        )


def test_ultralytics_cfg_and_generate_v3_viz_smoke(tmp_path: Path):
    import numpy as np
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from scripts.eval.generate_v3_report_and_viz import (
        CLASS_NAMES_17,
        V3_FIGURE_CATALOG,
        plot_01_story_what_changed,
        plot_02_data_recipe_and_quarantine,
        plot_03_layperson_scorecard,
        plot_04_training_journey_plain_story,
        plot_05_real_vs_sim_tradeoff,
        plot_09_train_loss_and_e2e_dynamics,
        plot_10_optimization_backbone_protection,
        plot_11_val_trajectory_and_early_stop,
        plot_12_val_diagnostics_over_epochs,
        plot_13_sim_17cls_epoch_heatmap,
        plot_14_test_milestone_comparison,
        plot_15_test_sim_17cls_per_class_delta,
        plot_16_test_real_patient_doctor_deepdive,
        plot_17_confusion_and_error_taxonomy,
        plot_18_pr_f1_iou_size_calibration,
        plot_19_worst_failure_images_audit,
        plot_20_system_latency_and_hardware,
        write_v3_markdown_and_html,
    )
    assert len(V3_FIGURE_CATALOG) == 20

    cfg = get_cfg(DEFAULT_CFG, {"auto_augment": None, "erasing": 0.0, "patience": 0, "mosaic": 0.0})
    assert cfg.patience == 0

    sl = {
        "real_2class": {
            "num_images": 42, "mAP50": 80.0, "mAP50_95": 45.0, "op_precision": 82.0, "op_recall": 78.0,
            "op_f1": 79.9, "op_tp": 40, "op_fp": 9, "op_fn": 11,
            "per_class": {"patient": {"mAP50": 75.0}, "doctor": {"mAP50": 85.0}},
            "pr_curves": {"patient": {"recall": [0.0, 50.0, 100.0], "precision": [100.0, 80.0, 60.0]}},
        },
        "real_all17_unfiltered": {
            "num_images": 42, "mAP50": 80.0, "mAP50_95": 45.0, "op_precision": 80.0, "op_recall": 78.0,
            "op_f1": 79.0, "op_tp": 40, "op_fp": 10, "op_fn": 11, "equipment_fp_count": 1,
        },
        "real_person_unified": {
            "num_images": 42, "mAP50": 88.0, "mAP50_95": 52.0, "op_precision": 86.0, "op_recall": 84.0,
            "op_f1": 85.0, "op_tp": 45, "op_fp": 7, "op_fn": 8,
        },
        "sim_17class_custom": {
            "num_images": 884, "mAP50": 91.0, "mAP50_95": 68.0, "op_precision": 90.0, "op_recall": 88.0,
            "op_f1": 89.0, "op_tp": 800, "op_fp": 88, "op_fn": 100,
            "iou_sweep_mAP": {"0.50": 91.0, "0.75": 75.0},
            "per_class": {c: {"mAP50": 90.0, "mAP50_95": 67.0} for c in CLASS_NAMES_17},
            "pr_curves": {"hospital_bed": {"recall": [0.0, 50.0, 100.0], "precision": [100.0, 95.0, 80.0]}},
        },
        "ext_hospital_person_person_unified": {
            "num_images": 226, "mAP50": 82.0, "mAP50_95": 49.0, "op_precision": 81.0, "op_recall": 79.0,
            "op_f1": 80.0, "op_tp": 180, "op_fp": 42, "op_fn": 48,
        },
        "ext_hospital_person_all17_unfiltered": {"equipment_fp_count": 2},
        "ext_giam_sat_person_unified": {
            "num_images": 119, "mAP50": 77.0, "mAP50_95": 42.0, "op_precision": 76.0, "op_recall": 74.0,
            "op_f1": 75.0, "op_tp": 220, "op_fp": 69, "op_fn": 77,
        },
        "ext_giam_sat_all17_unfiltered": {"equipment_fp_count": 3},
    }
    diag = {
        "real_all17": {
            "size_buckets": {"small": {"recall": 40.0, "gt_boxes": 5}, "medium": {"recall": 75.0, "gt_boxes": 15}, "large": {"recall": 90.0, "gt_boxes": 31}},
            "conf_sweep": [{"conf": 0.25, "f1": 79.0, "equip_fp": 1}, {"conf": 0.5, "f1": 76.0, "equip_fp": 0}],
            "calibration": {"ece": 0.05, "bins": [{"lo": 0.25, "hi": 0.5, "count": 5, "avg_conf": 0.4, "accuracy": 0.6}], "tp_conf_hist": [1]*10, "fp_conf_hist": [1]*10},
            "error_taxonomy": {"tp": 40, "localization_error": 2, "class_confusion": 2, "equipment_hallucination_fp": 1, "background_fp": 4, "missed_fn": 11},
        },
        "sim_17class": {
            "size_buckets": {"small": {"recall": 60.0, "gt_boxes": 50}, "medium": {"recall": 85.0, "gt_boxes": 200}, "large": {"recall": 95.0, "gt_boxes": 650}},
            "conf_sweep": [{"conf": 0.25, "f1": 89.0, "equip_fp": 0}, {"conf": 0.5, "f1": 87.0, "equip_fp": 0}],
            "calibration": {"ece": 0.03, "bins": [{"lo": 0.25, "hi": 0.5, "count": 10, "avg_conf": 0.45, "accuracy": 0.85}], "tp_conf_hist": [2]*10, "fp_conf_hist": [1]*10},
            "confusion_matrix": np.eye(18, dtype=int).tolist(),
            "confusion_matrix_labels": CLASS_NAMES_17 + ["background"],
            "error_taxonomy": {"tp": 800, "localization_error": 20, "class_confusion": 10, "equipment_hallucination_fp": 0, "background_fp": 58, "missed_fn": 100},
        },
    }
    mock_m = {"slices": sl, "diagnostics": diag, "latency": {"device": "cpu", "p50_ms": 15.0, "p95_ms": 20.0, "fps": 60.0}}
    models = [("YOLO26n\nCOCO", mock_m), ("YOLO26n v3\n(Mới)", mock_m)]
    telemetry = [
        {
            "epoch": ep,
            "timing": {"train_duration_s": 5.0, "val_duration_s": 1.0, "images_per_sec": 80.0},
            "ultralytics": {"train/box_loss": 1.2, "val/box_loss": 1.3, "train/cls_loss": 1.1, "val/cls_loss": 1.2, "lr/pg0": 0.001},
            "e2e_and_domain": {"o2m_cls_loss": 1.0, "o2o_cls_loss": 0.9, "o2m_box_loss": 1.1, "o2o_box_loss": 1.0, "domain_o2m_sim_bce": 0.4, "domain_o2m_pub_bce": 0.6, "domain_o2o_sim_bce": 0.35, "domain_o2o_pub_bce": 0.55},
            "optimization": {"grad_norm_mean": 1.8, "grad_norm_p95": 2.4, "weight_delta_l2_norm": 0.2},
            "memory": {"process_max_rss_mb": 450.0, "mps_allocated_mb": 200.0},
            "val_summary": {
                "composite_score": 60.0 + ep,
                "val_real_mAP50": 70.0 + ep,
                "val_sim_mAP50": 88.0,
                "val_sim_mAP50_95": 65.0 + ep,
                "val_real_patient_mAP50": 68.0,
                "val_real_doctor_mAP50": 78.0,
                "val_real_all17_op_f1": 75.0 + ep,
                "val_real_equip_fp": 2,
                "epochs_since_best": 0 if ep == 1 else 1,
            },
            "val_sim_per_class_mAP50": {c: 88.0 for c in CLASS_NAMES_17},
            "early_stop": {"epochs_since_best": 0 if ep == 1 else 1, "patience": 15},
        }
        for ep in [1, 2]
    ]
    run_summary = {
        "selected_epoch": 2, "selected_checkpoint_mb": 5.5, "train_minutes": 1.2, "early_stop_triggered": False,
        "hyperparams": {"epochs_max": 100, "epochs_ran": 2, "patience": 15},
        "semantic_init_report": {"mapped_targets": {"0:patient": "COCO 0:person"}},
    }
    audit = {
        "splits": {
            "train": {"total_images": 100, "sim_images": 80, "pub_images": 20},
            "val": {"total_images": 20, "sim_images": 15, "pub_images": 5},
            "test": {"total_images": 50, "sim_images": 40, "pub_images": 10},
        },
        "cleaning_stats": {"polygons_converted": 95, "duplicate_boxes_removed": 2},
        "audit_passed": True,
    }
    val_cal = {"recommended_equip_conf": 0.50}

    viz = tmp_path / "viz"
    plot_01_story_what_changed(models, run_summary, viz / "01_story_what_changed_infographic.png")
    plot_02_data_recipe_and_quarantine(audit, viz / "02_data_recipe_and_quarantine.png")
    plot_03_layperson_scorecard(mock_m, viz / "03_layperson_accuracy_scorecard.png")
    plot_04_training_journey_plain_story(telemetry, run_summary, viz / "04_training_journey_plain_story.png")
    plot_05_real_vs_sim_tradeoff(models, viz / "05_layperson_real_vs_sim_tradeoff.png")
    plot_09_train_loss_and_e2e_dynamics(telemetry, run_summary, viz / "09_train_loss_and_e2e_dynamics.png")
    plot_10_optimization_backbone_protection(telemetry, run_summary, viz / "10_optimization_backbone_protection.png")
    plot_11_val_trajectory_and_early_stop(telemetry, run_summary, viz / "11_val_trajectory_and_early_stop.png")
    plot_12_val_diagnostics_over_epochs(telemetry, run_summary, viz / "12_val_diagnostics_over_epochs.png")
    plot_13_sim_17cls_epoch_heatmap(telemetry, run_summary, viz / "13_sim_17cls_epoch_heatmap.png")
    plot_14_test_milestone_comparison(models, viz / "14_test_milestone_comparison.png")
    plot_15_test_sim_17cls_per_class_delta(models, viz / "15_test_sim_17cls_per_class_delta.png")
    plot_16_test_real_patient_doctor_deepdive(models, viz / "16_test_real_patient_doctor_deepdive.png")
    plot_17_confusion_and_error_taxonomy(mock_m, viz / "17_confusion_matrices_and_error_taxonomy.png")
    plot_18_pr_f1_iou_size_calibration(mock_m, val_cal, viz / "18_pr_f1_iou_size_calibration.png")
    plot_19_worst_failure_images_audit(mock_m, viz / "19_worst_failure_images_audit.png")
    plot_20_system_latency_and_hardware(telemetry, mock_m, viz / "20_system_latency_and_hardware.png")
    md_out = tmp_path / "report.md"
    html_out = tmp_path / "report.html"
    write_v3_markdown_and_html(models, run_summary, audit, val_cal, viz, md_out, html_out)

    pngs = list(viz.glob("*.png"))
    assert len(pngs) == 17
    for png in pngs:
        assert png.stat().st_size > 1000
    assert md_out.is_file() and html_out.is_file()
    assert "YOLO26n" in html_out.read_text(encoding="utf-8")


def test_colab_notebook_valid_json_and_detector_v3_resolution(tmp_path: Path):
    import json
    import sys

    nb_path = REPO_ROOT / "notebooks" / "finetune_yolo26_v3_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] >= 4
    first_src = "".join(nb["cells"][0]["source"])
    assert nb["cells"][0]["cell_type"] == "markdown"
    for req in ["Created", "Last Updated", "Author", "Objective", "References & Consumed Artifacts"]:
        assert req in first_src
    all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "for epoch in range" not in all_code
    assert "finetune_hospital_merged.py" in all_code
    assert "train_hospital_merged" in all_code
    assert "pub_images" in all_code and "real_images" not in all_code
    # Verify every notebook code cell parses as valid Python syntax
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<nb_cell_{idx}>", "exec")

    # Verify CLI scripts import cleanly when invoked directly without PYTHONPATH
    import subprocess
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval" / "generate_v3_report_and_viz.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--run-dir" in res.stdout

    # Verify standalone _match_iou matches one-to-one greedily without Ultralytics private import
    from scripts.eval.eval_hospital_merged import _match_iou
    iou_mat = np.array([[0.90, 0.85], [0.10, 0.60]], dtype=float)
    matched = _match_iou(iou_mat, np.array([0.50, 0.75]))
    assert matched.tolist() == [[True, True], [True, False]]
    assert _match_iou(np.zeros((0, 2)), np.array([0.50])).shape == (2, 1)
    assert _match_iou(np.zeros((2, 0)), np.array([0.50])).shape == (0, 1)

    # Verify HF auth header helper honors HF_TOKEN
    import os
    from scripts.data_pipeline.build_merged_hospital_dataset import _hf_auth_headers
    old_tok = os.environ.get("HF_TOKEN")
    try:
        os.environ["HF_TOKEN"] = "hf_test_dummy_token"
        assert _hf_auth_headers().get("Authorization") == "Bearer hf_test_dummy_token"
    finally:
        if old_tok is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = old_tok

    sim_py = str(REPO_ROOT / "sim_vision" / "python")
    if sim_py not in sys.path:
        sys.path.insert(0, sim_py)
    import detector as det_mod

    resolved = det_mod.resolve_model_path()
    assert Path(resolved).is_file() or "yolo26n" in resolved

    # Verify v3 checkpoint takes priority when present without mutating real repo
    orig_repo, orig_this = det_mod._REPO_ROOT, det_mod._THIS_DIR
    try:
        fake_repo = tmp_path / "repo"
        fake_this = fake_repo / "sim_vision" / "python"
        v3_ckpt = fake_repo / "models" / "yolo26n_hospital_merged_v3" / "yolo26n_hospital_merged_v3_best.pt"
        v6_ckpt = fake_repo / "models" / "yolo26n_hospital_robot_v6_best" / "yolo26n_hospital_robot_best_map92.6.pt"
        v6_ckpt.parent.mkdir(parents=True, exist_ok=True)
        v6_ckpt.write_bytes(b"v6")
        det_mod._REPO_ROOT = fake_repo
        det_mod._THIS_DIR = fake_this
        assert det_mod.resolve_model_path() == str(v6_ckpt)
        v3_ckpt.parent.mkdir(parents=True, exist_ok=True)
        v3_ckpt.write_bytes(b"v3")
        assert det_mod.resolve_model_path() == str(v3_ckpt)
    finally:
        det_mod._REPO_ROOT = orig_repo
        det_mod._THIS_DIR = orig_this

    # If real yolo26n.pt is present locally, verify HospitalMergedTrainer.setup_model() + semantic init
    # using a self-contained synthetic data.yaml in tmp_path (works even before v3 dataset is built).
    base_pt = REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt"
    if base_pt.is_file():
        from scripts.train.finetune_hospital_merged import HospitalMergedTrainer

        synth_ds = tmp_path / "synth_v3"
        for sp in ("train", "val"):
            (synth_ds / sp / "images").mkdir(parents=True, exist_ok=True)
            (synth_ds / sp / "labels").mkdir(parents=True, exist_ok=True)
            img_p = synth_ds / sp / "images" / "sim_0.jpg"
            _make_rgb_jpg(img_p, size=(64, 64))
            (synth_ds / sp / "labels" / "sim_0.txt").write_text("0 0.5 0.5 0.3 0.4\n", encoding="utf-8")
        names_yaml = "\n".join(f"  {i}: cls_{i}" for i in range(17))
        synth_yaml = synth_ds / "data.yaml"
        synth_yaml.write_text(
            f"path: {synth_ds}\ntrain: train/images\nval: val/images\nnc: 17\nnames:\n{names_yaml}\n",
            encoding="utf-8",
        )

        HospitalMergedTrainer.semantic_coco_init = True
        HospitalMergedTrainer.semantic_include_furniture = False
        HospitalMergedTrainer.domain_masked_loss = True
        HospitalMergedTrainer.backbone_layers = 11
        HospitalMergedTrainer.backbone_freeze_epochs = 10
        HospitalMergedTrainer.backbone_lr_mult = 0.2
        HospitalMergedTrainer.semantic_init_report = {}
        tr = HospitalMergedTrainer(
            overrides={
                "model": str(base_pt),
                "data": str(synth_yaml),
                "epochs": 1,
                "device": "cpu",
                "workers": 0,
                "optimizer": "AdamW",
                "lr0": 5e-4,
                "warmup_bias_lr": 0.0,
                "auto_augment": None,
                "erasing": 0.25,
                "patience": 0,
                "mosaic": 0.0,
                "project": str(tmp_path / "runs"),
                "name": "smoke_setup",
                "exist_ok": True,
                "verbose": False,
            }
        )
        tr.setup_model()
        assert HospitalMergedTrainer.semantic_init_report.get("applied") is True
        assert HospitalMergedTrainer.semantic_init_report.get("include_furniture") is False
        assert HospitalMergedTrainer.semantic_init_report.get("scale_shapes", {}).get("cv3", [[0]])[0][:2] == [17, 80]

        # Verify differential LR optimizer & Stage-1/Stage-2 backbone freeze toggling
        opt = tr.build_optimizer(tr.model, name="AdamW", lr=5e-4, momentum=0.9, decay=5e-4)
        head_lrs = [pg["lr"] for pg in opt.param_groups if pg.get("scope") == "head"]
        bb_lrs = [pg["lr"] for pg in opt.param_groups if pg.get("scope") == "backbone"]
        assert head_lrs and all(lr == pytest.approx(5e-4) for lr in head_lrs)
        assert bb_lrs and all(lr == pytest.approx(1e-4) for lr in bb_lrs)

        tr.apply_backbone_freeze_state(frozen=True)
        bb_grads_frz = [p.requires_grad for n, p in tr.model.named_parameters() if HospitalMergedTrainer.is_backbone_param(n)]
        hd_grads_frz = [p.requires_grad for n, p in tr.model.named_parameters() if not HospitalMergedTrainer.is_backbone_param(n)]
        assert bb_grads_frz and not any(bb_grads_frz)
        assert hd_grads_frz and all(hd_grads_frz)
        assert len(tr.freeze_layer_names) == 11

        tr.apply_backbone_freeze_state(frozen=False)
        assert all(p.requires_grad for p in tr.model.parameters())
        assert tr.freeze_layer_names == []


# ---------------------------------------------------------------------------
# E7 (v3.2): Domain-Pure Mosaic, pub_cls_weight, Per-Class Equip Calibration
# ---------------------------------------------------------------------------


class TestE7DomainPureMosaicAndCalibration:
    def test_domain_pure_mosaic_never_mixes_domains(self):
        import pickle
        from ultralytics.data.augment import Compose, Mosaic
        from scripts.train.finetune_hospital_merged import (
            DomainPureMosaic,
            domain_tier_of_path,
            patch_dataset_domain_pure_mosaic,
        )

        class _DummyDS:
            def __init__(self, files):
                self.im_files = files
                self.cache = False
                self.buffer = list(range(len(files)))
                self.transforms = Compose([Mosaic(self, imgsz=640, p=1.0, n=4)])

            def __len__(self):
                return len(self.im_files)

        files = [
            "/tmp/sim_001.jpg",
            "/tmp/sim_002.jpg",
            "/tmp/sim_003.jpg",
            "/tmp/sim_004.jpg",
            "/tmp/pub_h2_001.jpg",
            "/tmp/pub_pd_002.jpg",
            "/tmp/pub_h2_003.jpg",
            "/tmp/pub_dv2_001.jpg",
        ]
        ds = _DummyDS(files)
        patched = patch_dataset_domain_pure_mosaic(ds)
        assert patched == 1
        dpm = ds.transforms.transforms[0]
        assert isinstance(dpm, DomainPureMosaic)
        assert dpm.buffer_enabled is False

        # Verify pickleability for multiprocessing DataLoader workers
        dpm._tier_indices_copy = pickle.loads(pickle.dumps(dpm._tier_indices))
        assert dpm._tier_indices_copy == dpm._tier_indices

        # Check 50 draws per tier: strictly same-tier indices!
        for path, expected_tier in [
            ("/tmp/sim_001.jpg", "sim"),
            ("/tmp/pub_h2_001.jpg", "pub_2cls"),
            ("/tmp/pub_dv2_001.jpg", "pub_doc"),
        ]:
            dpm._active_tier = domain_tier_of_path(path)
            for _ in range(50):
                idxs = dpm.get_indexes()
                assert len(idxs) == 3
                for idx in idxs:
                    assert domain_tier_of_path(files[idx]) == expected_tier
            dpm._active_tier = None

    def test_pub_cls_weight_scales_pub_loss_without_corrupting_telemetry(self):
        from scripts.train.finetune_hospital_merged import DomainMaskedDetectionLoss, build_domain_mask

        loss_obj = DomainMaskedDetectionLoss.__new__(DomainMaskedDetectionLoss)
        loss_obj._raw_bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        loss_obj.pub_cls_weight = 2.5
        loss_obj.reset_epoch_stats()

        im_files = ["sim_01.jpg", "pub_h2_01.jpg"]
        loss_obj._active_mask = build_domain_mask(im_files, nc=17, device=torch.device("cpu"), dtype=torch.float32)
        loss_obj._active_is_pub = torch.tensor([False, True])
        loss_obj._sim_imgs = 1
        loss_obj._pub_imgs = 1

        logits = torch.zeros((2, 4, 17), dtype=torch.float32)
        targets = torch.zeros((2, 4, 17), dtype=torch.float32)
        out = loss_obj._masked_bce(logits, targets)

        # Equipment classes 2..16 still zero on pub image
        assert out[1, :, 2:].abs().sum().item() == 0.0
        # Pub person classes (0..1) scaled by 2.5x relative to identical sim logits/targets
        ratio = out[1, :, :2].sum().item() / out[0, :, :2].sum().item()
        assert ratio == pytest.approx(2.5, rel=1e-4)
        # Telemetry records unweighted per-img BCE
        stats = loss_obj.get_epoch_domain_stats()
        expected_unweighted_pub = float(loss_obj._raw_bce(logits[1:2, :, :2], targets[1:2, :, :2]).sum().item())
        assert stats["pub_bce_per_img"] == pytest.approx(expected_unweighted_pub, abs=1e-3)

    def test_per_class_equip_conf_preserves_clean_class_recall_and_pr_curve(self, tmp_path):
        from scripts.eval.eval_hospital_merged import CLASS_NAMES_17, _build_op_conf_mask, evaluate_slice

        # Verify mask logic
        cls_arr = np.array([0, 1, 11, 15, 11])
        conf_arr = np.array([0.30, 0.30, 0.40, 0.30, 0.60])
        pc_map = {cid: 0.25 for cid in range(2, 17)}
        pc_map[11] = 0.55  # elevate only hospital_bed
        mask = _build_op_conf_mask(cls_arr, conf_arr, op_conf=0.25, equip_conf_override=pc_map)
        assert mask.tolist() == [True, True, False, True, True]

        # Verify evaluate_slice keeps vital_monitor (15) at 0.30 while suppressing bed (11) FP at 0.40
        lbl = tmp_path / "sim_01.txt"
        lbl.write_text("15 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        sample = {
            "name": "sim_01.jpg",
            "domain": "sim_hospital",
            "img_path": tmp_path / "sim_01.jpg",
            "lbl_path": lbl,
            "width": 100,
            "height": 100,
            "pred_boxes": np.array([[40.0, 40.0, 60.0, 60.0], [5.0, 5.0, 25.0, 25.0]]),
            "pred_confs": np.array([0.30, 0.40]),
            "pred_cls": np.array([15, 11]),
        }
        res_scalar = evaluate_slice([sample], CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=0.25, equip_conf_override=0.45)
        res_pc = evaluate_slice([sample], CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=0.25, equip_conf_override=pc_map)
        assert res_scalar["op_tp"] == 0 and res_scalar["op_fn"] == 1  # scalar 0.45 killed vital_monitor TP!
        assert res_pc["op_tp"] == 1 and res_pc["op_fp"] == 0 and res_pc["op_fn"] == 0  # per-class kept vital_monitor & killed bed FP!
        assert res_pc["mAP50"] == pytest.approx(res_scalar["mAP50"], abs=1e-4)  # PR-curve untouched!


# ---------------------------------------------------------------------------
# Phase 1: Layer-wise WiSE-FT + Frozen Foundation Person-Role Reranker
# ---------------------------------------------------------------------------


class _ToyWiseNet(torch.nn.Module):
    def __init__(self, val: float):
        super().__init__()
        self.model = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4, bias=False) for _ in range(13)]
        )
        with torch.no_grad():
            for layer in self.model:
                layer.weight.fill_(val)


class TestPhase1WiseFTAndReranker:
    def test_wise_ft_blends_only_backbone_layers(self, tmp_path):
        from scripts.eval.wise_ft_and_reranker import build_wise_ft_checkpoint

        ft_p = tmp_path / "ft.pt"
        coco_p = tmp_path / "coco.pt"
        out_p = tmp_path / "wise.pt"
        torch.save({"model": _ToyWiseNet(1.0), "ema": None}, ft_p)
        torch.save({"model": _ToyWiseNet(3.0), "ema": None}, coco_p)

        _, n_blended = build_wise_ft_checkpoint(ft_p, coco_p, alpha=0.25, out_path=out_p, backbone_layers=11)
        assert n_blended == 11
        loaded = torch.load(out_p, map_location="cpu", weights_only=False)["model"]
        # Backbone layers 0..10: 0.75 * 1.0 + 0.25 * 3.0 = 1.5
        for i in range(11):
            assert loaded.model[i].weight.mean().item() == pytest.approx(1.5, abs=1e-5)
        # Neck/head layers 11..12: untouched at 1.0
        for i in range(11, 13):
            assert loaded.model[i].weight.mean().item() == pytest.approx(1.0, abs=1e-5)

    def test_logistic_probe_and_person_role_rerank_untouched_equipment(self):
        from scripts.eval.wise_ft_and_reranker import (
            apply_person_role_rerank,
            fit_l2_logistic_probe,
            predict_probe_proba,
        )

        rng = np.random.default_rng(0)
        x0 = rng.normal(-2.0, 0.5, size=(40, 8)).astype(np.float32)
        x1 = rng.normal(+2.0, 0.5, size=(40, 8)).astype(np.float32)
        X = np.vstack([x0, x1])
        y = np.array([0] * 40 + [1] * 40, dtype=np.int64)
        coef, bias = fit_l2_logistic_probe(X, y, l2_reg=0.1)
        probs = predict_probe_proba(X, coef, bias)
        acc = float(((probs >= 0.5) == y).mean())
        assert acc >= 0.98

        # Verify rerank flips misclassified patient->doctor but NEVER touches equipment class 11
        sample = {
            "domain": "real_public",
            "pred_boxes": np.array([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 80, 80]], dtype=float),
            "pred_confs": np.array([0.40, 0.80, 0.75], dtype=float),
            "pred_cls": np.array([0, 1, 11], dtype=int),
        }
        # Reranker strongly says box 0 is doctor (0.95) and box 1 is patient (0.05)
        out = apply_person_role_rerank([sample], [{0: 0.95, 1: 0.05, 2: 0.99}], lam=0.8, tau=0.5, gamma=0.0)
        assert out[0]["pred_cls"].tolist() == [1, 0, 11]
        assert out[0]["pred_confs"].tolist() == pytest.approx([0.40, 0.80, 0.75])

    def test_model_soup_averages_checkpoints_cleanly(self, tmp_path):
        from scripts.eval.wise_ft_and_reranker import build_model_soup_checkpoint

        p1, p2, p3, out = tmp_path / "c1.pt", tmp_path / "c2.pt", tmp_path / "c3.pt", tmp_path / "soup.pt"
        torch.save({"model": _ToyWiseNet(1.0), "ema": None}, p1)
        torch.save({"model": _ToyWiseNet(2.0), "ema": None}, p2)
        torch.save({"model": _ToyWiseNet(6.0), "ema": None}, p3)
        build_model_soup_checkpoint([p1, p2, p3], out)
        loaded = torch.load(out, map_location="cpu", weights_only=False)["model"]
        assert loaded.model[0].weight.mean().item() == pytest.approx(3.0, abs=1e-5)
        assert loaded.model[12].weight.mean().item() == pytest.approx(3.0, abs=1e-5)


class TestE8TeacherPrimitives:
    def test_rfs_and_auto_class_weights_boost_rare_sim_classes(self, tmp_path):
        from scripts.train.finetune_hospital_merged import build_rfs_train_yaml, compute_train_class_weights

        idir = tmp_path / "train" / "images"
        ldir = tmp_path / "train" / "labels"
        idir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        # 20 common sim images (class 16), 1 rare sim image (class 12), 2 pub images
        for i in range(20):
            (idir / f"sim_c_{i:02d}.jpg").write_bytes(b"jpg")
            (ldir / f"sim_c_{i:02d}.txt").write_text("16 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (idir / "sim_rare_00.jpg").write_bytes(b"jpg")
        (ldir / "sim_rare_00.txt").write_text("12 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (idir / "pub_h2_00.jpg").write_bytes(b"jpg")
        (ldir / "pub_h2_00.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (idir / "pub_pd_01.jpg").write_bytes(b"jpg")
        (ldir / "pub_pd_01.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        base_yaml = tmp_path / "base.yaml"
        base_yaml.write_text("path: .\ntrain: train/images\nval: val/images\nnc: 17\n", encoding="utf-8")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        out_yaml, stats = build_rfs_train_yaml(tmp_path, base_yaml, run_dir, rfs_threshold=0.25, max_repeat=3)
        assert out_yaml.is_file()
        assert stats["class_repeat_factors"]["stretcher_cart"] > stats["class_repeat_factors"]["hospital_chair"]
        assert stats["pub_entries"] == 3  # 2x patient + 1x doctor

        cw = compute_train_class_weights(tmp_path, nc=17)
        assert len(cw) == 17
        assert 1.0 <= cw[12] <= 2.0
        assert cw[12] > cw[16]

    def test_rare_sim_copy_paste_and_real_degrade_respect_domain_boundaries(self, tmp_path):
        import cv2
        from ultralytics.utils.instance import Instances
        from scripts.train.finetune_hospital_merged import RareClassSimCopyPaste, RealDomainDegradeAug

        src_img_p = tmp_path / "sim_src.jpg"
        cv2.imwrite(str(src_img_p), np.full((128, 128, 3), 200, dtype=np.uint8))
        bank = [(str(src_img_p), 12, (0.5, 0.5, 0.2, 0.2))]
        cp = RareClassSimCopyPaste(patch_bank=bank, p=1.0, max_pastes=1)
        deg = RealDomainDegradeAug(p=1.0)

        def _make_lbl(im_file: str):
            return {
                "im_file": im_file,
                "img": np.full((256, 256, 3), 40, dtype=np.uint8),
                "instances": Instances(
                    bboxes=np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32),
                    segments=np.zeros((1, 0, 2), dtype=np.float32),
                    bbox_format="xyxy",
                    normalized=False,
                ),
                "cls": np.array([[0]], dtype=np.float32),
            }

        # CopyPaste touches sim_* ONLY, never pub_*
        out_pub = cp(_make_lbl("/tmp/pub_h2_01.jpg"))
        assert len(out_pub["cls"]) == 1
        out_sim = cp(_make_lbl("/tmp/sim_01.jpg"))
        assert len(out_sim["cls"]) == 2
        assert int(out_sim["cls"][-1, 0]) == 12

        # RealDomainDegradeAug touches pub_* ONLY, never sim_*
        sim_lbl = _make_lbl("/tmp/sim_01.jpg")
        orig_sim_img = sim_lbl["img"].copy()
        assert np.array_equal(deg(sim_lbl)["img"], orig_sim_img)
        pub_lbl = _make_lbl("/tmp/pub_h2_01.jpg")
        pub_lbl["img"] = np.random.default_rng(42).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        orig_pub_img = pub_lbl["img"].copy()
        assert not np.array_equal(deg(pub_lbl)["img"], orig_pub_img)
