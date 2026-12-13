#!/usr/bin/env python3
"""Unified evaluation suite for YOLO26n across Merged, Real Public, and Sim Hospital splits.

Supports:
  - Pretrained COCO models (--coco-pretrained):
      * Person-Unified (1 class: COCO person vs GT patient U doctor)
      * COCO-to-Hospital 17-class mapped (person->patient, bed->hospital_bed, chair/bench/couch->hospital_chair)
  - Hospital Finetuned models (17 classes):
      * Merged 2-class (patient, doctor)
      * Real Public 2-class (patient, doctor)
      * Sim Hospital 2-class (patient, doctor)
      * Person-Unified 1-class (for direct apples-to-apples comparison with COCO pretrained)
      * Sim Hospital 17-class official Ultralytics model.val()
  - Both PR-curve metrics (conf=0.001) and operating-point metrics (conf=0.25), plus MPS/CPU latency.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.validator import _match_iou
from ultralytics.utils.metrics import ap_per_class, box_iou

REPO_ROOT = Path(__file__).resolve().parents[2]
MERGED_DIR = REPO_ROOT / "data" / "hospital_merged_yolo26"

CLASS_NAMES_17 = {
    0: "patient",
    1: "doctor",
    2: "wheelchair",
    3: "queue_kiosk",
    4: "reception_counter",
    5: "sanitizer_stand",
    6: "pccc_station",
    7: "medical_waste_bin",
    8: "water_dispenser",
    9: "wc_station",
    10: "elevator_doors",
    11: "hospital_bed",
    12: "stretcher_cart",
    13: "iv_stand",
    14: "medical_trolley",
    15: "vital_monitor",
    16: "hospital_chair",
}

COCO_NAME_TO_HOSPITAL = {
    "person": 0,
    "bed": 11,
    "chair": 16,
    "bench": 16,
    "couch": 16,
}

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def build_coco_lut(model_names: dict[int, str]) -> dict[int, int]:
    """Map COCO class IDs to Hospital 17-class IDs using detector.py semantics."""
    lut: dict[int, int] = {}
    for cid, cname in model_names.items():
        hid = COCO_NAME_TO_HOSPITAL.get(str(cname).lower())
        if hid is not None:
            lut[int(cid)] = hid
    return lut


def remap_predictions(
    pred_boxes: np.ndarray,
    pred_confs: np.ndarray,
    pred_cls: np.ndarray,
    class_lut: dict[int, int] | None,
    allowed_classes: set[int] | None,
    collapse_to_zero: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter and optionally remap predicted boxes/classes."""
    if len(pred_cls) == 0:
        return np.zeros((0, 4), dtype=float), np.zeros((0,), dtype=float), np.zeros((0,), dtype=int)

    keep_idx = []
    mapped_cls = []
    for i, cid in enumerate(pred_cls):
        c = int(cid)
        if class_lut is not None:
            if c not in class_lut:
                continue
            c = class_lut[c]
        if collapse_to_zero is not None and c in collapse_to_zero:
            c = 0
        if allowed_classes is not None and c not in allowed_classes:
            continue
        keep_idx.append(i)
        mapped_cls.append(c)

    if not keep_idx:
        return np.zeros((0, 4), dtype=float), np.zeros((0,), dtype=float), np.zeros((0,), dtype=int)

    idx_arr = np.asarray(keep_idx, dtype=int)
    return pred_boxes[idx_arr], pred_confs[idx_arr], np.asarray(mapped_cls, dtype=int)


def load_gt_xyxy(
    lbl_path: Path,
    img_w: int,
    img_h: int,
    allowed_classes: set[int] | None = None,
    collapse_to_zero: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read YOLO normalized txt labels into pixel xyxy boxes and class IDs."""
    boxes = []
    classes = []
    if lbl_path.exists():
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                if allowed_classes is not None and cid not in allowed_classes:
                    continue
                if collapse_to_zero is not None and cid in collapse_to_zero:
                    cid = 0
                xc, yc, w, h = map(float, parts[1:5])
                x1 = (xc - w / 2.0) * img_w
                y1 = (yc - h / 2.0) * img_h
                x2 = (xc + w / 2.0) * img_w
                y2 = (yc + h / 2.0) * img_h
                boxes.append([x1, y1, x2, y2])
                classes.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=float), np.zeros((0,), dtype=int)
    return np.asarray(boxes, dtype=float), np.asarray(classes, dtype=int)


def evaluate_slice(
    samples: list[dict[str, Any]],
    names: dict[int, str],
    allowed_gt_classes: set[int],
    allowed_pred_classes: set[int],
    pred_lut: dict[int, int] | None = None,
    collapse_to_zero: set[int] | None = None,
    op_conf: float = 0.25,
) -> dict[str, Any]:
    """Compute Ultralytics-exact PR-curve mAP and operating-point P/R/F1 on a slice."""
    tp_all = []
    conf_all = []
    pred_cls_all = []
    target_cls_all = []

    op_tp = 0
    op_fp = 0
    op_fn = 0

    for item in samples:
        gt_boxes, gt_cls = load_gt_xyxy(
            item["lbl_path"],
            item["width"],
            item["height"],
            allowed_classes=allowed_gt_classes,
            collapse_to_zero=collapse_to_zero,
        )
        p_boxes, p_confs, p_cls = remap_predictions(
            item["pred_boxes"],
            item["pred_confs"],
            item["pred_cls"],
            class_lut=pred_lut,
            allowed_classes=allowed_pred_classes,
            collapse_to_zero=collapse_to_zero,
        )
        # Sort predictions descending by confidence (required by _match_iou & ap_per_class)
        if len(p_confs) > 0:
            order = np.argsort(-p_confs)
            p_boxes, p_confs, p_cls = p_boxes[order], p_confs[order], p_cls[order]

        target_cls_all.append(gt_cls)
        if len(p_cls) == 0:
            tp_mat = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
        elif len(gt_cls) == 0:
            tp_mat = np.zeros((len(p_cls), len(IOU_THRESHOLDS)), dtype=bool)
        else:
            iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(p_boxes)).numpy()
            iou_cls = iou_mat * (gt_cls[:, None] == p_cls[None, :])
            tp_mat = _match_iou(iou_cls, IOU_THRESHOLDS)

        tp_all.append(tp_mat)
        conf_all.append(p_confs)
        pred_cls_all.append(p_cls)

        # Operating point @ op_conf (IoU=0.50)
        mask_op = p_confs >= op_conf
        if len(gt_cls) == 0:
            op_fp += int(mask_op.sum())
        elif not mask_op.any():
            op_fn += len(gt_cls)
        else:
            p_op_b = p_boxes[mask_op]
            p_op_c = p_cls[mask_op]
            iou_op = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(p_op_b)).numpy()
            iou_op_cls = iou_op * (gt_cls[:, None] == p_op_c[None, :])
            matched_op = _match_iou(iou_op_cls, np.array([0.50]))[:, 0]
            tp_img = int(matched_op.sum())
            op_tp += tp_img
            op_fp += int(len(p_op_c) - tp_img)
            op_fn += int(len(gt_cls) - tp_img)

    tp_cat = np.concatenate(tp_all, axis=0) if tp_all else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    conf_cat = np.concatenate(conf_all, axis=0) if conf_all else np.zeros((0,), dtype=float)
    pred_cls_cat = np.concatenate(pred_cls_all, axis=0) if pred_cls_all else np.zeros((0,), dtype=int)
    target_cls_cat = np.concatenate(target_cls_all, axis=0) if target_cls_all else np.zeros((0,), dtype=int)

    per_class: dict[str, dict[str, Any]] = {}
    if len(target_cls_cat) > 0:
        _, _, p_arr, r_arr, f1_arr, ap_arr, uniq_cls, *_ = ap_per_class(
            tp_cat, conf_cat, pred_cls_cat, target_cls_cat, plot=False, names=names
        )
        gt_counts = np.bincount(target_cls_cat.astype(int), minlength=max(names.keys()) + 1)
        uniq_list = uniq_cls.tolist()
        for cid, cname in sorted(names.items()):
            gt_n = int(gt_counts[cid]) if cid < len(gt_counts) else 0
            if cid in uniq_list:
                idx = uniq_list.index(cid)
                per_class[cname] = {
                    "class_id": cid,
                    "gt_boxes": gt_n,
                    "precision": round(float(p_arr[idx]) * 100.0, 2),
                    "recall": round(float(r_arr[idx]) * 100.0, 2),
                    "f1": round(float(f1_arr[idx]) * 100.0, 2),
                    "mAP50": round(float(ap_arr[idx, 0]) * 100.0, 2),
                    "mAP50_95": round(float(ap_arr[idx].mean()) * 100.0, 2),
                }
            else:
                per_class[cname] = {
                    "class_id": cid,
                    "gt_boxes": gt_n,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "mAP50": 0.0,
                    "mAP50_95": 0.0,
                }
        # Macro average across all classes in `names` that have GT > 0 (or all names)
        active = [v for v in per_class.values() if v["gt_boxes"] > 0]
        macro_p = float(np.mean([v["precision"] for v in active])) if active else 0.0
        macro_r = float(np.mean([v["recall"] for v in active])) if active else 0.0
        macro_map50 = float(np.mean([v["mAP50"] for v in active])) if active else 0.0
        macro_map = float(np.mean([v["mAP50_95"] for v in active])) if active else 0.0
    else:
        macro_p = macro_r = macro_map50 = macro_map = 0.0

    op_p = (op_tp / max(1, op_tp + op_fp)) * 100.0
    op_r = (op_tp / max(1, op_tp + op_fn)) * 100.0
    op_f1 = (2 * op_p * op_r / max(1e-6, op_p + op_r)) if (op_p + op_r) > 0 else 0.0

    return {
        "num_images": len(samples),
        "total_gt_boxes": int(len(target_cls_cat)),
        "mAP50": round(macro_map50, 2),
        "mAP50_95": round(macro_map, 2),
        "precision": round(macro_p, 2),
        "recall": round(macro_r, 2),
        "f1": round(float(2 * macro_p * macro_r / max(1e-6, macro_p + macro_r)), 2),
        "op_conf": op_conf,
        "op_precision": round(op_p, 2),
        "op_recall": round(op_r, 2),
        "op_f1": round(op_f1, 2),
        "op_tp": op_tp,
        "op_fp": op_fp,
        "op_fn": op_fn,
        "per_class": per_class,
    }


def _predict_samples(
    model: YOLO,
    idir: Path,
    ldir: Path,
    imgsz: int,
    iou_nms: float,
    device: str,
) -> list[dict[str, Any]]:
    """Run batched YOLO inference on all JPGs in `idir` and return raw prediction records."""
    img_paths = sorted(idir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg files found in {idir}")

    samples: list[dict[str, Any]] = []
    batch_size = 16
    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=0.001,
            iou=iou_nms,
            device=device,
            verbose=False,
            max_det=300,
        )
        for img_p, res in zip(chunk, results):
            h_img, w_img = res.orig_shape
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                p_xyxy = boxes.xyxy.cpu().numpy()
                p_conf = boxes.conf.cpu().numpy()
                p_cls = boxes.cls.cpu().numpy().astype(int)
            else:
                p_xyxy = np.zeros((0, 4), dtype=float)
                p_conf = np.zeros((0,), dtype=float)
                p_cls = np.zeros((0,), dtype=int)
            samples.append(
                {
                    "name": img_p.name,
                    "domain": "real_public" if img_p.name.startswith("pub_") else "sim_hospital",
                    "img_path": img_p,
                    "lbl_path": ldir / f"{img_p.stem}.txt",
                    "width": w_img,
                    "height": h_img,
                    "pred_boxes": p_xyxy,
                    "pred_confs": p_conf,
                    "pred_cls": p_cls,
                }
            )
    return samples


def run_evaluation(
    model_path: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "mps",
    coco_pretrained: bool = False,
    op_conf: float = 0.25,
    iou_nms: float = 0.50,
    run_official_sim_val: bool = True,
    measure_latency: bool = True,
    output_json: Path | None = None,
    merged_dir: Path = MERGED_DIR,
    eval_patient_cctv: bool = False,
    eval_cctv_external: bool = False,
) -> dict[str, Any]:
    """Run comprehensive multi-slice evaluation of a YOLO model on the merged dataset."""
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("==================================================================")
    print(f"🔬 EVALUATING MODEL: {model_path.name}")
    print(f"   Dataset: {merged_dir.name} | Split: {split} | imgsz={imgsz} | device={device} | coco={coco_pretrained}")
    print("==================================================================")

    model = YOLO(str(model_path))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    coco_lut = build_coco_lut(model_names) if coco_pretrained else None

    samples = _predict_samples(
        model,
        merged_dir / split / "images",
        merged_dir / split / "labels",
        imgsz=imgsz,
        iou_nms=iou_nms,
        device=device,
    )

    real_samples = [s for s in samples if s["domain"] == "real_public"]
    sim_samples = [s for s in samples if s["domain"] == "sim_hospital"]

    metrics_out: dict[str, Any] = {
        "model_path": str(model_path),
        "model_name": model_path.stem,
        "split": split,
        "imgsz": imgsz,
        "device": device,
        "coco_pretrained": coco_pretrained,
        "op_conf": op_conf,
        "iou_nms": iou_nms,
        "slices": {},
    }

    # 1. Person-Unified (1 class: person = patient U doctor) — comparable across ALL models
    person_names = {0: "person"}
    metrics_out["slices"]["merged_person_unified"] = evaluate_slice(
        samples,
        person_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0},
        pred_lut=coco_lut,
        collapse_to_zero={0, 1},
        op_conf=op_conf,
    )
    metrics_out["slices"]["real_person_unified"] = evaluate_slice(
        real_samples,
        person_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0},
        pred_lut=coco_lut,
        collapse_to_zero={0, 1},
        op_conf=op_conf,
    )
    metrics_out["slices"]["sim_person_unified"] = evaluate_slice(
        sim_samples,
        person_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0},
        pred_lut=coco_lut,
        collapse_to_zero={0, 1},
        op_conf=op_conf,
    )

    # 2. 2-class Person Breakdown (patient vs doctor)
    two_cls_names = {0: "patient", 1: "doctor"}
    metrics_out["slices"]["merged_2class"] = evaluate_slice(
        samples,
        two_cls_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0, 1},
        pred_lut=coco_lut,
        op_conf=op_conf,
    )
    metrics_out["slices"]["real_2class"] = evaluate_slice(
        real_samples,
        two_cls_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0, 1},
        pred_lut=coco_lut,
        op_conf=op_conf,
    )
    metrics_out["slices"]["sim_2class"] = evaluate_slice(
        sim_samples,
        two_cls_names,
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0, 1},
        pred_lut=coco_lut,
        op_conf=op_conf,
    )

    # 3. Sim 17-class breakdown
    metrics_out["slices"]["sim_17class_custom"] = evaluate_slice(
        sim_samples,
        CLASS_NAMES_17,
        allowed_gt_classes=set(range(17)),
        allowed_pred_classes=set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
    )

    if run_official_sim_val and not coco_pretrained:
        yaml_name = "hospital_merged_v2_eval_sim.yaml" if "_v2" in merged_dir.name else "hospital_merged_eval_sim.yaml"
        sim_yaml = REPO_ROOT / "configs" / yaml_name
        val_res = model.val(
            data=str(sim_yaml),
            split=split,
            imgsz=imgsz,
            conf=0.001,
            iou=iou_nms,
            device=device,
            plots=False,
            verbose=False,
        )
        per_c = {}
        ap_idx = list(val_res.box.ap_class_index) if val_res.box.ap_class_index is not None else []
        for cid, cname in CLASS_NAMES_17.items():
            if cid in ap_idx:
                pos = ap_idx.index(cid)
                per_c[cname] = {
                    "class_id": cid,
                    "precision": round(float(val_res.box.p[pos]) * 100.0, 2),
                    "recall": round(float(val_res.box.r[pos]) * 100.0, 2),
                    "mAP50": round(float(val_res.box.ap50[pos]) * 100.0, 2),
                    "mAP50_95": round(float(val_res.box.maps[pos]) * 100.0, 2),
                }
        metrics_out["slices"]["sim_17class_official_val"] = {
            "num_images": len(sim_samples),
            "mAP50": round(float(val_res.box.map50) * 100.0, 2),
            "mAP50_95": round(float(val_res.box.map) * 100.0, 2),
            "precision": round(float(val_res.box.mp) * 100.0, 2),
            "recall": round(float(val_res.box.mr) * 100.0, 2),
            "per_class": per_c,
        }

    # 3b. Held-out Vietnamese Patient CCTV slice (hospital_person_filtered_patient)
    if eval_patient_cctv and (merged_dir / "test_patient_cctv" / "images").is_dir():
        hp_samples = _predict_samples(
            model,
            merged_dir / "test_patient_cctv" / "images",
            merged_dir / "test_patient_cctv" / "labels",
            imgsz=imgsz,
            iou_nms=iou_nms,
            device=device,
        )
        metrics_out["slices"]["test_patient_cctv_strict"] = evaluate_slice(
            hp_samples,
            {0: "patient"},
            allowed_gt_classes={0},
            allowed_pred_classes={0},
            pred_lut=coco_lut,
            op_conf=op_conf,
        )
        metrics_out["slices"]["test_patient_cctv_person_unified"] = evaluate_slice(
            hp_samples,
            {0: "person"},
            allowed_gt_classes={0},
            allowed_pred_classes={0},
            pred_lut=coco_lut,
            collapse_to_zero={0, 1},
            op_conf=op_conf,
        )

    # 3c. Isolated External Clinic CCTV stress test (giam_sat_benh_vien: 1-class person only)
    if eval_cctv_external and (merged_dir / "test_cctv_person_external" / "images").is_dir():
        gs_samples = _predict_samples(
            model,
            merged_dir / "test_cctv_person_external" / "images",
            merged_dir / "test_cctv_person_external" / "labels",
            imgsz=imgsz,
            iou_nms=iou_nms,
            device=device,
        )
        metrics_out["slices"]["test_cctv_person_external_1class"] = evaluate_slice(
            gs_samples,
            {0: "person"},
            allowed_gt_classes={0},
            allowed_pred_classes={0},
            pred_lut=coco_lut,
            collapse_to_zero={0, 1},
            op_conf=op_conf,
        )

    # 4. Single-image latency benchmark (warmup 5 + up to 100 images stratified)
    if measure_latency:
        lat_imgs = (real_samples[:30] + sim_samples[:70])[:100]
        for _ in range(5):
            _ = model.predict(str(lat_imgs[0]["img_path"]), imgsz=imgsz, conf=op_conf, device=device, verbose=False)
        lat_ms = []
        for s in lat_imgs:
            t0 = time.perf_counter()
            _ = model.predict(str(s["img_path"]), imgsz=imgsz, conf=op_conf, device=device, verbose=False)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(lat_ms))
        metrics_out["latency"] = {
            "n_samples": len(lat_ms),
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
        }

    # Print concise report
    print_keys = [
        "merged_person_unified",
        "real_person_unified",
        "merged_2class",
        "real_2class",
        "sim_2class",
        "sim_17class_custom",
        "test_patient_cctv_strict",
        "test_patient_cctv_person_unified",
        "test_cctv_person_external_1class",
    ]
    for key in print_keys:
        if key not in metrics_out["slices"]:
            continue
        sl = metrics_out["slices"][key]
        print(
            f"  [{key:<32}] imgs={sl['num_images']:3d} | mAP50={sl['mAP50']:5.2f}% | "
            f"mAP50-95={sl['mAP50_95']:5.2f}% | P={sl['precision']:5.2f}% | R={sl['recall']:5.2f}% | "
            f"F1@{op_conf}={sl['op_f1']:5.2f}%"
        )
    if "sim_17class_official_val" in metrics_out["slices"]:
        ov = metrics_out["slices"]["sim_17class_official_val"]
        print(
            f"  [sim_17class_official  ] imgs={ov['num_images']:3d} | mAP50={ov['mAP50']:5.2f}% | "
            f"mAP50-95={ov['mAP50_95']:5.2f}% | P={ov['precision']:5.2f}% | R={ov['recall']:5.2f}%"
        )
    if "latency" in metrics_out:
        lat = metrics_out["latency"]
        print(f"  [latency               ] P50={lat['p50_ms']} ms | P95={lat['p95_ms']} ms | {lat['fps']} FPS")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"💾 Saved metrics JSON -> {output_json}")

    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO26 model on merged Hospital + Public dataset")
    parser.add_argument("--model", required=True, help="Path to .pt model weights")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--coco-pretrained", action="store_true")
    parser.add_argument("--op-conf", type=float, default=0.25)
    parser.add_argument("--iou-nms", type=float, default=0.50)
    parser.add_argument("--no-official-val", action="store_true")
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--eval-patient-cctv", action="store_true")
    parser.add_argument("--eval-cctv-external", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    run_evaluation(
        model_path=Path(args.model),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        coco_pretrained=args.coco_pretrained,
        op_conf=args.op_conf,
        iou_nms=args.iou_nms,
        run_official_sim_val=not args.no_official_val,
        measure_latency=not args.no_latency,
        output_json=args.output_json,
        merged_dir=Path(args.merged_dir),
        eval_patient_cctv=args.eval_patient_cctv,
        eval_cctv_external=args.eval_cctv_external,
    )


if __name__ == "__main__":
    main()
