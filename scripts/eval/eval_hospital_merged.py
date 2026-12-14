#!/usr/bin/env python3
"""Unified, anti-leakage evaluation and diagnostic suite for YOLO26n Hospital+Public.

Supports:
  - Pretrained COCO models (--coco-pretrained):
      * Person-Unified (1 class: COCO person vs GT patient U doctor)
      * COCO-to-Hospital 17-class mapped
  - Hospital Finetuned models (17 classes):
      * Real Public 2-class (patient, doctor) AND Unfiltered Real 17-class (exposes equipment FPs!)
      * Merged & Sim 2-class (patient, doctor)
      * Person-Unified 1-class (apples-to-apples comparison with COCO pretrained)
      * Sim Hospital 17-class (custom evaluator + official Ultralytics model.val())
      * Isolated External CCTV 1-class (v3: hospital_person & giam_sat; v2: patient_cctv & cctv_external)
  - Extended Diagnostics:
      * Object scale (Small / Medium / Large) breakdown
      * IoU threshold sweep (0.50..0.95) & Confidence threshold sweep (0.05..0.90)
      * Expected Calibration Error (ECE) & TP/FP confidence histograms
      * 17x17 + Background confusion matrix & TP/Loc/Swap/Hallucination/BG-FP/FN taxonomy
      * Val-only equipment confidence threshold calibration (zero test leakage)
      * Single-shot test guard (--require-train-finished) + Test_V1_Frozen SHA-256 verification
      * Optional ONNX parity & MPS/CUDA/CPU latency benchmark (P50/P90/P95/P99/FPS)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou


def _match_iou(iou: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Greedy one-to-one IoU matching (Ultralytics-compatible across all 8.x versions).

    Args:
        iou: Class-masked IoU matrix of shape (num_gt, num_preds), preds sorted by descending confidence.
        thresholds: 1D array of IoU thresholds of shape (T,).

    Returns:
        Boolean matrix of shape (num_preds, T).
    """
    n_gt, n_pred = iou.shape
    n_thr = len(thresholds)
    correct = np.zeros((n_pred, n_thr), dtype=bool)
    if n_gt == 0 or n_pred == 0 or n_thr == 0:
        return correct
    matched = np.zeros((n_gt, n_thr), dtype=bool)
    t_idx = np.arange(n_thr)
    min_thr = float(np.min(thresholds))
    for j in np.flatnonzero((iou >= min_thr).any(axis=0)):
        available = np.where(matched, 0.0, iou[:, j, None])
        k = available.argmax(axis=0)
        hits = available[k, t_idx] >= thresholds
        correct[j] = hits
        matched[k, t_idx] |= hits
    return correct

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
CONF_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]


def resolve_device(device: str = "auto") -> str:
    """Resolve compute device consistently across CUDA (Colab/Linux), Apple MPS, and CPU."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_test_checksums(merged_dir: Path) -> bool:
    """Verify Test_V1_Frozen image & label integrity before single-shot test benchmark."""
    manifest_path = merged_dir / "test_manifest_sha256.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen test manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, expected in manifest.items():
        img_p = merged_dir / "test" / "images" / fname
        lbl_p = merged_dir / "test" / "labels" / f"{Path(fname).stem}.txt"
        if not img_p.is_file() or not lbl_p.is_file():
            raise RuntimeError(f"Missing frozen test file: {fname}")
        if _compute_sha256(img_p) != expected["image_sha256"] or _compute_sha256(lbl_p) != expected["label_sha256"]:
            raise RuntimeError(f"Frozen test SHA-256 mismatch on {fname}")
    return True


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
    equip_conf_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter and optionally remap predicted boxes/classes (with optional equipment conf gating)."""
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
        if equip_conf_override is not None and c >= 2 and float(pred_confs[i]) < equip_conf_override:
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


def _build_op_conf_mask(
    p_cls: np.ndarray,
    p_confs: np.ndarray,
    op_conf: float,
    equip_conf_override: float | dict[int, float] | None,
) -> np.ndarray:
    """Build boolean operating-point mask supporting scalar or per-class equipment thresholds."""
    if len(p_cls) == 0:
        return np.zeros((0,), dtype=bool)
    if equip_conf_override is None:
        return p_confs >= op_conf
    if isinstance(equip_conf_override, dict):
        thrs = np.array(
            [
                op_conf if int(c) < 2 else max(op_conf, float(equip_conf_override.get(int(c), op_conf)))
                for c in p_cls
            ],
            dtype=float,
        )
        return p_confs >= thrs
    eff_eq_conf = max(op_conf, float(equip_conf_override))
    return np.where(p_cls >= 2, p_confs >= eff_eq_conf, p_confs >= op_conf)


def evaluate_slice(
    samples: list[dict[str, Any]],
    names: dict[int, str],
    allowed_gt_classes: set[int],
    allowed_pred_classes: set[int],
    pred_lut: dict[int, int] | None = None,
    collapse_to_zero: set[int] | None = None,
    op_conf: float = 0.25,
    equip_conf_override: float | dict[int, float] | None = None,
) -> dict[str, Any]:
    """Compute Ultralytics-exact PR-curve mAP and operating-point P/R/F1 on a slice."""
    tp_all = []
    conf_all = []
    pred_cls_all = []
    target_cls_all = []

    op_tp = 0
    op_fp = 0
    op_fn = 0
    equip_fp_by_cls: Counter[str] = Counter()
    patient_as_doctor = 0
    doctor_as_patient = 0

    for item in samples:
        gt_boxes, gt_cls = load_gt_xyxy(
            item["lbl_path"],
            item["width"],
            item["height"],
            allowed_classes=allowed_gt_classes,
            collapse_to_zero=collapse_to_zero,
        )
        # IMPORTANT: Do NOT apply equip_conf_override before PR-curve / ap_per_class!
        # Truncating classes 2..16 at e.g. 0.55 before ap_per_class artificially destroys
        # mAP@50 and mAP@50-95. Keep full conf>=0.001 predictions for PR/mAP, and apply
        # equip_conf_override strictly at the operating point below.
        p_boxes, p_confs, p_cls = remap_predictions(
            item["pred_boxes"],
            item["pred_confs"],
            item["pred_cls"],
            class_lut=pred_lut,
            allowed_classes=allowed_pred_classes,
            collapse_to_zero=collapse_to_zero,
            equip_conf_override=None,
        )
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

        # Operating point @ op_conf (with optional stricter scalar or per-class threshold for equipment 2..16)
        mask_op = _build_op_conf_mask(p_cls, p_confs, op_conf, equip_conf_override)
        p_op_b = p_boxes[mask_op]
        p_op_c = p_cls[mask_op]
        for pc in p_op_c:
            if int(pc) >= 2 and int(pc) not in allowed_gt_classes:
                equip_fp_by_cls[CLASS_NAMES_17.get(int(pc), f"cls_{int(pc)}")] += 1

        if len(gt_cls) == 0:
            op_fp += int(len(p_op_c))
        elif len(p_op_c) == 0:
            op_fn += len(gt_cls)
        else:
            iou_op = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(p_op_b)).numpy()
            iou_op_cls = iou_op * (gt_cls[:, None] == p_op_c[None, :])
            matched_op = _match_iou(iou_op_cls, np.array([0.50]))[:, 0]
            tp_img = int(matched_op.sum())
            op_tp += tp_img
            op_fp += int(len(p_op_c) - tp_img)
            op_fn += int(len(gt_cls) - tp_img)

            # Track person role swaps (patient <-> doctor) for unmatched boxes with IoU >= 0.50
            if 0 in allowed_gt_classes and 1 in allowed_gt_classes:
                for pi, m_ok in enumerate(matched_op):
                    if m_ok:
                        continue
                    best_gt_idx = int(np.argmax(iou_op[:, pi]))
                    if iou_op[best_gt_idx, pi] >= 0.50:
                        gc = int(gt_cls[best_gt_idx])
                        pc = int(p_op_c[pi])
                        if gc == 0 and pc == 1:
                            patient_as_doctor += 1
                        elif gc == 1 and pc == 0:
                            doctor_as_patient += 1

    tp_cat = np.concatenate(tp_all, axis=0) if tp_all else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    conf_cat = np.concatenate(conf_all, axis=0) if conf_all else np.zeros((0,), dtype=float)
    pred_cls_cat = np.concatenate(pred_cls_all, axis=0) if pred_cls_all else np.zeros((0,), dtype=int)
    target_cls_cat = np.concatenate(target_cls_all, axis=0) if target_cls_all else np.zeros((0,), dtype=int)

    per_class: dict[str, dict[str, Any]] = {}
    iou_sweep_map: dict[str, float] = {f"{t:.2f}": 0.0 for t in IOU_THRESHOLDS}
    pr_curves: dict[str, dict[str, list[float]]] = {}

    if len(target_cls_cat) > 0:
        _, _, p_arr, r_arr, f1_arr, ap_arr, uniq_cls, *curve_rest = ap_per_class(
            tp_cat, conf_cat, pred_cls_cat, target_cls_cat, plot=False, names=names
        )
        gt_counts = np.bincount(target_cls_cat.astype(int), minlength=max(names.keys()) + 1)
        uniq_list = uniq_cls.tolist()

        # Store downsampled PR curves if available (p_curve, r_curve in ap_per_class return)
        p_curve = curve_rest[0] if len(curve_rest) >= 2 else None
        r_curve = curve_rest[1] if len(curve_rest) >= 2 else None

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
                    "mAP75": round(float(ap_arr[idx, 5]) * 100.0, 2),
                    "mAP50_95": round(float(ap_arr[idx].mean()) * 100.0, 2),
                }
                if p_curve is not None and r_curve is not None and len(p_curve) > idx:
                    step = max(1, p_curve.shape[1] // 25)
                    pr_curves[cname] = {
                        "precision": [round(float(x) * 100.0, 2) for x in p_curve[idx, ::step]],
                        "recall": [round(float(x) * 100.0, 2) for x in r_curve[idx, ::step]],
                    }
            else:
                per_class[cname] = {
                    "class_id": cid,
                    "gt_boxes": gt_n,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "mAP50": 0.0,
                    "mAP75": 0.0,
                    "mAP50_95": 0.0,
                }
        active = [v for v in per_class.values() if v["gt_boxes"] > 0]
        macro_p = float(np.mean([v["precision"] for v in active])) if active else 0.0
        macro_r = float(np.mean([v["recall"] for v in active])) if active else 0.0
        macro_f1 = float(np.mean([v["f1"] for v in active])) if active else 0.0
        macro_map50 = float(np.mean([v["mAP50"] for v in active])) if active else 0.0
        macro_map75 = float(np.mean([v["mAP75"] for v in active])) if active else 0.0
        macro_map = float(np.mean([v["mAP50_95"] for v in active])) if active else 0.0

        active_cids = [v["class_id"] for v in active]
        active_indices = [uniq_list.index(cid) for cid in active_cids if cid in uniq_list]
        if active_indices:
            for ti, thr in enumerate(IOU_THRESHOLDS):
                iou_sweep_map[f"{thr:.2f}"] = round(float(ap_arr[active_indices, ti].mean()) * 100.0, 2)
    else:
        macro_p = macro_r = macro_f1 = macro_map50 = macro_map75 = macro_map = 0.0

    op_p = (op_tp / max(1, op_tp + op_fp)) * 100.0
    op_r = (op_tp / max(1, op_tp + op_fn)) * 100.0
    op_f1 = (2 * op_p * op_r / max(1e-6, op_p + op_r)) if (op_p + op_r) > 0 else 0.0

    return {
        "num_images": len(samples),
        "total_gt_boxes": int(len(target_cls_cat)),
        "mAP50": round(macro_map50, 2),
        "mAP75": round(macro_map75, 2),
        "mAP50_95": round(macro_map, 2),
        "precision": round(macro_p, 2),
        "recall": round(macro_r, 2),
        "f1": round(macro_f1, 2),
        "op_conf": op_conf,
        "op_precision": round(op_p, 2),
        "op_recall": round(op_r, 2),
        "op_f1": round(op_f1, 2),
        "op_tp": op_tp,
        "op_fp": op_fp,
        "op_fn": op_fn,
        "equipment_fp_count": int(sum(equip_fp_by_cls.values())),
        "equipment_fp_by_class": dict(sorted(equip_fp_by_cls.items())),
        "cross_class_swaps": {
            "patient_as_doctor": patient_as_doctor,
            "doctor_as_patient": doctor_as_patient,
        },
        "iou_sweep_mAP": iou_sweep_map,
        "pr_curves": pr_curves,
        "per_class": per_class,
    }


def compute_extended_diagnostics(
    samples: list[dict[str, Any]],
    names: dict[int, str],
    allowed_gt_classes: set[int],
    allowed_pred_classes: set[int],
    pred_lut: dict[int, int] | None = None,
    collapse_to_zero: set[int] | None = None,
    op_conf: float = 0.25,
    equip_conf_override: float | dict[int, float] | None = None,
    canonical_imgsz: int = 640,
) -> dict[str, Any]:
    """Compute size-bucket metrics, conf sweep, calibration (ECE), confusion matrix, and error taxonomy."""
    size_bins = {
        "small": {"gt": 0, "tp": 0, "fn": 0},
        "medium": {"gt": 0, "tp": 0, "fn": 0},
        "large": {"gt": 0, "tp": 0, "fn": 0},
    }
    n_cls = len(names)
    cls_keys = sorted(names.keys())
    cid_to_idx = {c: i for i, c in enumerate(cls_keys)}
    conf_mat = np.zeros((n_cls + 1, n_cls + 1), dtype=int)

    taxonomy = Counter(
        {
            "tp": 0,
            "localization_error": 0,
            "class_confusion": 0,
            "equipment_hallucination_fp": 0,
            "background_fp": 0,
            "missed_fn": 0,
        }
    )

    all_op_confs: list[float] = []
    all_op_is_tp: list[int] = []
    tp_ious: list[float] = []
    per_image_rows: list[dict[str, Any]] = []

    cached_items = []
    for item in samples:
        gt_b, gt_c = load_gt_xyxy(
            item["lbl_path"],
            item["width"],
            item["height"],
            allowed_classes=allowed_gt_classes,
            collapse_to_zero=collapse_to_zero,
        )
        # Keep all predictions for conf_sweep; apply equip_conf_override strictly at operating point
        p_b, p_cf, p_c = remap_predictions(
            item["pred_boxes"],
            item["pred_confs"],
            item["pred_cls"],
            class_lut=pred_lut,
            allowed_classes=allowed_pred_classes,
            collapse_to_zero=collapse_to_zero,
            equip_conf_override=None,
        )
        if len(p_cf) > 0:
            order = np.argsort(-p_cf)
            p_b, p_cf, p_c = p_b[order], p_cf[order], p_c[order]
        cached_items.append((item, gt_b, gt_c, p_b, p_cf, p_c))

        scale_area = (canonical_imgsz * canonical_imgsz) / max(1.0, float(item["width"] * item["height"]))
        gt_buckets = []
        for b in gt_b:
            area_640 = max(0.0, (b[2] - b[0]) * (b[3] - b[1])) * scale_area
            if area_640 < 32.0 * 32.0:
                bk = "small"
            elif area_640 < 96.0 * 96.0:
                bk = "medium"
            else:
                bk = "large"
            gt_buckets.append(bk)
            size_bins[bk]["gt"] += 1

        mask_op = _build_op_conf_mask(p_c, p_cf, op_conf, equip_conf_override)
        op_b, op_cf_v, op_c = p_b[mask_op], p_cf[mask_op], p_c[mask_op]

        img_tp = 0
        img_fp = 0
        img_fn = 0
        img_eq_fp = 0
        img_ious: list[float] = []

        if len(gt_c) == 0:
            img_fp = len(op_c)
            for pc, pcf in zip(op_c, op_cf_v):
                all_op_confs.append(float(pcf))
                all_op_is_tp.append(0)
                if int(pc) >= 2 and int(pc) not in allowed_gt_classes:
                    taxonomy["equipment_hallucination_fp"] += 1
                    img_eq_fp += 1
                else:
                    taxonomy["background_fp"] += 1
                if int(pc) in cid_to_idx:
                    conf_mat[n_cls, cid_to_idx[int(pc)]] += 1
        elif len(op_c) == 0:
            img_fn = len(gt_c)
            taxonomy["missed_fn"] += len(gt_c)
            for gc, bk in zip(gt_c, gt_buckets):
                size_bins[bk]["fn"] += 1
                if int(gc) in cid_to_idx:
                    conf_mat[cid_to_idx[int(gc)], n_cls] += 1
        else:
            iou_mat = box_iou(torch.from_numpy(gt_b), torch.from_numpy(op_b)).numpy()
            iou_cls = iou_mat * (gt_c[:, None] == op_c[None, :])
            matched_pred = _match_iou(iou_cls, np.array([0.50]))[:, 0]

            gt_matched = np.zeros(len(gt_c), dtype=bool)
            for pi in range(len(op_c)):
                pc = int(op_c[pi])
                pcf = float(op_cf_v[pi])
                all_op_confs.append(pcf)
                if matched_pred[pi]:
                    cand_ious = iou_cls[:, pi].copy()
                    cand_ious[gt_matched] = -1.0
                    gi = int(np.argmax(cand_ious))
                    best_iou = float(cand_ious[gi])
                    gt_matched[gi] = True
                    img_tp += 1
                    taxonomy["tp"] += 1
                    all_op_is_tp.append(1)
                    tp_ious.append(best_iou)
                    img_ious.append(best_iou)
                    size_bins[gt_buckets[gi]]["tp"] += 1
                    if int(gt_c[gi]) in cid_to_idx and pc in cid_to_idx:
                        conf_mat[cid_to_idx[int(gt_c[gi])], cid_to_idx[pc]] += 1
                else:
                    all_op_is_tp.append(0)
                    img_fp += 1
                    best_gi = int(np.argmax(iou_mat[:, pi]))
                    best_any_iou = float(iou_mat[best_gi, pi])
                    if pc >= 2 and pc not in allowed_gt_classes:
                        taxonomy["equipment_hallucination_fp"] += 1
                        img_eq_fp += 1
                    elif best_any_iou >= 0.50 and int(gt_c[best_gi]) != pc:
                        taxonomy["class_confusion"] += 1
                        if int(gt_c[best_gi]) in cid_to_idx and pc in cid_to_idx:
                            conf_mat[cid_to_idx[int(gt_c[best_gi])], cid_to_idx[pc]] += 1
                    elif 0.10 <= best_any_iou < 0.50 and int(gt_c[best_gi]) == pc:
                        taxonomy["localization_error"] += 1
                        if pc in cid_to_idx:
                            conf_mat[n_cls, cid_to_idx[pc]] += 1
                    else:
                        taxonomy["background_fp"] += 1
                        if pc in cid_to_idx:
                            conf_mat[n_cls, cid_to_idx[pc]] += 1

            for gi, is_m in enumerate(gt_matched):
                if not is_m:
                    img_fn += 1
                    taxonomy["missed_fn"] += 1
                    size_bins[gt_buckets[gi]]["fn"] += 1
                    if int(gt_c[gi]) in cid_to_idx:
                        conf_mat[cid_to_idx[int(gt_c[gi])], n_cls] += 1

        per_image_rows.append(
            {
                "image": item["name"],
                "domain": item["domain"],
                "gt_boxes": int(len(gt_c)),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "equip_fp": img_eq_fp,
                "mean_iou": round(float(np.mean(img_ious)), 4) if img_ious else 0.0,
                "mean_conf": round(float(op_cf_v.mean()), 4) if len(op_cf_v) > 0 else 0.0,
            }
        )

    conf_sweep_rows = []
    for c_thr in CONF_SWEEP:
        s_tp = s_fp = s_fn = s_eq = 0
        for _, gt_b, gt_c, p_b, p_cf, p_c in cached_items:
            mk = p_cf >= c_thr
            pb, pc = p_b[mk], p_c[mk]
            for cid in pc:
                if int(cid) >= 2 and int(cid) not in allowed_gt_classes:
                    s_eq += 1
            if len(gt_c) == 0:
                s_fp += len(pc)
            elif len(pc) == 0:
                s_fn += len(gt_c)
            else:
                iou_m = box_iou(torch.from_numpy(gt_b), torch.from_numpy(pb)).numpy()
                matched = _match_iou(iou_m * (gt_c[:, None] == pc[None, :]), np.array([0.50]))[:, 0]
                tp_n = int(matched.sum())
                s_tp += tp_n
                s_fp += int(len(pc) - tp_n)
                s_fn += int(len(gt_c) - tp_n)
        sp = (s_tp / max(1, s_tp + s_fp)) * 100.0
        sr = (s_tp / max(1, s_tp + s_fn)) * 100.0
        sf1 = (2 * sp * sr / max(1e-6, sp + sr)) if (sp + sr) > 0 else 0.0
        conf_sweep_rows.append(
            {
                "conf": c_thr,
                "precision": round(sp, 2),
                "recall": round(sr, 2),
                "f1": round(sf1, 2),
                "tp": s_tp,
                "fp": s_fp,
                "fn": s_fn,
                "equip_fp": s_eq,
            }
        )

    confs_arr = np.asarray(all_op_confs, dtype=float)
    hits_arr = np.asarray(all_op_is_tp, dtype=float)
    ece = 0.0
    cal_bins = []
    edges = np.linspace(op_conf, 1.0, 9) if op_conf > 0 else np.linspace(0.0, 1.0, 11)
    n_total = max(1, len(confs_arr))
    for b_i in range(len(edges) - 1):
        lo, hi = float(edges[b_i]), float(edges[b_i + 1])
        mask_b = (confs_arr >= lo) & (confs_arr <= hi if b_i == len(edges) - 2 else confs_arr < hi)
        cnt = int(mask_b.sum())
        if cnt > 0:
            avg_conf = float(confs_arr[mask_b].mean())
            acc = float(hits_arr[mask_b].mean())
            ece += (cnt / n_total) * abs(acc - avg_conf)
        else:
            avg_conf = (lo + hi) / 2.0
            acc = 0.0
        cal_bins.append({"lo": round(lo, 3), "hi": round(hi, 3), "count": cnt, "avg_conf": round(avg_conf, 4), "accuracy": round(acc, 4)})

    tp_confs = confs_arr[hits_arr == 1]
    fp_confs = confs_arr[hits_arr == 0]
    size_summary = {
        bk: {
            "gt_boxes": st["gt"],
            "tp": st["tp"],
            "fn": st["fn"],
            "recall": round(st["tp"] / max(1, st["gt"]) * 100.0, 2) if st["gt"] > 0 else 0.0,
        }
        for bk, st in size_bins.items()
    }

    def _pcts(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
        return {
            f"p{q}": round(float(np.percentile(arr, q)), 4)
            for q in (10, 25, 50, 75, 90)
        }

    worst_images = sorted(
        per_image_rows,
        key=lambda r: (-(r["fn"] + r["fp"]), -r["fn"], -r["equip_fp"], r["image"]),
    )[:15]
    per_img_error_counts = [r["fn"] + r["fp"] for r in per_image_rows]

    return {
        "size_buckets": size_summary,
        "conf_sweep": conf_sweep_rows,
        "calibration": {
            "ece": round(float(ece), 4),
            "bins": cal_bins,
            "mean_tp_conf": round(float(tp_confs.mean()), 4) if len(tp_confs) else 0.0,
            "mean_fp_conf": round(float(fp_confs.mean()), 4) if len(fp_confs) else 0.0,
            "mean_tp_iou": round(float(np.mean(tp_ious)), 4) if tp_ious else 0.0,
            "tp_conf_percentiles": _pcts(tp_confs),
            "fp_conf_percentiles": _pcts(fp_confs),
            "tp_conf_hist": np.histogram(tp_confs, bins=10, range=(0.0, 1.0))[0].tolist(),
            "fp_conf_hist": np.histogram(fp_confs, bins=10, range=(0.0, 1.0))[0].tolist(),
        },
        "error_taxonomy": dict(taxonomy),
        "confusion_matrix_labels": [names[c] for c in cls_keys] + ["background"],
        "confusion_matrix": conf_mat.tolist(),
        "worst_images": worst_images,
        "per_image_error_summary": {
            "total_images": len(per_image_rows),
            "zero_error_images": int(sum(1 for e in per_img_error_counts if e == 0)),
            "mean_errors_per_img": round(float(np.mean(per_img_error_counts)), 3) if per_img_error_counts else 0.0,
            "max_errors_per_img": int(max(per_img_error_counts)) if per_img_error_counts else 0,
        },
        "per_image_rows": per_image_rows,
    }


def calibrate_thresholds_on_val(
    model_path: Path,
    merged_dir: Path,
    imgsz: int = 640,
    device: str = "auto",
    op_conf: float = 0.25,
    iou_nms: float = 0.50,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Select optimal equipment confidence threshold strictly on `val` (zero test leakage)."""
    resolved_dev = resolve_device(device)
    model = YOLO(str(model_path))
    samples = _predict_samples(
        model,
        merged_dir / "val" / "images",
        merged_dir / "val" / "labels",
        imgsz=imgsz,
        iou_nms=iou_nms,
        device=resolved_dev,
    )
    real_samples = [s for s in samples if s["domain"] == "real_public"]
    sim_samples = [s for s in samples if s["domain"] == "sim_hospital"]

    candidates = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    sweep = []
    base_sim_recall: float | None = None
    for eq_thr in candidates:
        real_all17 = evaluate_slice(
            real_samples,
            CLASS_NAMES_17,
            allowed_gt_classes={0, 1},
            allowed_pred_classes=set(range(17)),
            op_conf=op_conf,
            equip_conf_override=eq_thr,
        )
        sim_17 = evaluate_slice(
            sim_samples,
            CLASS_NAMES_17,
            allowed_gt_classes=set(range(17)),
            allowed_pred_classes=set(range(17)),
            op_conf=op_conf,
            equip_conf_override=eq_thr,
        )
        if base_sim_recall is None:
            base_sim_recall = sim_17["op_recall"]
        sim_recall_drop = round(max(0.0, base_sim_recall - sim_17["op_recall"]), 2)
        score = round(0.5 * real_all17["op_f1"] + 0.5 * sim_17["op_f1"], 3)
        sweep.append(
            {
                "equip_conf": eq_thr,
                "val_real_all17_op_f1": real_all17["op_f1"],
                "val_real_all17_op_precision": real_all17["op_precision"],
                "val_real_equip_fp": real_all17["equipment_fp_count"],
                "val_sim_17_op_f1": sim_17["op_f1"],
                "val_sim_17_op_precision": sim_17["op_precision"],
                "val_sim_17_op_recall": sim_17["op_recall"],
                "val_sim_17_mAP50": sim_17["mAP50"],
                "sim_recall_drop_vs_025": sim_recall_drop,
                "recall_guard_ok": sim_recall_drop <= 2.5,
                "calibration_score": score,
            }
        )
    guarded = [r for r in sweep if r["recall_guard_ok"]] or sweep
    best = max(guarded, key=lambda r: (r["calibration_score"], -r["val_real_equip_fp"], -r["equip_conf"]))

    # Per-class calibration strictly on val: keep op_conf (0.25) for equipment classes with 0 val_real FPs,
    # and raise only classes that actually hallucinate on val_real (while respecting Sim recall guard).
    base_real = evaluate_slice(
        real_samples,
        CLASS_NAMES_17,
        allowed_gt_classes={0, 1},
        allowed_pred_classes=set(range(17)),
        op_conf=op_conf,
        equip_conf_override=None,
    )
    fp_by_cls = base_real.get("equipment_fp_by_class", {})
    per_class_map: dict[int, float] = {cid: float(op_conf) for cid in range(2, 17)}
    for cid in range(2, 17):
        cname = CLASS_NAMES_17[cid]
        if fp_by_cls.get(cname, 0) <= 0:
            continue
        best_c_thr = float(op_conf)
        best_c_key: tuple[float, int, float] | None = None
        for eq_thr in candidates:
            trial_map = dict(per_class_map)
            trial_map[cid] = float(eq_thr)
            r_eval = evaluate_slice(
                real_samples,
                CLASS_NAMES_17,
                allowed_gt_classes={0, 1},
                allowed_pred_classes=set(range(17)),
                op_conf=op_conf,
                equip_conf_override=trial_map,
            )
            s_eval = evaluate_slice(
                sim_samples,
                CLASS_NAMES_17,
                allowed_gt_classes=set(range(17)),
                allowed_pred_classes=set(range(17)),
                op_conf=op_conf,
                equip_conf_override=trial_map,
            )
            s_drop = round(max(0.0, (base_sim_recall or s_eval["op_recall"]) - s_eval["op_recall"]), 2)
            if s_drop > 2.5:
                continue
            sc = round(0.5 * r_eval["op_f1"] + 0.5 * s_eval["op_f1"], 3)
            key = (sc, -r_eval["equipment_fp_count"], -float(eq_thr))
            if best_c_key is None or key > best_c_key:
                best_c_key = key
                best_c_thr = float(eq_thr)
        per_class_map[cid] = best_c_thr

    pc_real = evaluate_slice(
        real_samples,
        CLASS_NAMES_17,
        allowed_gt_classes={0, 1},
        allowed_pred_classes=set(range(17)),
        op_conf=op_conf,
        equip_conf_override=per_class_map,
    )
    pc_sim = evaluate_slice(
        sim_samples,
        CLASS_NAMES_17,
        allowed_gt_classes=set(range(17)),
        allowed_pred_classes=set(range(17)),
        op_conf=op_conf,
        equip_conf_override=per_class_map,
    )
    pc_recall_drop = round(max(0.0, (base_sim_recall or pc_sim["op_recall"]) - pc_sim["op_recall"]), 2)
    pc_summary = {
        "val_real_all17_op_f1": pc_real["op_f1"],
        "val_real_all17_op_precision": pc_real["op_precision"],
        "val_real_equip_fp": pc_real["equipment_fp_count"],
        "val_sim_17_op_f1": pc_sim["op_f1"],
        "val_sim_17_op_precision": pc_sim["op_precision"],
        "val_sim_17_op_recall": pc_sim["op_recall"],
        "val_sim_17_mAP50": pc_sim["mAP50"],
        "sim_recall_drop_vs_025": pc_recall_drop,
        "calibration_score": round(0.5 * pc_real["op_f1"] + 0.5 * pc_sim["op_f1"], 3),
        "elevated_classes": {
            CLASS_NAMES_17[cid]: thr for cid, thr in per_class_map.items() if thr > float(op_conf) + 1e-6
        },
    }

    result = {
        "model_path": str(model_path),
        "split": "val",
        "person_conf": op_conf,
        "recommended_equip_conf": best["equip_conf"],
        "recommended_per_class_equip_conf": {str(cid): thr for cid, thr in per_class_map.items()},
        "recommended_per_class_equip_conf_named": {CLASS_NAMES_17[cid]: thr for cid, thr in per_class_map.items()},
        "per_class_summary": pc_summary,
        "best_row": best,
        "sweep": sweep,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"🎯 Calibrated on VAL -> scalar equip_conf={best['equip_conf']} (score={best['calibration_score']}) | "
            f"per-class score={pc_summary['calibration_score']} (elevated={pc_summary['elevated_classes']}) ({output_json})"
        )
    return result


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
                    "domain": "real_public" if img_p.name.startswith(("pub_", "real_")) else "sim_hospital",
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


def _measure_latency(model_or_path: YOLO | Path, imgs: list[dict[str, Any]], imgsz: int, op_conf: float, device: str) -> dict[str, Any]:
    """Measure single-image inference latency (warmup 5 + up to 100 images)."""
    m = model_or_path if isinstance(model_or_path, YOLO) else YOLO(str(model_or_path), task="detect")
    for _ in range(5):
        _ = m.predict(str(imgs[0]["img_path"]), imgsz=imgsz, conf=op_conf, device=device, verbose=False)
    lat_ms = []
    for s in imgs:
        t0 = time.perf_counter()
        _ = m.predict(str(s["img_path"]), imgsz=imgsz, conf=op_conf, device=device, verbose=False)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(lat_ms))
    return {
        "n_samples": len(lat_ms),
        "device": device,
        "min_ms": round(float(np.min(lat_ms)), 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
        "p90_ms": round(float(np.percentile(lat_ms, 90)), 2),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 2),
        "max_ms": round(float(np.max(lat_ms)), 2),
        "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
    }


def evaluate_hard_negative_fp_rate(
    samples: list[dict[str, Any]],
    op_conf: float = 0.25,
    equip_conf_override: float | dict[int, float] | None = None,
) -> dict[str, Any]:
    """Measure False-Positive rate specifically on 0-GT Hard Negative images."""
    hn_total = 0
    hn_with_fp = 0
    total_fp_boxes = 0
    per_cls_fp: dict[str, int] = {}

    for s in samples:
        _, gt_cls = load_gt_xyxy(s["lbl_path"], s["width"], s["height"])
        if len(gt_cls) > 0:
            continue
        hn_total += 1
        p_cls = s["pred_cls"]
        p_conf = s["pred_confs"]
        img_fps = 0
        for c, cf in zip(p_cls, p_conf):
            ci = int(c)
            thr = op_conf
            if ci >= 2 and equip_conf_override is not None:
                if isinstance(equip_conf_override, dict):
                    thr = float(equip_conf_override.get(ci, op_conf))
                else:
                    thr = float(equip_conf_override)
            if float(cf) >= thr:
                img_fps += 1
                cname = CLASS_NAMES_17.get(ci, str(ci))
                per_cls_fp[cname] = per_cls_fp.get(cname, 0) + 1
        if img_fps > 0:
            hn_with_fp += 1
            total_fp_boxes += img_fps

    fp_img_rate = (100.0 * hn_with_fp / hn_total) if hn_total > 0 else 0.0
    avg_fp = (total_fp_boxes / hn_total) if hn_total > 0 else 0.0
    return {
        "hard_negative_images": hn_total,
        "images_with_fp": hn_with_fp,
        "fp_image_rate_pct": round(fp_img_rate, 2),
        "total_fp_boxes": total_fp_boxes,
        "avg_fp_per_hn_image": round(avg_fp, 4),
        "per_class_fp_boxes": per_cls_fp,
    }


def run_evaluation(
    model_path: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "auto",
    coco_pretrained: bool = False,
    op_conf: float = 0.25,
    equip_conf_override: float | dict[int, float] | None = None,
    iou_nms: float = 0.50,
    run_official_sim_val: bool = True,
    measure_latency: bool = True,
    output_json: Path | None = None,
    output_per_image_csv: Path | None = None,
    merged_dir: Path = MERGED_DIR,
    eval_patient_cctv: bool = False,
    eval_cctv_external: bool = False,
    eval_v3_external: bool = False,
    eval_v4_gold_real: bool = False,
    require_train_finished: bool = False,
    train_summary_path: Path | None = None,
    onnx_model_path: Path | None = None,
) -> dict[str, Any]:
    """Run comprehensive multi-slice evaluation of a YOLO model on the merged dataset."""
    device = resolve_device(device)

    if split == "test" and require_train_finished:
        if train_summary_path is None or not train_summary_path.is_file():
            raise RuntimeError(f"Single-shot test guard: missing train summary at {train_summary_path}")
        summary_data = json.loads(train_summary_path.read_text(encoding="utf-8"))
        if not summary_data.get("train_finished", False):
            raise RuntimeError("Single-shot test guard: train_finished is False! Complete finetuning first.")
        verify_frozen_test_checksums(merged_dir)

    eq_disp = (
        f"per_class({sum(1 for v in equip_conf_override.values() if v > op_conf)} elevated)"
        if isinstance(equip_conf_override, dict)
        else str(equip_conf_override or op_conf)
    )
    print("==================================================================")
    print(f"🔬 EVALUATING MODEL: {model_path.name}")
    print(
        f"   Dataset: {merged_dir.name} | Split: {split} | imgsz={imgsz} | "
        f"device={device} | op_conf={op_conf} | equip_conf={eq_disp}"
    )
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
        "merged_dir": str(merged_dir),
        "split": split,
        "imgsz": imgsz,
        "device": device,
        "coco_pretrained": coco_pretrained,
        "op_conf": op_conf,
        "equip_conf_override": (
            "per_class" if isinstance(equip_conf_override, dict) else equip_conf_override
        ),
        "equip_conf_per_class": (
            {str(k): float(v) for k, v in equip_conf_override.items()}
            if isinstance(equip_conf_override, dict)
            else None
        ),
        "iou_nms": iou_nms,
        "slices": {},
        "diagnostics": {},
    }

    # 1. Person-Unified (1 class: person = patient U doctor)
    person_names = {0: "person"}
    metrics_out["slices"]["merged_person_unified"] = evaluate_slice(
        samples, person_names, {0, 1}, {0}, pred_lut=coco_lut, collapse_to_zero={0, 1}, op_conf=op_conf
    )
    metrics_out["slices"]["real_person_unified"] = evaluate_slice(
        real_samples, person_names, {0, 1}, {0}, pred_lut=coco_lut, collapse_to_zero={0, 1}, op_conf=op_conf
    )
    metrics_out["slices"]["sim_person_unified"] = evaluate_slice(
        sim_samples, person_names, {0, 1}, {0}, pred_lut=coco_lut, collapse_to_zero={0, 1}, op_conf=op_conf
    )

    # 2. 2-class Person Breakdown (patient vs doctor) + Unfiltered Real 17-class (honest equipment FP check!)
    two_cls_names = {0: "patient", 1: "doctor"}
    metrics_out["slices"]["merged_2class"] = evaluate_slice(
        samples, two_cls_names, {0, 1}, {0, 1}, pred_lut=coco_lut, op_conf=op_conf
    )
    metrics_out["slices"]["real_2class"] = evaluate_slice(
        real_samples, two_cls_names, {0, 1}, {0, 1}, pred_lut=coco_lut, op_conf=op_conf
    )
    metrics_out["slices"]["real_all17_raw_025"] = evaluate_slice(
        real_samples,
        CLASS_NAMES_17,
        {0, 1},
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=None,
    )
    metrics_out["slices"]["real_all17_unfiltered"] = evaluate_slice(
        real_samples,
        CLASS_NAMES_17,
        {0, 1},
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=equip_conf_override,
    )
    metrics_out["slices"]["sim_2class"] = evaluate_slice(
        sim_samples, two_cls_names, {0, 1}, {0, 1}, pred_lut=coco_lut, op_conf=op_conf
    )

    # 3. Sim 17-class breakdown (full PR-curve mAP + operating point at calibrated equip_conf)
    metrics_out["slices"]["sim_17class_raw_025"] = evaluate_slice(
        sim_samples,
        CLASS_NAMES_17,
        set(range(17)),
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=None,
    )
    metrics_out["slices"]["sim_17class_custom"] = evaluate_slice(
        sim_samples,
        CLASS_NAMES_17,
        set(range(17)),
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=equip_conf_override,
    )

    # Extended diagnostics on Real & Sim
    diag_real = compute_extended_diagnostics(
        real_samples,
        CLASS_NAMES_17,
        {0, 1},
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=equip_conf_override,
        canonical_imgsz=imgsz,
    )
    diag_sim = compute_extended_diagnostics(
        sim_samples,
        CLASS_NAMES_17,
        set(range(17)),
        set(range(17)),
        pred_lut=coco_lut,
        op_conf=op_conf,
        equip_conf_override=equip_conf_override,
        canonical_imgsz=imgsz,
    )
    per_img_all = diag_real.pop("per_image_rows") + diag_sim.pop("per_image_rows")
    metrics_out["diagnostics"]["real_all17"] = diag_real
    metrics_out["diagnostics"]["sim_17class"] = diag_sim

    if run_official_sim_val and not coco_pretrained:
        if "_v3" in merged_dir.name:
            yaml_name = "hospital_merged_v3_eval_sim.yaml"
        elif "_v2" in merged_dir.name:
            yaml_name = "hospital_merged_v2_eval_sim.yaml"
        else:
            yaml_name = "hospital_merged_eval_sim.yaml"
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
                    "mAP50_95": round(float(val_res.box.ap[pos]) * 100.0, 2),
                }
        metrics_out["slices"]["sim_17class_official_val"] = {
            "num_images": len(sim_samples),
            "mAP50": round(float(val_res.box.map50) * 100.0, 2),
            "mAP50_95": round(float(val_res.box.map) * 100.0, 2),
            "precision": round(float(val_res.box.mp) * 100.0, 2),
            "recall": round(float(val_res.box.mr) * 100.0, 2),
            "per_class": per_c,
        }

    # 3b. v2 Held-out Vietnamese Patient CCTV slice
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
            hp_samples, {0: "patient"}, {0}, {0}, pred_lut=coco_lut, op_conf=op_conf
        )
        metrics_out["slices"]["test_patient_cctv_person_unified"] = evaluate_slice(
            hp_samples, {0: "person"}, {0}, {0}, pred_lut=coco_lut, collapse_to_zero={0, 1}, op_conf=op_conf
        )

    # 3c. v2 Isolated External Clinic CCTV stress test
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
            gs_samples, {0: "person"}, {0}, {0}, pred_lut=coco_lut, collapse_to_zero={0, 1}, op_conf=op_conf
        )

    # 3d. v3 Quarantined External CCTV person_unified benchmarks (hospital_person + polygon-fixed giam_sat)
    if eval_v3_external:
        for folder_name, slice_prefix in [
            ("test_hospital_person_cctv_external", "ext_hospital_person"),
            ("test_giam_sat_cctv_external", "ext_giam_sat"),
        ]:
            if not (merged_dir / folder_name / "images").is_dir():
                continue
            ext_s = _predict_samples(
                model,
                merged_dir / folder_name / "images",
                merged_dir / folder_name / "labels",
                imgsz=imgsz,
                iou_nms=iou_nms,
                device=device,
            )
            metrics_out["slices"][f"{slice_prefix}_person_unified"] = evaluate_slice(
                ext_s,
                {0: "person"},
                {0},
                {0},
                pred_lut=coco_lut,
                collapse_to_zero={0, 1},
                op_conf=op_conf,
            )
            metrics_out["slices"][f"{slice_prefix}_all17_unfiltered"] = evaluate_slice(
                ext_s,
                CLASS_NAMES_17,
                {0},
                set(range(17)),
                pred_lut=coco_lut,
                collapse_to_zero={0, 1},
                op_conf=op_conf,
                equip_conf_override=equip_conf_override,
            )

    # 3e. v4_gold Exhaustive 17-Class Real Benchmark (`test_v4_gold_real`, 700 imgs)
    if eval_v4_gold_real and (merged_dir / "test_v4_gold_real" / "images").is_dir():
        v4_real_s = _predict_samples(
            model,
            merged_dir / "test_v4_gold_real" / "images",
            merged_dir / "test_v4_gold_real" / "labels",
            imgsz=imgsz,
            iou_nms=iou_nms,
            device=device,
        )
        metrics_out["slices"]["test_v4_gold_real_17class"] = evaluate_slice(
            v4_real_s,
            CLASS_NAMES_17,
            set(range(17)),
            set(range(17)),
            pred_lut=coco_lut,
            op_conf=op_conf,
            equip_conf_override=equip_conf_override,
        )
        metrics_out["slices"]["test_v4_gold_real_2class"] = evaluate_slice(
            v4_real_s,
            two_cls_names,
            {0, 1},
            {0, 1},
            pred_lut=coco_lut,
            op_conf=op_conf,
        )
        metrics_out["slices"]["test_v4_gold_real_person_unified"] = evaluate_slice(
            v4_real_s,
            {0: "person"},
            {0},
            {0},
            pred_lut=coco_lut,
            collapse_to_zero={0, 1},
            op_conf=op_conf,
        )
        metrics_out["v4_gold_hard_negative_fp"] = evaluate_hard_negative_fp_rate(
            v4_real_s,
            op_conf=op_conf,
            equip_conf_override=equip_conf_override,
        )

    # 4. Single-image latency benchmark (warmup 5 + up to 100 images stratified)
    if measure_latency:
        lat_imgs = (real_samples[:30] + sim_samples[:70])[:100]
        metrics_out["latency"] = _measure_latency(model, lat_imgs, imgsz, op_conf, device)
        if device != "cpu":
            metrics_out["latency_cpu"] = _measure_latency(model_path, lat_imgs[:30], imgsz, op_conf, "cpu")
        if onnx_model_path is not None and onnx_model_path.is_file():
            onnx_dev = "cpu" if device == "mps" else device
            onnx_samples = _predict_samples(
                YOLO(str(onnx_model_path), task="detect"),
                merged_dir / split / "images",
                merged_dir / split / "labels",
                imgsz=imgsz,
                iou_nms=iou_nms,
                device=onnx_dev,
            )
            onnx_real = [s for s in onnx_samples if s["domain"] == "real_public"]
            onnx_sim = [s for s in onnx_samples if s["domain"] == "sim_hospital"]
            metrics_out["onnx_parity"] = {
                "onnx_path": str(onnx_model_path),
                "real_2class": evaluate_slice(
                    onnx_real, two_cls_names, {0, 1}, {0, 1}, pred_lut=coco_lut, op_conf=op_conf
                ),
                "sim_17class_custom": evaluate_slice(
                    onnx_sim,
                    CLASS_NAMES_17,
                    set(range(17)),
                    set(range(17)),
                    pred_lut=coco_lut,
                    op_conf=op_conf,
                    equip_conf_override=equip_conf_override,
                ),
                "latency": _measure_latency(onnx_model_path, lat_imgs[:40], imgsz, op_conf, onnx_dev),
            }

    # Print concise report
    print_keys = [
        "merged_person_unified",
        "real_person_unified",
        "merged_2class",
        "real_2class",
        "real_all17_unfiltered",
        "sim_2class",
        "sim_17class_custom",
        "test_patient_cctv_strict",
        "ext_hospital_person_person_unified",
        "ext_hospital_person_all17_unfiltered",
        "ext_giam_sat_person_unified",
        "ext_giam_sat_all17_unfiltered",
        "test_v4_gold_real_17class",
        "test_v4_gold_real_2class",
        "test_v4_gold_real_person_unified",
    ]
    for key in print_keys:
        if key not in metrics_out["slices"]:
            continue
        sl = metrics_out["slices"][key]
        eq_note = f" | eqFP={sl['equipment_fp_count']}" if "all17" in key else ""
        print(
            f"  [{key:<36}] imgs={sl['num_images']:3d} | mAP50={sl['mAP50']:5.2f}% | "
            f"mAP50-95={sl['mAP50_95']:5.2f}% | P={sl['precision']:5.2f}% | R={sl['recall']:5.2f}% | "
            f"F1@{op_conf}={sl['op_f1']:5.2f}%{eq_note}"
        )
    if "sim_17class_official_val" in metrics_out["slices"]:
        ov = metrics_out["slices"]["sim_17class_official_val"]
        print(
            f"  [sim_17class_official                ] imgs={ov['num_images']:3d} | mAP50={ov['mAP50']:5.2f}% | "
            f"mAP50-95={ov['mAP50_95']:5.2f}% | P={ov['precision']:5.2f}% | R={ov['recall']:5.2f}%"
        )
    if "latency" in metrics_out:
        lat = metrics_out["latency"]
        print(f"  [latency ({lat['device']})                    ] P50={lat['p50_ms']} ms | P95={lat['p95_ms']} ms | {lat['fps']} FPS")

    if output_per_image_csv is not None and per_img_all:
        output_per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(output_per_image_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_img_all[0].keys()))
            writer.writeheader()
            writer.writerows(per_img_all)
        print(f"📄 Saved per-image CSV -> {output_per_image_csv}")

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
    parser.add_argument("--equip-conf", type=float, default=None, help="Optional scalar calibrated threshold for classes 2..16")
    parser.add_argument(
        "--equip-conf-json",
        type=Path,
        default=None,
        help="Optional val_threshold_calibration.json to apply per-class equipment thresholds (classes 2..16)",
    )
    parser.add_argument("--iou-nms", type=float, default=0.50)
    parser.add_argument("--no-official-val", action="store_true")
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--eval-patient-cctv", action="store_true")
    parser.add_argument("--eval-cctv-external", action="store_true")
    parser.add_argument("--eval-v3-external", action="store_true")
    parser.add_argument("--eval-v4-gold-real", action="store_true", help="Evaluate exhaustive 17-class test_v4_gold_real split + Hard-Negative FP rate")
    parser.add_argument("--calibrate-on-val", action="store_true", help="Run val-only equipment confidence sweep and exit")
    parser.add_argument("--require-train-finished", action="store_true", help="Refuse test eval unless training finished cleanly")
    parser.add_argument("--train-summary", type=Path, default=None, help="Path to val_selection_summary.json")
    parser.add_argument("--onnx-model", type=Path, default=None, help="Optional .onnx model for parity benchmark")
    parser.add_argument("--output-per-image-csv", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.calibrate_on_val:
        calibrate_thresholds_on_val(
            model_path=Path(args.model),
            merged_dir=Path(args.merged_dir),
            imgsz=args.imgsz,
            device=args.device,
            op_conf=args.op_conf,
            iou_nms=args.iou_nms,
            output_json=args.output_json,
        )
        return

    eq_override: float | dict[int, float] | None = args.equip_conf
    if args.equip_conf_json is not None and args.equip_conf_json.is_file():
        cal_payload = json.loads(args.equip_conf_json.read_text(encoding="utf-8"))
        pc_raw = cal_payload.get("recommended_per_class_equip_conf")
        if isinstance(pc_raw, dict) and pc_raw:
            eq_override = {int(k): float(v) for k, v in pc_raw.items()}
        elif "recommended_equip_conf" in cal_payload:
            eq_override = float(cal_payload["recommended_equip_conf"])

    run_evaluation(
        model_path=Path(args.model),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        coco_pretrained=args.coco_pretrained,
        op_conf=args.op_conf,
        equip_conf_override=eq_override,
        iou_nms=args.iou_nms,
        run_official_sim_val=not args.no_official_val,
        measure_latency=not args.no_latency,
        output_json=args.output_json,
        output_per_image_csv=args.output_per_image_csv,
        merged_dir=Path(args.merged_dir),
        eval_patient_cctv=args.eval_patient_cctv,
        eval_cctv_external=args.eval_cctv_external,
        eval_v3_external=args.eval_v3_external,
        eval_v4_gold_real=args.eval_v4_gold_real,
        require_train_finished=args.require_train_finished,
        train_summary_path=args.train_summary,
        onnx_model_path=args.onnx_model,
    )


if __name__ == "__main__":
    main()
