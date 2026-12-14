#!/usr/bin/env python3
"""Anti-leakage, telemetry-rich finetuning of YOLO26n on Hospital Env + Public datasets.

Key features:
  1. Direct Training from Original `yolo26n.pt` + Semantic COCO Head Init (--semantic-coco-init):
     Preserves real-world COCO generalization while initializing patient/doctor/bed/chair rows cleanly.
  2. Domain-Masked E2ELoss (--domain-masked-loss) with Branch & Domain Telemetry:
     Masks unannotated equipment classes (2..16) on `pub_*` images across both `one2many` and
     `one2one` branches, and tracks decomposed o2m/o2o + per-domain (sim vs pub) losses.
  3. Authoritative Val-Only Early Stopping (--epochs 100 --patience 15):
     Evaluates every epoch (`--eval-interval 1`) strictly on `val` (unfiltered Real 17-class FP
     awareness + Real 2-class + Sim 17-class) and drives `trainer.stop = True` via Composite Val Score.
     Never touches `test`. Sets `train_finished: true` only on clean completion.
  4. Clean Stripped Checkpoint (`~5.5 MB`) + Exhaustive JSONL/CSV Telemetry Logging.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import Compose, MixUp, Mosaic
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.instance import Instances
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import strip_optimizer, unwrap_model

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_hospital_merged import (
    CLASS_NAMES_17,
    compute_extended_diagnostics,
    evaluate_slice,
    resolve_device,
)
from scripts.train.semantic_init import (
    apply_semantic_coco_head_init,
    ensure_base_yolo26,
    ensure_base_yolo26n,
)


def domain_tier_of_path(
    path_str: str | Path,
    image_masks: dict[str, list[int]] | None = None,
) -> str:
    """Return canonical domain-mask tier for an image path so Mosaic only mixes identical tiers."""
    fname = Path(str(path_str)).name
    if image_masks is not None and fname in image_masks:
        sig = ",".join(str(int(c)) for c in sorted(set(image_masks[fname])))
        return f"mask_{sig}"
    if fname.startswith("real_"):
        return "real_17cls"
    if not fname.startswith("pub_"):
        return "sim"
    if fname.startswith(("pub_hp_", "pub_gs_")):
        return "pub_pat"
    if fname.startswith("pub_dv2_"):
        return "pub_doc"
    return "pub_2cls"


class DomainPureMosaic(Mosaic):
    """Ultralytics Mosaic subclass that strictly composes 4 images from the exact same domain tier.

    Guarantees that `im_file` (quadrant 0) and all 3 sampled mosaic quadrants share an identical
    class-annotation mask (`sim` 17-class, `pub_2cls`, or exact `v4_image_masks.json` signature),
    enabling full small-object Mosaic augmentation with zero cross-domain label leakage.
    """

    def __init__(
        self,
        orig: Mosaic,
        tier_indices: dict[str, list[int]],
        image_masks: dict[str, list[int]] | None = None,
    ):
        super().__init__(dataset=orig.dataset, imgsz=orig.imgsz, p=orig.p, n=orig.n)
        self.pre_transform = orig.pre_transform
        self.border = orig.border
        self.buffer_enabled = False
        self._tier_indices = {k: list(v) for k, v in tier_indices.items()}
        self._image_masks = image_masks
        self._active_tier: str | None = None

    def get_indexes(self) -> list[int]:
        if self._active_tier is not None:
            pool = self._tier_indices.get(self._active_tier)
            if pool:
                return random.choices(pool, k=self.n - 1)
        return super().get_indexes()

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        im_file = labels.get("im_file", "")
        self._active_tier = domain_tier_of_path(im_file, self._image_masks) if im_file else None
        try:
            return super().get_params(labels)
        finally:
            self._active_tier = None


def _unwrap_student(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP and Ultralytics DistillationModel to access the underlying student DetectionModel."""
    m = unwrap_model(model)
    return m.student_model if hasattr(m, "student_model") else m


class DomainPureMixUp(MixUp):
    """MixUp subclass strictly pairing 2 images from the exact same domain tier."""

    def __init__(
        self,
        orig: MixUp,
        tier_indices: dict[str, list[int]],
        image_masks: dict[str, list[int]] | None = None,
    ):
        super().__init__(dataset=orig.dataset, pre_transform=orig.pre_transform, p=orig.p)
        self._tier_indices = {k: list(v) for k, v in tier_indices.items()}
        self._image_masks = image_masks
        self._active_tier: str | None = None

    def get_indexes(self) -> int:
        if self._active_tier is not None:
            pool = self._tier_indices.get(self._active_tier)
            if pool:
                return random.choice(pool)
        return super().get_indexes()

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        im_file = labels.get("im_file", "")
        self._active_tier = domain_tier_of_path(im_file, self._image_masks) if im_file else None
        try:
            return super().get_params(labels)
        finally:
            self._active_tier = None


RARE_SIM_CLASSES_DEFAULT: tuple[int, ...] = (8, 10, 12, 13, 14, 15)


class RareClassSimCopyPaste:
    """Top-level pickleable transform pasting 1-2 rare Sim equipment patches strictly onto `sim_*` images."""

    def __init__(
        self,
        patch_bank: list[tuple[str, int, tuple[float, float, float, float]]],
        p: float = 0.4,
        max_pastes: int = 2,
    ):
        self.patch_bank = list(patch_bank)
        self.p = float(p)
        self.max_pastes = int(max_pastes)

    @staticmethod
    def _box_iou_max(box: np.ndarray, others: np.ndarray) -> float:
        if len(others) == 0:
            return 0.0
        xx1 = np.maximum(box[0], others[:, 0])
        yy1 = np.maximum(box[1], others[:, 1])
        xx2 = np.minimum(box[2], others[:, 2])
        yy2 = np.minimum(box[3], others[:, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a1 = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        a2 = np.maximum(1.0, (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]))
        return float(np.max(inter / np.maximum(1.0, a1 + a2 - inter)))

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if not self.patch_bank or self.p <= 0.0 or random.random() > self.p:
            return labels
        im_file = labels.get("im_file", "")
        if not im_file or Path(str(im_file)).name.startswith("pub_"):
            return labels
        img = labels.get("img")
        inst: Instances | None = labels.get("instances")
        cls = labels.get("cls")
        if img is None or inst is None or cls is None:
            return labels

        h, w = img.shape[:2]
        was_norm = bool(inst.normalized)
        orig_fmt = inst._bboxes.format
        inst.convert_bbox("xyxy")
        if was_norm:
            inst.denormalize(w, h)
        existing = inst.bboxes.copy() if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)

        added_boxes: list[list[float]] = []
        added_cls: list[int] = []
        n_try = random.randint(1, self.max_pastes)
        for _ in range(n_try):
            src_path, cid, (cx, cy, bw, bh) = random.choice(self.patch_bank)
            src_img = cv2.imread(src_path)
            if src_img is None:
                continue
            sh, sw = src_img.shape[:2]
            sx1 = max(0, int(round((cx - bw / 2.0) * sw)))
            sy1 = max(0, int(round((cy - bh / 2.0) * sh)))
            sx2 = min(sw, int(round((cx + bw / 2.0) * sw)))
            sy2 = min(sh, int(round((cy + bh / 2.0) * sh)))
            pw, ph = sx2 - sx1, sy2 - sy1
            if pw < 10 or ph < 10:
                continue
            patch = src_img[sy1:sy2, sx1:sx2]
            if random.random() < 0.5:
                patch = cv2.flip(patch, 1)
            sc = random.uniform(0.75, 1.15) * (w / max(1.0, float(sw)))
            nw = max(12, min(int(round(pw * sc)), w // 2))
            nh = max(12, min(int(round(ph * sc)), h // 2))
            patch_rs = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

            placed = False
            for _attempt in range(10):
                tx1 = random.randint(0, max(0, w - nw))
                ty1 = random.randint(max(0, int(h * 0.2)), max(0, h - nh))
                cand = np.array([tx1, ty1, tx1 + nw, ty1 + nh], dtype=np.float32)
                all_cur = np.vstack([existing, np.array(added_boxes, dtype=np.float32)]) if added_boxes else existing
                if self._box_iou_max(cand, all_cur) < 0.05:
                    # 2-pixel feathered border blend
                    alpha = np.ones((nh, nw, 1), dtype=np.float32)
                    if nh > 6 and nw > 6:
                        alpha[0, :, 0] = 0.35
                        alpha[-1, :, 0] = 0.35
                        alpha[:, 0, 0] = 0.35
                        alpha[:, -1, 0] = 0.35
                        alpha[1, 1:-1, 0] = 0.70
                        alpha[-2, 1:-1, 0] = 0.70
                        alpha[1:-1, 1, 0] = 0.70
                        alpha[1:-1, -2, 0] = 0.70
                    roi = img[ty1 : ty1 + nh, tx1 : tx1 + nw].astype(np.float32)
                    blended = alpha * patch_rs.astype(np.float32) + (1.0 - alpha) * roi
                    img[ty1 : ty1 + nh, tx1 : tx1 + nw] = np.clip(blended, 0, 255).astype(np.uint8)
                    added_boxes.append([float(tx1), float(ty1), float(tx1 + nw), float(ty1 + nh)])
                    added_cls.append(int(cid))
                    placed = True
                    break
            if not placed:
                continue

        if added_boxes:
            new_inst = Instances(
                bboxes=np.array(added_boxes, dtype=np.float32),
                segments=np.zeros((len(added_boxes), 0, 2), dtype=np.float32),
                bbox_format="xyxy",
                normalized=False,
            )
            merged_inst = Instances.concatenate([inst, new_inst], axis=0) if len(inst) > 0 else new_inst
            new_cls = np.array(added_cls, dtype=cls.dtype).reshape(-1, 1)
            labels["cls"] = np.concatenate([cls, new_cls], axis=0) if len(cls) > 0 else new_cls
            inst = merged_inst

        if was_norm:
            inst.normalize(w, h)
        if orig_fmt != "xyxy":
            inst.convert_bbox(orig_fmt)
        labels["instances"] = inst
        labels["img"] = img
        return labels


class RealDomainDegradeAug:
    """Top-level pickleable photometric/compression degradation applied STRICTLY to `pub_*` images."""

    def __init__(self, p: float = 0.35):
        self.p = float(p)

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if self.p <= 0.0 or random.random() > self.p:
            return labels
        im_file = labels.get("im_file", "")
        if not im_file or not Path(str(im_file)).name.startswith("pub_"):
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        h, w = img.shape[:2]
        ops = random.sample(["blur", "jpeg", "downscale", "gamma"], k=random.randint(1, 2))
        out = img
        for op in ops:
            if op == "blur":
                k = random.choice([3, 5])
                out = cv2.GaussianBlur(out, (k, k), 0)
            elif op == "jpeg":
                q = random.randint(35, 80)
                ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None:
                        out = dec
            elif op == "downscale":
                sc = random.uniform(0.45, 0.75)
                sw, sh = max(32, int(w * sc)), max(32, int(h * sc))
                small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
                out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            elif op == "gamma":
                g = random.uniform(0.75, 1.35)
                lut = np.array([min(255, int(((i / 255.0) ** g) * 255.0)) for i in range(256)], dtype=np.uint8)
                out = cv2.LUT(out, lut)
        labels["img"] = out
        return labels


def build_rare_sim_patch_bank(
    merged_dir: Path,
    rare_classes: Sequence[int] = RARE_SIM_CLASSES_DEFAULT,
) -> list[tuple[str, int, tuple[float, float, float, float]]]:
    """Scan strictly `train` `sim_*` labels to collect rare equipment crop coordinates."""
    rare_set = set(int(c) for c in rare_classes)
    idir = merged_dir / "train" / "images"
    ldir = merged_dir / "train" / "labels"
    bank: list[tuple[str, int, tuple[float, float, float, float]]] = []
    if not idir.is_dir():
        return bank
    for img_p in sorted(idir.glob("*.jpg")):
        if img_p.name.startswith("pub_"):
            continue
        lbl_p = ldir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if cid in rare_set:
                cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                if bw > 0.015 and bh > 0.015:
                    bank.append((str(img_p), cid, (cx, cy, bw, bh)))
    return bank


def build_rfs_train_yaml(
    merged_dir: Path,
    base_yaml: Path,
    run_dir: Path,
    rfs_threshold: float = 0.06,
    max_repeat: int = 3,
) -> tuple[Path, dict[str, Any]]:
    """Build LVIS Repeat-Factor-Sampled train list strictly from `train` labels (0% val/test touch)."""
    idir = merged_dir / "train" / "images"
    ldir = merged_dir / "train" / "labels"
    sim_imgs: list[tuple[Path, set[int]]] = []
    pub_imgs: list[tuple[Path, set[int]]] = []
    cls_img_cnt: Counter[int] = Counter()

    for img_p in sorted(idir.glob("*.jpg")):
        lbl_p = ldir / f"{img_p.stem}.txt"
        cset: set[int] = set()
        if lbl_p.is_file():
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 5:
                    cset.add(int(float(parts[0])))
        if img_p.name.startswith("pub_"):
            pub_imgs.append((img_p, cset))
        else:
            sim_imgs.append((img_p, cset))
            for c in cset:
                cls_img_cnt[c] += 1

    n_sim = max(1, len(sim_imgs))
    cls_rf: dict[int, float] = {}
    for c, cnt in cls_img_cnt.items():
        freq = cnt / n_sim
        cls_rf[c] = min(float(max_repeat), max(1.0, math.sqrt(float(rfs_threshold) / max(1e-6, freq))))

    entries: list[str] = []
    sim_total = 0
    for img_p, cset in sim_imgs:
        rf = max((cls_rf.get(c, 1.0) for c in cset), default=1.0)
        rep = max(1, min(int(max_repeat), int(round(rf))))
        rel = f"train/images/{img_p.name}"
        entries.extend([rel] * rep)
        sim_total += rep

    pub_total = 0
    for img_p, cset in pub_imgs:
        # Keep 2x on patient-containing real images, 1x on doctor-only (same clean ratio as v3)
        rep = 2 if 0 in cset else 1
        rel = f"train/images/{img_p.name}"
        entries.extend([rel] * rep)
        pub_total += rep

    list_path = merged_dir / "lists" / f"train_rfs_{run_dir.name}.txt"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(entries) + "\n", encoding="utf-8")

    raw_yaml = base_yaml.read_text(encoding="utf-8")
    out_lines = []
    for ln in raw_yaml.splitlines():
        if ln.strip().startswith("train:"):
            out_lines.append(f"train: lists/{list_path.name}")
        else:
            out_lines.append(ln)
    out_yaml = run_dir / "data_rfs.yaml"
    out_yaml.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    stats = {
        "rfs_threshold": rfs_threshold,
        "max_repeat": max_repeat,
        "sim_entries": sim_total,
        "pub_entries": pub_total,
        "total_entries": len(entries),
        "class_repeat_factors": {CLASS_NAMES_17.get(c, str(c)): round(v, 2) for c, v in sorted(cls_rf.items())},
    }
    return out_yaml, stats


def compute_train_class_weights(merged_dir: Path, nc: int = 17) -> list[float]:
    """Compute gentle inverse-frequency BCE weights capped in [1.0, 2.0] strictly from `train`."""
    ldir = merged_dir / "train" / "labels"
    sim_cnt: Counter[int] = Counter()
    if ldir.is_dir():
        for lp in ldir.glob("*.txt"):
            if lp.name.startswith("pub_"):
                continue
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 5:
                    sim_cnt[int(float(parts[0]))] += 1
    eq_counts = [sim_cnt[c] for c in range(2, nc) if sim_cnt[c] > 0]
    med = float(np.median(eq_counts)) if eq_counts else 100.0
    weights = [1.0] * nc
    weights[0] = 1.25  # Gentle boost for minority `patient` in Real & Sim
    weights[1] = 1.00
    for c in range(2, nc):
        cnt = max(1, sim_cnt[c])
        w = (med / float(cnt)) ** 0.35
        weights[c] = round(float(np.clip(w, 1.0, 2.0)), 4)
    return weights


def patch_dataset_domain_pure_mosaic(
    dataset: Any,
    rare_patch_bank: list[tuple[str, int, tuple[float, float, float, float]]] | None = None,
    rare_copy_paste_p: float = 0.0,
    real_degrade_p: float = 0.0,
    image_masks: dict[str, list[int]] | None = None,
) -> int:
    """Recursively replace Mosaic/MixUp with domain-pure variants and inject Sim copy-paste & Real degrade augs."""
    im_files = getattr(dataset, "im_files", None)
    if not im_files:
        return 0
    tier_indices: dict[str, list[int]] = {}
    for idx, p in enumerate(im_files):
        tier = domain_tier_of_path(p, image_masks=image_masks)
        tier_indices.setdefault(tier, []).append(idx)

    patched = 0

    def _walk(transform: Any) -> Any:
        nonlocal patched
        if isinstance(transform, (DomainPureMosaic, DomainPureMixUp)):
            return transform
        if isinstance(transform, Mosaic):
            patched += 1
            return DomainPureMosaic(transform, tier_indices, image_masks=image_masks)
        if isinstance(transform, MixUp):
            patched += 1
            return DomainPureMixUp(transform, tier_indices, image_masks=image_masks)
        if isinstance(transform, Compose) or hasattr(transform, "transforms"):
            t_list = getattr(transform, "transforms", None)
            if isinstance(t_list, list):
                for i, child in enumerate(t_list):
                    t_list[i] = _walk(child)
        return transform

    if hasattr(dataset, "transforms") and dataset.transforms is not None:
        dataset.transforms = _walk(dataset.transforms)
        t_list = getattr(dataset.transforms, "transforms", None)
        if isinstance(t_list, list):
            # Insert before Format (last transform) & RandomHSV so color jitter blends pasted patches naturally
            insert_pos = max(1, len(t_list) - 4)
            if real_degrade_p > 0.0:
                t_list.insert(insert_pos, RealDomainDegradeAug(p=real_degrade_p))
            if rare_copy_paste_p > 0.0 and rare_patch_bank:
                t_list.insert(insert_pos, RareClassSimCopyPaste(patch_bank=rare_patch_bank, p=rare_copy_paste_p))
    return patched


def build_domain_mask(
    im_files: Sequence[str],
    nc: int,
    device: torch.device,
    dtype: torch.dtype,
    person_class_count: int = 2,
    image_masks: dict[str, list[int]] | None = None,
) -> torch.Tensor:
    """Build per-image class-loss mask of shape (batch_size, 1, nc).

    Resolution order (100% backward-compatible with v1/v2/v3):
      1. If `image_masks` (loaded from `v4_image_masks.json`) contains `fname`:
         1.0 on annotated classes in `image_masks[fname]`, 0.0 elsewhere.
      2. `sim_*` or `real_*` not in `image_masks`: 1.0 on all `[0..nc-1]`.
      3. `pub_h2_*`, `pub_pd_*` (2-cls real): 1.0 on `[0..person_class_count-1]`, 0.0 on `[person_class_count..]`.
      4. Legacy `pub_hp_*` / `pub_gs_*`: 1.0 on `[0]`; Legacy `pub_dv2_*`: 1.0 on `[1]`.
    """
    bs = len(im_files)
    mask = torch.ones((bs, 1, nc), device=device, dtype=dtype)
    for i, path_str in enumerate(im_files):
        fname = Path(str(path_str)).name
        if image_masks is not None and fname in image_masks:
            mask[i, 0, :] = 0.0
            for cid in image_masks[fname]:
                c_int = int(cid)
                if 0 <= c_int < nc:
                    mask[i, 0, c_int] = 1.0
            continue
        if not fname.startswith("pub_"):
            continue
        mask[i, 0, :] = 0.0
        if fname.startswith(("pub_hp_", "pub_gs_")):
            mask[i, 0, 0] = 1.0
        elif fname.startswith("pub_dv2_"):
            mask[i, 0, 1] = 1.0
        else:
            mask[i, 0, :person_class_count] = 1.0
    return mask


class DomainMaskedDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss variant that masks unannotated classes on pub_* and partial v4 real_* images."""

    def __init__(
        self,
        model: torch.nn.Module,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        pub_cls_weight: float = 1.0,
        class_weights: Sequence[float] | None = None,
        image_masks: dict[str, list[int]] | None = None,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self._raw_bce = self.bce
        self._active_mask: torch.Tensor | None = None
        self._active_is_pub: torch.Tensor | None = None
        self.pub_cls_weight = float(pub_cls_weight)
        self._image_masks: dict[str, list[int]] | None = dict(image_masks) if image_masks else None
        self._class_weights = (
            torch.tensor([float(x) for x in class_weights], dtype=torch.float32).view(1, 1, -1)
            if class_weights is not None
            else None
        )
        self.bce = self._masked_bce
        # GPU/device scalar accumulators (flushed once per epoch to avoid per-batch syncs)
        self._sim_bce_sum: torch.Tensor | None = None
        self._pub_bce_sum: torch.Tensor | None = None
        self._sim_imgs: int = 0
        self._pub_imgs: int = 0

    def reset_epoch_stats(self) -> None:
        self._sim_bce_sum = None
        self._pub_bce_sum = None
        self._sim_imgs = 0
        self._pub_imgs = 0

    def get_epoch_domain_stats(self) -> dict[str, Any]:
        sim_bce = float(self._sim_bce_sum.item()) if self._sim_bce_sum is not None else 0.0
        pub_bce = float(self._pub_bce_sum.item()) if self._pub_bce_sum is not None else 0.0
        return {
            "sim_imgs": self._sim_imgs,
            "pub_imgs": self._pub_imgs,
            "sim_bce_per_img": round(sim_bce / max(1, self._sim_imgs), 4),
            "pub_bce_per_img": round(pub_bce / max(1, self._pub_imgs), 4),
        }

    def _masked_bce(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        loss = self._raw_bce(pred_scores, target_scores)
        if self._active_mask is not None:
            loss = loss * self._active_mask.to(device=loss.device, dtype=loss.dtype)
        if self._active_is_pub is not None:
            pub_m = self._active_is_pub.to(device=loss.device)
            with torch.no_grad():
                per_img = loss.sum(dim=(1, 2))
                sim_m = ~pub_m
                if sim_m.any():
                    val = per_img[sim_m].sum().detach()
                    self._sim_bce_sum = val if self._sim_bce_sum is None else (self._sim_bce_sum + val)
                if pub_m.any():
                    val = per_img[pub_m].sum().detach()
                    self._pub_bce_sum = val if self._pub_bce_sum is None else (self._pub_bce_sum + val)
            if self.pub_cls_weight != 1.0 and pub_m.any():
                w = torch.where(
                    pub_m,
                    torch.tensor(self.pub_cls_weight, device=loss.device, dtype=loss.dtype),
                    torch.tensor(1.0, device=loss.device, dtype=loss.dtype),
                ).view(-1, 1, 1)
                loss = loss * w
        cw = getattr(self, "_class_weights", None)
        if cw is not None and cw.shape[-1] == loss.shape[-1]:
            loss = loss * cw.to(device=loss.device, dtype=loss.dtype)
        return loss

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        im_files = batch.get("im_file")
        bs = preds["scores"].shape[0]
        if im_files is not None and len(im_files) == bs:
            self._active_mask = build_domain_mask(
                im_files,
                nc=self.nc,
                device=preds["scores"].device,
                dtype=preds["scores"].dtype,
                image_masks=getattr(self, "_image_masks", None),
            )
            is_pub = [Path(str(p)).name.startswith(("pub_", "real_")) for p in im_files]
            pub_cnt = sum(1 for x in is_pub if x)
            self._pub_imgs += pub_cnt
            self._sim_imgs += bs - pub_cnt
            self._active_is_pub = torch.tensor(is_pub, device=preds["scores"].device, dtype=torch.bool)
        else:
            self._active_mask = None
            self._active_is_pub = None
        try:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        finally:
            self._active_mask = None
            self._active_is_pub = None


class InstrumentedDomainMaskedE2ELoss(E2ELoss):
    """E2ELoss subclass recording o2m vs o2o loss components and domain stats per epoch."""

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn=DomainMaskedDetectionLoss,
        pub_cls_weight: float = 1.0,
        class_weights: Sequence[float] | None = None,
        image_masks: dict[str, list[int]] | None = None,
    ):
        super().__init__(model, loss_fn=loss_fn)
        self.one2many.pub_cls_weight = float(pub_cls_weight)
        self.one2one.pub_cls_weight = float(pub_cls_weight)
        self.one2many._image_masks = dict(image_masks) if image_masks else None
        self.one2one._image_masks = dict(image_masks) if image_masks else None
        if class_weights is not None:
            cw = torch.tensor([float(x) for x in class_weights], dtype=torch.float32).view(1, 1, -1)
            self.one2many._class_weights = cw
            self.one2one._class_weights = cw
        self._o2m_accum: torch.Tensor | None = None
        self._o2o_accum: torch.Tensor | None = None
        self._batch_count: int = 0

    def reset_epoch_stats(self) -> None:
        self._o2m_accum = None
        self._o2o_accum = None
        self._batch_count = 0
        if hasattr(self.one2many, "reset_epoch_stats"):
            self.one2many.reset_epoch_stats()
        if hasattr(self.one2one, "reset_epoch_stats"):
            self.one2one.reset_epoch_stats()

    def get_epoch_telemetry(self) -> dict[str, Any]:
        n = max(1, self._batch_count)
        o2m_v = (self._o2m_accum / n).tolist() if self._o2m_accum is not None else [0.0, 0.0, 0.0]
        o2o_v = (self._o2o_accum / n).tolist() if self._o2o_accum is not None else [0.0, 0.0, 0.0]
        dom_o2m = self.one2many.get_epoch_domain_stats() if hasattr(self.one2many, "get_epoch_domain_stats") else {}
        dom_o2o = self.one2one.get_epoch_domain_stats() if hasattr(self.one2one, "get_epoch_domain_stats") else {}
        return {
            "e2e_o2m_weight": round(float(self.o2m), 5),
            "e2e_o2o_weight": round(float(self.o2o), 5),
            "o2m_box_loss": round(float(o2m_v[0]), 5),
            "o2m_cls_loss": round(float(o2m_v[1]), 5),
            "o2m_l1_loss": round(float(o2m_v[2]), 5),
            "o2o_box_loss": round(float(o2o_v[0]), 5),
            "o2o_cls_loss": round(float(o2o_v[1]), 5),
            "o2o_l1_loss": round(float(o2o_v[2]), 5),
            "domain_sim_imgs": dom_o2m.get("sim_imgs", 0),
            "domain_pub_imgs": dom_o2m.get("pub_imgs", 0),
            "domain_o2m_sim_bce": dom_o2m.get("sim_bce_per_img", 0.0),
            "domain_o2m_pub_bce": dom_o2m.get("pub_bce_per_img", 0.0),
            "domain_o2o_sim_bce": dom_o2o.get("sim_bce_per_img", 0.0),
            "domain_o2o_pub_bce": dom_o2o.get("pub_bce_per_img", 0.0),
        }

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        preds_parsed = self.one2many.parse_output(preds)
        one2many, one2one = preds_parsed["one2many"], preds_parsed["one2one"]
        loss_one2many = self.one2many.loss(one2many, batch)
        loss_one2one = self.one2one.loss(one2one, batch)
        with torch.no_grad():
            o2m_vec = torch.stack(list(loss_one2many[1].values())).detach()
            o2o_vec = torch.stack(list(loss_one2one[1].values())).detach()
            self._o2m_accum = o2m_vec if self._o2m_accum is None else (self._o2m_accum + o2m_vec)
            self._o2o_accum = o2o_vec if self._o2o_accum is None else (self._o2o_accum + o2o_vec)
            self._batch_count += 1
        return loss_one2many[0] * self.o2m + loss_one2one[0] * self.o2o, loss_one2one[1]


def attach_domain_masked_criterion(
    model: torch.nn.Module,
    pub_cls_weight: float = 1.0,
    class_weights: Sequence[float] | None = None,
    image_masks: dict[str, list[int]] | None = None,
) -> None:
    """Attach DomainMaskedDetectionLoss directly as student model.criterion (pickle & distill safe)."""
    student = _unwrap_student(model)
    is_e2e = getattr(student.model[-1], "one2one_cv2", None) is not None
    if is_e2e:
        student.criterion = InstrumentedDomainMaskedE2ELoss(
            student,
            loss_fn=DomainMaskedDetectionLoss,
            pub_cls_weight=pub_cls_weight,
            class_weights=class_weights,
            image_masks=image_masks,
        )
    else:
        student.criterion = DomainMaskedDetectionLoss(
            student,
            pub_cls_weight=pub_cls_weight,
            class_weights=class_weights,
            image_masks=image_masks,
        )


class HospitalMergedTrainer(DetectionTrainer):
    """DetectionTrainer subclass enabling:
      - 2/3-stage COCO backbone protection (Stage-1 freeze warmup + Stage-2 differential LR)
      - Domain-masked E2ELoss (+ pub_cls_weight, per-class weights, Domain-Pure Mosaic/MixUp)
      - Rare-Class Sim Copy-Paste & Real-Only Degradation Augmentation
      - Native YOLO26 DistillationModel compatibility (unwraps student cleanly)
      - Separate Backbone vs Head pre-clip gradient L2 norm telemetry
    """

    domain_masked_loss: bool = False
    domain_pure_mosaic: bool = False
    pub_cls_weight: float = 1.0
    class_weights: list[float] | None = None
    image_masks: dict[str, list[int]] | None = None
    rare_patch_bank: list[tuple[str, int, tuple[float, float, float, float]]] = []
    rare_copy_paste_p: float = 0.0
    real_degrade_p: float = 0.0
    semantic_coco_init: bool = False
    semantic_include_furniture: bool = False
    semantic_init_report: dict[str, Any] = {}
    backbone_layers: int = 11
    backbone_freeze_epochs: int = 10
    backbone_lr_mult: float = 0.2
    epoch_grad_norms: list[float] = []
    epoch_backbone_grad_norms: list[float] = []
    epoch_head_grad_norms: list[float] = []

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        ds = super().build_dataset(img_path, mode=mode, batch=batch)
        if mode == "train" and (self.domain_pure_mosaic or self.rare_copy_paste_p > 0.0 or self.real_degrade_p > 0.0):
            n_patched = patch_dataset_domain_pure_mosaic(
                ds,
                rare_patch_bank=self.rare_patch_bank if self.rare_copy_paste_p > 0.0 else None,
                rare_copy_paste_p=self.rare_copy_paste_p,
                real_degrade_p=self.real_degrade_p,
                image_masks=self.image_masks,
            )
            print(
                f"🧩 Train augmentations patched: domain_pure_mix={n_patched} | "
                f"rare_copy_paste={self.rare_copy_paste_p} (bank={len(self.rare_patch_bank)}) | "
                f"real_degrade={self.real_degrade_p}",
                flush=True,
            )
        return ds

    @classmethod
    def is_backbone_param(cls, fullname: str) -> bool:
        clean = fullname[len("student_model.") :] if fullname.startswith("student_model.") else fullname
        parts = clean.split(".")
        if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
            return int(parts[1]) < cls.backbone_layers
        return False

    def get_model(self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if self.semantic_coco_init and weights is not None:
            HospitalMergedTrainer.semantic_init_report = apply_semantic_coco_head_init(
                model,
                weights,
                verbose=verbose,
                include_furniture=self.semantic_include_furniture,
            )
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Build AdamW/SGD optimizer with differential LR for COCO backbone vs neck/head."""
        if str(name).lower() not in {"adam", "adamw", "sgd", "adamax", "nadam", "radam"} or self.backbone_lr_mult >= 0.999:
            return super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)

        bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)
        # 6 groups: head (w, bn, bias) at lr; backbone (w, bn, bias) at lr * backbone_lr_mult
        groups: dict[str, list[torch.nn.Parameter]] = {
            "head_weight": [],
            "head_bn": [],
            "head_bias": [],
            "backbone_weight": [],
            "backbone_bn": [],
            "backbone_bias": [],
        }
        for module_name, module in unwrap_model(model).named_modules():
            if module_name == "teacher_model" or module_name.startswith("teacher_model."):
                continue
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if fullname.startswith("teacher_model."):
                    continue
                prefix = "backbone" if self.is_backbone_param(fullname) else "head"
                if "bias" in fullname:
                    groups[f"{prefix}_bias"].append(param)
                elif isinstance(module, bn) or "logit_scale" in fullname:
                    groups[f"{prefix}_bn"].append(param)
                else:
                    groups[f"{prefix}_weight"].append(param)

        opt_name = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "adamax": "Adamax", "nadam": "NAdam", "radam": "RAdam"}[
            str(name).lower()
        ]
        bb_lr = lr * float(self.backbone_lr_mult)
        base_kw = {"betas": (momentum, 0.999)} if opt_name != "SGD" else {"momentum": momentum, "nesterov": True}

        param_groups = [
            {"params": groups["head_weight"], "lr": lr, "weight_decay": decay, "param_group": "weight", "scope": "head", **base_kw},
            {"params": groups["head_bn"], "lr": lr, "weight_decay": 0.0, "param_group": "bn", "scope": "head", **base_kw},
            {"params": groups["head_bias"], "lr": lr, "weight_decay": 0.0, "param_group": "bias", "scope": "head", **base_kw},
            {"params": groups["backbone_weight"], "lr": bb_lr, "weight_decay": decay, "param_group": "weight", "scope": "backbone", **base_kw},
            {"params": groups["backbone_bn"], "lr": bb_lr, "weight_decay": 0.0, "param_group": "bn", "scope": "backbone", **base_kw},
            {"params": groups["backbone_bias"], "lr": bb_lr, "weight_decay": 0.0, "param_group": "bias", "scope": "backbone", **base_kw},
        ]
        param_groups = [pg for pg in param_groups if pg["params"]]
        fused = {"fused": True} if opt_name in {"Adam", "AdamW"} and next(model.parameters()).is_cuda else {}
        return getattr(torch.optim, opt_name)(params=param_groups, **fused)

    def apply_backbone_freeze_state(self, frozen: bool) -> None:
        """Freeze or unfreeze student backbone layers (model.0..model.{backbone_layers-1}) cleanly."""
        raw = unwrap_model(self.model)
        is_distill = hasattr(raw, "student_model")
        prefix_s = "student_model." if is_distill else ""
        self.freeze_layer_names = [f"{prefix_s}model.{i}." for i in range(self.backbone_layers)] if frozen else []
        for fullname, p in raw.named_parameters():
            if fullname.startswith("teacher_model."):
                p.requires_grad = False
                continue
            if self.is_backbone_param(fullname):
                p.requires_grad = not frozen
            else:
                p.requires_grad = True

    def optimizer_step(self):
        """Perform optimizer step while recording pre-clip total, backbone, and head gradient L2 norms."""
        self.scaler.unscale_(self.optimizer)
        m = _unwrap_student(self.model)
        bb_sq = 0.0
        hd_sq = 0.0
        with torch.no_grad():
            for fullname, p in m.named_parameters():
                if p.grad is None:
                    continue
                g_sq = float(p.grad.detach().float().pow(2).sum().item())
                if self.is_backbone_param(fullname):
                    bb_sq += g_sq
                else:
                    hd_sq += g_sq
        total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        HospitalMergedTrainer.epoch_grad_norms.append(float(total_norm))
        HospitalMergedTrainer.epoch_backbone_grad_norms.append(float(np.sqrt(bb_sq)))
        HospitalMergedTrainer.epoch_head_grad_norms.append(float(np.sqrt(hd_sq)))
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)


def evaluate_val_slices_fast(
    ckpt_path: Path,
    imgsz: int,
    device: str,
    op_conf: float = 0.25,
    iou_nms: float = 0.50,
    merged_dir: Path | None = None,
    with_diagnostics: bool = False,
) -> dict[str, Any]:
    """Evaluate a checkpoint strictly on `val` (Real 2-class + Unfiltered Real 17-class + Sim 17-class)."""
    resolved_dev = resolve_device(device)
    target_dir = merged_dir or (REPO_ROOT / "data" / "hospital_merged_yolo26")
    idir = target_dir / "val" / "images"
    ldir = target_dir / "val" / "labels"
    img_paths = sorted(idir.glob("*.jpg"))

    model = YOLO(str(ckpt_path))
    samples: list[dict[str, Any]] = []
    batch_size = 16
    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=0.001,
            iou=iou_nms,
            device=resolved_dev,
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

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    real_samples = [s for s in samples if s["domain"] == "real_public"]
    real_patient_samples = [s for s in real_samples if s["name"].startswith(("pub_hp_", "pub_gs_"))]
    real_2cls_samples = [s for s in real_samples if not s["name"].startswith(("pub_hp_", "pub_gs_"))]
    sim_samples = [s for s in samples if s["domain"] == "sim_hospital"]

    val_real_2cls = evaluate_slice(
        real_2cls_samples,
        {0: "patient", 1: "doctor"},
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0, 1},
        op_conf=op_conf,
    )
    val_real_all17 = evaluate_slice(
        real_2cls_samples,
        CLASS_NAMES_17,
        allowed_gt_classes={0, 1},
        allowed_pred_classes=set(range(17)),
        op_conf=op_conf,
    )
    val_real_person_unified = evaluate_slice(
        real_2cls_samples,
        {0: "person"},
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0},
        collapse_to_zero={0, 1},
        op_conf=op_conf,
    )
    val_sim_17cls = evaluate_slice(
        sim_samples,
        CLASS_NAMES_17,
        allowed_gt_classes=set(range(17)),
        allowed_pred_classes=set(range(17)),
        op_conf=op_conf,
    )
    val_sim_2cls = evaluate_slice(
        sim_samples,
        {0: "patient", 1: "doctor"},
        allowed_gt_classes={0, 1},
        allowed_pred_classes={0, 1},
        op_conf=op_conf,
    )

    out: dict[str, Any] = {
        "val_real_2cls": val_real_2cls,
        "val_real_all17": val_real_all17,
        "val_real_person_unified": val_real_person_unified,
        "val_sim_17cls": val_sim_17cls,
        "val_sim_2cls": val_sim_2cls,
    }
    if real_patient_samples:
        val_real_patient = evaluate_slice(
            real_patient_samples,
            {0: "patient"},
            allowed_gt_classes={0},
            allowed_pred_classes={0},
            op_conf=op_conf,
        )
        out["val_real_patient"] = val_real_patient
        composite_score = (
            0.25 * val_real_2cls["mAP50_95"]
            + 0.25 * val_real_patient["mAP50_95"]
            + 0.50 * val_sim_17cls["mAP50_95"]
        )
    else:
        # Balanced Val-Only Composite Score: rewards real patient/doctor accuracy, COCO person-unified
        # preservation, real all-17 hallucination-free F1, and full Sim 17-class accuracy & tightness.
        real_score = (
            0.35 * val_real_2cls["mAP50"]
            + 0.25 * val_real_2cls["mAP50_95"]
            + 0.20 * val_real_person_unified["mAP50"]
            + 0.20 * val_real_all17["op_f1"]
        )
        sim_score = 0.50 * val_sim_17cls["mAP50"] + 0.50 * val_sim_17cls["mAP50_95"]
        composite_score = 0.55 * real_score + 0.45 * sim_score
        out["real_score"] = round(real_score, 3)
        out["sim_score"] = round(sim_score, 3)

    if with_diagnostics:
        dr = compute_extended_diagnostics(
            real_2cls_samples, CLASS_NAMES_17, {0, 1}, set(range(17)), op_conf=op_conf, canonical_imgsz=imgsz
        )
        ds = compute_extended_diagnostics(
            sim_samples, CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=op_conf, canonical_imgsz=imgsz
        )
        dr.pop("per_image_rows", None)
        ds.pop("per_image_rows", None)
        out["diag_real"] = dr
        out["diag_sim"] = ds

    out["composite_score"] = round(composite_score, 3)
    return out


def _get_memory_stats(device: str) -> dict[str, float]:
    """Read current MPS/CUDA and process RSS memory in MB safely."""
    stats: dict[str, float] = {}
    try:
        import resource

        rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes; Linux returns KiB
        stats["process_max_rss_mb"] = round(
            rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024.0, 2
        )
    except Exception:
        stats["process_max_rss_mb"] = 0.0

    if device not in {"cpu", "mps"} and torch.cuda.is_available():
        stats["gpu_mem_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 2)
        stats["gpu_mem_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        try:
            stats["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 2)
            stats["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1e6, 2)
        except Exception:
            pass
    return stats


def _split_param_l2(model: torch.nn.Module) -> tuple[float, float, float]:
    bb_sq = 0.0
    hd_sq = 0.0
    with torch.no_grad():
        for fullname, p in model.named_parameters():
            v = float(p.detach().float().pow(2).sum().item())
            if HospitalMergedTrainer.is_backbone_param(fullname):
                bb_sq += v
            else:
                hd_sq += v
    return float(np.sqrt(bb_sq + hd_sq)), float(np.sqrt(bb_sq)), float(np.sqrt(hd_sq))


def _split_param_delta_l2(
    model: torch.nn.Module,
    prev_snapshot: dict[str, torch.Tensor],
    init_backbone_snapshot: dict[str, torch.Tensor],
) -> tuple[float, float, float, float, dict[str, torch.Tensor]]:
    tot_sq = 0.0
    bb_sq = 0.0
    hd_sq = 0.0
    drift_sq = 0.0
    new_snap: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for fullname, p in model.named_parameters():
            cur = p.detach().float().cpu()
            is_bb = HospitalMergedTrainer.is_backbone_param(fullname)
            if fullname in prev_snapshot:
                d_sq = float((cur - prev_snapshot[fullname]).pow(2).sum().item())
                tot_sq += d_sq
                if is_bb:
                    bb_sq += d_sq
                else:
                    hd_sq += d_sq
            if is_bb and fullname in init_backbone_snapshot:
                drift_sq += float((cur - init_backbone_snapshot[fullname]).pow(2).sum().item())
            new_snap[fullname] = cur
    return (
        float(np.sqrt(tot_sq)),
        float(np.sqrt(bb_sq)),
        float(np.sqrt(hd_sq)),
        float(np.sqrt(drift_sq)),
        new_snap,
    )


def _collect_run_environment(
    run_dir: Path,
    init_model: Path,
    data_yaml: Path,
    resolved_merged_dir: Path,
    device: str,
    overrides: dict[str, Any],
    semantic_report: dict[str, Any],
) -> dict[str, Any]:
    """Capture complete hardware, software, git, dataset, and hyperparameter provenance."""
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        git_commit, git_branch = "unknown", "unknown"

    audit_path = resolved_merged_dir / "dataset_audit_report.json"
    dataset_summary = json.loads(audit_path.read_text(encoding="utf-8")).get("splits", {}) if audit_path.is_file() else {}

    gpu_name = "CPU"
    if device not in {"cpu", "mps"} and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    elif device == "mps":
        gpu_name = "Apple MPS"

    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "ultralytics_version": __import__("ultralytics").__version__,
        "device_resolved": device,
        "accelerator_name": gpu_name,
        "cpu_count": os.cpu_count(),
        "git_branch": git_branch,
        "git_commit": git_commit,
        "init_model": str(init_model),
        "data_yaml": str(data_yaml),
        "merged_dir": str(resolved_merged_dir),
        "dataset_splits": dataset_summary,
        "semantic_coco_init": semantic_report,
        "ultralytics_overrides": {k: str(v) if isinstance(v, Path) else v for k, v in overrides.items()},
    }
    (run_dir / "run_environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    return env


def _flatten_telemetry_row(rec: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested epoch telemetry JSON record into scalar CSV columns."""
    flat: dict[str, Any] = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                if not isinstance(sv, (dict, list)):
                    flat[f"{k}/{sk}"] = sv
        elif not isinstance(v, list):
            flat[k] = v
    return flat


def run_finetune(
    init_model: Path,
    data_yaml: Path,
    run_name: str,
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    lr0: float = 5e-4,
    lrf: float = 0.05,
    device: str = "auto",
    workers: int | None = None,
    domain_masked_loss: bool = True,
    domain_pure_mosaic: bool = False,
    pub_cls_weight: float = 1.0,
    auto_class_weights: bool = False,
    rfs_threshold: float = 0.0,
    rare_copy_paste: float = 0.0,
    real_degrade_prob: float = 0.0,
    mixup: float = 0.0,
    multi_scale: float = 0.0,
    save_top_k: int = 0,
    distill_model: Path | None = None,
    semantic_coco_init: bool = False,
    semantic_include_furniture: bool = False,
    backbone_layers: int = 11,
    backbone_freeze_epochs: int = 10,
    backbone_lr_mult: float = 0.2,
    box_gain: float = 7.5,
    cls_gain: float = 0.5,
    dfl_gain: float = 1.5,
    erasing: float = 0.25,
    scale: float = 0.6,
    degrees: float = 8.0,
    hsv_s: float = 0.4,
    hsv_v: float = 0.4,
    mosaic: float = 0.0,
    close_mosaic: int = 0,
    eval_interval: int = 1,
    patience: int = 15,
    warmup_min_epoch: int = 20,
    val_ema_alpha: float = 1.0,
    min_delta: float = 0.05,
    max_sim_drop: float = 100.0,
    seed: int = 42,
    merged_dir: Path | None = None,
    image_masks_json: Path | None = None,
    backup_dir: Path | None = None,
    hf_backup_repo: str | None = None,
) -> dict[str, Any]:
    """Run controlled 2/3-stage COCO-protected finetuning with val-only early stopping and exhaustive telemetry."""
    resolved_dev = resolve_device(device)
    is_cuda = resolved_dev not in {"cpu", "mps"}
    if workers is None:
        workers = min(4, max(2, os.cpu_count() or 2)) if is_cuda else 0
    amp_flag = bool(is_cuda)

    resolved_merged_dir = merged_dir or (REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    loaded_image_masks: dict[str, list[int]] | None = None
    if image_masks_json is not None and Path(image_masks_json).is_file():
        loaded_image_masks = json.loads(Path(image_masks_json).read_text(encoding="utf-8"))
        print(f"🧩 Loaded per-image class masks ({len(loaded_image_masks)} entries) from {image_masks_json}", flush=True)
    if init_model.name in {"yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"} and not init_model.is_file():
        init_model = ensure_base_yolo26(init_model)

    if domain_masked_loss and not domain_pure_mosaic:
        mosaic = 0.0
        close_mosaic = 0
        mixup = 0.0

    project_dir = REPO_ROOT / "experiments" / "runs" / "train_hospital_merged"
    run_dir = project_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    telemetry_jsonl = run_dir / "training_telemetry.jsonl"
    telemetry_csv = run_dir / "training_telemetry.csv"
    if telemetry_jsonl.exists():
        telemetry_jsonl.unlink()

    effective_data_yaml = data_yaml
    rfs_stats: dict[str, Any] = {}
    if rfs_threshold > 0.0:
        effective_data_yaml, rfs_stats = build_rfs_train_yaml(
            resolved_merged_dir, data_yaml, run_dir, rfs_threshold=rfs_threshold
        )
        print(
            f"⚖️ RFS enabled (t={rfs_threshold}): sim={rfs_stats['sim_entries']}, pub={rfs_stats['pub_entries']} "
            f"-> {effective_data_yaml}",
            flush=True,
        )

    cls_weights: list[float] | None = compute_train_class_weights(resolved_merged_dir) if auto_class_weights else None
    if cls_weights is not None:
        print(f"⚖️ Auto per-class BCE weights: {cls_weights}", flush=True)

    rare_bank = build_rare_sim_patch_bank(resolved_merged_dir) if rare_copy_paste > 0.0 else []
    if rare_copy_paste > 0.0:
        print(f"✂️ Rare-Class Sim Copy-Paste bank ready: {len(rare_bank)} patches (p={rare_copy_paste})", flush=True)

    print("==================================================================")
    print(f"🚀 FINETUNE RUN: {run_name}")
    print(
        f"   Init model:         {init_model} "
        f"(semantic_coco_init={semantic_coco_init}, distill_model={distill_model})"
    )
    print(f"   Data YAML:          {effective_data_yaml} (rfs_t={rfs_threshold})")
    print(
        f"   Backbone Guard:     Stage-1 freeze={backbone_freeze_epochs}ep (layers 0..{backbone_layers - 1}) | "
        f"Stage-2 diff LR={backbone_lr_mult}x (head={lr0}, backbone={lr0 * backbone_lr_mult:.1e})"
    )
    print(
        f"   Loss & Reg:         domain_mask={domain_masked_loss} (pub_w={pub_cls_weight}, auto_cw={auto_class_weights}, pure_mosaic={domain_pure_mosaic}) | "
        f"box={box_gain}, cls={cls_gain}, dfl={dfl_gain} | rare_cp={rare_copy_paste}, real_deg={real_degrade_prob}, "
        f"mixup={mixup}, ms={multi_scale}, erasing={erasing}, scale={scale}, mosaic={mosaic} (close={close_mosaic})"
    )
    print(
        f"   Schedule:           MaxEpochs={epochs} | EarlyStop patience={patience} (after ep {warmup_min_epoch}, ema={val_ema_alpha}) | "
        f"TopK={save_top_k} | Batch={batch} | Imgsz={imgsz} | Device={resolved_dev} | amp={amp_flag} | workers={workers}"
    )
    print("==================================================================")

    # Measure starting checkpoint on `val`
    base_val = evaluate_val_slices_fast(
        init_model, imgsz=imgsz, device=resolved_dev, merged_dir=resolved_merged_dir, with_diagnostics=False
    )
    base_sim_map50 = base_val["val_sim_17cls"]["mAP50"]
    print(
        f"📌 Baseline on VAL ({resolved_merged_dir.name}): real_2cls={base_val['val_real_2cls']['mAP50']:.2f}%/"
        f"{base_val['val_real_2cls']['mAP50_95']:.2f}% | real_uni={base_val['val_real_person_unified']['mAP50']:.2f}% | "
        f"real_all17_F1={base_val['val_real_all17']['op_f1']:.2f}% (eqFP={base_val['val_real_all17']['equipment_fp_count']}) | "
        f"sim_17cls={base_sim_map50:.2f}%/{base_val['val_sim_17cls']['mAP50_95']:.2f}% | "
        f"Composite={base_val['composite_score']:.3f}"
    )

    history: list[dict[str, Any]] = []
    telemetry_records: list[dict[str, Any]] = []
    seen_epochs: set[int] = set()
    state: dict[str, Any] = {
        "best_composite": -1.0,
        "best_epoch": -1,
        "best_ema_composite": -1.0,
        "ema_composite": None,
        "best_unconstrained": -1.0,
        "best_unconstrained_epoch": -1,
        "guardrail_satisfied": False,
        "epochs_since_best": 0,
        "early_stop_triggered": False,
        "early_stop_epoch": None,
        "stop_reason": "completed_max_epochs",
        "prev_weights": {},
        "init_backbone_weights": {},
        "epoch_t0": time.time(),
        "train_t0": time.time(),
        "last_train_duration_s": 0.0,
        "backbone_frozen": False,
        "topk": [],
    }

    def _mirror_to_backup(include_summary: bool = False, upload_hf: bool = False) -> None:
        if backup_dir is not None:
            try:
                backup_dir.mkdir(parents=True, exist_ok=True)
                (backup_dir / "weights").mkdir(parents=True, exist_ok=True)
                for fname in [
                    "training_telemetry.jsonl",
                    "training_telemetry.csv",
                    "run_environment.json",
                    "results.csv",
                    *(["val_selection_summary.json"] if include_summary else []),
                ]:
                    src_f = run_dir / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, backup_dir / fname)
                for wname in ["best_composite.pt", "best_unconstrained.pt"]:
                    src_w = run_dir / "weights" / wname
                    if src_w.is_file():
                        shutil.copy2(src_w, backup_dir / "weights" / wname)
            except Exception as exc:
                print(f"⚠️ Backup mirror warning ({backup_dir}): {exc}", flush=True)

        hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if upload_hf and hf_backup_repo and hf_token:
            try:
                from huggingface_hub import CommitOperationAdd, HfApi

                ops = []
                for fname in [
                    "training_telemetry.jsonl",
                    "training_telemetry.csv",
                    "run_environment.json",
                    "results.csv",
                    *(["val_selection_summary.json"] if include_summary else []),
                ]:
                    src_f = run_dir / fname
                    if src_f.is_file():
                        ops.append(CommitOperationAdd(path_in_repo=f"{run_name}/run/{fname}", path_or_fileobj=str(src_f)))
                for wname in ["best_composite.pt", "best_unconstrained.pt"]:
                    src_w = run_dir / "weights" / wname
                    if src_w.is_file():
                        ops.append(
                            CommitOperationAdd(path_in_repo=f"{run_name}/run/weights/{wname}", path_or_fileobj=str(src_w))
                        )
                if ops:
                    api = HfApi(token=hf_token)
                    api.create_commit(
                        repo_id=hf_backup_repo,
                        repo_type="model",
                        operations=ops,
                        commit_message=f"Live checkpoint backup ({run_name})",
                    )
            except Exception as exc:
                print(f"⚠️ HF live backup warning ({hf_backup_repo}): {exc}", flush=True)

    def on_train_start(trainer) -> None:
        m = _unwrap_student(trainer.model)
        if domain_masked_loss:
            attach_domain_masked_criterion(
                m,
                pub_cls_weight=pub_cls_weight,
                class_weights=cls_weights,
                image_masks=loaded_image_masks,
            )
        snap = {n: p.detach().float().cpu() for n, p in m.named_parameters()}
        state["prev_weights"] = snap
        state["init_backbone_weights"] = {
            n: t.clone() for n, t in snap.items() if HospitalMergedTrainer.is_backbone_param(n)
        }
        state["train_t0"] = time.time()
        _collect_run_environment(
            run_dir,
            init_model,
            effective_data_yaml,
            resolved_merged_dir,
            resolved_dev,
            overrides,
            HospitalMergedTrainer.semantic_init_report,
        )

    def on_train_epoch_start(trainer) -> None:
        HospitalMergedTrainer.epoch_grad_norms = []
        HospitalMergedTrainer.epoch_backbone_grad_norms = []
        HospitalMergedTrainer.epoch_head_grad_norms = []
        state["epoch_t0"] = time.time()

        should_freeze = backbone_freeze_epochs > 0 and trainer.epoch < backbone_freeze_epochs
        if should_freeze != state["backbone_frozen"] or trainer.epoch == 0:
            trainer.apply_backbone_freeze_state(frozen=should_freeze)
            state["backbone_frozen"] = should_freeze
            stage_label = (
                f"STAGE 1 — Backbone FROZEN (layers 0..{backbone_layers - 1}) for head warmup"
                if should_freeze
                else f"STAGE 2 — Backbone UNFROZEN with differential LR ({backbone_lr_mult}x)"
            )
            print(f"🔄 [Epoch {trainer.epoch + 1:03d}] {stage_label}", flush=True)

        m = _unwrap_student(trainer.model)
        crit = getattr(m, "criterion", None)
        if crit is not None and hasattr(crit, "reset_epoch_stats"):
            crit.reset_epoch_stats()

    def on_train_epoch_end(trainer) -> None:
        state["last_train_duration_s"] = time.time() - state["epoch_t0"]

    def on_fit_epoch_end(trainer) -> None:
        ep = trainer.epoch + 1
        # Guard against Ultralytics final_eval() calling on_fit_epoch_end again with epoch+1
        if ep > trainer.epochs or ep in seen_epochs:
            return
        seen_epochs.add(ep)

        is_last = ep >= trainer.epochs
        if ep % eval_interval != 0 and not is_last:
            return

        last_ckpt = Path(trainer.last)
        if not last_ckpt.exists():
            return

        val_t0 = time.time()
        val_res = evaluate_val_slices_fast(
            last_ckpt,
            imgsz=imgsz,
            device=resolved_dev,
            merged_dir=resolved_merged_dir,
            with_diagnostics=True,
        )
        val_dur_s = time.time() - val_t0
        train_dur_s = state["last_train_duration_s"]

        sim_m50 = val_res["val_sim_17cls"]["mAP50"]
        comp = val_res["composite_score"]
        guard_ok = sim_m50 >= (base_sim_map50 - max_sim_drop)

        # Optimization, gradient (total / backbone / head), E2E branch & weight telemetry
        m = _unwrap_student(trainer.model)
        crit = getattr(m, "criterion", None)
        e2e_tel = crit.get_epoch_telemetry() if (crit is not None and hasattr(crit, "get_epoch_telemetry")) else {}
        if e2e_tel:
            sim_b = float(e2e_tel.get("domain_o2m_sim_bce", 0.0))
            pub_b = float(e2e_tel.get("domain_o2m_pub_bce", 0.0))
            e2e_tel["pub_to_sim_bce_ratio"] = round(pub_b / max(1e-6, sim_b), 4) if sim_b > 0 else 0.0

        def _gnorm_summary(vals: list[float], prefix: str) -> dict[str, Any]:
            fin = [g for g in vals if np.isfinite(g)]
            return {
                f"{prefix}_mean": round(float(np.mean(fin)), 4) if fin else 0.0,
                f"{prefix}_max": round(float(np.max(fin)), 4) if fin else 0.0,
                f"{prefix}_p95": round(float(np.percentile(fin, 95)), 4) if fin else 0.0,
            }

        gnorms = HospitalMergedTrainer.epoch_grad_norms
        finite_gnorms = [g for g in gnorms if np.isfinite(g)]
        nonfinite_count = len(gnorms) - len(finite_gnorms)
        clip_cnt = int(sum(1 for g in finite_gnorms if g > 10.0))
        grad_stats = {
            **_gnorm_summary(gnorms, "grad_norm"),
            **_gnorm_summary(HospitalMergedTrainer.epoch_backbone_grad_norms, "backbone_grad_norm"),
            **_gnorm_summary(HospitalMergedTrainer.epoch_head_grad_norms, "head_grad_norm"),
            "grad_clip_count": clip_cnt,
            "grad_clip_rate": round(clip_cnt / max(1, len(finite_gnorms)), 4),
            "grad_nonfinite_count": int(nonfinite_count),
            "optimizer_steps": len(gnorms),
        }

        w_delta, bb_delta, hd_delta, bb_drift_coco, state["prev_weights"] = _split_param_delta_l2(
            m, state["prev_weights"], state["init_backbone_weights"]
        )
        w_l2, bb_l2, hd_l2 = _split_param_l2(m)
        total_params = sum(p.numel() for p in m.parameters())
        trainable_params = sum(p.numel() for p in m.parameters() if p.requires_grad)

        lr_head = 0.0
        lr_backbone = 0.0
        for pg in trainer.optimizer.param_groups:
            if pg.get("scope") == "backbone":
                lr_backbone = float(pg["lr"])
            elif pg.get("scope") == "head":
                lr_head = float(pg["lr"])
        if lr_head == 0.0 and trainer.optimizer.param_groups:
            lr_head = float(trainer.optimizer.param_groups[0]["lr"])
        if state["backbone_frozen"]:
            lr_backbone = 0.0
        elif lr_backbone == 0.0:
            lr_backbone = lr_head

        # Read Ultralytics train/val loss rows from results.csv
        ul_row: dict[str, float] = {}
        res_csv = run_dir / "results.csv"
        if res_csv.is_file():
            with res_csv.open("r", encoding="utf-8") as f_csv:
                rows = list(csv.DictReader(f_csv))
            if rows:
                for k, v in rows[-1].items():
                    ks = k.strip()
                    if ks == "epoch" or v is None or str(v).strip() == "":
                        continue
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            ul_row[ks] = fv
                    except ValueError:
                        continue
        if "val/cls_loss" in ul_row and "train/cls_loss" in ul_row:
            ul_row["gap/cls_loss"] = round(ul_row["val/cls_loss"] - ul_row["train/cls_loss"], 5)
        if "val/box_loss" in ul_row and "train/box_loss" in ul_row:
            ul_row["gap/box_loss"] = round(ul_row["val/box_loss"] - ul_row["train/box_loss"], 5)

        wdir = Path(trainer.wdir)
        if comp > state["best_unconstrained"]:
            state["best_unconstrained"] = comp
            state["best_unconstrained_epoch"] = ep
            strip_optimizer(last_ckpt, s=str(wdir / "best_unconstrained.pt"))

        alpha = max(0.05, min(1.0, float(val_ema_alpha)))
        if state["ema_composite"] is None:
            ema_comp = comp
        else:
            ema_comp = round(alpha * comp + (1.0 - alpha) * float(state["ema_composite"]), 3)
        state["ema_composite"] = ema_comp

        improved = False
        ema_improved = False
        if guard_ok and comp > (state["best_composite"] + min_delta):
            state["best_composite"] = comp
            state["best_epoch"] = ep
            state["guardrail_satisfied"] = True
            improved = True
            strip_optimizer(last_ckpt, s=str(wdir / "best_composite.pt"))

        if save_top_k > 0 and guard_ok:
            topk_list: list[tuple[float, int, str]] = state["topk"]
            if len(topk_list) < save_top_k or comp > topk_list[-1][0]:
                tk_path = wdir / f"topk_ep{ep:03d}.pt"
                strip_optimizer(last_ckpt, s=str(tk_path))
                topk_list.append((comp, ep, str(tk_path)))
                topk_list.sort(key=lambda x: (-x[0], -x[1]))
                while len(topk_list) > save_top_k:
                    _, _, drop_p = topk_list.pop()
                    Path(drop_p).unlink(missing_ok=True)
        if guard_ok and ema_comp > (state["best_ema_composite"] + min_delta):
            state["best_ema_composite"] = ema_comp
            ema_improved = True

        if improved or (alpha < 0.999 and ema_improved):
            state["epochs_since_best"] = 0
        else:
            state["epochs_since_best"] += eval_interval

        if patience > 0 and ep >= warmup_min_epoch and state["epochs_since_best"] >= patience:
            state["early_stop_triggered"] = True
            state["early_stop_epoch"] = ep
            state["stop_reason"] = (
                f"Early stopping: no Composite improvement >= {min_delta} for {state['epochs_since_best']} "
                f"epochs (best={state['best_composite']:.3f} at epoch {state['best_epoch']})"
            )
            trainer.stop = True

        n_train_imgs = len(trainer.train_loader.dataset) if getattr(trainer, "train_loader", None) else 0
        n_batches = len(trainer.train_loader) if getattr(trainer, "train_loader", None) else 0
        cum_min = (time.time() - state["train_t0"]) / 60.0
        avg_ep_min = cum_min / ep
        eta_min = max(0.0, (trainer.epochs - ep) * avg_ep_min)

        r2 = val_res["val_real_2cls"]
        r17 = val_res["val_real_all17"]
        runi = val_res["val_real_person_unified"]
        s17 = val_res["val_sim_17cls"]
        dr = val_res.get("diag_real", {})
        ds = val_res.get("diag_sim", {})

        entry = {
            "epoch": ep,
            "stage": "stage1_frozen_backbone" if state["backbone_frozen"] else "stage2_unfrozen_diff_lr",
            "backbone_frozen": bool(state["backbone_frozen"]),
            "composite_score": comp,
            "ema_composite_score": ema_comp,
            "real_score": val_res.get("real_score", 0.0),
            "sim_score": val_res.get("sim_score", 0.0),
            "improved": improved,
            "best_composite_so_far": round(state["best_composite"], 3),
            "best_epoch_so_far": state["best_epoch"],
            "epochs_since_best": state["epochs_since_best"],
            "guardrail_ok": guard_ok,
            "val_real_mAP50": r2["mAP50"],
            "val_real_mAP75": r2.get("mAP75", 0.0),
            "val_real_mAP50_95": r2["mAP50_95"],
            "val_real_precision": r2["precision"],
            "val_real_recall": r2["recall"],
            "val_real_f1": r2["f1"],
            "val_real_patient_mAP50": r2["per_class"].get("patient", {}).get("mAP50", 0.0),
            "val_real_patient_mAP50_95": r2["per_class"].get("patient", {}).get("mAP50_95", 0.0),
            "val_real_patient_recall": r2["per_class"].get("patient", {}).get("recall", 0.0),
            "val_real_doctor_mAP50": r2["per_class"].get("doctor", {}).get("mAP50", 0.0),
            "val_real_doctor_mAP50_95": r2["per_class"].get("doctor", {}).get("mAP50_95", 0.0),
            "val_real_doctor_recall": r2["per_class"].get("doctor", {}).get("recall", 0.0),
            "val_real_all17_op_f1": r17["op_f1"],
            "val_real_all17_op_precision": r17["op_precision"],
            "val_real_all17_op_recall": r17["op_recall"],
            "val_real_equip_fp": r17["equipment_fp_count"],
            "val_real_person_unified_mAP50": runi["mAP50"],
            "val_real_person_unified_mAP50_95": runi["mAP50_95"],
            "val_real_person_unified_op_f1": runi["op_f1"],
            "val_sim_mAP50": sim_m50,
            "val_sim_mAP75": s17.get("mAP75", 0.0),
            "val_sim_mAP50_95": s17["mAP50_95"],
            "val_sim_op_f1": s17["op_f1"],
            "val_sim_op_precision": s17["op_precision"],
            "val_sim_op_recall": s17["op_recall"],
            "val_sim_2cls_mAP50": val_res["val_sim_2cls"]["mAP50"],
        }
        history.append(entry)

        full_record: dict[str, Any] = {
            "epoch": ep,
            "stage": entry["stage"],
            "backbone_frozen": bool(state["backbone_frozen"]),
            "timing": {
                "train_duration_s": round(train_dur_s, 2),
                "val_duration_s": round(val_dur_s, 2),
                "cumulative_min": round(cum_min, 2),
                "eta_min": round(eta_min, 2),
                "images_per_sec": round(n_train_imgs / max(0.1, train_dur_s), 2),
                "batches_per_sec": round(n_batches / max(0.1, train_dur_s), 3),
            },
            "ultralytics": ul_row,
            "e2e_and_domain": e2e_tel,
            "optimization": {
                **grad_stats,
                "lr_head": round(lr_head, 7),
                "lr_backbone": round(lr_backbone, 7),
                "trainable_params": int(trainable_params),
                "total_params": int(total_params),
                "weight_l2_norm": round(w_l2, 4),
                "backbone_weight_l2_norm": round(bb_l2, 4),
                "head_weight_l2_norm": round(hd_l2, 4),
                "weight_delta_l2_norm": round(w_delta, 4),
                "backbone_weight_delta_l2_norm": round(bb_delta, 4),
                "head_weight_delta_l2_norm": round(hd_delta, 4),
                "backbone_drift_from_coco_l2": round(bb_drift_coco, 4),
            },
            "memory": _get_memory_stats(resolved_dev),
            "val_summary": entry,
            "val_real_equip_fp_by_class": r17["equipment_fp_by_class"],
            "val_real_swaps": r17["cross_class_swaps"],
            "val_real_diag": {
                "size_buckets": dr.get("size_buckets", {}),
                "ece": dr.get("calibration", {}).get("ece", 0.0),
                "mean_tp_conf": dr.get("calibration", {}).get("mean_tp_conf", 0.0),
                "mean_fp_conf": dr.get("calibration", {}).get("mean_fp_conf", 0.0),
                "mean_tp_iou": dr.get("calibration", {}).get("mean_tp_iou", 0.0),
                "error_taxonomy": dr.get("error_taxonomy", {}),
            },
            "val_sim_diag": {
                "size_buckets": ds.get("size_buckets", {}),
                "ece": ds.get("calibration", {}).get("ece", 0.0),
                "mean_tp_conf": ds.get("calibration", {}).get("mean_tp_conf", 0.0),
                "mean_fp_conf": ds.get("calibration", {}).get("mean_fp_conf", 0.0),
                "mean_tp_iou": ds.get("calibration", {}).get("mean_tp_iou", 0.0),
                "iou_sweep_mAP": s17.get("iou_sweep_mAP", {}),
                "error_taxonomy": ds.get("error_taxonomy", {}),
            },
            "val_sim_per_class_mAP50": {c: v["mAP50"] for c, v in s17["per_class"].items()},
            "val_sim_per_class_mAP50_95": {c: v["mAP50_95"] for c, v in s17["per_class"].items()},
            "early_stop": {
                "patience": patience,
                "warmup_min_epoch": warmup_min_epoch,
                "epochs_since_best": state["epochs_since_best"],
                "triggered": state["early_stop_triggered"],
            },
        }
        telemetry_records.append(full_record)
        with open(telemetry_jsonl, "a", encoding="utf-8") as fj:
            fj.write(json.dumps(full_record, ensure_ascii=False) + "\n")

        flat_rows = [_flatten_telemetry_row(r) for r in telemetry_records]
        if flat_rows:
            fieldnames = list(dict.fromkeys(k for row in flat_rows for k in row.keys()))
            with open(telemetry_csv, "w", newline="", encoding="utf-8") as fc:
                writer = csv.DictWriter(fc, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(flat_rows)

        if improved or ep % 5 == 0 or state["early_stop_triggered"] or is_last:
            _mirror_to_backup(
                include_summary=False,
                upload_hf=(improved or state["early_stop_triggered"] or is_last),
            )

        st_tag = "S1-FRZ" if state["backbone_frozen"] else "S2-DLR"
        print(
            f"  [VAL Ep {ep:03d}/{trainer.epochs} {st_tag}] real2={r2['mAP50']:.2f}%/{r2['mAP50_95']:.2f}% "
            f"(pat={entry['val_real_patient_mAP50']:.1f}%, doc={entry['val_real_doctor_mAP50']:.1f}%, "
            f"uni={runi['mAP50']:.1f}%) | real17_F1={r17['op_f1']:.2f}% (eqFP={r17['equipment_fp_count']}) | "
            f"sim17={sim_m50:.2f}%/{s17['mAP50_95']:.2f}% | drift={bb_drift_coco:.2f} | "
            f"Comp={comp:.3f} (best={state['best_composite']:.3f}@{state['best_epoch']}) | "
            f"wait={state['epochs_since_best']}/{patience}",
            flush=True,
        )
        if state["early_stop_triggered"]:
            print(f"🛑 {state['stop_reason']}", flush=True)

    overrides = {
        "model": str(init_model),
        "data": str(effective_data_yaml),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": resolved_dev,
        "workers": workers,
        "amp": amp_flag,
        "seed": seed,
        "deterministic": True,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "optimizer": "AdamW",
        "lr0": lr0,
        "lrf": lrf,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "warmup_bias_lr": 0.0,  # CRITICAL: prevent AdamW 0.1 bias LR explosion on epochs 1..3!
        "box": box_gain,
        "cls": cls_gain,
        "dfl": dfl_gain,
        "mosaic": mosaic,
        "close_mosaic": close_mosaic,
        "mixup": mixup,
        "multi_scale": multi_scale,
        "copy_paste": 0.0,
        "auto_augment": None,
        "erasing": erasing,
        "scale": scale,
        "degrees": degrees,
        "translate": 0.1,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": hsv_s,
        "hsv_v": hsv_v,
        "patience": 0,  # Disable Ultralytics' unmasked val stopper; Composite Val Score controls early stop
        "save": True,
        "save_period": -1,
        "plots": True,
        "verbose": True,
    }
    if distill_model is not None:
        overrides["distill_model"] = str(distill_model)

    HospitalMergedTrainer.domain_masked_loss = domain_masked_loss
    HospitalMergedTrainer.domain_pure_mosaic = domain_pure_mosaic
    HospitalMergedTrainer.pub_cls_weight = pub_cls_weight
    HospitalMergedTrainer.class_weights = cls_weights
    HospitalMergedTrainer.image_masks = loaded_image_masks
    HospitalMergedTrainer.rare_patch_bank = rare_bank
    HospitalMergedTrainer.rare_copy_paste_p = rare_copy_paste
    HospitalMergedTrainer.real_degrade_p = real_degrade_prob
    HospitalMergedTrainer.semantic_coco_init = semantic_coco_init
    HospitalMergedTrainer.semantic_include_furniture = semantic_include_furniture
    HospitalMergedTrainer.semantic_init_report = {}
    HospitalMergedTrainer.backbone_layers = backbone_layers
    HospitalMergedTrainer.backbone_freeze_epochs = backbone_freeze_epochs
    HospitalMergedTrainer.backbone_lr_mult = backbone_lr_mult
    trainer = HospitalMergedTrainer(overrides=overrides)
    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_train_epoch_start", on_train_epoch_start)
    trainer.add_callback("on_train_epoch_end", on_train_epoch_end)
    trainer.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    t0 = time.time()
    trainer.train()
    elapsed_min = (time.time() - t0) / 60.0

    best_comp_path = run_dir / "weights" / "best_composite.pt"
    if not best_comp_path.exists():
        best_comp_path = run_dir / "weights" / "best_unconstrained.pt"
    if not best_comp_path.exists():
        best_comp_path = run_dir / "weights" / "best.pt"

    final_val = evaluate_val_slices_fast(
        best_comp_path,
        imgsz=imgsz,
        device=resolved_dev,
        merged_dir=resolved_merged_dir,
        with_diagnostics=True,
    )

    summary = {
        "run_name": run_name,
        "train_finished": True,
        "merged_dir": str(resolved_merged_dir),
        "init_model": str(init_model),
        "semantic_coco_init": semantic_coco_init,
        "semantic_include_furniture": semantic_include_furniture,
        "semantic_init_report": HospitalMergedTrainer.semantic_init_report,
        "data_yaml": str(data_yaml),
        "domain_masked_loss": domain_masked_loss,
        "hyperparams": {
            "epochs_max": epochs,
            "epochs_ran": len(seen_epochs),
            "patience": patience,
            "warmup_min_epoch": warmup_min_epoch,
            "min_delta": min_delta,
            "backbone_layers": backbone_layers,
            "backbone_freeze_epochs": backbone_freeze_epochs,
            "backbone_lr_mult": backbone_lr_mult,
            "batch": batch,
            "imgsz": imgsz,
            "lr0": lr0,
            "lrf": lrf,
            "warmup_bias_lr": 0.0,
            "box": box_gain,
            "cls": cls_gain,
            "dfl": dfl_gain,
            "erasing": erasing,
            "scale": scale,
            "degrees": degrees,
            "hsv_s": hsv_s,
            "hsv_v": hsv_v,
            "mosaic": mosaic,
            "close_mosaic": close_mosaic,
            "domain_pure_mosaic": domain_pure_mosaic,
            "pub_cls_weight": pub_cls_weight,
            "auto_class_weights": auto_class_weights,
            "rfs_threshold": rfs_threshold,
            "rare_copy_paste": rare_copy_paste,
            "real_degrade_prob": real_degrade_prob,
            "mixup": mixup,
            "multi_scale": multi_scale,
            "save_top_k": save_top_k,
            "distill_model": str(distill_model) if distill_model is not None else None,
            "val_ema_alpha": val_ema_alpha,
            "amp": amp_flag,
            "workers": workers,
            "seed": seed,
            "device": resolved_dev,
        },
        "train_minutes": round(elapsed_min, 2),
        "early_stop_triggered": state["early_stop_triggered"],
        "early_stop_epoch": state["early_stop_epoch"],
        "stop_reason": state["stop_reason"],
        "baseline_val": base_val,
        "selected_checkpoint": str(best_comp_path),
        "selected_checkpoint_mb": round(best_comp_path.stat().st_size / 1e6, 2) if best_comp_path.exists() else 0.0,
        "selected_epoch": state["best_epoch"] if state["guardrail_satisfied"] else state["best_unconstrained_epoch"],
        "topk_checkpoints": [
            {"composite": round(c, 3), "epoch": ep_k, "path": p_k} for c, ep_k, p_k in state["topk"]
        ],
        "rfs_stats": rfs_stats,
        "guardrail_satisfied": state["guardrail_satisfied"],
        "selected_val": final_val,
        "epoch_history": history,
    }
    (run_dir / "val_selection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _mirror_to_backup(include_summary=True, upload_hf=True)
    print(
        f"\n✅ Finished {run_name} in {elapsed_min:.2f} min "
        f"(epochs_ran={len(seen_epochs)}, best_epoch={summary['selected_epoch']}). "
        f"Selected ckpt: {best_comp_path} ({summary['selected_checkpoint_mb']} MB)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune YOLO26n on merged Hospital+Public dataset (val-selected)")
    parser.add_argument("--init-model", default=str(REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt"))
    parser.add_argument("--data-yaml", default=str(REPO_ROOT / "configs" / "hospital_merged_v3_balanced_17class.yaml"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=5e-4)
    parser.add_argument("--lrf", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--domain-masked-loss", action="store_true")
    parser.add_argument(
        "--domain-pure-mosaic",
        action="store_true",
        help="Allow Mosaic augmentation under domain-masked loss by restricting each 2x2 mosaic strictly to same-domain images",
    )
    parser.add_argument(
        "--pub-cls-weight",
        type=float,
        default=1.0,
        help="Classification BCE loss multiplier for real/public (pub_*) images under domain-masked loss",
    )
    parser.add_argument("--auto-class-weights", action="store_true", help="Enable capped inverse-freq per-class BCE weights from train")
    parser.add_argument("--rfs-threshold", type=float, default=0.0, help="LVIS Repeat Factor Sampling threshold on Sim train (e.g. 0.06)")
    parser.add_argument("--rare-copy-paste", type=float, default=0.0, help="Probability of pasting 1-2 rare Sim equipment boxes onto Sim images")
    parser.add_argument("--real-degrade-prob", type=float, default=0.0, help="Probability of realistic blur/JPEG/downscale degradation on pub_* images")
    parser.add_argument("--mixup", type=float, default=0.0, help="Domain-pure MixUp probability (requires --domain-pure-mosaic)")
    parser.add_argument("--multi-scale", type=float, default=0.0, help="Ultralytics multi_scale jitter range (e.g. 0.2)")
    parser.add_argument("--save-top-k", type=int, default=0, help="Save top-K stripped val checkpoints for Model Soup")
    parser.add_argument("--distill-model", type=Path, default=None, help="Optional YOLO26 teacher .pt checkpoint for built-in distillation")
    parser.add_argument("--semantic-coco-init", action="store_true")
    parser.add_argument("--semantic-include-furniture", action="store_true")
    parser.add_argument("--backbone-layers", type=int, default=11)
    parser.add_argument("--backbone-freeze-epochs", type=int, default=10)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.2)
    parser.add_argument("--box-gain", type=float, default=7.5)
    parser.add_argument("--cls-gain", type=float, default=0.5)
    parser.add_argument("--dfl-gain", type=float, default=1.5)
    parser.add_argument("--erasing", type=float, default=0.25)
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--degrees", type=float, default=8.0)
    parser.add_argument("--hsv-s", type=float, default=0.4)
    parser.add_argument("--hsv-v", type=float, default=0.4)
    parser.add_argument("--mosaic", type=float, default=0.0)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--warmup-min-epoch", type=int, default=20)
    parser.add_argument(
        "--val-ema-alpha",
        type=float,
        default=1.0,
        help="EMA smoothing alpha (0<alpha<=1) for early-stop patience on Composite Val Score (1.0=raw)",
    )
    parser.add_argument("--min-delta", type=float, default=0.05)
    parser.add_argument("--max-sim-drop", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    parser.add_argument(
        "--image-masks-json",
        type=Path,
        default=None,
        help="Optional v4_image_masks.json mapping real_* filenames to annotated class IDs for DomainMaskedDetectionLoss & DomainPureMosaic",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Optional persistent directory (e.g. Google Drive) to mirror best checkpoints & telemetry during training",
    )
    parser.add_argument(
        "--hf-backup-repo",
        default=None,
        help="Optional Hugging Face model repo (uses HF_TOKEN env var) for live checkpoint backup on each new best",
    )
    args = parser.parse_args()

    run_finetune(
        init_model=Path(args.init_model),
        data_yaml=Path(args.data_yaml),
        run_name=args.run_name,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        lrf=args.lrf,
        device=args.device,
        workers=args.workers,
        domain_masked_loss=args.domain_masked_loss,
        domain_pure_mosaic=args.domain_pure_mosaic,
        pub_cls_weight=args.pub_cls_weight,
        auto_class_weights=args.auto_class_weights,
        rfs_threshold=args.rfs_threshold,
        rare_copy_paste=args.rare_copy_paste,
        real_degrade_prob=args.real_degrade_prob,
        mixup=args.mixup,
        multi_scale=args.multi_scale,
        save_top_k=args.save_top_k,
        distill_model=Path(args.distill_model) if args.distill_model else None,
        semantic_coco_init=args.semantic_coco_init,
        semantic_include_furniture=args.semantic_include_furniture,
        backbone_layers=args.backbone_layers,
        backbone_freeze_epochs=args.backbone_freeze_epochs,
        backbone_lr_mult=args.backbone_lr_mult,
        box_gain=args.box_gain,
        cls_gain=args.cls_gain,
        dfl_gain=args.dfl_gain,
        erasing=args.erasing,
        scale=args.scale,
        degrees=args.degrees,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        eval_interval=args.eval_interval,
        patience=args.patience,
        warmup_min_epoch=args.warmup_min_epoch,
        val_ema_alpha=args.val_ema_alpha,
        min_delta=args.min_delta,
        max_sim_drop=args.max_sim_drop,
        seed=args.seed,
        merged_dir=Path(args.merged_dir),
        image_masks_json=Path(args.image_masks_json) if args.image_masks_json else None,
        backup_dir=Path(args.backup_dir) if args.backup_dir else None,
        hf_backup_repo=(args.hf_backup_repo.strip() if args.hf_backup_repo else None),
    )


if __name__ == "__main__":
    main()
