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
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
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
    ensure_base_yolo26n,
)


def build_domain_mask(
    im_files: Sequence[str],
    nc: int,
    device: torch.device,
    dtype: torch.dtype,
    person_class_count: int = 2,
) -> torch.Tensor:
    """Build per-image class-loss mask of shape (batch_size, 1, nc).

    Tiers by image filename prefix:
      - `sim_*` (full 17-class Godot):          1.0 on all [0..nc-1]
      - `pub_h2_*`, `pub_pd_*` (2-cls real):    1.0 on [0..person_class_count-1], 0.0 on [person_class_count..]
      - Legacy `pub_hp_*` / `pub_gs_*`:         1.0 on [0], 0.0 on [1..nc-1]
      - Legacy `pub_dv2_*`:                     1.0 on [1], 0.0 on [0, 2..nc-1]
    """
    bs = len(im_files)
    mask = torch.ones((bs, 1, nc), device=device, dtype=dtype)
    for i, path_str in enumerate(im_files):
        fname = Path(str(path_str)).name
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
    """v8DetectionLoss variant that masks unannotated equipment classes on pub_* images."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self._raw_bce = self.bce
        self._active_mask: torch.Tensor | None = None
        self._active_is_pub: torch.Tensor | None = None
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
            with torch.no_grad():
                per_img = loss.sum(dim=(1, 2))
                pub_m = self._active_is_pub.to(device=loss.device)
                sim_m = ~pub_m
                if sim_m.any():
                    val = per_img[sim_m].sum().detach()
                    self._sim_bce_sum = val if self._sim_bce_sum is None else (self._sim_bce_sum + val)
                if pub_m.any():
                    val = per_img[pub_m].sum().detach()
                    self._pub_bce_sum = val if self._pub_bce_sum is None else (self._pub_bce_sum + val)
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
            )
            is_pub = [Path(str(p)).name.startswith("pub_") for p in im_files]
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

    def __init__(self, model: torch.nn.Module, loss_fn=DomainMaskedDetectionLoss):
        super().__init__(model, loss_fn=loss_fn)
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


def attach_domain_masked_criterion(model: torch.nn.Module) -> None:
    """Attach DomainMaskedDetectionLoss directly as model.criterion without mutating model class/methods.

    Setting `model.criterion` (rather than monkey-patching `model.init_criterion` with a closure)
    keeps the model and its EMA copy 100% pickle-safe for Ultralytics checkpoint serialization.
    """
    is_e2e = getattr(model.model[-1], "one2one_cv2", None) is not None
    if is_e2e:
        model.criterion = InstrumentedDomainMaskedE2ELoss(model, loss_fn=DomainMaskedDetectionLoss)
    else:
        model.criterion = DomainMaskedDetectionLoss(model)


class HospitalMergedTrainer(DetectionTrainer):
    """DetectionTrainer subclass enabling domain-masked E2ELoss, semantic COCO head init, and grad telemetry."""

    domain_masked_loss: bool = False
    semantic_coco_init: bool = False
    semantic_init_report: dict[str, Any] = {}
    epoch_grad_norms: list[float] = []

    def get_model(self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if self.semantic_coco_init and weights is not None:
            HospitalMergedTrainer.semantic_init_report = apply_semantic_coco_head_init(model, weights, verbose=verbose)
        return model

    def optimizer_step(self):
        """Perform optimizer step while recording pre-clip gradient L2 norm for telemetry."""
        self.scaler.unscale_(self.optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        HospitalMergedTrainer.epoch_grad_norms.append(float(total_norm))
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
        # Penalize real-world equipment hallucinations via val_real_all17.op_f1 alongside mAP50-95
        real_blend = 0.70 * val_real_2cls["mAP50_95"] + 0.30 * val_real_all17["op_f1"]
        composite_score = 0.50 * real_blend + 0.50 * val_sim_17cls["mAP50_95"]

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


def _model_param_l2(model: torch.nn.Module) -> float:
    with torch.no_grad():
        sq = sum(float(p.detach().float().pow(2).sum().item()) for p in model.parameters())
    return float(np.sqrt(sq))


def _param_delta_l2(model: torch.nn.Module, prev_snapshot: list[torch.Tensor]) -> tuple[float, list[torch.Tensor]]:
    sq = 0.0
    new_snap: list[torch.Tensor] = []
    with torch.no_grad():
        for idx, p in enumerate(model.parameters()):
            cur = p.detach().float().cpu()
            if idx < len(prev_snapshot):
                sq += float((cur - prev_snapshot[idx]).pow(2).sum().item())
            new_snap.append(cur)
    return float(np.sqrt(sq)), new_snap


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
    lr0: float = 1e-3,
    lrf: float = 0.01,
    device: str = "auto",
    workers: int | None = None,
    domain_masked_loss: bool = True,
    semantic_coco_init: bool = False,
    mosaic: float = 0.0,
    close_mosaic: int = 0,
    eval_interval: int = 1,
    patience: int = 15,
    warmup_min_epoch: int = 15,
    min_delta: float = 0.05,
    max_sim_drop: float = 100.0,
    seed: int = 42,
    merged_dir: Path | None = None,
    backup_dir: Path | None = None,
    hf_backup_repo: str | None = None,
) -> dict[str, Any]:
    """Run controlled finetuning with val-only early stopping and exhaustive epoch telemetry."""
    resolved_dev = resolve_device(device)
    is_cuda = resolved_dev not in {"cpu", "mps"}
    if workers is None:
        workers = min(4, max(2, os.cpu_count() or 2)) if is_cuda else 0
    amp_flag = bool(is_cuda)

    resolved_merged_dir = merged_dir or (REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    if init_model.name == "yolo26n.pt" and not init_model.is_file():
        init_model = ensure_base_yolo26n(init_model)

    if domain_masked_loss:
        mosaic = 0.0
        close_mosaic = 0

    project_dir = REPO_ROOT / "experiments" / "runs" / "train_hospital_merged"
    run_dir = project_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    telemetry_jsonl = run_dir / "training_telemetry.jsonl"
    telemetry_csv = run_dir / "training_telemetry.csv"
    if telemetry_jsonl.exists():
        telemetry_jsonl.unlink()

    print("==================================================================")
    print(f"🚀 FINETUNE RUN: {run_name}")
    print(f"   Init model:         {init_model} (semantic_coco_init={semantic_coco_init})")
    print(f"   Data YAML:          {data_yaml}")
    print(f"   Domain masked loss: {domain_masked_loss} (mosaic={mosaic})")
    print(
        f"   MaxEpochs={epochs} | EarlyStop patience={patience} (after ep {warmup_min_epoch}) | "
        f"Batch={batch} | Imgsz={imgsz} | lr0={lr0} | Device={resolved_dev} | amp={amp_flag} | workers={workers}"
    )
    print("==================================================================")

    # Measure starting checkpoint on `val`
    base_val = evaluate_val_slices_fast(
        init_model, imgsz=imgsz, device=resolved_dev, merged_dir=resolved_merged_dir, with_diagnostics=False
    )
    base_sim_map50 = base_val["val_sim_17cls"]["mAP50"]
    print(
        f"📌 Baseline on VAL ({resolved_merged_dir.name}): real_2cls={base_val['val_real_2cls']['mAP50']:.2f}%/"
        f"{base_val['val_real_2cls']['mAP50_95']:.2f}% | real_all17_F1={base_val['val_real_all17']['op_f1']:.2f}% "
        f"(eqFP={base_val['val_real_all17']['equipment_fp_count']}) | "
        f"sim_17cls={base_sim_map50:.2f}%/{base_val['val_sim_17cls']['mAP50_95']:.2f}% | "
        f"Composite={base_val['composite_score']:.3f}"
    )

    history: list[dict[str, Any]] = []
    telemetry_records: list[dict[str, Any]] = []
    seen_epochs: set[int] = set()
    state: dict[str, Any] = {
        "best_composite": -1.0,
        "best_epoch": -1,
        "best_unconstrained": -1.0,
        "best_unconstrained_epoch": -1,
        "guardrail_satisfied": False,
        "epochs_since_best": 0,
        "early_stop_triggered": False,
        "early_stop_epoch": None,
        "stop_reason": "completed_max_epochs",
        "prev_weights": [],
        "epoch_t0": time.time(),
        "train_t0": time.time(),
        "last_train_duration_s": 0.0,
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
        m = unwrap_model(trainer.model)
        if domain_masked_loss:
            attach_domain_masked_criterion(m)
        state["prev_weights"] = [p.detach().float().cpu() for p in m.parameters()]
        state["train_t0"] = time.time()
        _collect_run_environment(
            run_dir,
            init_model,
            data_yaml,
            resolved_merged_dir,
            resolved_dev,
            overrides,
            HospitalMergedTrainer.semantic_init_report,
        )

    def on_train_epoch_start(trainer) -> None:
        HospitalMergedTrainer.epoch_grad_norms = []
        state["epoch_t0"] = time.time()
        m = unwrap_model(trainer.model)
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

        # Optimization, gradient, E2E branch & weight telemetry
        m = unwrap_model(trainer.model)
        crit = getattr(m, "criterion", None)
        e2e_tel = crit.get_epoch_telemetry() if (crit is not None and hasattr(crit, "get_epoch_telemetry")) else {}

        gnorms = HospitalMergedTrainer.epoch_grad_norms
        finite_gnorms = [g for g in gnorms if np.isfinite(g)]
        nonfinite_count = len(gnorms) - len(finite_gnorms)
        grad_stats = {
            "grad_norm_mean": round(float(np.mean(finite_gnorms)), 4) if finite_gnorms else 0.0,
            "grad_norm_max": round(float(np.max(finite_gnorms)), 4) if finite_gnorms else 0.0,
            "grad_norm_p95": round(float(np.percentile(finite_gnorms, 95)), 4) if finite_gnorms else 0.0,
            "grad_clip_count": int(sum(1 for g in finite_gnorms if g > 10.0)),
            "grad_nonfinite_count": int(nonfinite_count),
            "optimizer_steps": len(gnorms),
        }
        w_delta, state["prev_weights"] = _param_delta_l2(m, state["prev_weights"])
        w_l2 = _model_param_l2(m)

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

        wdir = Path(trainer.wdir)
        if comp > state["best_unconstrained"]:
            state["best_unconstrained"] = comp
            state["best_unconstrained_epoch"] = ep
            strip_optimizer(last_ckpt, s=str(wdir / "best_unconstrained.pt"))

        improved = False
        if guard_ok and comp > (state["best_composite"] + min_delta):
            state["best_composite"] = comp
            state["best_epoch"] = ep
            state["guardrail_satisfied"] = True
            state["epochs_since_best"] = 0
            improved = True
            strip_optimizer(last_ckpt, s=str(wdir / "best_composite.pt"))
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
        s17 = val_res["val_sim_17cls"]
        dr = val_res.get("diag_real", {})
        ds = val_res.get("diag_sim", {})

        entry = {
            "epoch": ep,
            "composite_score": comp,
            "improved": improved,
            "best_composite_so_far": round(state["best_composite"], 3),
            "best_epoch_so_far": state["best_epoch"],
            "epochs_since_best": state["epochs_since_best"],
            "guardrail_ok": guard_ok,
            "val_real_mAP50": r2["mAP50"],
            "val_real_mAP50_95": r2["mAP50_95"],
            "val_real_patient_mAP50": r2["per_class"].get("patient", {}).get("mAP50", 0.0),
            "val_real_doctor_mAP50": r2["per_class"].get("doctor", {}).get("mAP50", 0.0),
            "val_real_all17_op_f1": r17["op_f1"],
            "val_real_all17_op_precision": r17["op_precision"],
            "val_real_equip_fp": r17["equipment_fp_count"],
            "val_real_person_unified_mAP50": val_res["val_real_person_unified"]["mAP50"],
            "val_sim_mAP50": sim_m50,
            "val_sim_mAP50_95": s17["mAP50_95"],
            "val_sim_2cls_mAP50": val_res["val_sim_2cls"]["mAP50"],
        }
        history.append(entry)

        full_record: dict[str, Any] = {
            "epoch": ep,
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
                "weight_l2_norm": round(w_l2, 4),
                "weight_delta_l2_norm": round(w_delta, 4),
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
                "error_taxonomy": dr.get("error_taxonomy", {}),
            },
            "val_sim_diag": {
                "size_buckets": ds.get("size_buckets", {}),
                "ece": ds.get("calibration", {}).get("ece", 0.0),
                "mean_tp_conf": ds.get("calibration", {}).get("mean_tp_conf", 0.0),
                "mean_fp_conf": ds.get("calibration", {}).get("mean_fp_conf", 0.0),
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

        print(
            f"  [VAL Ep {ep:03d}/{trainer.epochs}] real2={r2['mAP50']:.2f}%/{r2['mAP50_95']:.2f}% "
            f"(pat={entry['val_real_patient_mAP50']:.1f}%, doc={entry['val_real_doctor_mAP50']:.1f}%) | "
            f"real17_F1={r17['op_f1']:.2f}% (eqFP={r17['equipment_fp_count']}) | "
            f"sim17={sim_m50:.2f}%/{s17['mAP50_95']:.2f}% | "
            f"Comp={comp:.3f} (best={state['best_composite']:.3f}@{state['best_epoch']}) | "
            f"wait={state['epochs_since_best']}/{patience}",
            flush=True,
        )
        if state["early_stop_triggered"]:
            print(f"🛑 {state['stop_reason']}", flush=True)

    overrides = {
        "model": str(init_model),
        "data": str(data_yaml),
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
        "box": 8.5,
        "cls": 1.2,
        "dfl": 1.8,
        "mosaic": mosaic,
        "close_mosaic": close_mosaic,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "auto_augment": None,
        "erasing": 0.0,
        "scale": 0.4,
        "degrees": 6.0,
        "translate": 0.1,
        "fliplr": 0.5,
        "hsv_h": 0.01,
        "hsv_s": 0.3,
        "hsv_v": 0.3,
        "patience": 0,  # Disable Ultralytics' unmasked val stopper; Composite Val Score controls early stop
        "save": True,
        "save_period": -1,
        "plots": True,
        "verbose": True,
    }

    HospitalMergedTrainer.domain_masked_loss = domain_masked_loss
    HospitalMergedTrainer.semantic_coco_init = semantic_coco_init
    HospitalMergedTrainer.semantic_init_report = {}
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
        "semantic_init_report": HospitalMergedTrainer.semantic_init_report,
        "data_yaml": str(data_yaml),
        "domain_masked_loss": domain_masked_loss,
        "hyperparams": {
            "epochs_max": epochs,
            "epochs_ran": len(seen_epochs),
            "patience": patience,
            "warmup_min_epoch": warmup_min_epoch,
            "min_delta": min_delta,
            "batch": batch,
            "imgsz": imgsz,
            "lr0": lr0,
            "lrf": lrf,
            "mosaic": mosaic,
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
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--domain-masked-loss", action="store_true")
    parser.add_argument("--semantic-coco-init", action="store_true")
    parser.add_argument("--mosaic", type=float, default=0.0)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--warmup-min-epoch", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=0.05)
    parser.add_argument("--max-sim-drop", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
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
        semantic_coco_init=args.semantic_coco_init,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        eval_interval=args.eval_interval,
        patience=args.patience,
        warmup_min_epoch=args.warmup_min_epoch,
        min_delta=args.min_delta,
        max_sim_drop=args.max_sim_drop,
        seed=args.seed,
        merged_dir=Path(args.merged_dir),
        backup_dir=Path(args.backup_dir) if args.backup_dir else None,
        hf_backup_repo=(args.hf_backup_repo.strip() if args.hf_backup_repo else None),
    )


if __name__ == "__main__":
    main()
