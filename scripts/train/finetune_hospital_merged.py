#!/usr/bin/env python3
"""Anti-leakage finetuning of YOLO26n on the merged Hospital Env + Public dataset.

Key features:
  1. Optional Domain-Masked E2ELoss (--domain-masked-loss):
     Public images (pub_*) only annotate classes 0 (patient) and 1 (doctor).
     Masking classes 2..16 out of BCE classification loss for pub_* images prevents
     catastrophic forgetting of hospital equipment classes while improving real-world
     patient/doctor detection.
  2. Validation-only Composite Model Selection:
     Evaluates checkpoints strictly on `val` (val_real 2-class + val_sim 17-class)
     using Composite Val Score = 0.5 * val_real_mAP50_95 + 0.5 * val_sim_mAP50_95
     with an anti-forgetting guardrail on val_sim_17cls mAP@50. Never touches `test`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_hospital_merged import CLASS_NAMES_17, evaluate_slice


def build_domain_mask(
    im_files: Sequence[str],
    nc: int,
    device: torch.device,
    dtype: torch.dtype,
    person_class_count: int = 2,
) -> torch.Tensor:
    """Build 4-tier per-image class-loss mask of shape (batch_size, 1, nc).

    Tiers by image filename prefix:
      - `pub_hp_*` / `pub_gs_*` (patient-only): 1.0 on [0], 0.0 on [1..nc-1] (protects doctor & equipment)
      - `pub_dv2_*` (doctor-only):              1.0 on [1], 0.0 on [0, 2..nc-1]
      - Other `pub_*` (`pub_h2_*`, `pub_pd_*`): 1.0 on [0..person_class_count-1], 0.0 on [person_class_count..]
      - `sim_*` (full 17-class Godot):          1.0 on all [0..nc-1]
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
        self.bce = self._masked_bce

    def _masked_bce(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        loss = self._raw_bce(pred_scores, target_scores)
        if self._active_mask is not None:
            loss = loss * self._active_mask.to(device=loss.device, dtype=loss.dtype)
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
        else:
            self._active_mask = None
        try:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        finally:
            self._active_mask = None


def attach_domain_masked_criterion(model: torch.nn.Module) -> None:
    """Attach DomainMaskedDetectionLoss directly as model.criterion without mutating model class/methods.

    Setting `model.criterion` (rather than monkey-patching `model.init_criterion` with a closure)
    keeps the model and its EMA copy 100% pickle-safe for Ultralytics checkpoint serialization.
    """
    is_e2e = getattr(model.model[-1], "one2one_cv2", None) is not None
    if is_e2e:
        model.criterion = E2ELoss(model, loss_fn=DomainMaskedDetectionLoss)
    else:
        model.criterion = DomainMaskedDetectionLoss(model)


class HospitalMergedTrainer(DetectionTrainer):
    """DetectionTrainer subclass enabling domain-masked E2ELoss for partial-label replay."""

    domain_masked_loss: bool = False


def evaluate_val_slices_fast(
    ckpt_path: Path,
    imgsz: int,
    device: str,
    op_conf: float = 0.25,
    iou_nms: float = 0.50,
    merged_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint strictly on `val` (v1 2-slice or v2 3-slice with val_real_patient)."""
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
                import numpy as np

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
        composite_score = 0.5 * val_real_2cls["mAP50_95"] + 0.5 * val_sim_17cls["mAP50_95"]
    out["composite_score"] = round(composite_score, 3)
    return out


def run_finetune(
    init_model: Path,
    data_yaml: Path,
    run_name: str,
    epochs: int = 20,
    batch: int = 16,
    imgsz: int = 640,
    lr0: float = 5e-4,
    lrf: float = 0.05,
    device: str = "mps",
    domain_masked_loss: bool = False,
    mosaic: float = 0.5,
    close_mosaic: int = 5,
    eval_interval: int = 4,
    max_sim_drop: float = 1.5,
    merged_dir: Path | None = None,
) -> dict[str, Any]:
    """Run controlled finetuning with validation-only composite checkpoint selection."""
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    resolved_merged_dir = merged_dir or (REPO_ROOT / "data" / "hospital_merged_yolo26")

    if domain_masked_loss:
        # Enforce domain purity per batch item when masking classes 2..16 by filename
        mosaic = 0.0
        close_mosaic = 0

    project_dir = REPO_ROOT / "experiments" / "runs" / "train_hospital_merged"
    run_dir = project_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print(f"🚀 FINETUNE RUN: {run_name}")
    print(f"   Init model:         {init_model}")
    print(f"   Data YAML:          {data_yaml}")
    print(f"   Domain masked loss: {domain_masked_loss} (mosaic={mosaic})")
    print(f"   Epochs={epochs} | Batch={batch} | Imgsz={imgsz} | lr0={lr0} | Device={device}")
    print("==================================================================")

    # Measure starting checkpoint on `val` for the anti-forgetting guardrail
    base_val = evaluate_val_slices_fast(init_model, imgsz=imgsz, device=device, merged_dir=resolved_merged_dir)
    base_sim_map50 = base_val["val_sim_17cls"]["mAP50"]
    pat_str = (
        f" | real_pat mAP50={base_val['val_real_patient']['mAP50']:.2f}%/{base_val['val_real_patient']['mAP50_95']:.2f}%"
        if "val_real_patient" in base_val
        else ""
    )
    print(
        f"📌 Baseline on VAL ({resolved_merged_dir.name}): real_2cls mAP50={base_val['val_real_2cls']['mAP50']:.2f}% "
        f"(mAP50-95={base_val['val_real_2cls']['mAP50_95']:.2f}%){pat_str} | "
        f"sim_17cls mAP50={base_sim_map50:.2f}% (mAP50-95={base_val['val_sim_17cls']['mAP50_95']:.2f}%) | "
        f"Composite={base_val['composite_score']:.3f}"
    )

    history: list[dict[str, Any]] = []
    state = {
        "best_composite": -1.0,
        "best_epoch": -1,
        "best_unconstrained": -1.0,
        "best_unconstrained_epoch": -1,
        "guardrail_satisfied": False,
    }

    def on_train_start(trainer) -> None:
        if domain_masked_loss:
            m = unwrap_model(trainer.model)
            attach_domain_masked_criterion(m)

    def on_fit_epoch_end(trainer) -> None:
        ep = trainer.epoch + 1
        is_last = ep >= trainer.epochs
        if ep % eval_interval != 0 and not is_last:
            return
        last_ckpt = Path(trainer.last)
        if not last_ckpt.exists():
            return

        val_res = evaluate_val_slices_fast(last_ckpt, imgsz=imgsz, device=device, merged_dir=resolved_merged_dir)
        sim_m50 = val_res["val_sim_17cls"]["mAP50"]
        comp = val_res["composite_score"]
        guard_ok = sim_m50 >= (base_sim_map50 - max_sim_drop)

        entry = {
            "epoch": ep,
            "composite_score": comp,
            "guardrail_ok": guard_ok,
            "val_real_mAP50": val_res["val_real_2cls"]["mAP50"],
            "val_real_mAP50_95": val_res["val_real_2cls"]["mAP50_95"],
            "val_sim_mAP50": sim_m50,
            "val_sim_mAP50_95": val_res["val_sim_17cls"]["mAP50_95"],
            "val_sim_2cls_mAP50": val_res["val_sim_2cls"]["mAP50"],
        }
        pat_msg = ""
        if "val_real_patient" in val_res:
            entry["val_real_patient_mAP50"] = val_res["val_real_patient"]["mAP50"]
            entry["val_real_patient_mAP50_95"] = val_res["val_real_patient"]["mAP50_95"]
            pat_msg = f" | real_pat={entry['val_real_patient_mAP50']:.2f}%/{entry['val_real_patient_mAP50_95']:.2f}%"
        history.append(entry)
        print(
            f"  [VAL Epoch {ep:02d}] real_2cls={entry['val_real_mAP50']:.2f}%/{entry['val_real_mAP50_95']:.2f}%{pat_msg} | "
            f"sim_17cls={entry['val_sim_mAP50']:.2f}%/{entry['val_sim_mAP50_95']:.2f}% | "
            f"Composite={comp:.3f} | Guardrail={'PASS' if guard_ok else 'FAIL'}",
            flush=True,
        )

        wdir = Path(trainer.wdir)
        if comp > state["best_unconstrained"]:
            state["best_unconstrained"] = comp
            state["best_unconstrained_epoch"] = ep
            shutil.copy2(last_ckpt, wdir / "best_unconstrained.pt")

        if guard_ok and comp > state["best_composite"]:
            state["best_composite"] = comp
            state["best_epoch"] = ep
            state["guardrail_satisfied"] = True
            shutil.copy2(last_ckpt, wdir / "best_composite.pt")

    overrides = {
        "model": str(init_model),
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "workers": 0,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "optimizer": "AdamW",
        "lr0": lr0,
        "lrf": lrf,
        "cos_lr": True,
        "warmup_epochs": 2.0,
        "box": 8.5,
        "cls": 1.2,
        "dfl": 1.8,
        "mosaic": mosaic,
        "close_mosaic": close_mosaic,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "scale": 0.4,
        "degrees": 8.0,
        "translate": 0.1,
        "fliplr": 0.5,
        "hsv_h": 0.01,
        "hsv_s": 0.3,
        "hsv_v": 0.3,
        "patience": 25,
        "save": True,
        "save_period": -1,
        "plots": True,
        "verbose": True,
    }

    HospitalMergedTrainer.domain_masked_loss = domain_masked_loss
    trainer = HospitalMergedTrainer(overrides=overrides)
    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    t0 = time.time()
    trainer.train()
    elapsed_min = (time.time() - t0) / 60.0

    best_comp_path = run_dir / "weights" / "best_composite.pt"
    if not best_comp_path.exists():
        best_comp_path = run_dir / "weights" / "best_unconstrained.pt"
    if not best_comp_path.exists():
        best_comp_path = run_dir / "weights" / "best.pt"

    final_val = evaluate_val_slices_fast(best_comp_path, imgsz=imgsz, device=device, merged_dir=resolved_merged_dir)

    summary = {
        "run_name": run_name,
        "merged_dir": str(resolved_merged_dir),
        "init_model": str(init_model),
        "data_yaml": str(data_yaml),
        "domain_masked_loss": domain_masked_loss,
        "hyperparams": {
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "lr0": lr0,
            "lrf": lrf,
            "mosaic": mosaic,
        },
        "train_minutes": round(elapsed_min, 2),
        "baseline_val": base_val,
        "selected_checkpoint": str(best_comp_path),
        "selected_epoch": state["best_epoch"] if state["guardrail_satisfied"] else state["best_unconstrained_epoch"],
        "guardrail_satisfied": state["guardrail_satisfied"],
        "selected_val": final_val,
        "epoch_history": history,
    }
    (run_dir / "val_selection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n✅ Finished {run_name} in {elapsed_min:.2f} min. Selected ckpt: {best_comp_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune YOLO26n on merged Hospital+Public dataset (val-selected)")
    parser.add_argument("--init-model", required=True)
    parser.add_argument("--data-yaml", default=str(REPO_ROOT / "configs" / "hospital_merged_17class.yaml"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=5e-4)
    parser.add_argument("--lrf", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--domain-masked-loss", action="store_true")
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--max-sim-drop", type=float, default=1.5)
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26")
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
        domain_masked_loss=args.domain_masked_loss,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        eval_interval=args.eval_interval,
        max_sim_drop=args.max_sim_drop,
        merged_dir=Path(args.merged_dir),
    )


if __name__ == "__main__":
    main()
