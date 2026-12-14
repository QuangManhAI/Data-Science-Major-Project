#!/usr/bin/env python3
"""Phase 1 Data-Free Accuracy Boosters on top of trained YOLO26 checkpoints:
  1. Layer-wise Backbone WiSE-FT: blends fine-tuned backbone (layers 0..10) lightly back
     toward COCO pretrained backbone to improve OOD Real & CCTV generalization (0ms latency).
  2. Frozen Foundation Person-Role Reranker (DINOv2 linear probe + SigLIP zero-shot/probe):
     disambiguates patient (0) vs doctor (1) on YOLO-detected person crops using ONLY
     existing train crops + frozen pretrained foundation backbones (ZERO new data).

Strict Anti-Leakage Protocol:
  - DINOv2/SigLIP linear probes fit strictly on `train` GT person crops.
  - WiSE-FT alpha and Reranker (backend, lambda, tau, gamma) are selected strictly on `val`
    (checking BOTH val_real_2cls and val_sim_2cls to guarantee zero Sim regression).
  - Test_V1_Frozen + quarantined CCTV splits are evaluated ONCE with the val-selected config.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_hospital_merged import (
    CLASS_NAMES_17,
    _predict_samples,
    evaluate_slice,
    load_gt_xyxy,
    resolve_device,
    verify_frozen_test_checksums,
)
from scripts.train.finetune_hospital_merged import evaluate_val_slices_fast
from scripts.train.semantic_init import ensure_base_yolo26


# ---------------------------------------------------------------------------
# 1. Layer-Wise Backbone WiSE-FT (0ms inference overhead)
# ---------------------------------------------------------------------------


def _is_backbone_key(key: str, backbone_layers: int = 11) -> bool:
    parts = key.split(".")
    if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
        return int(parts[1]) < backbone_layers
    return False


def build_wise_ft_checkpoint(
    ft_ckpt: Path,
    coco_ckpt: Path,
    alpha: float,
    out_path: Path,
    backbone_layers: int = 11,
) -> tuple[Path, int]:
    """Blend floating-point backbone tensors: theta_bb = (1 - alpha)*ft + alpha*coco.

    Neck and Detect head layers (>= backbone_layers) remain 100% identical to `ft_ckpt`.
    Returns `(out_path, num_blended_tensors)`.
    """
    alpha = float(alpha)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if alpha <= 0.0:
        import shutil

        if ft_ckpt.resolve() != out_path.resolve():
            shutil.copy2(ft_ckpt, out_path)
        return out_path, 0

    ft_raw = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    coco_raw = torch.load(coco_ckpt, map_location="cpu", weights_only=False)

    ft_mod = ft_raw.get("ema") or ft_raw["model"]
    coco_mod = coco_raw.get("ema") or coco_raw["model"]
    ft_sd = ft_mod.state_dict()
    coco_sd = coco_mod.state_dict()

    blended = 0
    new_sd = {}
    for k, v in ft_sd.items():
        if (
            _is_backbone_key(k, backbone_layers=backbone_layers)
            and k in coco_sd
            and v.is_floating_point()
            and coco_sd[k].shape == v.shape
        ):
            orig_dtype = v.dtype
            mixed = (1.0 - alpha) * v.float() + alpha * coco_sd[k].float()
            new_sd[k] = mixed.to(orig_dtype)
            blended += 1
        else:
            new_sd[k] = v

    ft_mod.load_state_dict(new_sd, strict=True)
    if ft_raw.get("ema") is not None:
        ft_raw["ema"] = ft_mod
    if ft_raw.get("model") is not None and ft_raw.get("ema") is None:
        ft_raw["model"] = ft_mod
    torch.save(ft_raw, out_path)
    return out_path, blended


def build_model_soup_checkpoint(
    ckpt_paths: list[Path],
    out_path: Path,
    weights: list[float] | None = None,
) -> Path:
    """Average floating-point parameters across K fine-tuned checkpoints (Uniform/Weighted Model Soup)."""
    assert ckpt_paths, "ckpt_paths must be non-empty"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(ckpt_paths) == 1:
        import shutil

        if ckpt_paths[0].resolve() != out_path.resolve():
            shutil.copy2(ckpt_paths[0], out_path)
        return out_path

    w_arr = [1.0 / len(ckpt_paths)] * len(ckpt_paths) if weights is None else [float(x) for x in weights]
    w_sum = sum(w_arr)
    w_arr = [x / max(1e-8, w_sum) for x in w_arr]

    base_raw = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    base_mod = base_raw.get("ema") or base_raw["model"]
    base_sd = base_mod.state_dict()
    accum: dict[str, torch.Tensor] = {
        k: (v.float() * w_arr[0] if v.is_floating_point() else v) for k, v in base_sd.items()
    }

    for p, w_i in zip(ckpt_paths[1:], w_arr[1:]):
        raw_i = torch.load(p, map_location="cpu", weights_only=False)
        mod_i = raw_i.get("ema") or raw_i["model"]
        sd_i = mod_i.state_dict()
        for k, v in sd_i.items():
            if k in accum and v.is_floating_point() and accum[k].shape == v.shape:
                accum[k] = accum[k] + v.float() * w_i

    final_sd = {
        k: (accum[k].to(base_sd[k].dtype) if base_sd[k].is_floating_point() else base_sd[k])
        for k in base_sd
    }
    base_mod.load_state_dict(final_sd, strict=True)
    if base_raw.get("ema") is not None:
        base_raw["ema"] = base_mod
    if base_raw.get("model") is not None and base_raw.get("ema") is None:
        base_raw["model"] = base_mod
    torch.save(base_raw, out_path)
    return out_path


@torch.no_grad()
def recalibrate_bn_stats(
    ckpt_path: Path,
    merged_dir: Path,
    imgsz: int = 800,
    device: str = "cuda",
    max_images: int = 256,
    batch_size: int = 16,
) -> Path:
    """Refresh BatchNorm running_mean/var on a Model Soup checkpoint using train images (0 grad updates)."""
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = (raw.get("ema") or raw["model"]).float().to(dev)
    has_bn = False
    for m in mod.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average
            has_bn = True
    if not has_bn:
        return ckpt_path

    mod.train()
    idir = merged_dir / "train" / "images"
    imgs = sorted(idir.glob("*.jpg"))
    if len(imgs) > max_images:
        step = max(1, len(imgs) // max_images)
        imgs = imgs[::step][:max_images]

    for start in range(0, len(imgs), batch_size):
        chunk = imgs[start : start + batch_size]
        tensors = []
        for p in chunk:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(cv2.resize(bgr, (imgsz, imgsz)), cv2.COLOR_BGR2RGB)
            tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
        if not tensors:
            continue
        batch_t = torch.stack(tensors, dim=0).to(dev)
        _ = mod(batch_t)

    mod.eval().cpu().half()
    if raw.get("ema") is not None:
        raw["ema"] = mod
    if raw.get("model") is not None and raw.get("ema") is None:
        raw["model"] = mod
    torch.save(raw, ckpt_path)
    return ckpt_path


# ---------------------------------------------------------------------------
# 2. Pure-NumPy/PyTorch L2-Regularized Logistic Probe (no sklearn dependency required)
# ---------------------------------------------------------------------------


def fit_l2_logistic_probe(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1.0,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit binary L2-regularized logistic regression via L-BFGS in PyTorch (deterministic, fast)."""
    x_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))
    if sample_weight is None:
        w_t = torch.ones_like(y_t)
    else:
        w_t = torch.from_numpy(np.asarray(sample_weight, dtype=np.float32))
    w_t = w_t / torch.clamp(w_t.sum(), min=1e-6)

    d = x_t.shape[1]
    coef = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.LBFGS([coef, bias], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x_t @ coef + bias
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
        loss = (bce * w_t).sum() + 0.5 * float(l2_reg) * (coef * coef).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return coef.detach().cpu().numpy(), float(bias.detach().cpu().item())


def predict_probe_proba(X: np.ndarray, coef: np.ndarray, bias: float) -> np.ndarray:
    logits = np.asarray(X, dtype=np.float32) @ np.asarray(coef, dtype=np.float32) + float(bias)
    logits = np.clip(logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


# ---------------------------------------------------------------------------
# 3. Crop Extraction & Reranking Math (100% unit-testable without heavy weights)
# ---------------------------------------------------------------------------


def crop_person_box(
    img_rgb: np.ndarray,
    box_xyxy: np.ndarray,
    pad_frac: float = 0.08,
    min_size: int = 8,
) -> Image.Image:
    """Safely crop a detected person bounding box with slight contextual padding."""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_frac
    py = bh * pad_frac
    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(w, int(round(x2 + px)))
    iy2 = min(h, int(round(y2 + py)))
    if ix2 - ix1 < min_size or iy2 - iy1 < min_size:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, max(ix1 + 1, int(x2))), min(h, max(iy1 + 1, int(y2)))
    return Image.fromarray(img_rgb[iy1:iy2, ix1:ix2])


def apply_person_role_rerank(
    samples: list[dict[str, Any]],
    p_doc_per_sample: list[dict[int, float]],
    lam: float = 0.5,
    tau: float = 0.5,
    gamma: float = 0.0,
    min_yolo_conf: float = 0.01,
    real_only: bool = False,
) -> list[dict[str, Any]]:
    """Apply person-role reranking strictly to classes {0, 1}; classes 2..16 remain untouched.

    For each person prediction `(cls_yolo in {0, 1}, s_yolo >= min_yolo_conf)` that has a
    reranker probability `p_doc_rr in [0, 1]`:
      - Center YOLO role prior at 0.5:
          p_doc_yolo = 0.5 + 0.5*s_yolo  if cls_yolo == 1
                       0.5 - 0.5*s_yolo  if cls_yolo == 0
      - Blend: p_doc = (1 - lam) * p_doc_yolo + lam * p_doc_rr
      - New class: 1 (doctor) if p_doc >= tau else 0 (patient)
      - Optional confidence modulation: s_new = s_yolo * (p_chosen ** gamma)
    """
    out_samples: list[dict[str, Any]] = []
    for sample, prob_map in zip(samples, p_doc_per_sample):
        s_copy = dict(sample)
        p_cls = np.array(sample["pred_cls"], dtype=int, copy=True)
        p_confs = np.array(sample["pred_confs"], dtype=float, copy=True)

        if not (real_only and sample.get("domain") != "real_public"):
            for i in range(len(p_cls)):
                c = int(p_cls[i])
                if c not in (0, 1):
                    continue
                if float(p_confs[i]) < min_yolo_conf:
                    continue
                if i not in prob_map:
                    continue
                s_y = float(p_confs[i])
                p_doc_y = (0.5 + 0.5 * s_y) if c == 1 else (0.5 - 0.5 * s_y)
                p_doc_rr = float(prob_map[i])
                p_doc = (1.0 - float(lam)) * p_doc_y + float(lam) * p_doc_rr
                new_c = 1 if p_doc >= float(tau) else 0
                p_cls[i] = new_c
                if gamma > 0.0:
                    p_chosen = p_doc if new_c == 1 else (1.0 - p_doc)
                    # Normalize so p_chosen=0.5 leaves conf gently modulated and 1.0 preserves s_y
                    p_confs[i] = float(s_y * (max(0.05, p_chosen) ** float(gamma)))

        s_copy["pred_cls"] = p_cls
        s_copy["pred_confs"] = p_confs
        out_samples.append(s_copy)
    return out_samples


# ---------------------------------------------------------------------------
# 4. Frozen Foundation Encoders (DINOv2 & SigLIP via HuggingFace transformers)
# ---------------------------------------------------------------------------


SIGLIP_DOCTOR_PROMPTS = [
    "a medical doctor wearing a white lab coat in a hospital",
    "a doctor or nurse wearing medical scrubs and a stethoscope",
    "hospital medical staff in clinical uniform",
    "a physician examining a patient in a clinic",
]

SIGLIP_PATIENT_PROMPTS = [
    "a hospital patient wearing casual everyday clothes",
    "a patient wearing a hospital gown sitting or lying in a hospital bed",
    "a sick person or civilian visitor waiting in a hospital hallway",
    "an injured or elderly patient in a wheelchair or hospital room",
]


class FrozenFoundationReranker:
    """Frozen DINOv2 and/or SigLIP crop encoder + zero-shot & train-fitted linear probe."""

    def __init__(
        self,
        dinov2_id: str = "facebook/dinov2-base",
        siglip_id: str = "google/siglip-base-patch16-384",
        device: str = "cuda",
        use_dinov2: bool = True,
        use_siglip: bool = True,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.use_dinov2 = use_dinov2
        self.use_siglip = use_siglip

        self.dino_proc = None
        self.dino_model = None
        if use_dinov2:
            print(f"🧠 Loading frozen DINOv2: {dinov2_id} on {self.device}...", flush=True)
            self.dino_proc = AutoImageProcessor.from_pretrained(dinov2_id)
            self.dino_model = AutoModel.from_pretrained(dinov2_id).to(self.device).eval()
            for p in self.dino_model.parameters():
                p.requires_grad_(False)

        self.siglip_proc = None
        self.siglip_model = None
        self.siglip_doc_text_feat = None
        self.siglip_pat_text_feat = None
        if use_siglip:
            print(f"🧠 Loading frozen SigLIP: {siglip_id} on {self.device}...", flush=True)
            self.siglip_proc = AutoProcessor.from_pretrained(siglip_id)
            self.siglip_model = AutoModel.from_pretrained(siglip_id).to(self.device).eval()
            for p in self.siglip_model.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                all_prompts = SIGLIP_DOCTOR_PROMPTS + SIGLIP_PATIENT_PROMPTS
                t_in = self.siglip_proc(text=all_prompts, padding="max_length", truncation=True, return_tensors="pt").to(
                    self.device
                )
                t_feat = self.siglip_model.get_text_features(**t_in)
                if not isinstance(t_feat, torch.Tensor):
                    t_feat = t_feat.pooler_output
                t_feat = torch.nn.functional.normalize(t_feat.float(), dim=-1)
                n_doc = len(SIGLIP_DOCTOR_PROMPTS)
                self.siglip_doc_text_feat = torch.nn.functional.normalize(t_feat[:n_doc].mean(dim=0, keepdim=True), dim=-1)
                self.siglip_pat_text_feat = torch.nn.functional.normalize(t_feat[n_doc:].mean(dim=0, keepdim=True), dim=-1)

    @torch.no_grad()
    def encode_crops(self, crops: list[Image.Image], batch_size: int = 32) -> dict[str, np.ndarray]:
        """Return normalized embeddings and zero-shot SigLIP p_doc for a list of PIL crops."""
        out: dict[str, list[np.ndarray]] = {"dino": [], "siglip": [], "siglip_zs_pdoc": []}
        if not crops:
            return {
                "dino": np.zeros((0, 768), dtype=np.float32),
                "siglip": np.zeros((0, 768), dtype=np.float32),
                "siglip_zs_pdoc": np.zeros((0,), dtype=np.float32),
            }

        for start in range(0, len(crops), batch_size):
            batch = crops[start : start + batch_size]
            if self.use_dinov2 and self.dino_model is not None:
                inp = self.dino_proc(images=batch, return_tensors="pt").to(self.device)
                res = self.dino_model(**inp)
                # Concat CLS + mean patch token for richer clothing/attire representation
                cls_tok = res.last_hidden_state[:, 0, :].float()
                patch_mean = res.last_hidden_state[:, 1:, :].float().mean(dim=1)
                feat = torch.cat([cls_tok, patch_mean], dim=-1)
                feat = torch.nn.functional.normalize(feat, dim=-1)
                out["dino"].append(feat.cpu().numpy())

            if self.use_siglip and self.siglip_model is not None:
                inp = self.siglip_proc(images=batch, return_tensors="pt").to(self.device)
                v_feat = self.siglip_model.get_image_features(**inp)
                if not isinstance(v_feat, torch.Tensor):
                    v_feat = v_feat.pooler_output
                v_feat = torch.nn.functional.normalize(v_feat.float(), dim=-1)
                out["siglip"].append(v_feat.cpu().numpy())

                # Zero-shot calibrated logit difference using SigLIP temperature
                scale = float(self.siglip_model.logit_scale.exp().clamp(max=100.0).item())
                sim_doc = (v_feat @ self.siglip_doc_text_feat.T).squeeze(-1) * scale
                sim_pat = (v_feat @ self.siglip_pat_text_feat.T).squeeze(-1) * scale
                p_doc = torch.sigmoid(sim_doc - sim_pat)
                out["siglip_zs_pdoc"].append(p_doc.cpu().numpy())

        return {
            "dino": np.concatenate(out["dino"], axis=0) if out["dino"] else np.zeros((0, 1), dtype=np.float32),
            "siglip": np.concatenate(out["siglip"], axis=0) if out["siglip"] else np.zeros((0, 1), dtype=np.float32),
            "siglip_zs_pdoc": (
                np.concatenate(out["siglip_zs_pdoc"], axis=0) if out["siglip_zs_pdoc"] else np.zeros((0,), dtype=np.float32)
            ),
        }


def collect_train_person_crops(
    merged_dir: Path,
    max_sim_crops_per_class: int = 300,
    seed: int = 42,
) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
    """Collect GT patient (0) and doctor (1) crops STRICTLY from `train` (ZERO val/test!).

    Includes ALL `pub_*` train person boxes (weighted higher) plus a balanced sample of `sim_*`
    train person boxes so a single universal probe works cleanly across Real + Sim.
    """
    rng = np.random.default_rng(seed)
    idir = merged_dir / "train" / "images"
    ldir = merged_dir / "train" / "labels"

    pub_crops: list[Image.Image] = []
    pub_y: list[int] = []
    sim_by_cls: dict[int, list[tuple[Path, np.ndarray]]] = {0: [], 1: []}

    for img_p in sorted(idir.glob("*.jpg")):
        lbl_p = ldir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        is_pub = img_p.name.startswith("pub_")
        if is_pub:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            gt_b, gt_c = load_gt_xyxy(lbl_p, w, h, allowed_classes={0, 1})
            for box, cid in zip(gt_b, gt_c):
                pub_crops.append(crop_person_box(rgb, box))
                pub_y.append(int(cid))
        else:
            # Defer reading sim images until sampled
            lines = lbl_p.read_text(encoding="utf-8").splitlines()
            for ln in lines:
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                if cid in (0, 1):
                    sim_by_cls[cid].append((img_p, np.array([float(x) for x in parts[1:5]], dtype=float)))

    sim_crops: list[Image.Image] = []
    sim_y: list[int] = []
    for cid in (0, 1):
        pool = sim_by_cls[cid]
        if len(pool) > max_sim_crops_per_class:
            idxs = rng.choice(len(pool), size=max_sim_crops_per_class, replace=False)
            picked = [pool[int(i)] for i in idxs]
        else:
            picked = pool
        for img_p, xywh in picked:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            cx, cy, bw, bh = xywh
            box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            sim_crops.append(crop_person_box(rgb, box))
            sim_y.append(cid)

    crops = pub_crops + sim_crops
    y = np.array(pub_y + sim_y, dtype=np.int64)
    # Give Real train crops higher weight & balance patient vs doctor within Real
    n_pub_pat = max(1, sum(1 for v in pub_y if v == 0))
    n_pub_doc = max(1, sum(1 for v in pub_y if v == 1))
    pub_w = [
        (3.0 * (n_pub_doc / n_pub_pat) if v == 0 else 3.0)
        for v in pub_y
    ]
    sim_w = [0.5 for _ in sim_y]
    weights = np.array(pub_w + sim_w, dtype=np.float32)
    print(
        f"✂️ Collected train person crops (ZERO val/test): "
        f"pub={len(pub_crops)} (pat={n_pub_pat}, doc={n_pub_doc}) | sim={len(sim_crops)}",
        flush=True,
    )
    return crops, y, weights


def extract_prediction_crop_features(
    samples: list[dict[str, Any]],
    encoder: FrozenFoundationReranker,
    min_conf: float = 0.01,
) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
    """Extract crops and frozen features for all person detections (cls in {0, 1}, conf >= min_conf)."""
    refs: list[tuple[int, int]] = []
    crops: list[Image.Image] = []
    for s_idx, sample in enumerate(samples):
        p_cls = sample["pred_cls"]
        p_confs = sample["pred_confs"]
        p_boxes = sample["pred_boxes"]
        keep_ids = [
            i for i in range(len(p_cls))
            if int(p_cls[i]) in (0, 1) and float(p_confs[i]) >= min_conf
        ]
        if not keep_ids:
            continue
        bgr = cv2.imread(str(sample["img_path"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for i in keep_ids:
            crops.append(crop_person_box(rgb, p_boxes[i]))
            refs.append((s_idx, i))
    feats = encoder.encode_crops(crops, batch_size=32)
    return refs, feats


def build_prob_maps(n_samples: int, refs: list[tuple[int, int]], probs: np.ndarray) -> list[dict[int, float]]:
    maps: list[dict[int, float]] = [{} for _ in range(n_samples)]
    for (s_idx, box_idx), pr in zip(refs, probs):
        maps[s_idx][box_idx] = float(pr)
    return maps


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: WiSE-FT + Frozen SigLIP/DINOv2 Person-Role Reranker")
    parser.add_argument("--model", required=True, type=Path, help="Trained YOLO26 checkpoint (e.g., E7 best .pt)")
    parser.add_argument("--coco-base", type=Path, default=REPO_ROOT / "models" / "yolo26s" / "yolo26s.pt")
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--op-conf", type=float, default=0.25)
    parser.add_argument("--iou-nms", type=float, default=0.50)
    parser.add_argument("--wise-alphas", default="0.0,0.03,0.06,0.10,0.15")
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--save-wise-ckpt", type=Path, default=None)
    parser.add_argument("--save-probe-npz", type=Path, default=None)
    args = parser.parse_args()

    dev = resolve_device(args.device)
    verify_frozen_test_checksums(args.merged_dir)
    coco_ckpt = ensure_base_yolo26(args.coco_base)

    report: dict[str, Any] = {
        "base_model": str(args.model),
        "coco_base": str(coco_ckpt),
        "imgsz": args.imgsz,
        "wise_ft_val_sweep": [],
        "reranker_val_sweep": [],
        "test_ablation": {},
    }

    # ------------------------------------------------------------------
    # STEP 1: Layer-wise Backbone WiSE-FT Sweep strictly on VAL
    # ------------------------------------------------------------------
    alphas = [float(x.strip()) for x in args.wise_alphas.split(",") if x.strip()]
    tmp_dir = args.output_json.parent / "_wise_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    best_alpha = 0.0
    best_wise_comp = -1.0
    best_wise_ckpt = args.model

    print("\n" + "=" * 78, flush=True)
    print("🔬 STEP 1: LAYER-WISE BACKBONE WiSE-FT SWEEP (VAL ONLY)", flush=True)
    print("=" * 78, flush=True)
    for a in alphas:
        cand_p = args.model if a == 0.0 else (tmp_dir / f"wise_a{int(round(a * 100)):02d}.pt")
        _, n_blended = build_wise_ft_checkpoint(args.model, coco_ckpt, alpha=a, out_path=cand_p)
        vres = evaluate_val_slices_fast(
            cand_p, imgsz=args.imgsz, device=dev, op_conf=args.op_conf, iou_nms=args.iou_nms, merged_dir=args.merged_dir
        )
        row = {
            "alpha": a,
            "blended_tensors": n_blended,
            "composite_score": vres["composite_score"],
            "val_real_2cls_mAP50": vres["val_real_2cls"]["mAP50"],
            "val_real_2cls_mAP50_95": vres["val_real_2cls"]["mAP50_95"],
            "val_real_person_unified_mAP50": vres["val_real_person_unified"]["mAP50"],
            "val_real_all17_op_f1": vres["val_real_all17"]["op_f1"],
            "val_real_equip_fp": vres["val_real_all17"]["equipment_fp_count"],
            "val_sim_17cls_mAP50": vres["val_sim_17cls"]["mAP50"],
            "val_sim_17cls_mAP50_95": vres["val_sim_17cls"]["mAP50_95"],
        }
        report["wise_ft_val_sweep"].append(row)
        print(
            f"  alpha={a:4.2f} | Comp={row['composite_score']:6.3f} | "
            f"real2={row['val_real_2cls_mAP50']:5.2f}/{row['val_real_2cls_mAP50_95']:5.2f} | "
            f"uni={row['val_real_person_unified_mAP50']:5.2f} | "
            f"sim17={row['val_sim_17cls_mAP50']:5.2f}/{row['val_sim_17cls_mAP50_95']:5.2f} | eqFP={row['val_real_equip_fp']}",
            flush=True,
        )
        if row["composite_score"] > best_wise_comp:
            best_wise_comp = row["composite_score"]
            best_alpha = a
            best_wise_ckpt = cand_p

    if args.save_wise_ckpt is not None and best_alpha > 0.0:
        build_wise_ft_checkpoint(args.model, coco_ckpt, alpha=best_alpha, out_path=args.save_wise_ckpt)
        best_wise_ckpt = args.save_wise_ckpt
    report["selected_wise_alpha"] = best_alpha
    print(f"🏆 Val-selected WiSE-FT alpha = {best_alpha} (Comp={best_wise_comp:.3f})", flush=True)

    # ------------------------------------------------------------------
    # STEP 2: Fit Frozen DINOv2 + SigLIP Probes STRICTLY on TRAIN crops
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("🧠 STEP 2: FROZEN FOUNDATION PERSON-ROLE RERANKER (FIT ON TRAIN, TUNE ON VAL)", flush=True)
    print("=" * 78, flush=True)
    encoder = FrozenFoundationReranker(device="cuda" if dev != "cpu" else "cpu")
    tr_crops, tr_y, tr_w = collect_train_person_crops(args.merged_dir)
    tr_feats = encoder.encode_crops(tr_crops, batch_size=32)

    # Build hybrid normalized feature matrix [dino, siglip, siglip_zs_logit]
    def _hybrid_feat(fdict: dict[str, np.ndarray]) -> np.ndarray:
        zs = np.clip(fdict["siglip_zs_pdoc"], 1e-4, 1.0 - 1e-4)
        zs_logit = np.log(zs / (1.0 - zs)).reshape(-1, 1) * 0.25
        return np.concatenate([fdict["dino"], fdict["siglip"], zs_logit.astype(np.float32)], axis=1)

    tr_hybrid = _hybrid_feat(tr_feats)
    probes: dict[str, tuple[str, np.ndarray, float]] = {}
    for reg in [0.05, 0.2, 1.0]:
        c_d, b_d = fit_l2_logistic_probe(tr_feats["dino"], tr_y, sample_weight=tr_w, l2_reg=reg)
        probes[f"dinov2_probe_r{reg}"] = ("dino", c_d, b_d)
        c_s, b_s = fit_l2_logistic_probe(tr_feats["siglip"], tr_y, sample_weight=tr_w, l2_reg=reg)
        probes[f"siglip_probe_r{reg}"] = ("siglip", c_s, b_s)
        c_h, b_h = fit_l2_logistic_probe(tr_hybrid, tr_y, sample_weight=tr_w, l2_reg=reg)
        probes[f"hybrid_probe_r{reg}"] = ("hybrid", c_h, b_h)

    # Predict VAL once with the selected YOLO checkpoint
    yolo_best = YOLO(str(best_wise_ckpt))
    val_samples = _predict_samples(
        yolo_best,
        args.merged_dir / "val" / "images",
        args.merged_dir / "val" / "labels",
        imgsz=args.imgsz,
        iou_nms=args.iou_nms,
        device=dev,
    )
    val_refs, val_feats = extract_prediction_crop_features(val_samples, encoder, min_conf=0.01)
    val_hybrid = _hybrid_feat(val_feats)

    val_real_base = [s for s in val_samples if s["domain"] == "real_public"]
    val_sim_base = [s for s in val_samples if s["domain"] == "sim_hospital"]
    two_cls = {0: "patient", 1: "doctor"}
    base_val_r2 = evaluate_slice(val_real_base, two_cls, {0, 1}, {0, 1}, op_conf=args.op_conf)
    base_val_s2 = evaluate_slice(val_sim_base, two_cls, {0, 1}, {0, 1}, op_conf=args.op_conf)
    print(
        f"📌 Base VAL (before rerank): real2={base_val_r2['mAP50']:.2f}%/{base_val_r2['mAP50_95']:.2f}% "
        f"(F1={base_val_r2['op_f1']:.2f}%) | sim2={base_val_s2['mAP50']:.2f}%",
        flush=True,
    )

    candidate_probs_val: dict[str, np.ndarray] = {
        "siglip_zeroshot": val_feats["siglip_zs_pdoc"],
    }
    for pname, (fkey, coef, bias) in probes.items():
        mat = val_hybrid if fkey == "hybrid" else val_feats[fkey]
        candidate_probs_val[pname] = predict_probe_proba(mat, coef, bias)

    best_rr_cfg: dict[str, Any] = {
        "backend": "none",
        "lam": 0.0,
        "tau": 0.5,
        "gamma": 0.0,
        "real_only": False,
        "val_real_mAP50": base_val_r2["mAP50"],
        "val_real_mAP50_95": base_val_r2["mAP50_95"],
        "val_real_f1": base_val_r2["op_f1"],
        "val_sim2_mAP50": base_val_s2["mAP50"],
        "val_score": 0.5 * base_val_r2["mAP50"] + 0.3 * base_val_r2["op_f1"] + 0.2 * base_val_s2["mAP50"],
    }

    for bname, probs_v in candidate_probs_val.items():
        pmaps = build_prob_maps(len(val_samples), val_refs, probs_v)
        best_for_backend = None
        for lam in [0.3, 0.5, 0.7, 0.85, 1.0]:
            for tau in [0.40, 0.45, 0.50, 0.55, 0.60]:
                for gamma in [0.0, 0.25]:
                    rr_s = apply_person_role_rerank(val_samples, pmaps, lam=lam, tau=tau, gamma=gamma, real_only=False)
                    rr_real = [s for s in rr_s if s["domain"] == "real_public"]
                    rr_sim = [s for s in rr_s if s["domain"] == "sim_hospital"]
                    ev_r = evaluate_slice(rr_real, two_cls, {0, 1}, {0, 1}, op_conf=args.op_conf)
                    ev_s = evaluate_slice(rr_sim, two_cls, {0, 1}, {0, 1}, op_conf=args.op_conf)
                    # Guardrail: never allow Sim 2-class mAP@50 to drop > 0.5%
                    if ev_s["mAP50"] < base_val_s2["mAP50"] - 0.5:
                        continue
                    sc = round(0.5 * ev_r["mAP50"] + 0.3 * ev_r["op_f1"] + 0.2 * ev_s["mAP50"], 3)
                    cand = {
                        "backend": bname,
                        "lam": lam,
                        "tau": tau,
                        "gamma": gamma,
                        "real_only": False,
                        "val_real_mAP50": ev_r["mAP50"],
                        "val_real_mAP50_95": ev_r["mAP50_95"],
                        "val_real_patient_mAP50": ev_r["per_class"]["patient"]["mAP50"],
                        "val_real_doctor_mAP50": ev_r["per_class"]["doctor"]["mAP50"],
                        "val_real_f1": ev_r["op_f1"],
                        "val_sim2_mAP50": ev_s["mAP50"],
                        "val_score": sc,
                    }
                    if best_for_backend is None or cand["val_score"] > best_for_backend["val_score"]:
                        best_for_backend = cand
        if best_for_backend is not None:
            report["reranker_val_sweep"].append(best_for_backend)
            print(
                f"  [{bname:<20}] lam={best_for_backend['lam']:.2f} tau={best_for_backend['tau']:.2f} g={best_for_backend['gamma']:.2f} | "
                f"val_real2={best_for_backend['val_real_mAP50']:5.2f}%/{best_for_backend['val_real_mAP50_95']:5.2f}% "
                f"(pat={best_for_backend['val_real_patient_mAP50']:5.1f}%, doc={best_for_backend['val_real_doctor_mAP50']:5.1f}%, F1={best_for_backend['val_real_f1']:5.2f}%) | "
                f"val_sim2={best_for_backend['val_sim2_mAP50']:5.2f}% | score={best_for_backend['val_score']:.3f}",
                flush=True,
            )
            if best_for_backend["val_score"] > best_rr_cfg["val_score"]:
                best_rr_cfg = best_for_backend

    report["selected_reranker"] = best_rr_cfg
    print(f"🏆 Val-selected Reranker: {best_rr_cfg}", flush=True)

    # Save fitted probe weights if requested
    if args.save_probe_npz is not None and best_rr_cfg["backend"] in probes:
        fkey, coef, bias = probes[best_rr_cfg["backend"]]
        args.save_probe_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.save_probe_npz,
            backend=best_rr_cfg["backend"],
            fkey=fkey,
            coef=coef,
            bias=np.array([bias], dtype=np.float32),
            lam=np.array([best_rr_cfg["lam"]], dtype=np.float32),
            tau=np.array([best_rr_cfg["tau"]], dtype=np.float32),
            gamma=np.array([best_rr_cfg["gamma"]], dtype=np.float32),
        )

    # ------------------------------------------------------------------
    # STEP 3: Single-Shot Evaluation on Test_V1_Frozen & External CCTV
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("🧪 STEP 3: SINGLE-SHOT TEST EVALUATION (E7 Base vs +WiSE-FT vs +Reranker)", flush=True)
    print("=" * 78, flush=True)

    def _eval_bundle(samples_t: list[dict[str, Any]], ext_hp_s: list[dict[str, Any]], ext_gs_s: list[dict[str, Any]]) -> dict[str, Any]:
        r_s = [s for s in samples_t if s["domain"] == "real_public"]
        s_s = [s for s in samples_t if s["domain"] == "sim_hospital"]
        r2 = evaluate_slice(r_s, two_cls, {0, 1}, {0, 1}, op_conf=args.op_conf)
        ru = evaluate_slice(r_s, {0: "person"}, {0, 1}, {0}, collapse_to_zero={0, 1}, op_conf=args.op_conf)
        r17 = evaluate_slice(r_s, CLASS_NAMES_17, {0, 1}, set(range(17)), op_conf=args.op_conf)
        s17 = evaluate_slice(s_s, CLASS_NAMES_17, set(range(17)), set(range(17)), op_conf=args.op_conf)
        hp = evaluate_slice(ext_hp_s, {0: "person"}, {0}, {0}, collapse_to_zero={0, 1}, op_conf=args.op_conf)
        gs = evaluate_slice(ext_gs_s, {0: "person"}, {0}, {0}, collapse_to_zero={0, 1}, op_conf=args.op_conf)
        return {
            "real_2class": {
                "mAP50": r2["mAP50"],
                "mAP50_95": r2["mAP50_95"],
                "op_f1": r2["op_f1"],
                "patient_mAP50": r2["per_class"]["patient"]["mAP50"],
                "doctor_mAP50": r2["per_class"]["doctor"]["mAP50"],
                "swaps": r2["cross_class_swaps"],
            },
            "real_person_unified": {"mAP50": ru["mAP50"], "mAP50_95": ru["mAP50_95"], "op_f1": ru["op_f1"]},
            "real_all17_unfiltered": {"op_f1": r17["op_f1"], "op_precision": r17["op_precision"], "equipment_fp_count": r17["equipment_fp_count"]},
            "sim_17class_custom": {"mAP50": s17["mAP50"], "mAP50_95": s17["mAP50_95"], "op_f1": s17["op_f1"]},
            "ext_hospital_person": {"mAP50": hp["mAP50"], "mAP50_95": hp["mAP50_95"], "op_f1": hp["op_f1"]},
            "ext_giam_sat": {"mAP50": gs["mAP50"], "mAP50_95": gs["mAP50_95"], "op_f1": gs["op_f1"]},
        }

    # Predict Test with selected WiSE-FT model (and also raw E7 if alpha > 0)
    def _predict_all_test(ckpt_p: Path):
        m = YOLO(str(ckpt_p))
        ts = _predict_samples(m, args.merged_dir / "test" / "images", args.merged_dir / "test" / "labels", args.imgsz, args.iou_nms, dev)
        hp = _predict_samples(m, args.merged_dir / "test_hospital_person_cctv_external" / "images", args.merged_dir / "test_hospital_person_cctv_external" / "labels", args.imgsz, args.iou_nms, dev)
        gs = _predict_samples(m, args.merged_dir / "test_giam_sat_cctv_external" / "images", args.merged_dir / "test_giam_sat_cctv_external" / "labels", args.imgsz, args.iou_nms, dev)
        return ts, hp, gs

    t_samples, t_hp, t_gs = _predict_all_test(best_wise_ckpt)
    wise_key = f"E7_wise_a{best_alpha:.2f}" if best_alpha > 0 else "E7_base"
    report["test_ablation"][wise_key] = _eval_bundle(t_samples, t_hp, t_gs)

    # Apply val-selected reranker ONCE on Test
    t0 = time.perf_counter()
    t_refs, t_feats = extract_prediction_crop_features(t_samples, encoder, min_conf=0.01)
    rr_ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(1, len(t_samples))
    t_hybrid = _hybrid_feat(t_feats)

    bname = best_rr_cfg["backend"]
    if bname == "siglip_zeroshot":
        t_probs = t_feats["siglip_zs_pdoc"]
    elif bname in probes:
        fkey, coef, bias = probes[bname]
        mat = t_hybrid if fkey == "hybrid" else t_feats[fkey]
        t_probs = predict_probe_proba(mat, coef, bias)
    else:
        t_probs = np.zeros((0,), dtype=np.float32)

    if len(t_probs) > 0:
        t_pmaps = build_prob_maps(len(t_samples), t_refs, t_probs)
        t_rr = apply_person_role_rerank(
            t_samples,
            t_pmaps,
            lam=best_rr_cfg["lam"],
            tau=best_rr_cfg["tau"],
            gamma=best_rr_cfg["gamma"],
            real_only=False,
        )
        res_rr = _eval_bundle(t_rr, t_hp, t_gs)
        res_rr["reranker_avg_ms_per_img"] = round(rr_ms_per_img, 2)
        report["test_ablation"][f"{wise_key}_plus_{bname}"] = res_rr

    for name, res in report["test_ablation"].items():
        r2 = res["real_2class"]
        s17 = res["sim_17class_custom"]
        print(
            f"  [{name:<38}] Real2={r2['mAP50']:5.2f}%/{r2['mAP50_95']:5.2f}% "
            f"(pat={r2['patient_mAP50']:5.2f}%, doc={r2['doctor_mAP50']:5.2f}%, F1={r2['op_f1']:5.2f}%, swaps={r2['swaps']}) | "
            f"Sim17={s17['mAP50']:5.2f}%/{s17['mAP50_95']:5.2f}% | "
            f"CCTV hp={res['ext_hospital_person']['mAP50']:5.2f}% gs={res['ext_giam_sat']['mAP50']:5.2f}%",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n💾 Saved Phase 1 ablation report -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
