#!/usr/bin/env python3
"""Semantic COCO -> Hospital 17-Class head transfer for YOLO26n.

When transferring COCO-pretrained `yolo26n.pt` (80 classes) to the 17-class hospital
schema, Ultralytics' default `cls_remap=True` transfers 0/17 class-head rows because
COCO class names ('person', 'bed', 'chair') do not string-match hospital class names
('patient', 'hospital_bed', 'hospital_chair').

However, `DetectionModel.load()` preserves the hidden head width (`c3=80`), so the
final 1x1 class-logit convolutions in `cv3` and `one2one_cv3` retain shape
`(17, 80, 1, 1)` matching COCO's `(80, 80, 1, 1)` feature space. Copying the COCO
semantic rows for `person`, `bed`, and `chair/couch/bench` gives clean zero-shock
initialization on real-world people, beds, and chairs while keeping `head.bias_init()`
calibrated priors on the remaining 13 specialized hospital classes.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_YOLO26N = REPO_ROOT / "models" / "yolo26n" / "yolo26n.pt"

HOSPITAL_NAMES_17: dict[int, str] = {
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


def ensure_base_yolo26(model_path: Path = DEFAULT_BASE_YOLO26N) -> Path:
    """Ensure base pretrained YOLO26 weights (e.g. `yolo26n.pt`, `yolo26s.pt`) exist locally."""
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    weight_name = model_path.name
    print(f"📥 Base {weight_name} not found locally; downloading via Ultralytics...")
    y = YOLO(weight_name)
    src = Path(getattr(y, "ckpt_path", weight_name))
    if src.is_file() and src.resolve() != model_path.resolve():
        shutil.copy2(src, model_path)
    elif Path(weight_name).is_file() and Path(weight_name).resolve() != model_path.resolve():
        shutil.move(weight_name, str(model_path))
    if not model_path.is_file():
        raise FileNotFoundError(f"Failed to acquire base {weight_name} at {model_path}")
    print(f"✅ Base {weight_name} ready at {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    return model_path


def ensure_base_yolo26n(model_path: Path = DEFAULT_BASE_YOLO26N) -> Path:
    """Backward-compatible alias for `ensure_base_yolo26`."""
    return ensure_base_yolo26(model_path)


def _extract_model_and_names(source: torch.nn.Module | Path | str) -> tuple[torch.nn.Module, dict[int, str]]:
    if isinstance(source, (Path, str)):
        ckpt = torch.load(source, map_location="cpu", weights_only=False)
        src_model = ckpt.get("ema") or ckpt["model"] if isinstance(ckpt, dict) else ckpt
    else:
        src_model = source
    raw_names = getattr(src_model, "names", {}) or {}
    names = {int(k): str(v).strip().lower() for k, v in raw_names.items()}
    return src_model, names


def apply_semantic_coco_head_init(
    target_model: torch.nn.Module,
    source: torch.nn.Module | Path | str,
    verbose: bool = True,
    include_furniture: bool = False,
) -> dict[str, Any]:
    """Copy COCO semantic rows into a 17-class YOLO26 Detect head.

    By default (`include_furniture=False`), transfers ONLY `person -> patient(0) & doctor(1)`
    across all FPN scales in both `cv3` and `one2one_cv3`. Leaving `hospital_bed(11)` and
    `hospital_chair(16)` with standard `head.bias_init()` priors avoids injecting real-world
    bed/chair false positives on `pub_*` images whose classes 2..16 are domain-masked out.
    Set `include_furniture=True` to additionally copy COCO `bed` and `chair/couch/bench`.
    """
    src_model, src_names = _extract_model_and_names(source)
    name_to_src_id = {v: k for k, v in src_names.items()}

    required = {"person", "bed", "chair"} if include_furniture else {"person"}
    missing = [r for r in sorted(required) if r not in name_to_src_id]
    if missing:
        return {
            "applied": False,
            "reason": f"Source model missing COCO class names {missing}",
            "mapped_targets": {},
        }

    person_id = name_to_src_id["person"]
    target_map: dict[int, list[tuple[int, float]]] = {
        0: [(person_id, 1.0)],  # patient <- person
        1: [(person_id, 1.0)],  # doctor  <- person
    }
    mapped_desc: dict[str, str] = {
        "0:patient": f"COCO {person_id}:person",
        "1:doctor": f"COCO {person_id}:person",
    }

    if include_furniture:
        bed_id = name_to_src_id["bed"]
        chair_blend: list[tuple[int, float]] = [(name_to_src_id["chair"], 0.70)]
        if "couch" in name_to_src_id:
            chair_blend.append((name_to_src_id["couch"], 0.15))
        if "bench" in name_to_src_id:
            chair_blend.append((name_to_src_id["bench"], 0.15))
        total_w = sum(w for _, w in chair_blend)
        chair_blend = [(cid, w / total_w) for cid, w in chair_blend]
        target_map[11] = [(bed_id, 1.0)]
        target_map[16] = chair_blend
        mapped_desc["11:hospital_bed"] = f"COCO {bed_id}:bed"
        mapped_desc["16:hospital_chair"] = " + ".join(
            f"{w:.2f}*COCO_{cid}:{src_names[cid]}" for cid, w in chair_blend
        )

    tgt_head = target_model.model[-1]
    src_head = src_model.model[-1]

    transferred_branches: list[str] = []
    scale_shapes: dict[str, list[list[int]]] = {}

    with torch.no_grad():
        for branch_attr in ("cv3", "one2one_cv3"):
            tgt_seqs = getattr(tgt_head, branch_attr, None)
            src_seqs = getattr(src_head, branch_attr, None)
            if tgt_seqs is None or src_seqs is None:
                continue
            shapes_for_branch: list[list[int]] = []
            for tgt_seq, src_seq in zip(tgt_seqs, src_seqs):
                tgt_conv = tgt_seq[-1]
                src_conv = src_seq[-1]
                if tgt_conv.weight.shape[1:] != src_conv.weight.shape[1:]:
                    raise RuntimeError(
                        f"Incompatible {branch_attr} head channel shape: "
                        f"tgt={tuple(tgt_conv.weight.shape)} vs src={tuple(src_conv.weight.shape)}"
                    )
                for tgt_cid, blend in target_map.items():
                    w_acc = torch.zeros_like(tgt_conv.weight[tgt_cid])
                    b_acc = torch.zeros_like(tgt_conv.bias[tgt_cid]) if tgt_conv.bias is not None else None
                    for src_cid, alpha in blend:
                        w_acc += alpha * src_conv.weight[src_cid].to(device=tgt_conv.weight.device, dtype=tgt_conv.weight.dtype)
                        if b_acc is not None and src_conv.bias is not None:
                            b_acc += alpha * src_conv.bias[src_cid].to(device=tgt_conv.bias.device, dtype=tgt_conv.bias.dtype)
                    tgt_conv.weight[tgt_cid].copy_(w_acc)
                    if b_acc is not None and tgt_conv.bias is not None:
                        tgt_conv.bias[tgt_cid].copy_(b_acc)
                shapes_for_branch.append(list(tgt_conv.weight.shape))
            transferred_branches.append(branch_attr)
            scale_shapes[branch_attr] = shapes_for_branch

    unmapped_cnt = 17 - len(target_map)
    report = {
        "applied": True,
        "include_furniture": include_furniture,
        "branches": transferred_branches,
        "scale_shapes": scale_shapes,
        "mapped_targets": mapped_desc,
        "unmapped_classes_count": unmapped_cnt,
    }
    if verbose:
        print(
            f"🧠 Semantic COCO head init applied across {transferred_branches}: "
            f"{report['mapped_targets']} (remaining {unmapped_cnt} classes keep head.bias_init priors)"
        )
    return report
