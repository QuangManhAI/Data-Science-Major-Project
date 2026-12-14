#!/usr/bin/env python3
"""Batch 2 / Task 2.1: 3-Priority High-IoU + Dual-Consensus Auto-Labeler for Dataset v4_gold.

Designed for resumable execution on Colab L4 (24 GB VRAM) with VRAM-safe 2-stage flow:
  Stage 2A (Proposal Extraction — ~4 GB VRAM):
    - Priority 1: Official human-drawn OpenImages boxes (`openimages_prior_boxes`)
    - Priority 2: `yolo26x.pt` (COCO, `imgsz=960`) for ALL `person` boxes + `bed`, `chair/couch/bench`, `toilet/sink`, `tv`
    - Priority 3: `IDEA-Research/grounding-dino-base` for hospital-specific equipment classes
    - Merges proposals preferring Priority 1 > Priority 2 > Priority 3 via `merge_three_priority_proposals()`
  Stage 2B (Dual-Consensus Semantic Verification):
    - Independent crop scorer: `google/siglip-so400m-patch14-384` across 17 hospital classes + distractor prompts
    - Global Set-of-Mark verifier: `Qwen/Qwen2.5-VL-7B-Instruct` applying the 6-pair disambiguation rubric
      (`patient` vs `doctor`, `hospital_bed` vs `stretcher_cart`, `wheelchair` vs `hospital_chair`,
      `medical_trolley` vs `vital_monitor`, `queue_kiosk` vs `reception_counter`, indoor `pccc_station`)
    - Routes deterministically via `classify_consensus_decision_17cls()`:
      `AUTO_ACCEPT_EXHAUSTIVE`, `AUTO_ACCEPT_PARTIAL`, `HARD_NEGATIVE`, `QUARANTINE_REVIEW`, `AUTO_REJECT`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.v4_schema import (
    ALL_CLASS_IDS,
    CLASS_NAMES,
    CLASS_TO_ID,
    HARD_NEGATIVE_CLASS_ID,
    NUM_CLASSES,
    containment_ratio,
    iou_xyxy,
    xyxy_to_yolo,
    yolo_to_xyxy,
)

# ---------------------------------------------------------------------------
# Semantic Families & 6-Pair Disambiguation Configuration
# ---------------------------------------------------------------------------

# Classes that mutually compete for the SAME physical object bounding box
EXCLUSIVE_SUPERGROUPS: list[set[int]] = [
    {0, 1},    # person -> patient OR doctor
    {11, 12},  # hospital_bed OR stretcher_cart
    {2, 16},   # wheelchair OR hospital_chair
    {3, 4},    # queue_kiosk OR reception_counter
]

# COCO class ID -> tentative hospital class ID for Priority-2 YOLO26x proposals
COCO_TO_HOSPITAL_PROPOSAL: dict[int, int] = {
    0: 0,    # person -> patient/doctor (resolved by Dual-Consensus!)
    13: 16,  # bench -> hospital_chair
    56: 16,  # chair -> hospital_chair
    57: 16,  # couch -> hospital_chair
    59: 11,  # bed -> hospital_bed (or stretcher_cart)
    61: 9,   # toilet -> wc_station
    62: 15,  # tv -> vital_monitor (or reject if home TV)
    71: 9,   # sink -> wc_station
    72: 8,   # refrigerator -> water_dispenser (verified strictly by Dual-Consensus)
}

# GroundingDINO phrase -> hospital class ID (Priority-3 non-COCO hospital equipment)
GDINO_PHRASE_TO_CLASS: dict[str, int] = {
    "wheelchair": 2,
    "check-in kiosk": 3,
    "ticket kiosk": 3,
    "kiosk": 3,
    "touchscreen": 3,
    "reception counter": 4,
    "reception desk": 4,
    "counter": 4,
    "hand sanitizer dispenser": 5,
    "sanitizer stand": 5,
    "sanitizer": 5,
    "dispenser": 5,
    "fire extinguisher": 6,
    "fire hose cabinet": 6,
    "extinguisher": 6,
    "medical waste bin": 7,
    "biohazard bin": 7,
    "waste bin": 7,
    "trash bin": 7,
    "water dispenser": 8,
    "water cooler": 8,
    "toilet": 9,
    "elevator doors": 10,
    "elevator": 10,
    "hospital bed": 11,
    "stretcher": 12,
    "gurney": 12,
    "iv stand": 13,
    "iv drip pole": 13,
    "drip pole": 13,
    "iv pole": 13,
    "medical trolley": 14,
    "crash cart": 14,
    "trolley": 14,
    "cart": 14,
    "vital signs monitor": 15,
    "patient monitor": 15,
    "monitor": 15,
    "waiting chair": 16,
}

# Batched GroundingDINO prompt groups (concise phrases that match BERT tokenization cleanly!)
GDINO_PROMPT_GROUPS: list[str] = [
    "wheelchair . hospital bed . stretcher . gurney . iv pole . medical trolley . crash cart . patient monitor .",
    "kiosk . reception desk . sanitizer dispenser . fire extinguisher . waste bin . water cooler . elevator doors .",
]

# SigLIP-SO400M descriptive prompts for all 17 classes + explicit negative/distractor prompts
SIGLIP_CLASS_PROMPTS: dict[int, str] = {
    0: "a hospital patient or civilian visitor in regular clothes or patient gown",
    1: "a medical doctor, nurse, or surgeon wearing a white lab coat, scrubs, or stethoscope",
    2: "a wheelchair with large rear wheels and footrests",
    3: "a freestanding hospital touchscreen self check-in or queue ticket kiosk",
    4: "a hospital reception desk or nurses station counter",
    5: "a hand sanitizer dispenser stand or wall-mounted alcohol gel dispenser",
    6: "an indoor red fire extinguisher, fire hose cabinet, or indoor fire alarm station",
    7: "a medical waste bin, yellow biohazard trash bin, or clinical sharps container",
    8: "a floor-standing drinking water cooler dispenser machine",
    9: "a bathroom toilet, accessible toilet stall, or washroom sink basin",
    10: "closed or open metal elevator doors in a building corridor",
    11: "a hospital ward bed with headboard and side rails",
    12: "a narrow wheeled medical stretcher gurney for transporting patients",
    13: "an intravenous IV drip pole stand with hanging fluid bag or infusion pump",
    14: "a rolling medical trolley, stainless steel instrument cart, or hospital crash cart with drawers",
    15: "a bedside vital signs patient monitor screen showing ECG or SpO2 medical waveforms",
    16: "hospital waiting room chairs, clinic bench seating, or standard chair",
}

SIGLIP_DISTRACTOR_PROMPTS: list[str] = [
    "an outdoor street fire hydrant on a sidewalk",
    "a household television or home refrigerator in a living room or kitchen",
    "a medical x-ray scan, diagram, cartoon drawing, logo, or computer screenshot",
    "an empty blank wall, floor, ceiling, or random background object",
]

QWEN_SOM_SYSTEM_PROMPT = """Strict clinical CV auditor for 17 hospital classes:
0:patient 1:doctor 2:wheelchair 3:queue_kiosk 4:reception_counter 5:sanitizer_stand 6:pccc_station 7:medical_waste_bin 8:water_dispenser 9:wc_station 10:elevator_doors 11:hospital_bed 12:stretcher_cart 13:iv_stand 14:medical_trolley 15:vital_monitor 16:hospital_chair.
Classify each numbered box [0],[1],... to ONE exact class name or "reject".
6-PAIR RUBRIC:
1) patient vs doctor: white coat/scrubs/stethoscope/clinical badge="doctor"; civilian/gown/in bed/wheelchair="patient"; unclear/back="reject".
2) hospital_bed vs stretcher_cart: ward bed+headboard/rails="hospital_bed"; narrow wheeled transport gurney="stretcher_cart".
3) wheelchair vs hospital_chair: rear propulsion wheels+footrests="wheelchair"; waiting chair/bench="hospital_chair".
4) medical_trolley vs vital_monitor: rolling drawer/crash cart="medical_trolley"; ECG/SpO2 clinical screen="vital_monitor" (both ok if stacked).
5) queue_kiosk vs reception_counter: standing touchscreen kiosk="queue_kiosk"; staffed desk="reception_counter".
6) pccc_station: indoor red fire extinguisher/hose cabinet ONLY (reject outdoor street hydrants, home TVs, home fridges, non-photos).
Reply ONLY valid JSON (no markdown):
{"real_photo":true,"exhaustive":true,"missing_person":false,"b":[[0,"doctor",0.95],[1,"wheelchair",0.9]]}
Rules: real_photo=true for any real camera photograph (false ONLY for cartoons/diagrams/X-rays/screenshots); exhaustive=true if all obvious hospital objects/people are boxed; missing_person=true if an unboxed person is clearly visible; b=list of [box_id,class_name,conf] (omit rejected boxes)."""


def _same_exclusive_group(cls_a: int, cls_b: int) -> bool:
    if cls_a == cls_b:
        return True
    return any((cls_a in grp and cls_b in grp) for grp in EXCLUSIVE_SUPERGROUPS)


def merge_three_priority_proposals(
    openimages_boxes: list[dict[str, Any]],
    yolo26x_boxes: list[dict[str, Any]],
    gdino_qwen_boxes: list[dict[str, Any]],
    iou_thresh: float = 0.55,
    max_boxes: int = 35,
) -> list[dict[str, Any]]:
    """Merge proposals strictly preferring Priority 1 (OpenImages GT) > Priority 2 (YOLO26x) > Priority 3 (GDINO/Qwen).

    Each input box dict must have `class_id` (int) and `bbox_yolo` ([xc, yc, bw, bh]).
    """
    tagged: list[dict[str, Any]] = []
    for prio, default_src, blist in (
        (1, "openimages_human_gt", openimages_boxes),
        (2, "yolo26x_coco", yolo26x_boxes),
        (3, "grounding_dino", gdino_qwen_boxes),
    ):
        for b in blist:
            bb = b.get("bbox_yolo")
            if not bb or len(bb) != 4:
                continue
            xc, yc, bw, bh = [float(v) for v in bb]
            if bw < 0.015 or bh < 0.015 or bw > 1.0 or bh > 1.0:
                continue
            cls_id = int(b.get("class_id", 0))
            if cls_id < 0 or cls_id >= NUM_CLASSES:
                continue
            tagged.append(
                {
                    "class_id": cls_id,
                    "bbox_yolo": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
                    "source": str(b.get("source") or default_src),
                    "source_priority": prio,
                    "proposal_conf": float(b.get("proposal_conf", 1.0 if prio == 1 else 0.7)),
                }
            )

    # Sort strictly by source_priority asc (1 -> 2 -> 3), then proposal_conf desc
    tagged.sort(key=lambda x: (x["source_priority"], -x["proposal_conf"]))

    kept: list[dict[str, Any]] = []
    kept_xyxy: list[tuple[int, tuple[float, float, float, float], int]] = []

    for cand in tagged:
        if len(kept) >= max_boxes:
            break
        c_cls = cand["class_id"]
        c_xyxy = yolo_to_xyxy(*cand["bbox_yolo"])
        c_prio = cand["source_priority"]

        duplicate = False
        for k_cls, k_xyxy, k_prio in kept_xyxy:
            if not _same_exclusive_group(c_cls, k_cls):
                continue
            ov = iou_xyxy(c_xyxy, k_xyxy)
            if ov >= iou_thresh:
                duplicate = True
                break
            # Also drop lower-priority box heavily contained inside a higher-priority same-group box
            if c_prio >= k_prio and containment_ratio(c_xyxy, k_xyxy) >= 0.85 and c_cls == k_cls:
                duplicate = True
                break

        if not duplicate:
            kept.append(cand)
            kept_xyxy.append((c_cls, c_xyxy, c_prio))

    return kept


def classify_consensus_decision_17cls(
    scene_info: dict[str, Any],
    verified_boxes: list[dict[str, Any]],
    target_class_id: int = -1,
    min_accept_conf: float = 0.55,
    min_quarantine_conf: float = 0.35,
) -> dict[str, Any]:
    """Deterministically route an auto-labeled candidate into one of 5 audit buckets.

    Returns dict with:
      - `decision`: AUTO_ACCEPT_EXHAUSTIVE | AUTO_ACCEPT_PARTIAL | HARD_NEGATIVE | QUARANTINE_REVIEW | AUTO_REJECT
      - `annotated_classes`: list[int] (full 0..16 for exhaustive/hard-neg; subset for partial)
      - `accepted_boxes`: list[dict] (clean verified boxes with `consensus_conf`)
      - `min_box_conf`: float
      - `reason`: str
    """
    if not scene_info.get("is_real_photo", True):
        return {
            "decision": "AUTO_REJECT",
            "annotated_classes": [],
            "accepted_boxes": [],
            "min_box_conf": 0.0,
            "reason": "non_photo_rejected",
        }

    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    rejected_person_count = 0

    for b in verified_boxes:
        qwen_lbl = b.get("qwen_label")
        if qwen_lbl == "reject" or qwen_lbl is None:
            if int(b.get("class_id", -1)) in {0, 1}:
                rejected_person_count += 1
            continue
        cls_id = int(b["class_id"])
        qwen_conf = float(b.get("qwen_conf", 0.0))
        siglip_conf = float(b.get("siglip_conf", 0.0))
        siglip_distractor = float(b.get("siglip_distractor_prob", 0.0))
        prio = int(b.get("source_priority", 3))

        # Combine Qwen Set-of-Mark + SigLIP independent crop score + human-prior bonus
        prior_bonus = 0.08 if prio == 1 else 0.0
        consensus_conf = min(1.0, 0.60 * qwen_conf + 0.40 * siglip_conf + prior_bonus)
        if siglip_distractor >= 0.45:
            consensus_conf *= 0.55

        box_out = {
            "class_id": cls_id,
            "class_name": CLASS_NAMES[cls_id],
            "bbox_yolo": b["bbox_yolo"],
            "source": b.get("source", "unknown"),
            "source_priority": prio,
            "qwen_conf": round(qwen_conf, 4),
            "siglip_conf": round(siglip_conf, 4),
            "siglip_distractor_prob": round(siglip_distractor, 4),
            "consensus_conf": round(consensus_conf, 4),
        }

        if consensus_conf >= min_accept_conf and siglip_distractor < 0.45:
            accepted.append(box_out)
        elif consensus_conf >= min_quarantine_conf:
            quarantined.append(box_out)
        else:
            if cls_id in {0, 1}:
                rejected_person_count += 1

    # Hard negative: valid photo with zero accepted and zero quarantined objects
    if not accepted and not quarantined:
        if target_class_id == HARD_NEGATIVE_CLASS_ID or scene_info.get("exhaustive_17cls", False):
            if not scene_info.get("unlabeled_person_present", False) and rejected_person_count == 0:
                return {
                    "decision": "HARD_NEGATIVE",
                    "annotated_classes": list(ALL_CLASS_IDS),
                    "accepted_boxes": [],
                    "min_box_conf": 1.0,
                    "reason": "verified_zero_object_hard_negative",
                }
        return {
            "decision": "AUTO_REJECT",
            "annotated_classes": [],
            "accepted_boxes": [],
            "min_box_conf": 0.0,
            "reason": "no_verified_boxes",
        }

    # Any quarantined borderline boxes -> send to QUARANTINE_REVIEW (with all candidate boxes visible for audit)
    if quarantined:
        combined = accepted + quarantined
        min_cf = min(b["consensus_conf"] for b in combined)
        return {
            "decision": "QUARANTINE_REVIEW",
            "annotated_classes": sorted({b["class_id"] for b in combined}),
            "accepted_boxes": combined,
            "min_box_conf": round(min_cf, 4),
            "reason": f"borderline_boxes={len(quarantined)}",
        }

    min_cf = min(b["consensus_conf"] for b in accepted)
    has_missing_person = bool(scene_info.get("unlabeled_person_present", False)) or rejected_person_count > 0
    is_exhaustive = bool(scene_info.get("exhaustive_17cls", False)) and not has_missing_person

    if is_exhaustive:
        return {
            "decision": "AUTO_ACCEPT_EXHAUSTIVE",
            "annotated_classes": list(ALL_CLASS_IDS),
            "accepted_boxes": accepted,
            "min_box_conf": round(min_cf, 4),
            "reason": "dual_consensus_exhaustive_17cls",
        }

    # Partial verified subset -> safe for Train_V4_Real ONLY via DomainMaskedDetectionLoss!
    annotated_subset = sorted({b["class_id"] for b in accepted})
    # If people had ambiguous rejected instances, do NOT include 0/1 in annotated_classes unless fully resolved
    if has_missing_person:
        annotated_subset = [c for c in annotated_subset if c not in {0, 1}]
        accepted = [b for b in accepted if b["class_id"] not in {0, 1}]
        if not accepted:
            return {
                "decision": "QUARANTINE_REVIEW",
                "annotated_classes": [],
                "accepted_boxes": [],
                "min_box_conf": 0.0,
                "reason": "unresolved_person_ambiguity",
            }
    return {
        "decision": "AUTO_ACCEPT_PARTIAL",
        "annotated_classes": annotated_subset,
        "accepted_boxes": accepted,
        "min_box_conf": round(min(b["consensus_conf"] for b in accepted), 4),
        "reason": "dual_consensus_partial_masked",
    }


# ---------------------------------------------------------------------------
# Set-of-Mark Overlay & GPU Pipeline Implementation (Colab L4)
# ---------------------------------------------------------------------------

def render_set_of_mark_image(img_pil: Image.Image, proposals: list[dict[str, Any]]) -> Image.Image:
    """Draw numbered color-coded boxes [0], [1], ... onto a copy of `img_pil` for Qwen2.5-VL Set-of-Mark verification."""
    canvas = img_pil.copy().convert("RGB")
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    palette = [
        (255, 50, 50), (30, 144, 255), (0, 200, 83), (255, 179, 0),
        (171, 71, 188), (0, 188, 212), (255, 87, 34), (205, 220, 57),
    ]
    for idx, prop in enumerate(proposals):
        x1, y1, x2, y2 = yolo_to_xyxy(*prop["bbox_yolo"])
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        color = palette[idx % len(palette)]
        draw.rectangle([px1, py1, px2, py2], outline=color, width=max(2, int(min(w, h) / 260)))
        tag = f"[{idx}]"
        tx, ty = max(0, px1), max(0, py1 - 16)
        draw.rectangle([tx, ty, tx + 28, ty + 16], fill=color)
        draw.text((tx + 3, ty + 2), tag, fill=(255, 255, 255))
    return canvas


def _parse_qwen_json(raw_text: str) -> dict[str, Any]:
    """Robustly extract & normalize compact (`p/e/u/b`) or verbose JSON payload from Qwen2.5-VL output."""
    text = raw_text.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {"is_real_photo": True, "exhaustive_17cls": False, "unlabeled_person_present": False, "boxes": []}
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"is_real_photo": True, "exhaustive_17cls": False, "unlabeled_person_present": False, "boxes": []}

    is_photo = bool(raw.get("real_photo", raw.get("is_real_photo", raw.get("p", True))))
    is_exh = bool(raw.get("exhaustive", raw.get("exhaustive_17cls", raw.get("e", False))))
    unlbl_p = bool(raw.get("missing_person", raw.get("unlabeled_person_present", raw.get("u", False))))
    is_clin = bool(raw.get("is_clinical_or_facility", True))

    boxes_norm: list[dict[str, Any]] = []
    raw_boxes = raw.get("boxes") if "boxes" in raw else raw.get("b", [])
    if isinstance(raw_boxes, list):
        for item in raw_boxes:
            if isinstance(item, dict) and "id" in item:
                boxes_norm.append(
                    {
                        "id": int(item["id"]),
                        "label": str(item.get("label", "reject")),
                        "conf": float(item.get("conf", 0.0) or 0.0),
                    }
                )
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    bid = int(item[0])
                    blbl = str(item[1])
                    bconf = float(item[2]) if len(item) >= 3 else 0.85
                    boxes_norm.append({"id": bid, "label": blbl, "conf": bconf})
                except (ValueError, TypeError):
                    continue
    return {
        "is_real_photo": is_photo,
        "is_clinical_or_facility": is_clin,
        "exhaustive_17cls": is_exh,
        "unlabeled_person_present": unlbl_p,
        "boxes": boxes_norm,
    }


def _extract_feature_tensor(out: Any):
    """Extract raw feature tensor across transformers 4.x (Tensor) and 5.x (BaseModelOutputWithPooling)."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0]
    return out


def _map_gdino_label_to_class(label_str: str) -> int | None:
    low = label_str.strip().lower()
    # Check longer phrases first so "water dispenser" matches 8 before "dispenser" matches 5!
    for phrase in sorted(GDINO_PHRASE_TO_CLASS.keys(), key=len, reverse=True):
        if phrase in low:
            return GDINO_PHRASE_TO_CLASS[phrase]
    return None


def _run_stage2a_proposals(
    records: list[dict[str, Any]],
    proposals_path: Path,
    yolo_weights: str,
    gdino_model_id: str,
    yolo_imgsz: int = 960,
    gdino_box_thresh: float = 0.28,
    device: str = "cuda",
    max_new: int = 0,
) -> int:
    """Stage 2A: Extract 3-priority box proposals (OpenImages GT > YOLO26x > GroundingDINO) with JSONL resume."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from ultralytics import YOLO

    done_ids: set[str] = set()
    if proposals_path.exists():
        with proposals_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["candidate_id"])
                    except Exception:
                        pass

    todo = [r for r in records if r["candidate_id"] not in done_ids]
    remaining_before = len(todo)
    if max_new > 0:
        todo = todo[:max_new]
    print(f"[Stage 2A] Total={len(records)}, already_done={len(done_ids)}, remaining={remaining_before}, chunk={len(todo)}", flush=True)
    if not todo:
        return 0

    print(f"[Stage 2A] Loading YOLO26x ({yolo_weights}) & GroundingDINO ({gdino_model_id}) on {device} (FP16 autocast) ...")
    yolo_model = YOLO(yolo_weights)
    gdino_proc = AutoProcessor.from_pretrained(gdino_model_id)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model_id).to(device).eval()

    coco_classes = sorted(COCO_TO_HOSPITAL_PROPOSAL.keys())
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    t0 = time.time()

    with proposals_path.open("a", encoding="utf-8") as fout:
        for i, rec in enumerate(todo, start=1):
            img_p = Path(rec["path"])
            if not img_p.exists():
                continue
            try:
                with Image.open(img_p) as im:
                    img_rgb = ImageOps.exif_transpose(im).convert("RGB")
                w, h = img_rgb.size
            except Exception:
                continue

            # Priority 1: OpenImages native human boxes
            p1_boxes = rec.get("openimages_prior_boxes") or []

            # Priority 2: YOLO26x COCO tight boxes
            p2_boxes: list[dict[str, Any]] = []
            try:
                yres = yolo_model.predict(
                    img_rgb,
                    classes=coco_classes,
                    conf=0.25,
                    imgsz=yolo_imgsz,
                    verbose=False,
                    device=device,
                )[0]
                if yres.boxes is not None and len(yres.boxes) > 0:
                    xyxyn = yres.boxes.xyxyn.cpu().numpy()
                    clss = yres.boxes.cls.cpu().numpy().astype(int)
                    confs = yres.boxes.conf.cpu().numpy()
                    for bb, cc, cf in zip(xyxyn, clss, confs):
                        h_cls = COCO_TO_HOSPITAL_PROPOSAL.get(int(cc))
                        if h_cls is None:
                            continue
                        xc, yc, bw, bh = xyxy_to_yolo(bb[0], bb[1], bb[2], bb[3])
                        p2_boxes.append(
                            {
                                "class_id": h_cls,
                                "bbox_yolo": [xc, yc, bw, bh],
                                "source": f"yolo26x_coco_{int(cc)}",
                                "proposal_conf": float(cf),
                            }
                        )
            except Exception:
                pass

            # Priority 3: GroundingDINO non-COCO hospital equipment (FP16 autocast for 2.5x speedup on L4!)
            p3_boxes: list[dict[str, Any]] = []
            for prompt_txt in GDINO_PROMPT_GROUPS:
                try:
                    inputs = gdino_proc(images=img_rgb, text=prompt_txt, return_tensors="pt").to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        outputs = gdino_model(**inputs)
                    # Handle transformers API version differences cleanly
                    try:
                        results = gdino_proc.post_process_grounded_object_detection(
                            outputs,
                            inputs.input_ids,
                            threshold=gdino_box_thresh,
                            text_threshold=0.25,
                            target_sizes=[(h, w)],
                        )[0]
                    except TypeError:
                        results = gdino_proc.post_process_grounded_object_detection(
                            outputs,
                            inputs.input_ids,
                            box_threshold=gdino_box_thresh,
                            text_threshold=0.25,
                            target_sizes=[(h, w)],
                        )[0]
                    boxes_t = results.get("boxes", [])
                    scores_t = results.get("scores", [])
                    labels_t = results.get("text_labels", results.get("labels", []))
                    for bb, sc, lbl in zip(boxes_t, scores_t, labels_t):
                        h_cls = _map_gdino_label_to_class(str(lbl))
                        if h_cls is None:
                            continue
                        x1, y1, x2, y2 = [float(v) for v in bb.tolist()]
                        xc, yc, bw, bh = xyxy_to_yolo(x1 / w, y1 / h, x2 / w, y2 / h)
                        p3_boxes.append(
                            {
                                "class_id": h_cls,
                                "bbox_yolo": [xc, yc, bw, bh],
                                "source": "grounding_dino",
                                "proposal_conf": float(sc),
                            }
                        )
                except Exception:
                    continue

            merged = merge_three_priority_proposals(p1_boxes, p2_boxes, p3_boxes)
            out_rec = {
                **rec,
                "proposals": merged,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(todo):
                fout.flush()
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-3)
                print(
                    f"[Stage 2A] {i}/{len(todo)} ({rate:.1f} img/s) | last={rec['candidate_id']} proposals={len(merged)}",
                    flush=True,
                )

    del yolo_model, gdino_model, gdino_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return max(0, remaining_before - len(todo))


def _run_stage2b_dual_consensus(
    proposals_path: Path,
    results_path: Path,
    siglip_model_id: str,
    qwen_model_id: str,
    device: str = "cuda",
    hf_checkpoint_repo: str | None = None,
    max_new: int = 0,
    qwen_batch_size: int = 8,
) -> int:
    """Stage 2B: Independent SigLIP-SO400M crop scoring + Qwen2.5-VL-7B Set-of-Mark verification."""
    import torch
    from transformers import AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # Load all Stage 2A proposals
    all_props: list[dict[str, Any]] = []
    with proposals_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_props.append(json.loads(line))

    done_ids: set[str] = set()
    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["candidate_id"])
                    except Exception:
                        pass

    todo = [r for r in all_props if r["candidate_id"] not in done_ids]
    remaining_before = len(todo)
    if max_new > 0:
        todo = todo[:max_new]
    print(f"[Stage 2B] Total={len(all_props)}, already_done={len(done_ids)}, remaining={remaining_before}, chunk={len(todo)}", flush=True)
    if not todo:
        return 0

    # --- Substage 2B.1: SigLIP-SO400M batched independent crop scoring ---
    siglip_cache_path = proposals_path.with_name("stage2b_siglip_scores.jsonl")
    siglip_by_cid: dict[str, list[dict[str, Any]]] = {}
    if siglip_cache_path.exists():
        with siglip_cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    siglip_by_cid[row["candidate_id"]] = row["siglip_scores"]

    siglip_todo = [r for r in todo if r["candidate_id"] not in siglip_by_cid]
    if siglip_todo:
        print(f"[Stage 2B.1] Scoring crops with {siglip_model_id} for {len(siglip_todo)} images ...", flush=True)
        s_proc = AutoProcessor.from_pretrained(siglip_model_id)
        try:
            s_model = AutoModel.from_pretrained(siglip_model_id, dtype=torch.float16).to(device).eval()
        except TypeError:
            s_model = AutoModel.from_pretrained(siglip_model_id, torch_dtype=torch.float16).to(device).eval()

        all_texts = [SIGLIP_CLASS_PROMPTS[c] for c in range(NUM_CLASSES)] + SIGLIP_DISTRACTOR_PROMPTS
        text_inputs = s_proc(text=all_texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            text_feats = _extract_feature_tensor(s_model.get_text_features(**text_inputs)).float()
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            logit_scale = s_model.logit_scale.exp().float()
            logit_bias = s_model.logit_bias.float()

        t0 = time.time()
        with siglip_cache_path.open("a", encoding="utf-8") as sf:
            for idx, rec in enumerate(siglip_todo, start=1):
                props = rec.get("proposals") or []
                scores_out: list[dict[str, Any]] = []
                if props and Path(rec["path"]).exists():
                    with Image.open(rec["path"]) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = rgb.size
                    crops: list[Image.Image] = []
                    for p in props:
                        x1, y1, x2, y2 = yolo_to_xyxy(*p["bbox_yolo"])
                        pad_x, pad_y = (x2 - x1) * 0.08, (y2 - y1) * 0.08
                        px1 = max(0, int((x1 - pad_x) * w))
                        py1 = max(0, int((y1 - pad_y) * h))
                        px2 = min(w, max(px1 + 8, int((x2 + pad_x) * w)))
                        py2 = min(h, max(py1 + 8, int((y2 + pad_y) * h)))
                        crops.append(rgb.crop((px1, py1, px2, py2)))

                    # Batch crops through SigLIP vision tower
                    img_in = s_proc(images=crops, return_tensors="pt").to(device)
                    if "pixel_values" in img_in:
                        img_in["pixel_values"] = img_in["pixel_values"].to(torch.float16)
                    with torch.no_grad():
                        img_feats = _extract_feature_tensor(s_model.get_image_features(**img_in)).float()
                        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        logits = (img_feats @ text_feats.T) * logit_scale + logit_bias
                        probs = torch.sigmoid(logits).cpu().numpy()

                    for row_p in probs:
                        cls_probs = row_p[:NUM_CLASSES]
                        dist_prob = float(row_p[NUM_CLASSES:].max())
                        top_c = int(np.argmax(cls_probs))
                        scores_out.append(
                            {
                                "cls_probs": [round(float(v), 4) for v in cls_probs],
                                "top_cls": top_c,
                                "top_prob": round(float(cls_probs[top_c]), 4),
                                "distractor_prob": round(dist_prob, 4),
                            }
                        )

                siglip_by_cid[rec["candidate_id"]] = scores_out
                sf.write(json.dumps({"candidate_id": rec["candidate_id"], "siglip_scores": scores_out}) + "\n")
                if idx % 200 == 0 or idx == len(siglip_todo):
                    sf.flush()
                    rate = idx / max(time.time() - t0, 1e-3)
                    print(f"[Stage 2B.1:SigLIP] {idx}/{len(siglip_todo)} ({rate:.1f} img/s)", flush=True)

        del s_model, s_proc, text_feats
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Substage 2B.2: Batched Left-Padded Qwen2.5-VL-7B Set-of-Mark Global Verification ---
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 24.0
    )
    use_4bit = torch.cuda.is_available() and vram_gb < 20.0
    print(
        f"[Stage 2B.2] Loading {qwen_model_id} "
        f"({'4-bit NF4 + fp16 (T4/16GB mode)' if use_4bit else 'bfloat16'}, SDPA, batch={qwen_batch_size}) "
        f"on {device} (VRAM={vram_gb:.1f} GB) ...",
        flush=True,
    )
    q_proc = AutoProcessor.from_pretrained(qwen_model_id, min_pixels=192 * 28 * 28, max_pixels=320 * 28 * 28)
    if hasattr(q_proc, "tokenizer"):
        q_proc.tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
        "device_map": "auto",
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["dtype"] = torch.float16
    else:
        load_kwargs["dtype"] = torch.bfloat16

    try:
        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(qwen_model_id, **load_kwargs).eval()
    except TypeError:
        dtype_v = load_kwargs.pop("dtype", torch.bfloat16)
        load_kwargs["torch_dtype"] = dtype_v
        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(qwen_model_id, **load_kwargs).eval()

    def _infer_qwen_batch(batch_prompts: list[str], batch_imgs: list[Image.Image], max_toks: int = 180) -> list[dict[str, Any]]:
        try:
            inputs = q_proc(text=batch_prompts, images=batch_imgs, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                gen_ids = q_model.generate(**inputs, max_new_tokens=max_toks, do_sample=False)
            in_len = inputs.input_ids.shape[1]
            decoded = q_proc.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            return [_parse_qwen_json(raw_o) for raw_o in decoded]
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(batch_prompts) > 1:
                torch.cuda.empty_cache()
                out_list: list[dict[str, Any]] = []
                for tp, im in zip(batch_prompts, batch_imgs):
                    out_list.extend(_infer_qwen_batch([tp], [im], max_toks=max_toks))
                return out_list
            return [{"is_real_photo": True, "exhaustive_17cls": False, "boxes": [], "error": str(exc)} for _ in batch_prompts]

    t0 = time.time()
    decision_counts: Counter[str] = Counter()
    processed_count = 0
    bs = max(1, int(qwen_batch_size))

    with results_path.open("a", encoding="utf-8") as fout:
        for b_start in range(0, len(todo), bs):
            chunk_recs = todo[b_start : b_start + bs]
            valid_recs: list[dict[str, Any]] = []
            batch_prompts: list[str] = []
            batch_imgs: list[Image.Image] = []

            for rec in chunk_recs:
                if not Path(rec["path"]).exists():
                    continue
                props = rec.get("proposals") or []
                with Image.open(rec["path"]) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    if max(rgb.size) > 560:
                        scale = 560.0 / float(max(rgb.size))
                        rgb = rgb.resize((max(32, int(rgb.width * scale)), max(32, int(rgb.height * scale))), Image.Resampling.LANCZOS)
                som_img = render_set_of_mark_image(rgb, props) if props else rgb
                hint = ", ".join(f"[{j}]:{CLASS_NAMES[p['class_id']]}" for j, p in enumerate(props))
                user_prompt = (
                    f"Classify numbered boxes: {hint}"
                    if hint
                    else "No boxes proposed. Is this a real camera photograph with zero hospital objects? Reply JSON with real_photo, exhaustive, missing_person, b:[]."
                )
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": QWEN_SOM_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image", "image": som_img}, {"type": "text", "text": user_prompt}]},
                ]
                text_prompt = q_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                valid_recs.append(rec)
                batch_prompts.append(text_prompt)
                batch_imgs.append(som_img)

            if not valid_recs:
                continue

            max_props_in_batch = max(len(r.get("proposals") or []) for r in valid_recs)
            max_toks = 48 if max_props_in_batch == 0 else min(220, 48 + max_props_in_batch * 11)
            parsed_batch = _infer_qwen_batch(batch_prompts, batch_imgs, max_toks=max_toks)

            for rec, parsed in zip(valid_recs, parsed_batch):
                cid = rec["candidate_id"]
                props = rec.get("proposals") or []
                s_scores = siglip_by_cid.get(cid, [])

                q_by_id = {int(b["id"]): b for b in parsed.get("boxes", []) if isinstance(b, dict) and "id" in b}
                verified_boxes: list[dict[str, Any]] = []
                for j, prop in enumerate(props):
                    qb = q_by_id.get(j, {})
                    q_lbl = str(qb.get("label", "reject")).strip().lower()
                    q_conf = float(qb.get("conf", 0.0) or 0.0)
                    if q_lbl not in CLASS_TO_ID:
                        verified_boxes.append({**prop, "qwen_label": "reject", "qwen_conf": 0.0})
                        continue
                    assigned_cls = CLASS_TO_ID[q_lbl]
                    sc = s_scores[j] if j < len(s_scores) else {}
                    cls_probs = sc.get("cls_probs") or [0.0] * NUM_CLASSES
                    sig_conf = float(cls_probs[assigned_cls]) if assigned_cls < len(cls_probs) else 0.0
                    max_p = max(cls_probs) if cls_probs else 1e-6
                    rel_conf = (sig_conf / max(max_p, 1e-6)) if max_p > 0.05 else sig_conf
                    blended_siglip = min(1.0, 0.5 * sig_conf + 0.5 * rel_conf)
                    verified_boxes.append(
                        {
                            **prop,
                            "class_id": assigned_cls,
                            "qwen_label": q_lbl,
                            "qwen_conf": q_conf,
                            "siglip_conf": blended_siglip,
                            "siglip_distractor_prob": float(sc.get("distractor_prob", 0.0)),
                        }
                    )

                routing = classify_consensus_decision_17cls(
                    scene_info=parsed,
                    verified_boxes=verified_boxes,
                    target_class_id=int(rec.get("target_class_id", -1)),
                )
                decision_counts[routing["decision"]] += 1

                out_record = {
                    "candidate_id": cid,
                    "source": rec.get("source", "unknown"),
                    "target_class_id": int(rec.get("target_class_id", -1)),
                    "path": rec["path"],
                    "width": rec.get("width", 0),
                    "height": rec.get("height", 0),
                    "sha256": rec.get("sha256", ""),
                    "dhash64": rec.get("dhash64", ""),
                    "decision": routing["decision"],
                    "annotated_classes": routing["annotated_classes"],
                    "boxes": routing["accepted_boxes"],
                    "min_box_conf": routing["min_box_conf"],
                    "reason": routing["reason"],
                    "scene_info": {
                        "is_real_photo": bool(parsed.get("is_real_photo", True)),
                        "is_clinical_or_facility": bool(parsed.get("is_clinical_or_facility", True)),
                        "exhaustive_17cls": bool(parsed.get("exhaustive_17cls", False)),
                        "unlabeled_person_present": bool(parsed.get("unlabeled_person_present", False)),
                    },
                }
                fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                processed_count += 1
                if processed_count % 80 == 0 or processed_count == len(todo):
                    fout.flush()
                    rate = processed_count / max(time.time() - t0, 1e-3)
                    print(
                        f"[Stage 2B.2:Qwen] {processed_count}/{len(todo)} ({rate:.2f} img/s) | counts={dict(decision_counts)}",
                        flush=True,
                    )
                if hf_checkpoint_repo and (processed_count % 500 == 0 or processed_count == len(todo)):
                    try:
                        from huggingface_hub import HfApi
                        tok = (os.environ.get("HF_TOKEN") or "").strip() or None
                        if tok:
                            api = HfApi(token=tok)
                            api.create_repo(repo_id=hf_checkpoint_repo, repo_type="dataset", private=True, exist_ok=True)
                            api.upload_file(
                                path_or_fileobj=str(results_path),
                                path_in_repo="staging_checkpoints/autolabel_results.jsonl",
                                repo_id=hf_checkpoint_repo,
                                repo_type="dataset",
                                commit_message=f"Checkpoint autolabel_results.jsonl ({processed_count}/{len(todo)})",
                            )
                            print(f"  [HF Checkpoint] Mirrored autolabel_results.jsonl ({processed_count}/{len(todo)})", flush=True)
                    except Exception as exc:
                        print(f"  [HF Checkpoint] Warning: {exc}", flush=True)

    del q_model, q_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return max(0, remaining_before - len(todo))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 High-IoU + Dual-Consensus Auto-Labeler for Dataset v4_gold.")
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=REPO_ROOT / "data" / "v4_staging_by_class" / "manifests" / "hygiene_passed_manifest.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "v4_staging_by_class" / "manifests",
    )
    parser.add_argument("--stage", choices=["proposals", "verify", "all"], default="all")
    parser.add_argument("--yolo-weights", default="yolo26x.pt")
    parser.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--siglip-model", default="google/siglip-so400m-patch14-384")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--yolo-imgsz", type=int, default=960)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on images processed (0 = all)")
    parser.add_argument("--max-new", type=int, default=0, help="Process at most N new unprocessed images per call (for chunked Colab resume)")
    parser.add_argument("--qwen-batch-size", type=int, default=8, help="Batch size for left-padded Qwen2.5-VL inference on GPU")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hf-checkpoint-repo", default=None, help="Optional private HF dataset repo for periodic JSONL checkpoints")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    proposals_path = args.out_dir / "stage2a_proposals.jsonl"
    results_path = args.out_dir / "autolabel_results.jsonl"

    records: list[dict[str, Any]] = []
    with args.input_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if args.limit > 0:
        records = records[: args.limit]

    if args.stage in {"proposals", "all"}:
        _run_stage2a_proposals(
            records=records,
            proposals_path=proposals_path,
            yolo_weights=args.yolo_weights,
            gdino_model_id=args.gdino_model,
            yolo_imgsz=args.yolo_imgsz,
            device=args.device,
            max_new=args.max_new,
        )
    if args.stage in {"verify", "all"}:
        _run_stage2b_dual_consensus(
            proposals_path=proposals_path,
            results_path=results_path,
            siglip_model_id=args.siglip_model,
            qwen_model_id=args.qwen_model,
            device=args.device,
            hf_checkpoint_repo=args.hf_checkpoint_repo,
            max_new=args.max_new,
            qwen_batch_size=args.qwen_batch_size,
        )


if __name__ == "__main__":
    main()
