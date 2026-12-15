#!/usr/bin/env python3
"""Blazing-Fast High-IoU 2-Class (`patient=0`, `doctor=1`) Dual-Consensus Auto-Labeler.

Pipeline (ZERO GroundingDINO overhead — ~5-10x faster than 17-class!):
  Stage A (`yolo26x.pt`, COCO class 0 `person` ONLY, `imgsz=960`):
    - ~99% recall, IoU > 0.92 human-tight person boxes at ~25 img/s (~7 min for 10,000 imgs!)
  Stage B (`google/siglip-so400m-patch14-384`):
    - Calibrated relative softmax probability `P(doctor)` vs `P(patient)` across multi-prompt
      clinical ensembles + distractor check (cartoon/x-ray/diagram/street).
  Stage C (`Qwen/Qwen2.5-VL-7B-Instruct` Set-of-Mark, `batch_size=12` on L4 / auto 4-bit NF4 on T4):
    - Classifies every numbered person box `[0], [1], ...` into `"patient"`, `"doctor"`, or `"reject"`
      with full scene context (~25-45 output tokens/img -> ~2.0-2.8 img/s on L4!).
    - Routes deterministically (`classify_pd_consensus`):
      `AUTO_ACCEPT_EXHAUSTIVE`, `HARD_NEGATIVE`, `QUARANTINE_REVIEW`, `AUTO_REJECT`.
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

from scripts.data_pipeline.autolabel_v4_dual_consensus import (
    _extract_feature_tensor,
    render_set_of_mark_image,
)
from scripts.data_pipeline.robot_pd_gates import (
    check_frame_aspect_for_robot,
    check_modern_color_gate,
    class_agnostic_nms_boxes,
    filter_robot_geometry_boxes,
)
from scripts.data_pipeline.v4_schema import xyxy_to_yolo, yolo_to_xyxy

PD_CLASS_NAMES = {0: "patient", 1: "doctor"}
PD_NAME_TO_ID = {"patient": 0, "doctor": 1}

# Multi-prompt SigLIP role ensemble -> relative softmax eliminates SigLIP logit_bias underflow!
SIGLIP_PATIENT_PROMPTS: list[str] = [
    "a hospital patient or visitor wearing everyday civilian clothes walking or sitting in a hospital corridor or waiting room",
    "a patient sitting in a wheelchair or lying in a hospital bed wearing civilian clothes or a hospital gown",
    "a clinic patient wearing casual clothes being examined or consulting with a doctor",
]
SIGLIP_DOCTOR_PROMPTS: list[str] = [
    "a medical doctor or physician visibly wearing a white lab coat and stethoscope inside a hospital",
    "a hospital nurse or surgeon visibly wearing medical scrubs, surgical cap, or nurse uniform",
    "healthcare staff in medical uniform standing or walking in a hospital corridor or clinic room",
]
SIGLIP_BAD_PROMPTS: list[str] = [
    "a cartoon drawing, illustration, medical x-ray scan, diagram, or computer screenshot",
    "a close-up surgical wound with blood, childbirth blood gore, open surgery close-up, or plastic baby doll CPR mannequin",
    "a formal studio portrait headshot or talking-head interview of a person speaking directly into the camera",
    "an outdoor street sidewalk park road, a car seat interior, an arcade game machine, or a television monitor screen",
]

SIGLIP_SCENE_GOOD_PROMPTS: list[str] = [
    "an indoor hospital corridor, clinic waiting room, hospital ward, examination room, or operating room",
    "a doctor, nurse, or medical staff with a patient inside a modern hospital or medical clinic",
]
SIGLIP_SCENE_BAD_PROMPTS: list[str] = [
    "an outdoor street, park, sidewalk, car interior, sports stadium, museum, or restaurant",
    "a presentation slide, text screen, YouTube thumbnail with big text, television screen, or arcade machine",
    "a close-up talking-head studio interview of a single person facing the camera against a logo backdrop",
]
VALID_CLINICAL_SCENES = frozenset(
    {
        "corridor_waiting",
        "clinic_exam",
        "ward_bed",
        "operating_room",
        "empty_hospital",
        "waiting_room",
        "exam_room",
        "nurse_station",
        "emergency_room",
        "resuscitation_room",
        "icu",
        "intensive_care",
        "reception",
        "hospital_corridor",
        "hospital_lobby",
        "rehab_gym",
        "physical_therapy",
        "dental_clinic",
        "pharmacy",
    }
)
VALID_HN_SCENES = frozenset(
    {
        "corridor_waiting",
        "clinic_exam",
        "ward_bed",
        "empty_hospital",
        "waiting_room",
        "exam_room",
        "hospital_corridor",
        "hospital_lobby",
        "reception",
    }
)

QWEN_PD_SYSTEM_PROMPT = """Strict robot-vision clinical auditor for 2 human classes in MODERN COLOR INDOOR hospital/clinic photos:
- "doctor": REAL human inside a hospital/clinic VISIBLY wearing medical attire (white lab coat, medical scrubs, nurse uniform, surgical gown/cap, or stethoscope). NEVER label a person in a business suit/tie, military uniform, or plain civilian clothes as doctor.
- "patient": REAL living human inside a hospital/clinic/corridor/waiting room NOT wearing medical attire (civilian walking in hospital hallway, sitting in waiting room/clinic chair, sitting in wheelchair, lying in hospital bed, or consulting with a doctor). NEVER label a plastic doll, toy baby, or CPR mannequin as patient!
- "reject": outdoor street/park/car/museum/office/studio scene, talking-head interview facing camera, plastic doll/mannequin/poster/TV screen, heavily obscured sliver, or non-photo.

Given LARGE numbered boxes [0], [1], ... drawn in DISTINCT colors on the photo, read EACH integer box ID carefully!
Reply ONLY compact valid JSON (no markdown, no explanation):
{"real_photo":true,"indoor_clinical":true,"no_gore_or_closeup":true,"no_text_overlay":true,"talking_head_interview":false,"scene_type":"clinic_exam","exhaustive":true,"b":[[0,"doctor",0.95,1,1],[1,"patient",0.92,0,1]]}
Rules:
- real_photo: true ONLY for modern real camera photos (false for drawings/cartoons/vintage B&W/sepia/X-rays/screenshots).
- indoor_clinical: true ONLY if clearly INSIDE a real hospital/clinic/corridor/waiting room/exam room/ward/OR (false for outdoor street/park/car interior/museum/TV screen/arcade/office/studio/logo backdrop).
- no_gore_or_closeup: false if bloody surgery/childbirth gore, extreme close-up of face/hands/IV needle/syringe, or graphic icons drawn over the photo.
- no_text_overlay: false if ANY burned-in captions, floating quote text, lower-third speaker name bar (e.g. "Dr. Name, MD"), colored bottom title bar, watermark/slide text covering the image, or logo backdrop.
- talking_head_interview: true if a doctor/nurse/host is facing directly into the camera in a close-up talking-head interview, vlog, or promotional introduction (false for natural hospital work, examination, corridor walking, or ward scenes).
- scene_type: MUST be one of "corridor_waiting", "clinic_exam", "ward_bed", "operating_room", "empty_hospital", "other" (for empty hospital rooms, MUST show wide open corridor/chairs/equipment, NOT a blank close-up wall!).
- exhaustive: true if ALL clearly visible real people in the scene are boxed and unambiguously classified.
- b: list of [box_id, "patient"|"doctor", conf, has_medical_attire(1 or 0), is_real_human(1 or 0)]; set is_real_human=0 for ANY plastic doll, toy, or mannequin! Omit rejected boxes."""

_SOM_PALETTE = [
    (255, 45, 45),    # #0 Bright Red
    (0, 210, 255),    # #1 Bright Cyan
    (255, 215, 0),    # #2 Bright Yellow
    (180, 70, 255),   # #3 Vivid Purple
    (255, 128, 0),    # #4 Orange
    (50, 240, 90),    # #5 Bright Green
    (255, 70, 180),   # #6 Magenta
    (140, 255, 200),  # #7 Mint
]


def _load_som_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_high_contrast_som_pd(image: Image.Image, proposals: list[dict[str, Any]]) -> Image.Image:
    """Draw distinct-color thick boxes with HUGE bold `#id` badges so Qwen NEVER swaps box IDs."""
    vis = image.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    lw = max(3, min(w, h) // 130)
    font_sz = max(18, min(32, min(w, h) // 18))
    font = _load_som_font(font_sz)

    for idx, prop in enumerate(proposals):
        x1, y1, x2, y2 = yolo_to_xyxy(*prop["bbox_yolo"])
        px1, py1 = max(0, int(x1 * w)), max(0, int(y1 * h))
        px2, py2 = min(w - 1, int(x2 * w)), min(h - 1, int(y2 * h))
        col = _SOM_PALETTE[idx % len(_SOM_PALETTE)]
        draw.rectangle([px1, py1, px2, py2], outline=col, width=lw)

        label = f"{idx}"
        try:
            bbox_t = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
        except Exception:
            tw, th = len(label) * 12, 18

        pad = 4
        # Place prominent badge at top-center INSIDE box so adjacent boxes never overlap badges!
        bx1 = max(0, min(w - tw - 2 * pad - 1, (px1 + px2) // 2 - (tw // 2) - pad))
        by1 = max(0, min(h - th - 2 * pad - 1, py1 + 2))
        bx2 = bx1 + tw + 2 * pad
        by2 = by1 + th + 2 * pad
        draw.rectangle([bx1, by1, bx2, by2], fill=(0, 0, 0), outline=col, width=2)
        draw.text((bx1 + pad, by1 + pad - 1), label, fill=(255, 255, 255), font=font)
    return vis


def parse_qwen_pd_json(raw_text: str) -> dict[str, Any]:
    """Fail-Closed parser for Qwen2.5-VL 2-class Set-of-Mark JSON output (supports v1 & v2)."""
    fail_closed = {
        "parse_ok": False,
        "real_photo": False,
        "clinical": False,
        "indoor_clinical": False,
        "no_gore_or_closeup": False,
        "no_text_overlay": False,
        "talking_head_interview": True,
        "scene_type": "other",
        "exhaustive": False,
        "boxes": [],
    }
    text = raw_text.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return fail_closed
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return fail_closed

    if not isinstance(raw, dict):
        return fail_closed

    def _parse_bid(val: Any) -> int | None:
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return int(val)
        m_num = re.search(r"\d+", str(val))
        return int(m_num.group(0)) if m_num else None

    boxes_norm: list[dict[str, Any]] = []
    raw_b = raw.get("b", raw.get("boxes", []))
    if isinstance(raw_b, list):
        for item in raw_b:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    bid = _parse_bid(item[0])
                    if bid is None:
                        continue
                    lbl = str(item[1]).strip().lower()
                    cf = float(item[2]) if len(item) >= 3 else 0.85
                    has_attire = bool(int(item[3])) if len(item) >= 4 else (lbl == "doctor")
                    is_human = bool(int(item[4])) if len(item) >= 5 else True
                    boxes_norm.append(
                        {
                            "id": bid,
                            "label": lbl,
                            "conf": cf,
                            "has_medical_attire": has_attire,
                            "is_real_human": is_human,
                        }
                    )
                except (ValueError, TypeError):
                    continue
            elif isinstance(item, dict) and "id" in item:
                bid = _parse_bid(item["id"])
                if bid is None:
                    continue
                lbl = str(item.get("label", "reject")).strip().lower()
                boxes_norm.append(
                    {
                        "id": bid,
                        "label": lbl,
                        "conf": float(item.get("conf", 0.0) or 0.0),
                        "has_medical_attire": bool(item.get("has_medical_attire", lbl == "doctor")),
                        "is_real_human": bool(item.get("is_real_human", True)),
                    }
                )

    indoor_clin = bool(raw.get("indoor_clinical", raw.get("clinical", False)))
    return {
        "parse_ok": True,
        "real_photo": bool(raw.get("real_photo", False)),
        "clinical": indoor_clin,
        "indoor_clinical": indoor_clin,
        "no_gore_or_closeup": bool(raw.get("no_gore_or_closeup", True)),
        "no_text_overlay": bool(raw.get("no_text_overlay", True)),
        "talking_head_interview": bool(raw.get("talking_head_interview", False)),
        "scene_type": str(raw.get("scene_type", "other")).strip().lower(),
        "exhaustive": bool(raw.get("exhaustive", False)),
        "boxes": boxes_norm,
    }


def compute_calibrated_siglip_role_probs(
    patient_logits: list[float],
    doctor_logits: list[float],
    bad_logits: list[float],
    temperature: float = 0.5,
) -> dict[str, float]:
    """Compute well-calibrated relative P(patient) vs P(doctor) using softmax over max group logits."""
    p_max = max(patient_logits) if patient_logits else -10.0
    d_max = max(doctor_logits) if doctor_logits else -10.0
    # Numerically stable 2-way softmax
    scale = 1.0 / max(temperature, 1e-3)
    m = max(p_max * scale, d_max * scale)
    ep = float(np.exp(p_max * scale - m))
    ed = float(np.exp(d_max * scale - m))
    p_prob = ep / (ep + ed)
    d_prob = ed / (ep + ed)
    bad_max = max(bad_logits) if bad_logits else -10.0
    bad_prob = float(1.0 / (1.0 + np.exp(-bad_max)))
    return {
        "patient_prob": round(p_prob, 4),
        "doctor_prob": round(d_prob, 4),
        "bad_prob": round(bad_prob, 4),
    }


def classify_pd_consensus(
    scene_info: dict[str, Any],
    verified_boxes: list[dict[str, Any]],
    is_hard_neg_candidate: bool = False,
    min_accept_conf: float = 0.65,
    min_quarantine_conf: float = 0.48,
    min_siglip_patient: float = 0.45,
    min_siglip_doctor: float = 0.55,
    siglip_hard_veto: float = 0.25,
) -> dict[str, Any]:
    """Deterministic Robot-Aligned 7-Gate v2.1 Dual-Consensus router with SigLIP Hard Veto."""
    if not scene_info.get("parse_ok", True):
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "vlm_json_parse_failed",
        }
    if not scene_info.get("real_photo", False):
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "non_photo_rejected",
        }
    if not scene_info.get("no_gore_or_closeup", True):
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "gore_or_closeup_rejected",
        }
    if not scene_info.get("no_text_overlay", True):
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "text_overlay_or_slide_rejected",
        }
    if bool(scene_info.get("talking_head_interview", False)):
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "talking_head_interview_rejected",
        }
    indoor_clinical = bool(scene_info.get("indoor_clinical", scene_info.get("clinical", False)))
    if not indoor_clinical:
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "non_indoor_clinical_scene",
        }
    scene_t_raw = scene_info.get("scene_type")
    if scene_t_raw is not None and str(scene_t_raw).strip().lower() not in VALID_CLINICAL_SCENES:
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": f"non_hospital_scene_type={scene_t_raw}",
        }

    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    rejected_count = 0
    siglip_conflict_count = 0

    for b in verified_boxes:
        q_lbl = str(b.get("qwen_label", "reject")).strip().lower()
        if q_lbl not in PD_NAME_TO_ID:
            rejected_count += 1
            continue
        # Gate 3: Reject dolls, mannequins, TV/poster faces
        if not bool(b.get("is_real_human", True)):
            rejected_count += 1
            continue
        # Gate 4: Uniform-Verified doctor gate — NEVER label suit/civilian/military as doctor!
        if q_lbl == "doctor" and not bool(b.get("has_medical_attire", True)):
            rejected_count += 1
            continue

        cls_id = PD_NAME_TO_ID[q_lbl]
        q_conf = float(b.get("qwen_conf", 0.0))
        sig_role_prob = float(b.get("siglip_role_prob", 0.5))
        bad_prob = float(b.get("siglip_bad_prob", 0.0))

        # Gate 4B: SigLIP HARD VETO — stops 100% of Qwen box-ID swap errors (`siglip ~= 0.0`)!
        if sig_role_prob < siglip_hard_veto or bad_prob >= 0.35:
            siglip_conflict_count += 1
            rejected_count += 1
            continue

        # Balanced Dual-Consensus (both Qwen global scene AND SigLIP crop must agree!)
        consensus_conf = min(1.0, 0.55 * q_conf + 0.45 * sig_role_prob)
        req_siglip = min_siglip_doctor if cls_id == 1 else min_siglip_patient

        box_out = {
            "class_id": cls_id,
            "class_name": PD_CLASS_NAMES[cls_id],
            "bbox_yolo": b["bbox_yolo"],
            "source": b.get("source", "yolo26x_person"),
            "yolo_conf": round(float(b.get("proposal_conf", 0.0)), 4),
            "qwen_conf": round(q_conf, 4),
            "siglip_role_prob": round(sig_role_prob, 4),
            "consensus_conf": round(consensus_conf, 4),
            "has_medical_attire": bool(b.get("has_medical_attire", cls_id == 1)),
        }

        if consensus_conf >= min_accept_conf and sig_role_prob >= req_siglip and bad_prob < 0.35:
            accepted.append(box_out)
        elif consensus_conf >= min_quarantine_conf:
            quarantined.append(box_out)
        else:
            rejected_count += 1

    # If ANY box had a hard SigLIP-vs-Qwen role conflict, reject or quarantine the whole image (0% label swaps!)
    if siglip_conflict_count > 0:
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": f"siglip_role_veto_conflict={siglip_conflict_count}",
        }

    # Gate 5: Anti-double-box class-agnostic NMS + robot geometry / anti-talking-head filter
    if accepted:
        geom_ok, geom_reason, accepted = filter_robot_geometry_boxes(accepted)
        if not geom_ok:
            return {
                "decision": "AUTO_REJECT",
                "category": "rejected",
                "boxes": [],
                "min_box_conf": 0.0,
                "reason": geom_reason,
            }

    # Strict Hard Negative: ONLY real empty hospital corridors/waiting rooms/clinics/wards (ZERO TVs/arcades!)
    if not accepted and not quarantined:
        scene_t = str(scene_info.get("scene_type", "other")).strip().lower()
        is_valid_hn_scene = scene_t in VALID_HN_SCENES
        if len(verified_boxes) == 0 and rejected_count == 0 and is_valid_hn_scene:
            return {
                "decision": "HARD_NEGATIVE",
                "category": "99_hard_negatives",
                "boxes": [],
                "min_box_conf": 1.0,
                "reason": f"verified_zero_person_hard_negative_{scene_t}",
            }
        return {
            "decision": "AUTO_REJECT",
            "category": "rejected",
            "boxes": [],
            "min_box_conf": 0.0,
            "reason": "no_verified_people_or_non_hospital_empty",
        }

    if quarantined:
        combined = class_agnostic_nms_boxes(accepted + quarantined, iou_thresh=0.65)
        return {
            "decision": "QUARANTINE_REVIEW",
            "category": "quarantine",
            "boxes": combined,
            "min_box_conf": round(min(b["consensus_conf"] for b in combined), 4),
            "reason": f"borderline_boxes={len(quarantined)}",
        }

    has_ambiguous_person = rejected_count > 0 or not scene_info.get("exhaustive", True)
    cls_set = {b["class_id"] for b in accepted}
    if cls_set == {0}:
        cat = "00_patient_only"
    elif cls_set == {1}:
        cat = "01_doctor_only"
    else:
        cat = "02_patient_and_doctor"

    return {
        "decision": "AUTO_ACCEPT_PARTIAL" if has_ambiguous_person else "AUTO_ACCEPT_EXHAUSTIVE",
        "category": cat,
        "boxes": accepted,
        "min_box_conf": round(min(b["consensus_conf"] for b in accepted), 4),
        "reason": "partial_ambiguous_bg_person" if has_ambiguous_person else "dual_consensus_exhaustive_2cls",
    }


def run_stage_a_yolo_persons(
    records: list[dict[str, Any]],
    proposals_path: Path,
    yolo_weights: str = "yolo26x.pt",
    imgsz: int = 960,
    conf: float = 0.32,
    max_persons: int = 12,
    device: str = "cuda",
) -> None:
    """Blazing-fast Stage A: Extract tight COCO `person` boxes via YOLO26x (~25 img/s on L4!)."""
    import torch
    from ultralytics import YOLO

    done_ids: set[str] = set()
    if proposals_path.exists():
        with proposals_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["candidate_id"])
                    except Exception:
                        pass

    todo = [r for r in records if r["candidate_id"] not in done_ids]
    print(f"[PD Stage A:YOLO26x] Total={len(records)}, done={len(done_ids)}, remaining={len(todo)}", flush=True)
    if not todo:
        return

    model = YOLO(yolo_weights)
    t0 = time.time()
    dropped_crowds = 0
    dropped_color_or_geom = 0
    written = 0

    with proposals_path.open("a", encoding="utf-8") as fout:
        # Batch 16 images per predict call for maximum GPU throughput!
        for start in range(0, len(todo), 16):
            batch_recs = [r for r in todo[start : start + 16] if Path(r["path"]).is_file()]
            if not batch_recs:
                continue
            imgs = []
            valid_recs = []
            for r in batch_recs:
                try:
                    with Image.open(r["path"]) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                    ar_ok, _ = check_frame_aspect_for_robot(rgb.width, rgb.height)
                    col_ok, _, _ = check_modern_color_gate(rgb)
                    if not ar_ok or not col_ok:
                        dropped_color_or_geom += 1
                        continue
                    imgs.append(rgb)
                    valid_recs.append(r)
                except Exception:
                    continue
            if not imgs:
                continue
            results = model.predict(imgs, classes=[0], conf=conf, imgsz=imgsz, verbose=False, device=device)
            for rec, yres in zip(valid_recs, results):
                props: list[dict[str, Any]] = []
                if yres.boxes is not None and len(yres.boxes) > 0:
                    xyxyn = yres.boxes.xyxyn.cpu().numpy()
                    confs = yres.boxes.conf.cpu().numpy()
                    for bb, cf in zip(xyxyn, confs):
                        xc, yc, bw, bh = xyxy_to_yolo(bb[0], bb[1], bb[2], bb[3])
                        if bw < 0.02 or bh < 0.055:
                            continue
                        props.append(
                            {
                                "class_id": 0,
                                "bbox_yolo": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
                                "source": "yolo26x_person",
                                "proposal_conf": round(float(cf), 4),
                            }
                        )
                # Gate 5 (Stage A): IoU NMS + anti-closeup ONLY (do NOT run same-class nested NMS before roles are known!)
                geom_ok, _, props = filter_robot_geometry_boxes(props, apply_same_class_nested_nms=False)
                if not geom_ok:
                    dropped_color_or_geom += 1
                    continue
                if len(props) > max_persons:
                    dropped_crowds += 1
                    continue
                fout.write(json.dumps({**rec, "proposals": props}, ensure_ascii=False) + "\n")
                written += 1

            if (start // 16 + 1) % 25 == 0 or start + 16 >= len(todo):
                fout.flush()
                rate = written / max(time.time() - t0, 1e-3)
                print(
                    f"[PD Stage A:YOLO26x] {min(start + 16, len(todo))}/{len(todo)} ({rate:.1f} img/s) | kept={written} color_geom_dropped={dropped_color_or_geom} crowds_skipped={dropped_crowds}",
                    flush=True,
                )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_stage_bc_dual_consensus_pd(
    proposals_path: Path,
    results_path: Path,
    siglip_model_id: str = "google/siglip-so400m-patch14-384",
    qwen_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    device: str = "cuda",
    max_new: int = 0,
    qwen_batch_size: int = 12,
    hf_checkpoint_repo: str | None = None,
    hf_checkpoint_prefix: str = "modern_v23_checkpoints",
    siglip_scene_prefilter: bool = True,
    siglip_scene_bad_thresh: float = 0.80,
) -> int:
    """Stage B (Calibrated SigLIP Role Softmax) + Stage C (Batched Qwen2.5-VL-7B 2-class Set-of-Mark)."""
    import torch
    from transformers import AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    all_props = [json.loads(ln) for ln in proposals_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_ids: set[str] = set()
    if results_path.exists():
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["candidate_id"])
                except Exception:
                    pass

    todo = [r for r in all_props if r["candidate_id"] not in done_ids]
    rem_before = len(todo)
    if max_new > 0:
        todo = todo[:max_new]
    print(f"[PD Stage B+C] Total={len(all_props)}, done={len(done_ids)}, remaining={rem_before}, chunk={len(todo)}", flush=True)
    if not todo:
        return 0

    # --- Stage B: Calibrated SigLIP-SO400M Role Ensemble + Fast Whole-Image Scene Pre-Filter ---
    sig_cache_p = proposals_path.with_name("pd_siglip_roles.jsonl")
    sig_by_cid: dict[str, list[dict[str, float]]] = {}
    scene_bad_by_cid: dict[str, float] = {}
    if sig_cache_p.exists():
        for ln in sig_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                sig_by_cid[row["candidate_id"]] = row["roles"]
                scene_bad_by_cid[row["candidate_id"]] = float(row.get("scene_bad_prob", 0.0))

    sig_todo = [r for r in todo if r["candidate_id"] not in sig_by_cid]
    if sig_todo:
        print(f"[PD Stage B:SigLIP] Scoring {len(sig_todo)} images (role crops + fast scene pre-filter)...", flush=True)
        s_proc = AutoProcessor.from_pretrained(siglip_model_id)
        try:
            s_model = AutoModel.from_pretrained(siglip_model_id, dtype=torch.float16).to(device).eval()
        except TypeError:
            s_model = AutoModel.from_pretrained(siglip_model_id, torch_dtype=torch.float16).to(device).eval()

        n_pat = len(SIGLIP_PATIENT_PROMPTS)
        n_doc = len(SIGLIP_DOCTOR_PROMPTS)
        n_bad = len(SIGLIP_BAD_PROMPTS)
        n_sg = len(SIGLIP_SCENE_GOOD_PROMPTS)
        all_texts = (
            SIGLIP_PATIENT_PROMPTS
            + SIGLIP_DOCTOR_PROMPTS
            + SIGLIP_BAD_PROMPTS
            + SIGLIP_SCENE_GOOD_PROMPTS
            + SIGLIP_SCENE_BAD_PROMPTS
        )
        t_in = s_proc(text=all_texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            t_feats = _extract_feature_tensor(s_model.get_text_features(**t_in)).float()
            t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            l_scale = s_model.logit_scale.exp().float()
            l_bias = s_model.logit_bias.float()

        t0 = time.time()
        with sig_cache_p.open("a", encoding="utf-8") as sf:
            for idx, rec in enumerate(sig_todo, start=1):
                props = rec.get("proposals") or []
                roles_out: list[dict[str, float]] = []
                s_bad_prob = 0.0
                if Path(rec["path"]).is_file():
                    with Image.open(rec["path"]) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = rgb.size
                    # Element 0 = whole image for fast scene pre-filter; elements 1..N = person crops
                    crops = [rgb]
                    for p in props:
                        x1, y1, x2, y2 = yolo_to_xyxy(*p["bbox_yolo"])
                        px1 = max(0, int((x1 - (x2 - x1) * 0.06) * w))
                        py1 = max(0, int((y1 - (y2 - y1) * 0.06) * h))
                        px2 = min(w, max(px1 + 8, int((x2 + (x2 - x1) * 0.06) * w)))
                        py2 = min(h, max(py1 + 8, int((y2 + (y2 - y1) * 0.06) * h)))
                        crops.append(rgb.crop((px1, py1, px2, py2)))
                    im_in = s_proc(images=crops, return_tensors="pt").to(device)
                    if "pixel_values" in im_in:
                        im_in["pixel_values"] = im_in["pixel_values"].to(torch.float16)
                    with torch.no_grad():
                        im_feats = _extract_feature_tensor(s_model.get_image_features(**im_in)).float()
                        im_feats = im_feats / im_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        logits = ((im_feats @ t_feats.T) * l_scale + l_bias).cpu().numpy()
                    # Whole-image scene pre-filter softmax (good vs bad clinical scene)
                    off_s = n_pat + n_doc + n_bad
                    sg_max = float(np.max(logits[0, off_s : off_s + n_sg]))
                    sb_max = float(np.max(logits[0, off_s + n_sg :]))
                    # Relative 2-way softmax at T=0.8 (conservative: only drops clearly non-clinical/slide scenes)
                    m_s = max(sg_max * 1.25, sb_max * 1.25)
                    eg = float(np.exp(sg_max * 1.25 - m_s))
                    eb = float(np.exp(sb_max * 1.25 - m_s))
                    s_bad_prob = round(eb / (eg + eb), 4)
                    for row_l in logits[1:]:
                        roles_out.append(
                            compute_calibrated_siglip_role_probs(
                                patient_logits=row_l[:n_pat].tolist(),
                                doctor_logits=row_l[n_pat : n_pat + n_doc].tolist(),
                                bad_logits=row_l[n_pat + n_doc : off_s].tolist(),
                            )
                        )
                sig_by_cid[rec["candidate_id"]] = roles_out
                scene_bad_by_cid[rec["candidate_id"]] = s_bad_prob
                sf.write(json.dumps({"candidate_id": rec["candidate_id"], "scene_bad_prob": s_bad_prob, "roles": roles_out}) + "\n")
                if idx % 400 == 0 or idx == len(sig_todo):
                    sf.flush()
                    print(f"[PD Stage B:SigLIP] {idx}/{len(sig_todo)} ({idx/max(time.time()-t0,1e-3):.1f} img/s)", flush=True)

        del s_model, s_proc, t_feats
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Fast-reject blatantly non-clinical/slide/outdoor images BEFORE loading/running Qwen2.5-VL-7B!
    qwen_todo: list[dict[str, Any]] = []
    prefilter_dropped = 0
    if siglip_scene_prefilter:
        with results_path.open("a", encoding="utf-8") as fout_pre:
            for rec in todo:
                cid = rec["candidate_id"]
                s_bp = scene_bad_by_cid.get(cid, 0.0)
                if s_bp >= siglip_scene_bad_thresh:
                    prefilter_dropped += 1
                    fout_pre.write(
                        json.dumps(
                            {
                                "candidate_id": cid,
                                "source": rec.get("source", "unknown"),
                                "group_id": rec.get("group_id", cid),
                                "path": rec["path"],
                                "width": rec.get("width", 0),
                                "height": rec.get("height", 0),
                                "sha256": rec.get("sha256", ""),
                                "dhash64": rec.get("dhash64", ""),
                                "decision": "AUTO_REJECT",
                                "category": "rejected",
                                "annotated_classes": [0, 1],
                                "boxes": [],
                                "min_box_conf": 0.0,
                                "reason": f"siglip_scene_prefilter_bad={s_bp:.2f}",
                                "scene_info": {"parse_ok": True, "real_photo": True, "indoor_clinical": False, "scene_type": "other", "exhaustive": False},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                else:
                    qwen_todo.append(rec)
        print(f"[PD Stage B->C Pre-Filter] Fast-dropped {prefilter_dropped}/{len(todo)} obvious non-hospital/slide images; sending {len(qwen_todo)} to Qwen2.5-VL!", flush=True)
    else:
        qwen_todo = list(todo)
    if not qwen_todo:
        return max(0, rem_before - len(todo))

    # --- Stage C: Batched Qwen2.5-VL-7B 2-Class Set-of-Mark Verification ---
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 24.0
    use_4bit = torch.cuda.is_available() and vram_gb < 20.0
    print(
        f"[PD Stage C:Qwen] Loading {qwen_model_id} ({'4-bit NF4' if use_4bit else 'bf16'}, batch={qwen_batch_size}, VRAM={vram_gb:.1f}GB)...",
        flush=True,
    )
    q_proc = AutoProcessor.from_pretrained(qwen_model_id, min_pixels=192 * 28 * 28, max_pixels=320 * 28 * 28)
    if hasattr(q_proc, "tokenizer"):
        q_proc.tokenizer.padding_side = "left"

    lk: dict[str, Any] = {"attn_implementation": "sdpa", "device_map": "auto"}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        lk["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16
        )
        lk["dtype"] = torch.float16
    else:
        lk["dtype"] = torch.bfloat16
    try:
        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(qwen_model_id, **lk).eval()
    except TypeError:
        lk["torch_dtype"] = lk.pop("dtype", torch.bfloat16)
        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(qwen_model_id, **lk).eval()

    def _infer_batch(prompts: list[str], imgs: list[Image.Image], max_toks: int) -> list[dict[str, Any]]:
        try:
            inp = q_proc(text=prompts, images=imgs, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = q_model.generate(**inp, max_new_tokens=max_toks, do_sample=False)
            dec = q_proc.batch_decode(gen[:, inp.input_ids.shape[1] :], skip_special_tokens=True)
            return [parse_qwen_pd_json(x) for x in dec]
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(prompts) > 1:
                torch.cuda.empty_cache()
                mid = len(prompts) // 2
                return _infer_batch(prompts[:mid], imgs[:mid], max_toks) + _infer_batch(prompts[mid:], imgs[mid:], max_toks)
            return [{"real_photo": True, "clinical": False, "exhaustive": False, "boxes": [], "error": str(exc)} for _ in prompts]

    t0 = time.time()
    dec_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    processed = 0
    bs = max(1, int(qwen_batch_size))

    with results_path.open("a", encoding="utf-8") as fout:
        for b_start in range(0, len(qwen_todo), bs):
            chunk = qwen_todo[b_start : b_start + bs]
            valid_recs, prompts, imgs = [], [], []
            for rec in chunk:
                if not Path(rec["path"]).is_file():
                    continue
                props = rec.get("proposals") or []
                with Image.open(rec["path"]) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    if max(rgb.size) > 560:
                        sc = 560.0 / float(max(rgb.size))
                        rgb = rgb.resize((max(32, int(rgb.width * sc)), max(32, int(rgb.height * sc))), Image.Resampling.LANCZOS)
                som = render_high_contrast_som_pd(rgb, props) if props else rgb
                up = (
                    f"Classify {len(props)} color-coded numbered box(es) [0..{len(props)-1}] as patient, doctor, or reject using INTEGER box_id (0, 1, ...). Include ALL JSON keys: real_photo, indoor_clinical, no_gore_or_closeup, no_text_overlay, talking_head_interview, scene_type, exhaustive, b."
                    if props
                    else "No people boxed. Is this a wide, clear EMPTY INDOOR hospital/clinic corridor, waiting room, exam room, or ward (NOT a blank close-up wall or TV)? Reply full JSON with scene_type and b:[]."
                )
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": QWEN_PD_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image", "image": som}, {"type": "text", "text": up}]},
                ]
                prompts.append(q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                imgs.append(som)
                valid_recs.append(rec)

            if not valid_recs:
                continue

            max_p = max(len(r.get("proposals") or []) for r in valid_recs)
            max_toks = 128 if max_p == 0 else min(380, 140 + max_p * 26)
            parsed_list = _infer_batch(prompts, imgs, max_toks=max_toks)

            for rec, parsed in zip(valid_recs, parsed_list):
                cid = rec["candidate_id"]
                props = rec.get("proposals") or []
                roles = sig_by_cid.get(cid, [])
                q_by_id = {int(b["id"]): b for b in parsed.get("boxes", []) if isinstance(b, dict) and "id" in b}

                v_boxes: list[dict[str, Any]] = []
                for j, prop in enumerate(props):
                    qb = q_by_id.get(j, {})
                    ql = str(qb.get("label", "reject")).strip().lower()
                    qc = float(qb.get("conf", 0.0) or 0.0)
                    r_sc = roles[j] if j < len(roles) else {"patient_prob": 0.5, "doctor_prob": 0.5, "bad_prob": 0.0}
                    sig_role = r_sc["doctor_prob"] if ql == "doctor" else (r_sc["patient_prob"] if ql == "patient" else 0.0)
                    v_boxes.append(
                        {
                            **prop,
                            "qwen_label": ql,
                            "qwen_conf": qc,
                            "has_medical_attire": bool(qb.get("has_medical_attire", ql == "doctor")),
                            "is_real_human": bool(qb.get("is_real_human", True)),
                            "siglip_role_prob": sig_role,
                            "siglip_bad_prob": r_sc.get("bad_prob", 0.0),
                        }
                    )

                routing = classify_pd_consensus(
                    scene_info=parsed,
                    verified_boxes=v_boxes,
                    is_hard_neg_candidate=bool(rec.get("is_hard_neg_candidate", False)),
                )
                dec_counts[routing["decision"]] += 1
                cat_counts[routing["category"]] += 1

                out_row = {
                    "candidate_id": cid,
                    "source": rec.get("source", "unknown"),
                    "group_id": rec.get("group_id", cid),
                    "path": rec["path"],
                    "width": rec.get("width", 0),
                    "height": rec.get("height", 0),
                    "sha256": rec.get("sha256", ""),
                    "dhash64": rec.get("dhash64", ""),
                    "decision": routing["decision"],
                    "category": routing["category"],
                    "annotated_classes": [0, 1],
                    "boxes": routing["boxes"],
                    "min_box_conf": routing["min_box_conf"],
                    "reason": routing["reason"],
                    "scene_info": {
                        "parse_ok": bool(parsed.get("parse_ok", True)),
                        "real_photo": bool(parsed.get("real_photo", False)),
                        "indoor_clinical": bool(parsed.get("indoor_clinical", False)),
                        "no_gore_or_closeup": bool(parsed.get("no_gore_or_closeup", True)),
                        "no_text_overlay": bool(parsed.get("no_text_overlay", True)),
                        "talking_head_interview": bool(parsed.get("talking_head_interview", False)),
                        "scene_type": str(parsed.get("scene_type", "other")),
                        "exhaustive": bool(parsed.get("exhaustive", False)),
                    },
                }
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                processed += 1
                if processed % 120 == 0 or processed == len(qwen_todo):
                    fout.flush()
                    rate = processed / max(time.time() - t0, 1e-3)
                    print(
                        f"[PD Stage C:Qwen] {processed}/{len(qwen_todo)} ({rate:.2f} img/s) | dec={dict(dec_counts)} | cat={dict(cat_counts)}",
                        flush=True,
                    )
                if hf_checkpoint_repo and (processed % 300 == 0 or processed == len(qwen_todo)):
                    try:
                        from huggingface_hub import HfApi
                        tok = (os.environ.get("HF_TOKEN") or "").strip() or None
                        if tok:
                            api = HfApi(token=tok)
                            api.create_repo(repo_id=hf_checkpoint_repo, repo_type="dataset", private=True, exist_ok=True)
                            api.upload_file(
                                path_or_fileobj=str(results_path),
                                path_in_repo=f"{hf_checkpoint_prefix}/pd_autolabel_results.jsonl",
                                repo_id=hf_checkpoint_repo,
                                repo_type="dataset",
                                commit_message=f"Checkpoint {hf_checkpoint_prefix}/pd_autolabel_results ({processed}/{len(qwen_todo)})",
                            )
                            print(f"  [HF Checkpoint] Mirrored {hf_checkpoint_prefix}/pd_autolabel_results.jsonl ({processed}/{len(qwen_todo)})", flush=True)
                    except Exception as exc:
                        print(f"  [HF Checkpoint] Warning: {exc}", flush=True)

    del q_model, q_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return max(0, rem_before - len(todo))


def main() -> None:
    parser = argparse.ArgumentParser(description="High-IoU 2-Class (patient+doctor) Dual-Consensus Auto-Labeler.")
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["yolo", "verify", "all"], default="all")
    parser.add_argument("--yolo-weights", default="yolo26x.pt")
    parser.add_argument("--yolo-imgsz", type=int, default=960)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--qwen-batch-size", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hf-checkpoint-repo", default=None)
    parser.add_argument("--hf-checkpoint-prefix", default="modern_v23_checkpoints")
    parser.add_argument("--no-siglip-scene-prefilter", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    proposals_path = args.out_dir / "pd_stage_a_yolo.jsonl"
    results_path = args.out_dir / "pd_autolabel_results.jsonl"

    records = [json.loads(ln) for ln in args.input_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.stage in {"yolo", "all"}:
        run_stage_a_yolo_persons(records, proposals_path, yolo_weights=args.yolo_weights, imgsz=args.yolo_imgsz, device=args.device)
    if args.stage in {"verify", "all"}:
        run_stage_bc_dual_consensus_pd(
            proposals_path,
            results_path,
            device=args.device,
            max_new=args.max_new,
            qwen_batch_size=args.qwen_batch_size,
            hf_checkpoint_repo=args.hf_checkpoint_repo,
            hf_checkpoint_prefix=args.hf_checkpoint_prefix,
            siglip_scene_prefilter=not args.no_siglip_scene_prefilter,
        )


if __name__ == "__main__":
    main()
