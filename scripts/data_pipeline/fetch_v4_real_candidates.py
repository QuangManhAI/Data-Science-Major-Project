#!/usr/bin/env python3
"""Batch 1 / Task 1.1: 17-Class Organized Multi-Source Harvester for Dataset v4_gold.

Sources (100% Roboflow-free, 0 new API keys):
  1. OpenImages V5–V7 public S3 JPGs + official human-drawn bounding boxes
     - Applies INCLUDE MIDs across all 17 classes + 8 EXCLUDE Noise MIDs
     - Preserves exact human-drawn OpenImages bboxes (`openimages_prior_boxes`)
     - Harvests Hard Negatives (`99_hard_negatives/`)
  2. Wikimedia Commons MediaWiki API (polite >= 0.6s delay, exponential backoff on 429)
     - Fills specialized hospital & facility equipment folders (3..10, 12..15, etc.)
  3. Hugging Face public datasets (`Falah/wheel-chair-images-annotation4object-detec`,
     `Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection`) + clean local non-test
     stems (`hospital2`, `patient_doctor`).

Outputs into Tier-1 class folders:
  data/v4_staging_by_class/
    00_patient/ .. 16_hospital_chair/
    99_hard_negatives/
    manifests/candidates_manifest.jsonl
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.v4_schema import (
    CLASS_FOLDER_MAP,
    CLASS_NAMES,
    HARD_NEGATIVE_CLASS_ID,
    compute_dhash64,
    compute_sha256,
    dhash_to_hex,
    ensure_tier1_dirs,
    folder_for_class,
    is_roboflow_artifact,
    xyxy_to_yolo,
)

# ---------------------------------------------------------------------------
# OpenImages V5-V7 MIDs (verified live against storage.googleapis.com)
# ---------------------------------------------------------------------------

OPENIMAGES_EXCLUDE_MIDS: set[str] = {
    "/m/01j3br",   # Medical imaging
    "/m/0gsv4q",   # X-ray / radiography
    "/m/0bpj1z1",  # Medical radiography / scan
    "/m/02z4n82",  # Wheelchair racing / sports
    "/m/03gtxz",   # Wheelchair basketball / sports
    "/m/02w3hl",   # Award ceremony
    "/m/03j1ly",   # Emergency vehicle / ambulance exterior
    "/m/05khh",    # Operating system screenshot
}

# Context MIDs indicating an authentic clinical / hospital / healthcare setting
OPENIMAGES_HOSPITAL_CONTEXT_MIDS: set[str] = {
    "/m/0hpnr",    # Hospital
    "/m/03fk5c",   # Clinic
    "/m/02xht4g",  # Medical
    "/m/01xgg_",   # Medical equipment
    "/m/0221lk",   # Operating theater
    "/m/028hfb",   # Patient
    "/m/02y_93f",  # Surgeon
    "/m/05t4q",    # Physician
    "/m/05fh2",    # Nursing
    "/m/09_32m",   # Medical technologist
    "/m/025sbr0",  # Waiting room
    "/m/03c1dkx",  # Therapy
    "/m/02lbcq",   # Stretcher
    "/m/0qmmr",    # Wheelchair
    "/m/073g6",    # Stethoscope
}

# Map OpenImages Image-Level MIDs -> primary target class IDs
OPENIMAGES_CLASS_IMAGE_MIDS: dict[int, list[str]] = {
    0: ["/m/028hfb", "/m/03c1dkx", "/m/05441v"],                               # patient, therapy, crutch
    1: ["/m/05t4q", "/m/02y_93f", "/m/05fh2", "/m/09_32m", "/m/073g6"],       # physician, surgeon, nursing, med tech, stethoscope
    2: ["/m/0qmmr"],                                                          # wheelchair
    3: ["/m/04cy0"],                                                          # kiosk
    4: ["/m/0b3fp9", "/m/025sbr0"],                                           # countertop, waiting room
    5: ["/m/0c3mkw"],                                                         # soap/sanitizer dispenser
    6: ["/m/01nl4x"],                                                         # fire extinguisher
    7: ["/m/0bjyj5"],                                                         # waste container
    8: ["/m/01xgg_"],                                                         # medical/facility equipment (supplemented heavily by Wikimedia)
    9: ["/m/09g1w", "/m/0130jx"],                                             # toilet, sink
    10: ["/m/01h8n0", "/m/02dgv"],                                            # elevator / door (supplemented heavily by Wikimedia)
    11: ["/m/03ssj5", "/m/0hpnr"],                                            # bed (prefer hospital context)
    12: ["/m/02lbcq"],                                                        # stretcher
    13: ["/m/01xgg_", "/m/02xht4g", "/m/0221lk"],                             # IV stand / medical equipment
    14: ["/m/018p4k", "/m/0221lk", "/m/01xgg_"],                              # cart / operating theater / med equip
    15: ["/m/01xgg_", "/m/0221lk", "/m/02xht4g"],                             # vital monitor / ICU equipment
    16: ["/m/025sbr0", "/m/01mzpv", "/m/0cvnqh"],                             # waiting room / chair / bench
}

# Classes whose OpenImages generic MIDs MUST prefer hospital/indoor context first
CONTEXT_PREFERRED_CLASSES: set[int] = {4, 7, 8, 9, 10, 11, 14, 15, 16}

# OpenImages human-drawn bounding box MIDs -> exact 17-class IDs (Priority 1 boxes!)
OPENIMAGES_BBOX_MID_TO_CLASS: dict[str, int] = {
    "/m/0qmmr": 2,    # Wheelchair -> wheelchair
    "/m/04cy0": 3,    # Kiosk -> queue_kiosk (verified by Stage-2)
    "/m/0b3fp9": 4,   # Countertop -> reception_counter (in clinic/waiting context)
    "/m/0c3mkw": 5,   # Soap dispenser -> sanitizer_stand (verified by Stage-2)
    "/m/01nl4x": 6,   # Fire extinguisher -> pccc_station
    "/m/0bjyj5": 7,   # Waste container -> medical_waste_bin (verified by Stage-2)
    "/m/09g1w": 9,    # Toilet -> wc_station
    "/m/0130jx": 9,   # Sink -> wc_station
    "/m/03ssj5": 11,  # Bed -> hospital_bed (in hospital context)
    "/m/02lbcq": 12,  # Stretcher -> stretcher_cart
    "/m/018p4k": 14,  # Cart -> medical_trolley (in hospital context)
    "/m/01mzpv": 16,  # Chair -> hospital_chair (in hospital/waiting context)
    "/m/0cvnqh": 16,  # Bench -> hospital_chair (in hospital/waiting context)
}

# Hard negative OpenImages MIDs: empty corridors or non-hospital home/office distractors
OPENIMAGES_HARD_NEG_MIDS: set[str] = {
    "/m/039l3v",  # Living room
    "/m/021sdg",  # Office
    "/m/0d4wf",   # Kitchen
    "/m/040b_t",  # Refrigerator (distractor for water_dispenser)
    "/m/07c52",   # Television (distractor for vital_monitor)
}
OPENIMAGES_PERSON_MIDS: set[str] = {
    "/m/01g317", "/m/04yx4", "/m/03bt1vf", "/m/0dzct", "/m/028hfb", "/m/05t4q", "/m/02y_93f", "/m/05fh2"
}

OPENIMAGES_CSV_URLS: dict[str, dict[str, str]] = {
    "validation": {
        "labels": "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels.csv",
        "bboxes": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    },
    "test": {
        "labels": "https://storage.googleapis.com/openimages/v5/test-annotations-human-imagelabels.csv",
        "bboxes": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    },
    "train": {
        "labels": "https://storage.googleapis.com/openimages/v5/train-annotations-human-imagelabels.csv",
        "bboxes": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    },
}

# ---------------------------------------------------------------------------
# Wikimedia Commons Categories & Search Queries (all 17 classes, esp. facility/equipment)
# ---------------------------------------------------------------------------

WIKIMEDIA_USER_AGENT = (
    "HospitalVisionResearchBot/1.0 "
    "(https://github.com/QuangManhAI/Data-Science-Major-Project; academic dataset curation)"
)

WIKIMEDIA_CLASS_SOURCES: dict[int, dict[str, list[str]]] = {
    0: {
        "categories": ["Category:Hospital_patients", "Category:Patients_in_hospitals"],
        "queries": ["hospital patient bed ward", "patient clinic examination doctor"],
    },
    1: {
        "categories": ["Category:Physicians_in_hospitals", "Category:Nurses_at_work", "Category:Surgeons"],
        "queries": ["doctor hospital stethoscope white coat", "nurse hospital ward patient"],
    },
    2: {
        "categories": ["Category:Wheelchairs_in_hospitals", "Category:Wheelchairs"],
        "queries": ["hospital wheelchair corridor", "empty wheelchair hospital"],
    },
    3: {
        "categories": [
            "Category:Self-service_kiosks",
            "Category:Information_kiosks",
            "Category:Ticket_machines",
            "Category:Interactive_kiosks",
        ],
        "queries": [
            "hospital check-in kiosk touchscreen",
            "queue ticket dispenser kiosk lobby",
            "self check in kiosk clinic hospital",
            "digital information kiosk standing screen",
        ],
    },
    4: {
        "categories": [
            "Category:Hospital_receptions",
            "Category:Reception_desks",
            "Category:Nurses'_stations",
        ],
        "queries": [
            "hospital reception desk counter",
            "clinic reception counter lobby",
            "nurses station hospital counter",
            "medical reception desk interior",
        ],
    },
    5: {
        "categories": [
            "Category:Hand_sanitizer_dispensers",
            "Category:Hand_sanitizers",
            "Category:Soap_dispensers",
        ],
        "queries": [
            "hand sanitizer stand dispenser hospital",
            "alcohol gel dispenser floor stand",
            "wall mounted hand sanitizer hospital corridor",
            "hand disinfection station clinic",
        ],
    },
    6: {
        "categories": [
            "Category:Fire_extinguishers_in_buildings",
            "Category:Fire_hose_cabinets",
            "Category:Fire_alarm_pull_stations",
            "Category:Fire_extinguishers",
        ],
        "queries": [
            "indoor fire extinguisher wall corridor",
            "fire hose cabinet building hallway",
            "fire safety station red extinguisher hospital",
            "indoor fire extinguisher cabinet",
        ],
    },
    7: {
        "categories": [
            "Category:Medical_waste",
            "Category:Biohazard_containers",
            "Category:Sharps_containers",
            "Category:Waste_containers_in_hospitals",
        ],
        "queries": [
            "medical waste bin biohazard hospital",
            "yellow biohazard waste bin clinic",
            "clinical waste container pedal bin",
            "sharps disposal bin hospital room",
        ],
    },
    8: {
        "categories": [
            "Category:Water_dispensers",
            "Category:Drinking_fountains",
            "Category:Water_coolers",
        ],
        "queries": [
            "water cooler dispenser floor standing bottle",
            "office hospital water dispenser machine",
            "hot cold water dispenser hallway",
            "standing drinking water dispenser",
        ],
    },
    9: {
        "categories": [
            "Category:Hospital_bathrooms",
            "Category:Accessible_toilets",
            "Category:Public_toilets",
            "Category:Washbasins",
        ],
        "queries": [
            "hospital bathroom accessible toilet grab bar",
            "handicap restroom toilet sink",
            "clinic washroom sink mirror",
            "public restroom stall sink interior",
        ],
    },
    10: {
        "categories": [
            "Category:Elevator_doors",
            "Category:Elevators_in_hospitals",
            "Category:Elevators",
        ],
        "queries": [
            "hospital elevator doors stainless steel",
            "elevator doors hallway lobby button",
            "lift doors interior building corridor",
            "closed elevator doors floor indicator",
        ],
    },
    11: {
        "categories": [
            "Category:Hospital_beds",
            "Category:Intensive_care_unit_beds",
            "Category:Hospital_rooms",
        ],
        "queries": [
            "hospital bed ward room rails",
            "empty hospital bed clinic",
            "icu hospital bed room",
        ],
    },
    12: {
        "categories": [
            "Category:Stretchers",
            "Category:Gurneys",
            "Category:Hospital_stretchers",
        ],
        "queries": [
            "hospital stretcher gurney wheels corridor",
            "emergency room stretcher trolley bed",
            "patient transport stretcher cart",
            "ambulance stretcher gurney",
        ],
    },
    13: {
        "categories": [
            "Category:Intravenous_therapy",
            "Category:Infusion_pumps",
            "Category:IV_stands",
        ],
        "queries": [
            "iv pole stand infusion bag hospital",
            "intravenous drip stand hospital bed",
            "infusion pump pole hospital icu",
            "saline drip iv stand clinic",
        ],
    },
    14: {
        "categories": [
            "Category:Crash_carts",
            "Category:Medical_carts",
            "Category:Hospital_trolleys",
        ],
        "queries": [
            "medical crash cart trolley hospital",
            "stainless steel medical trolley instrument cart",
            "hospital dressing trolley rolling drawers",
            "emergency resuscitation cart hospital",
        ],
    },
    15: {
        "categories": [
            "Category:Patient_monitors",
            "Category:Medical_monitors",
            "Category:Vital_signs_monitors",
            "Category:Intensive_care_units",
        ],
        "queries": [
            "patient vital signs monitor ecg screen hospital",
            "icu bedside monitor waveform display",
            "cardiac monitor medical equipment screen",
            "multiparameter patient monitor hospital",
        ],
    },
    16: {
        "categories": [
            "Category:Hospital_waiting_rooms",
            "Category:Waiting_rooms",
        ],
        "queries": [
            "hospital waiting room chairs row",
            "clinic waiting area seating bench",
            "hospital corridor chairs empty",
        ],
    },
    HARD_NEGATIVE_CLASS_ID: {
        "categories": [
            "Category:Hospital_corridors",
            "Category:Empty_corridors",
        ],
        "queries": [
            "empty hospital corridor hallway lights",
            "empty modern office interior desk",
            "empty living room sofa television",
        ],
    },
}

WIKIMEDIA_BAD_TITLE_PATTERNS = re.compile(
    r"(logo|icon|symbol|diagram|schema|chart|graph|map|flag|coat_of_arms|signature|"
    r"xray|x-ray|radiograph|ct_scan|mri_scan|ultrasound|histolog|microscop|cartoon|"
    r"drawing|illustration|clipart|poster|banner|flyer|brochure|pdf|svg|patch|badge|stamp)",
    re.IGNORECASE,
)


def _load_existing_manifest(manifest_path: Path) -> tuple[set[str], set[str], Counter[int]]:
    """Load already-harvested candidate_ids, sha256s, and per-class counts for resumability."""
    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    counts: Counter[int] = Counter()
    if not manifest_path.exists():
        return seen_ids, seen_sha, counts
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("candidate_id")
            if cid:
                seen_ids.add(str(cid))
            sha = rec.get("sha256")
            if sha:
                seen_sha.add(str(sha))
            tcls = rec.get("target_class_id")
            if isinstance(tcls, int):
                counts[tcls] += 1
    return seen_ids, seen_sha, counts


def _append_manifest(manifest_path: Path, record: dict[str, Any]) -> None:
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _validate_and_save_jpg(raw_bytes: bytes, dest_path: Path, max_side: int = 1600) -> tuple[int, int, str, str] | None:
    """Decode bytes with PIL, EXIF-orient, convert RGB, optionally downscale >max_side, save clean JPG."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < 200:
                return None
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = im.size
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest_path, format="JPEG", quality=92, optimize=True)
            dhash_hex = dhash_to_hex(compute_dhash64(im))
        sha = compute_sha256(dest_path)
        return (w, h, sha, dhash_hex)
    except Exception:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return None


def filter_openimages_records(
    image_labels_by_id: dict[str, set[str]],
    bboxes_by_id: dict[str, list[dict[str, Any]]],
    per_class_cap: int = 900,
    hard_neg_cap: int = 350,
) -> list[dict[str, Any]]:
    """Pure selection & prior-box extraction logic for OpenImages records (easy to unit-test!).

    Applies:
      - Exclusion of all `OPENIMAGES_EXCLUDE_MIDS`
      - Context-first priority for ambiguous generic classes (bed/chair/cart/counter/sink/waste)
      - Preservation of human-drawn OpenImages bboxes mapped to our 17-class IDs
      - Selection of Hard Negative candidates (`target_class_id = -1`)
    """
    # Build reverse lookup MID -> candidate classes
    mid_to_classes: dict[str, list[int]] = defaultdict(list)
    for cid, mids in OPENIMAGES_CLASS_IMAGE_MIDS.items():
        for m in mids:
            mid_to_classes[m].append(cid)

    # Buckets per class: (context_rank, has_prior_box_rank, image_id, tags, prior_boxes)
    buckets: dict[int, list[tuple[int, int, str, list[str], list[dict[str, Any]]]]] = defaultdict(list)

    for img_id, pos_mids in sorted(image_labels_by_id.items()):
        if not pos_mids:
            continue
        if pos_mids & OPENIMAGES_EXCLUDE_MIDS:
            continue

        has_hosp_ctx = bool(pos_mids & OPENIMAGES_HOSPITAL_CONTEXT_MIDS)
        raw_boxes = bboxes_by_id.get(img_id, [])

        # Extract human-drawn prior boxes mapped to 0..16
        prior_boxes: list[dict[str, Any]] = []
        bbox_classes: set[int] = set()
        for b in raw_boxes:
            if int(b.get("is_depiction", 0)) == 1:
                continue
            mid = str(b.get("mid", ""))
            mapped_cls = OPENIMAGES_BBOX_MID_TO_CLASS.get(mid)
            if mapped_cls is None:
                continue
            # Require hospital context when mapping generic furniture/cart/countertop boxes
            if mapped_cls in {4, 11, 14, 16} and not has_hosp_ctx:
                continue
            xc, yc, bw, bh = xyxy_to_yolo(b["xmin"], b["ymin"], b["xmax"], b["ymax"])
            if bw < 0.015 or bh < 0.015:
                continue
            prior_boxes.append(
                {
                    "class_id": mapped_cls,
                    "source": "openimages_human_gt",
                    "mid": mid,
                    "bbox_yolo": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
                    "is_occluded": int(b.get("is_occluded", 0)),
                    "is_truncated": int(b.get("is_truncated", 0)),
                    "is_group_of": int(b.get("is_group_of", 0)),
                }
            )
            bbox_classes.add(mapped_cls)

        matched_classes: set[int] = set(bbox_classes)
        for m in pos_mids:
            for cid in mid_to_classes.get(m, []):
                matched_classes.add(cid)

        # Hard negative candidate?
        if not matched_classes:
            is_empty_hosp = has_hosp_ctx and not (pos_mids & OPENIMAGES_PERSON_MIDS)
            is_distractor = bool(pos_mids & OPENIMAGES_HARD_NEG_MIDS) and not has_hosp_ctx and not (pos_mids & OPENIMAGES_PERSON_MIDS)
            if is_empty_hosp or is_distractor:
                rank = 0 if is_empty_hosp else 1
                buckets[HARD_NEGATIVE_CLASS_ID].append((rank, 0, img_id, sorted(pos_mids), []))
            continue

        # Assign to best matching target class (prefer specialized classes with fewer photos over generic chair/person)
        # Priority order: rare equipment first -> wheelchair/bed/stretcher -> doctor -> patient -> chair
        class_priority = [12, 13, 14, 15, 3, 5, 6, 7, 8, 9, 10, 4, 2, 11, 1, 0, 16]
        chosen_cls: int | None = None
        for cid in class_priority:
            if cid not in matched_classes:
                continue
            if cid in CONTEXT_PREFERRED_CLASSES and not has_hosp_ctx and cid not in {3, 5, 6, 7, 9, 10}:
                # Require hospital context for generic bed/chair/cart/countertop/water/monitor
                continue
            chosen_cls = cid
            break

        if chosen_cls is None:
            continue

        ctx_rank = 0 if has_hosp_ctx else 1
        box_rank = 0 if (chosen_cls in bbox_classes) else 1
        buckets[chosen_cls].append((ctx_rank, box_rank, img_id, sorted(pos_mids), prior_boxes))

    selected: list[dict[str, Any]] = []
    seen_img_ids: set[str] = set()
    for cid in sorted(buckets.keys()):
        cap = hard_neg_cap if cid == HARD_NEGATIVE_CLASS_ID else per_class_cap
        entries = sorted(buckets[cid], key=lambda x: (x[0], x[1], x[2]))
        taken = 0
        for _, _, img_id, tags, pboxes in entries:
            if img_id in seen_img_ids:
                continue
            seen_img_ids.add(img_id)
            selected.append(
                {
                    "image_id": img_id,
                    "target_class_id": cid,
                    "source_tags": tags,
                    "openimages_prior_boxes": pboxes,
                }
            )
            taken += 1
            if taken >= cap:
                break
    return selected


def _stream_openimages_split_index(
    split: str,
    relevant_mids: set[str],
    cache_dir: Path,
    max_label_rows: int | None = None,
) -> tuple[dict[str, set[str]], dict[str, list[dict[str, Any]]]]:
    """Stream OpenImages imagelabels + bbox CSVs for a split, keeping only relevant image IDs in memory."""
    urls = OPENIMAGES_CSV_URLS[split]
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_cache = cache_dir / f"oi_{split}_filtered_index.json"
    if idx_cache.exists() and max_label_rows is None:
        data = json.loads(idx_cache.read_text(encoding="utf-8"))
        return (
            {k: set(v) for k, v in data["labels"].items()},
            data["bboxes"],
        )

    print(f"[OpenImages:{split}] Streaming human imagelabels CSV ...")
    pos_by_img: dict[str, set[str]] = defaultdict(set)
    excl_imgs: set[str] = set()
    rows_seen = 0

    with requests.get(urls["labels"], stream=True, timeout=120) as resp:
        resp.raise_for_status()
        lines = (line.decode("utf-8", errors="ignore") for line in resp.iter_lines())
        reader = csv.DictReader(lines)
        for row in reader:
            rows_seen += 1
            if max_label_rows is not None and rows_seen > max_label_rows:
                break
            if row.get("Confidence") != "1":
                continue
            mid = row.get("LabelName", "")
            img_id = row.get("ImageID", "")
            if not img_id or not mid:
                continue
            if mid in OPENIMAGES_EXCLUDE_MIDS:
                excl_imgs.add(img_id)
            elif mid in relevant_mids:
                pos_by_img[img_id].add(mid)

    # Remove excluded images before scanning bboxes
    for ex in excl_imgs:
        pos_by_img.pop(ex, None)

    print(
        f"[OpenImages:{split}] Matched {len(pos_by_img)} candidate image IDs from {rows_seen:,} label rows. "
        f"Streaming bbox CSV ..."
    )

    bboxes_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if pos_by_img:
        with requests.get(urls["bboxes"], stream=True, timeout=180) as resp:
            resp.raise_for_status()
            lines = (line.decode("utf-8", errors="ignore") for line in resp.iter_lines())
            reader = csv.DictReader(lines)
            for row in reader:
                img_id = row.get("ImageID", "")
                if img_id not in pos_by_img:
                    continue
                mid = row.get("LabelName", "")
                if mid not in OPENIMAGES_BBOX_MID_TO_CLASS:
                    continue
                try:
                    bboxes_by_img[img_id].append(
                        {
                            "mid": mid,
                            "xmin": float(row["XMin"]),
                            "xmax": float(row["XMax"]),
                            "ymin": float(row["YMin"]),
                            "ymax": float(row["YMax"]),
                            "is_occluded": int(row.get("IsOccluded", 0) or 0),
                            "is_truncated": int(row.get("IsTruncated", 0) or 0),
                            "is_group_of": int(row.get("IsGroupOf", 0) or 0),
                            "is_depiction": int(row.get("IsDepiction", 0) or 0),
                        }
                    )
                except (ValueError, KeyError):
                    continue

    if max_label_rows is None:
        idx_cache.write_text(
            json.dumps(
                {
                    "labels": {k: sorted(v) for k, v in pos_by_img.items()},
                    "bboxes": dict(bboxes_by_img),
                }
            ),
            encoding="utf-8",
        )
    return dict(pos_by_img), dict(bboxes_by_img)


def fetch_openimages_v4(
    out_dir: Path,
    per_class_cap: int = 900,
    hard_neg_cap: int = 350,
    workers: int = 16,
    splits: tuple[str, ...] = ("validation", "test", "train"),
    max_label_rows_per_split: int | None = None,
) -> dict[str, Any]:
    """Harvest OpenImages V5–V7 clean hospital JPGs + official human bboxes into Tier-1 folders."""
    ensure_tier1_dirs(out_dir)
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    cache_dir = out_dir / "manifests" / "oi_cache"
    seen_ids, seen_sha, existing_counts = _load_existing_manifest(manifest_path)

    relevant_mids: set[str] = set(OPENIMAGES_HOSPITAL_CONTEXT_MIDS) | set(OPENIMAGES_HARD_NEG_MIDS) | set(OPENIMAGES_PERSON_MIDS) | set(OPENIMAGES_BBOX_MID_TO_CLASS.keys())
    for mids in OPENIMAGES_CLASS_IMAGE_MIDS.values():
        relevant_mids.update(mids)

    total_added = 0
    per_class_added: Counter[int] = Counter()
    errors = 0

    for split in splits:
        labels_idx, bboxes_idx = _stream_openimages_split_index(
            split=split,
            relevant_mids=relevant_mids,
            cache_dir=cache_dir,
            max_label_rows=max_label_rows_per_split,
        )
        selected = filter_openimages_records(
            labels_idx,
            bboxes_idx,
            per_class_cap=per_class_cap,
            hard_neg_cap=hard_neg_cap,
        )

        # Filter to items still needed under per_class_cap
        todo: list[dict[str, Any]] = []
        projected = Counter(existing_counts)
        for item in selected:
            cid = item["target_class_id"]
            cap = hard_neg_cap if cid == HARD_NEGATIVE_CLASS_ID else per_class_cap
            if projected[cid] >= cap:
                continue
            cand_id = f"oi_{split}_{item['image_id']}"
            if cand_id in seen_ids:
                continue
            projected[cid] += 1
            item["candidate_id"] = cand_id
            item["split"] = split
            todo.append(item)

        if not todo:
            print(f"[OpenImages:{split}] Nothing new to download (caps satisfied or already cached).")
            continue

        print(f"[OpenImages:{split}] Downloading {len(todo)} JPGs from public S3 (workers={workers}) ...")
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=workers * 2, pool_maxsize=workers * 2)
        session.mount("https://", adapter)

        def _dl_one(item: dict[str, Any]) -> tuple[dict[str, Any], tuple[int, int, str, str] | None, Path]:
            img_id = item["image_id"]
            sp = item["split"]
            cid = item["target_class_id"]
            folder = folder_for_class(cid)
            dest = out_dir / folder / f"oi_{sp}_{img_id}.jpg"
            url = f"https://s3.amazonaws.com/open-images-dataset/{sp}/{img_id}.jpg"
            for attempt in range(3):
                try:
                    r = session.get(url, timeout=20)
                    if r.status_code == 200 and r.content:
                        meta = _validate_and_save_jpg(r.content, dest)
                        return (item, meta, dest)
                    if r.status_code in {403, 404}:
                        return (item, None, dest)
                except requests.RequestException:
                    time.sleep(0.5 * (attempt + 1))
            return (item, None, dest)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_dl_one, it) for it in todo]
            for fut in as_completed(futures):
                item, meta, dest = fut.result()
                if meta is None:
                    errors += 1
                    continue
                w, h, sha, dhash_hex = meta
                if sha in seen_sha:
                    dest.unlink(missing_ok=True)
                    continue
                seen_sha.add(sha)
                seen_ids.add(item["candidate_id"])
                cid = item["target_class_id"]
                existing_counts[cid] += 1
                per_class_added[cid] += 1
                total_added += 1
                rec = {
                    "candidate_id": item["candidate_id"],
                    "source": f"openimages_{item['split']}",
                    "target_class_id": cid,
                    "openimages_prior_boxes": item["openimages_prior_boxes"],
                    "source_tags": item["source_tags"],
                    "path": str(dest.resolve()),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "dhash64": dhash_hex,
                }
                _append_manifest(manifest_path, rec)
                if total_added % 200 == 0:
                    print(f"  [OpenImages] Saved {total_added} candidates so far ...")

    return {"source": "openimages", "added": total_added, "errors": errors, "per_class_added": dict(per_class_added)}


# ---------------------------------------------------------------------------
# Wikimedia Commons Polite Harvester (exponential backoff on 429)
# ---------------------------------------------------------------------------

def wikimedia_api_request(
    params: dict[str, Any],
    session: requests.Session | None = None,
    min_delay_s: float = 0.6,
    max_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
    state: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Perform a polite Wikimedia Commons API GET with rate-limiting and exponential backoff on 429/5xx."""
    api_url = "https://commons.wikimedia.org/w/api.php"
    q = dict(params)
    q["format"] = "json"
    headers = {"User-Agent": WIKIMEDIA_USER_AGENT}
    sess = session or requests.Session()
    last_state = state if state is not None else {"last_ts": 0.0}

    for attempt in range(max_retries):
        now = time.monotonic()
        elapsed = now - last_state.get("last_ts", 0.0)
        if elapsed < min_delay_s and last_state.get("last_ts", 0.0) > 0.0:
            sleep_fn(min_delay_s - elapsed)
        last_state["last_ts"] = time.monotonic()

        try:
            resp = sess.get(api_url, params=q, headers=headers, timeout=30)
        except requests.RequestException:
            backoff = min(30.0, (2.0 ** attempt) * max(min_delay_s, 0.5))
            sleep_fn(backoff)
            continue

        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                return {}

        if resp.status_code in {429, 500, 502, 503, 504}:
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                backoff = max(float(retry_after), min_delay_s)
            else:
                backoff = min(60.0, (2.0 ** attempt) * max(1.0, min_delay_s * 2.0))
            sleep_fn(backoff)
            continue

        # Non-retryable 4xx
        return {}

    return {}


def _is_clean_wikimedia_title(title: str) -> bool:
    low = title.lower()
    if not low.startswith("file:"):
        return False
    if not any(low.endswith(ext) for ext in (".jpg", ".jpeg", ".png")):
        return False
    if WIKIMEDIA_BAD_TITLE_PATTERNS.search(title):
        return False
    return True


def fetch_wikimedia_v4(
    out_dir: Path,
    per_class_cap: int = 350,
    min_delay_s: float = 0.6,
    target_classes: list[int] | None = None,
) -> dict[str, Any]:
    """Harvest clean real hospital/facility photos from Wikimedia Commons into Tier-1 class folders."""
    ensure_tier1_dirs(out_dir)
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_sha, existing_counts = _load_existing_manifest(manifest_path)

    sess = requests.Session()
    rate_state: dict[str, float] = {"last_ts": 0.0}
    total_added = 0
    per_class_added: Counter[int] = Counter()

    cids = target_classes if target_classes is not None else sorted(WIKIMEDIA_CLASS_SOURCES.keys())

    for cid in cids:
        spec = WIKIMEDIA_CLASS_SOURCES.get(cid)
        if not spec:
            continue
        folder = folder_for_class(cid)
        already = existing_counts[cid]
        # Allow Wikimedia to top up each class up to per_class_cap Wikimedia images
        wm_added_this_class = 0
        titles: list[str] = []
        seen_titles: set[str] = set()

        # 1) Category members (batched cmlimit=500)
        for cat in spec.get("categories", []):
            if len(titles) >= per_class_cap * 2:
                break
            data = wikimedia_api_request(
                {
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmtype": "file",
                    "cmlimit": 500,
                },
                session=sess,
                min_delay_s=min_delay_s,
                state=rate_state,
            )
            for item in data.get("query", {}).get("categorymembers", []):
                t = item.get("title", "")
                if t and t not in seen_titles and _is_clean_wikimedia_title(t):
                    seen_titles.add(t)
                    titles.append(t)

        # 2) File namespace search queries
        for q in spec.get("queries", []):
            if len(titles) >= per_class_cap * 2:
                break
            data = wikimedia_api_request(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srnamespace": 6,
                    "srlimit": 200,
                },
                session=sess,
                min_delay_s=min_delay_s,
                state=rate_state,
            )
            for item in data.get("query", {}).get("search", []):
                t = item.get("title", "")
                if t and t not in seen_titles and _is_clean_wikimedia_title(t):
                    seen_titles.add(t)
                    titles.append(t)

        print(f"[Wikimedia:{folder}] Collected {len(titles)} candidate titles (existing={already}). Fetching imageinfo ...")

        # 3) Batch imageinfo 40 titles at a time, requesting 1280px thumburl for fast clean download
        for i in range(0, len(titles), 40):
            if wm_added_this_class >= per_class_cap:
                break
            batch = titles[i : i + 40]
            info = wikimedia_api_request(
                {
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1280,
                },
                session=sess,
                min_delay_s=min_delay_s,
                state=rate_state,
            )
            pages = info.get("query", {}).get("pages", {})
            for page_id, pdata in pages.items():
                if wm_added_this_class >= per_class_cap:
                    break
                if str(page_id).startswith("-"):
                    continue
                title = pdata.get("title", "")
                iilist = pdata.get("imageinfo") or []
                if not iilist:
                    continue
                ii = iilist[0]
                mime = str(ii.get("mime", ""))
                if mime not in {"image/jpeg", "image/png"}:
                    continue
                orig_w = int(ii.get("width", 0) or 0)
                orig_h = int(ii.get("height", 0) or 0)
                if min(orig_w, orig_h) < 350:
                    continue
                dl_url = ii.get("thumburl") or ii.get("url")
                if not dl_url:
                    continue

                cand_id = f"wm_{cid:02d}_{page_id}" if cid >= 0 else f"wm_hn_{page_id}"
                if cand_id in seen_ids:
                    continue

                # Polite CDN thumbnail download delay (upload.wikimedia.org is separate from API)
                cdn_delay = min(0.15, min_delay_s)
                now = time.monotonic()
                elapsed = now - rate_state.get("last_cdn_ts", 0.0)
                if elapsed < cdn_delay:
                    time.sleep(cdn_delay - elapsed)
                rate_state["last_cdn_ts"] = time.monotonic()

                try:
                    r = sess.get(dl_url, headers={"User-Agent": WIKIMEDIA_USER_AGENT}, timeout=30)
                    if r.status_code == 429:
                        time.sleep(5.0)
                        continue
                    if r.status_code != 200 or not r.content:
                        continue
                except requests.RequestException:
                    continue

                dest = out_dir / folder / f"{cand_id}.jpg"
                meta = _validate_and_save_jpg(r.content, dest)
                if meta is None:
                    continue
                w, h, sha, dhash_hex = meta
                if sha in seen_sha:
                    dest.unlink(missing_ok=True)
                    continue

                seen_sha.add(sha)
                seen_ids.add(cand_id)
                wm_added_this_class += 1
                total_added += 1
                per_class_added[cid] += 1
                rec = {
                    "candidate_id": cand_id,
                    "source": "wikimedia_commons",
                    "target_class_id": cid,
                    "openimages_prior_boxes": [],
                    "source_tags": [title],
                    "path": str(dest.resolve()),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "dhash64": dhash_hex,
                }
                _append_manifest(manifest_path, rec)

        print(f"  [Wikimedia:{folder}] Saved {wm_added_this_class} images.")

    return {"source": "wikimedia", "added": total_added, "per_class_added": dict(per_class_added)}


# ---------------------------------------------------------------------------
# HuggingFace Public Datasets + Clean Local Stems (Zero Test_V1_Frozen Overlap)
# ---------------------------------------------------------------------------

def _collect_anchor_base_stems_and_hashes(test_v1_dir: Path) -> tuple[set[str], set[str]]:
    """Collect base stems and SHA-256 hashes from Test_V1_Frozen so local harvest never touches test images."""
    stems: set[str] = set()
    hashes: set[str] = set()
    if not test_v1_dir.exists():
        return stems, hashes
    for p in test_v1_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            name = p.name
            base = name.split(".rf.")[0]
            # Strip known prefixes like pub_h2_train_
            base = re.sub(r"^(pub_h2_|pub_pd_|pub_hp_|pub_gs_)(train|valid|val|test)_", "", base)
            stems.add(base)
            hashes.add(compute_sha256(p))
    return stems, hashes


def fetch_hf_and_local_clean(
    out_dir: Path,
    local_v3_dir: Path | None = None,
    test_v1_dir: Path | None = None,
    enable_hf: bool = True,
    max_hf_per_repo: int = 400,
) -> dict[str, Any]:
    """Pull HF wheelchair/CCTV datasets + clean non-test local stems into Tier-1 folders."""
    ensure_tier1_dirs(out_dir)
    manifest_path = out_dir / "manifests" / "candidates_manifest.jsonl"
    seen_ids, seen_sha, _ = _load_existing_manifest(manifest_path)

    test_stems, test_hashes = _collect_anchor_base_stems_and_hashes(test_v1_dir) if test_v1_dir else (set(), set())
    seen_sha.update(test_hashes)

    total_added = 0
    per_source: Counter[str] = Counter()

    # 1) Local clean non-test stems from v3 train/val (already deduplicated & black-border filtered by v3 cleaner)
    if local_v3_dir and local_v3_dir.exists():
        seen_local_base: set[str] = set()
        for split_name in ("train", "val"):
            img_dir = local_v3_dir / split_name / "images"
            lbl_dir = local_v3_dir / split_name / "labels"
            if not img_dir.exists():
                continue
            for img_p in sorted(img_dir.iterdir()):
                if not img_p.is_file() or img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                if img_p.name.startswith("sim_"):
                    continue
                # Extract canonical base stem (strip pub_h2_train_ prefix & .rf.<hash>)
                raw_stem = img_p.name.split(".rf.")[0]
                clean_stem = re.sub(r"^(pub_h2_|pub_pd_)(train|valid|val|test)_", "", raw_stem)
                clean_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", clean_stem).strip("_")
                if not clean_stem or clean_stem in test_stems or clean_stem in seen_local_base:
                    continue
                seen_local_base.add(clean_stem)

                # Determine majority class from existing label (0=patient or 1=doctor)
                target_cls = 1 if "pub_pd_" in img_p.name else 0
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    cls_counts: Counter[int] = Counter()
                    for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                        parts = ln.strip().split()
                        if len(parts) == 5:
                            cls_counts[int(parts[0])] += 1
                    if cls_counts:
                        target_cls = cls_counts.most_common(1)[0][0]
                        if target_cls not in CLASS_FOLDER_MAP:
                            target_cls = 0

                prefix = "local_h2" if "pub_h2_" in img_p.name else "local_pd"
                cand_id = f"{prefix}_{clean_stem}"
                if cand_id in seen_ids:
                    continue

                dest = out_dir / folder_for_class(target_cls) / f"{cand_id}.jpg"
                meta = _validate_and_save_jpg(img_p.read_bytes(), dest)
                if meta is None:
                    continue
                w, h, sha, dhash_hex = meta
                if sha in seen_sha:
                    dest.unlink(missing_ok=True)
                    continue
                seen_sha.add(sha)
                seen_ids.add(cand_id)
                total_added += 1
                per_source[prefix] += 1
                _append_manifest(
                    manifest_path,
                    {
                        "candidate_id": cand_id,
                        "source": prefix,
                        "target_class_id": target_cls,
                        "openimages_prior_boxes": [],
                        "source_tags": [prefix, f"orig_split:{split_name}"],
                        "path": str(dest.resolve()),
                        "width": w,
                        "height": h,
                        "sha256": sha,
                        "dhash64": dhash_hex,
                    },
                )

    # 2) HuggingFace public datasets (zero extra dependencies!)
    if enable_hf:
        token = (os.environ.get("HF_TOKEN") or "").strip() or None
        headers = {"Authorization": f"Bearer {token}"} if token else {}

        # 2a) Falah/wheel-chair-images-annotation4object-detec via HF Datasets Server API
        try:
            offset = 0
            fetched_wc = 0
            while fetched_wc < max_hf_per_repo:
                url = (
                    "https://datasets-server.huggingface.co/rows"
                    f"?dataset=Falah%2Fwheel-chair-images-annotation4object-detec"
                    f"&config=default&split=train&offset={offset}&length=100"
                )
                r = requests.get(url, headers=headers, timeout=30)
                if r.status_code != 200:
                    break
                payload = r.json()
                rows = payload.get("rows", [])
                if not rows:
                    break
                for row_obj in rows:
                    if fetched_wc >= max_hf_per_repo:
                        break
                    ridx = row_obj.get("row_idx", offset)
                    cand_id = f"hf_falah_wc_{ridx:05d}"
                    if cand_id in seen_ids:
                        fetched_wc += 1
                        continue
                    row = row_obj.get("row", {})
                    img_info = row.get("image") or {}
                    src_url = img_info.get("src") if isinstance(img_info, dict) else None
                    if not src_url:
                        continue
                    try:
                        ir = requests.get(src_url, timeout=20)
                        if ir.status_code != 200 or not ir.content:
                            continue
                    except requests.RequestException:
                        continue
                    dest = out_dir / folder_for_class(2) / f"{cand_id}.jpg"
                    meta = _validate_and_save_jpg(ir.content, dest)
                    if meta is None:
                        continue
                    w, h, sha, dhash_hex = meta
                    if sha in seen_sha:
                        dest.unlink(missing_ok=True)
                        continue
                    seen_sha.add(sha)
                    seen_ids.add(cand_id)
                    fetched_wc += 1
                    total_added += 1
                    per_source["hf_falah_wheelchair"] += 1
                    _append_manifest(
                        manifest_path,
                        {
                            "candidate_id": cand_id,
                            "source": "hf_falah_wheelchair",
                            "target_class_id": 2,
                            "openimages_prior_boxes": [],
                            "source_tags": ["wheelchair"],
                            "path": str(dest.resolve()),
                            "width": w,
                            "height": h,
                            "sha256": sha,
                            "dhash64": dhash_hex,
                        },
                    )
                offset += len(rows)
                if len(rows) < 100:
                    break
        except Exception as exc:
            print(f"[HF:Falah/wheelchair] Warning: {exc}")

        # 2b) Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection via huggingface_hub
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi(token=token)
            repo_id = "Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection"
            files = [
                f for f in api.list_repo_files(repo_id, repo_type="dataset")
                if "/images/" in f and f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            for idx, rel in enumerate(sorted(files)[:max_hf_per_repo]):
                cand_id = f"hf_simuletic_cctv_{idx:04d}"
                if cand_id in seen_ids:
                    continue
                local_p = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", token=token))
                dest = out_dir / folder_for_class(0) / f"{cand_id}.jpg"
                meta = _validate_and_save_jpg(local_p.read_bytes(), dest)
                if meta is None:
                    continue
                w, h, sha, dhash_hex = meta
                if sha in seen_sha:
                    dest.unlink(missing_ok=True)
                    continue
                seen_sha.add(sha)
                seen_ids.add(cand_id)
                total_added += 1
                per_source["hf_simuletic_cctv"] += 1
                _append_manifest(
                    manifest_path,
                    {
                        "candidate_id": cand_id,
                        "source": "hf_simuletic_cctv",
                        "target_class_id": 0,
                        "openimages_prior_boxes": [],
                        "source_tags": ["cctv", "patient_fall_or_lying"],
                        "path": str(dest.resolve()),
                        "width": w,
                        "height": h,
                        "sha256": sha,
                        "dhash64": dhash_hex,
                    },
                )
        except Exception as exc:
            print(f"[HF:Simuletic/CCTV] Warning: {exc}")

    return {"source": "hf_and_local", "added": total_added, "per_source": dict(per_source)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest 17-class Real candidates into Tier-1 staging folders.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "v4_staging_by_class")
    parser.add_argument("--local-v3-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3")
    parser.add_argument("--test-v1-dir", type=Path, default=REPO_ROOT / "data" / "hospital_merged_yolo26_v3" / "test")
    parser.add_argument("--oi-per-class-cap", type=int, default=900)
    parser.add_argument("--oi-hard-neg-cap", type=int, default=350)
    parser.add_argument("--oi-splits", nargs="+", default=["validation", "test", "train"])
    parser.add_argument("--wm-per-class-cap", type=int, default=350)
    parser.add_argument("--wm-min-delay", type=float, default=0.6)
    parser.add_argument("--wm-classes", nargs="+", type=int, default=None, help="Optional subset of class IDs for Wikimedia")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-openimages", action="store_true")
    parser.add_argument("--skip-wikimedia", action="store_true")
    parser.add_argument("--skip-hf-local", action="store_true")
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    if not args.skip_hf_local:
        summary["hf_and_local"] = fetch_hf_and_local_clean(
            out_dir=args.out_dir,
            local_v3_dir=args.local_v3_dir,
            test_v1_dir=args.test_v1_dir,
        )
    if not args.skip_openimages:
        summary["openimages"] = fetch_openimages_v4(
            out_dir=args.out_dir,
            per_class_cap=args.oi_per_class_cap,
            hard_neg_cap=args.oi_hard_neg_cap,
            workers=args.workers,
            splits=tuple(args.oi_splits),
        )
    if not args.skip_wikimedia:
        summary["wikimedia"] = fetch_wikimedia_v4(
            out_dir=args.out_dir,
            per_class_cap=args.wm_per_class_cap,
            min_delay_s=args.wm_min_delay,
            target_classes=args.wm_classes,
        )

    report_p = args.out_dir / "manifests" / "harvest_summary.json"
    report_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Harvest complete. Summary saved to {report_p}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
