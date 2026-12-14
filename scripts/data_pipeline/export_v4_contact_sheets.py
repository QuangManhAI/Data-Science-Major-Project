#!/usr/bin/env python3
"""Batch 2 / Task 2.2: Tier-2 Visual Audit Engine (Lowest-Confidence-First Crop Galleries & Contact Sheets).

Exports into `data/v4_visual_audit/`:
  1. `crop_galleries/{cid:02d}_{cname}_lowconf_{idx:03d}.jpg`:
     - 10x10 = 100 crops/sheet sorted ASCENDING by `consensus_conf` so mislabeled outliers jump out immediately!
  2. `contact_sheets/{val_v4_real,test_v4_gold_real,quarantine,by_class/00_patient..16_hospital_chair}/`:
     - 5x4 = 20 full-image annotated sheets with 17-class color-coded boxes, IDs & decision badges.
  3. Declarative patch applicator `apply_human_audit_overrides(records, overrides_json)` supporting:
     - `drop_ids`: list[str]
     - `delete_boxes`: dict[candidate_id, list[box_idx]]
     - `relabel_boxes`: dict[candidate_id, dict[str(box_idx), new_class_id_or_name]]
     - `add_boxes`: dict[candidate_id, list[{"class_id": int, "bbox_yolo": [xc, yc, bw, bh]}]]
     - `force_decision`: dict[candidate_id, decision_str]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_pipeline.v4_schema import (
    ALL_CLASS_IDS,
    CLASS_FOLDER_MAP,
    CLASS_NAMES,
    CLASS_TO_ID,
    NUM_CLASSES,
    yolo_to_xyxy,
)

# 17 distinct high-contrast RGB colors for instant visual scanning
CLASS_COLORS: list[tuple[int, int, int]] = [
    (239, 68, 68),    # 0: patient (red)
    (37, 99, 235),    # 1: doctor (blue)
    (16, 185, 129),   # 2: wheelchair (emerald)
    (245, 158, 11),   # 3: queue_kiosk (amber)
    (139, 92, 246),   # 4: reception_counter (violet)
    (6, 182, 212),    # 5: sanitizer_stand (cyan)
    (220, 38, 38),    # 6: pccc_station (crimson)
    (234, 179, 8),    # 7: medical_waste_bin (yellow)
    (14, 165, 233),   # 8: water_dispenser (sky)
    (20, 184, 166),   # 9: wc_station (teal)
    (107, 114, 128),  # 10: elevator_doors (gray)
    (236, 72, 153),   # 11: hospital_bed (pink)
    (249, 115, 22),   # 12: stretcher_cart (orange)
    (132, 204, 22),   # 13: iv_stand (lime)
    (168, 85, 247),   # 14: medical_trolley (purple)
    (34, 197, 94),    # 15: vital_monitor (green)
    (217, 119, 6),    # 16: hospital_chair (ochre)
]


def _resolve_class_id(val: int | str) -> int:
    if isinstance(val, int):
        if 0 <= val < NUM_CLASSES:
            return val
        raise ValueError(f"Invalid class_id: {val}")
    s = str(val).strip()
    if s.isdigit():
        return _resolve_class_id(int(s))
    if s in CLASS_TO_ID:
        return CLASS_TO_ID[s]
    raise ValueError(f"Unknown class label: {val}")


def apply_human_audit_overrides(
    records: list[dict[str, Any]],
    overrides: dict[str, Any] | Path | None,
) -> list[dict[str, Any]]:
    """Apply declarative human/reviewer visual audit overrides to auto-labeled records."""
    if overrides is None:
        return [copy.deepcopy(r) for r in records]

    if isinstance(overrides, (str, Path)):
        p = Path(overrides)
        if not p.exists():
            return [copy.deepcopy(r) for r in records]
        ov = json.loads(p.read_text(encoding="utf-8"))
    else:
        ov = overrides

    drop_ids = set(ov.get("drop_ids") or [])
    delete_boxes = ov.get("delete_boxes") or {}
    relabel_boxes = ov.get("relabel_boxes") or {}
    add_boxes = ov.get("add_boxes") or {}
    force_decision = ov.get("force_decision") or {}

    patched: list[dict[str, Any]] = []
    for rec in records:
        cid = str(rec.get("candidate_id", ""))
        if cid in drop_ids:
            continue
        new_rec = copy.deepcopy(rec)
        boxes = list(new_rec.get("boxes") or [])

        # 1) Relabel boxes by index before deletion so indices match rendered sheet
        if cid in relabel_boxes:
            for idx_k, new_cls_val in relabel_boxes[cid].items():
                bi = int(idx_k)
                if 0 <= bi < len(boxes):
                    nc = _resolve_class_id(new_cls_val)
                    boxes[bi]["class_id"] = nc
                    boxes[bi]["class_name"] = CLASS_NAMES[nc]
                    boxes[bi]["consensus_conf"] = 1.0
                    boxes[bi]["human_edited"] = True

        # 2) Delete boxes by index
        if cid in delete_boxes:
            del_set = {int(i) for i in delete_boxes[cid]}
            boxes = [b for i, b in enumerate(boxes) if i not in del_set]

        # 3) Add missing boxes
        if cid in add_boxes:
            for ab in add_boxes[cid]:
                nc = _resolve_class_id(ab["class_id"])
                boxes.append(
                    {
                        "class_id": nc,
                        "class_name": CLASS_NAMES[nc],
                        "bbox_yolo": [float(v) for v in ab["bbox_yolo"]],
                        "source": "human_audit_override",
                        "source_priority": 0,
                        "consensus_conf": 1.0,
                        "human_edited": True,
                    }
                )

        new_rec["boxes"] = boxes
        if cid in force_decision:
            new_rec["decision"] = str(force_decision[cid])
            if new_rec["decision"] in {"AUTO_ACCEPT_EXHAUSTIVE", "HARD_NEGATIVE"}:
                new_rec["annotated_classes"] = list(ALL_CLASS_IDS)

        if boxes:
            new_rec["min_box_conf"] = round(min(float(b.get("consensus_conf", 1.0)) for b in boxes), 4)
        else:
            new_rec["min_box_conf"] = 1.0

        patched.append(new_rec)
    return patched


def render_crop_galleries(
    records: list[dict[str, Any]],
    out_dir: Path,
    grid_cols: int = 10,
    grid_rows: int = 10,
    cell_size: int = 160,
    max_sheets_per_class: int = 3,
) -> dict[str, list[str]]:
    """Render 10x10 lowest-confidence-first crop galleries per class into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_by_cls: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        if rec.get("decision") == "AUTO_REJECT":
            continue
        img_p = Path(rec["path"])
        if not img_p.exists():
            continue
        for b_idx, box in enumerate(rec.get("boxes") or []):
            cid = int(box["class_id"])
            if 0 <= cid < NUM_CLASSES:
                crops_by_cls[cid].append(
                    {
                        "candidate_id": rec["candidate_id"],
                        "path": img_p,
                        "box_idx": b_idx,
                        "bbox_yolo": box["bbox_yolo"],
                        "consensus_conf": float(box.get("consensus_conf", 0.5)),
                        "source": str(box.get("source", "")),
                    }
                )

    per_sheet = grid_cols * grid_rows
    header_h = 22
    tile_h = cell_size + header_h
    exported: dict[str, list[str]] = {}

    for cls_id in range(NUM_CLASSES):
        items = crops_by_cls.get(cls_id, [])
        if not items:
            continue
        # Sort ASCENDING by consensus_conf -> worst/riskiest crops appear FIRST on sheet 001!
        items.sort(key=lambda x: (x["consensus_conf"], x["candidate_id"], x["box_idx"]))
        cname = CLASS_NAMES[cls_id]
        color = CLASS_COLORS[cls_id]
        sheets: list[str] = []

        n_sheets = min(max_sheets_per_class, math.ceil(len(items) / per_sheet))
        for s_idx in range(n_sheets):
            chunk = items[s_idx * per_sheet : (s_idx + 1) * per_sheet]
            canvas = Image.new("RGB", (grid_cols * cell_size, grid_rows * tile_h + 34), (20, 22, 26))
            draw = ImageDraw.Draw(canvas)
            banner = (
                f"CROP GALLERY [{cls_id:02d}:{cname}] | Sheet {s_idx + 1}/{n_sheets} "
                f"| Sorted LOWEST-CONFIDENCE FIRST (total={len(items)} crops)"
            )
            draw.rectangle([0, 0, canvas.width, 32], fill=color)
            draw.text((10, 9), banner, fill=(255, 255, 255))

            for pos, item in enumerate(chunk):
                r, c = divmod(pos, grid_cols)
                x0 = c * cell_size
                y0 = 34 + r * tile_h
                try:
                    with Image.open(item["path"]) as im:
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = rgb.size
                    bx1, by1, bx2, by2 = yolo_to_xyxy(*item["bbox_yolo"])
                    pad_x, pad_y = (bx2 - bx1) * 0.12, (by2 - by1) * 0.12
                    px1 = max(0, int((bx1 - pad_x) * w))
                    py1 = max(0, int((by1 - pad_y) * h))
                    px2 = min(w, max(px1 + 8, int((bx2 + pad_x) * w)))
                    py2 = min(h, max(py1 + 8, int((by2 + pad_y) * h)))
                    crop = ImageOps.contain(rgb.crop((px1, py1, px2, py2)), (cell_size - 4, cell_size - 4))
                    ox = x0 + (cell_size - crop.width) // 2
                    oy = y0 + header_h + (cell_size - crop.height) // 2
                    canvas.paste(crop, (ox, oy))
                except Exception:
                    draw.rectangle([x0 + 2, y0 + header_h + 2, x0 + cell_size - 2, y0 + tile_h - 2], fill=(60, 20, 20))

                draw.rectangle([x0, y0, x0 + cell_size - 1, y0 + header_h - 1], fill=(35, 39, 46))
                short_id = str(item["candidate_id"])[-12:]
                lbl = f"{short_id}#{item['box_idx']} {item['consensus_conf']:.2f}"
                draw.text((x0 + 4, y0 + 5), lbl, fill=(240, 240, 240))
                draw.rectangle([x0, y0, x0 + cell_size - 1, y0 + tile_h - 1], outline=(55, 60, 70), width=1)

            out_p = out_dir / f"{cls_id:02d}_{cname}_lowconf_{s_idx + 1:03d}.jpg"
            canvas.save(out_p, format="JPEG", quality=88)
            sheets.append(str(out_p))
        exported[CLASS_FOLDER_MAP[cls_id]] = sheets
    return exported


def render_contact_sheets(
    records: list[dict[str, Any]],
    out_dir: Path,
    sheet_prefix: str = "sheet",
    grid_cols: int = 5,
    grid_rows: int = 4,
    cell_w: int = 360,
    cell_h: int = 270,
    max_sheets: int = 50,
) -> list[str]:
    """Render 5x4 color-coded annotated full-image Contact Sheets with candidate IDs & box indices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = grid_cols * grid_rows
    header_h = 24
    tile_h = cell_h + header_h
    sheets: list[str] = []

    if not records:
        return sheets

    n_sheets = min(max_sheets, math.ceil(len(records) / per_sheet))
    for s_idx in range(n_sheets):
        chunk = records[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        canvas = Image.new("RGB", (grid_cols * cell_w, grid_rows * tile_h + 32), (18, 20, 24))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas.width, 30], fill=(30, 41, 59))
        draw.text(
            (10, 8),
            f"CONTACT SHEET [{sheet_prefix}] {s_idx + 1}/{n_sheets} ({len(chunk)} imgs)",
            fill=(255, 255, 255),
        )

        for pos, rec in enumerate(chunk):
            r, c = divmod(pos, grid_cols)
            x0 = c * cell_w
            y0 = 32 + r * tile_h
            img_p = Path(rec["path"])
            try:
                with Image.open(img_p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                resized = ImageOps.contain(rgb, (cell_w - 4, cell_h - 4))
                ox = x0 + (cell_w - resized.width) // 2
                oy = y0 + header_h + (cell_h - resized.height) // 2
                canvas.paste(resized, (ox, oy))

                # Draw every box with color + index + short class name
                rw, rh = resized.size
                for bi, box in enumerate(rec.get("boxes") or []):
                    cls_id = int(box["class_id"])
                    color = CLASS_COLORS[cls_id % NUM_CLASSES]
                    bx1, by1, bx2, by2 = yolo_to_xyxy(*box["bbox_yolo"])
                    px1 = ox + int(bx1 * rw)
                    py1 = oy + int(by1 * rh)
                    px2 = ox + int(bx2 * rw)
                    py2 = oy + int(by2 * rh)
                    draw.rectangle([px1, py1, px2, py2], outline=color, width=2)
                    tag = f"{bi}:{cls_id}:{CLASS_NAMES[cls_id][:6]}"
                    draw.rectangle([px1, max(oy, py1 - 13), min(ox + rw, px1 + len(tag) * 6 + 4), py1], fill=color)
                    draw.text((px1 + 2, max(oy, py1 - 12)), tag, fill=(255, 255, 255))
            except Exception:
                draw.rectangle([x0 + 2, y0 + header_h + 2, x0 + cell_w - 2, y0 + tile_h - 2], fill=(60, 20, 20))

            dec = str(rec.get("decision", ""))[:14]
            short_id = str(rec.get("candidate_id", ""))[-22:]
            badge = f"{short_id} | {dec} ({len(rec.get('boxes') or [])}b)"
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(34, 38, 46))
            draw.text((x0 + 5, y0 + 5), badge, fill=(235, 240, 245))
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + tile_h - 1], outline=(55, 62, 74), width=1)

        out_p = out_dir / f"{sheet_prefix}_{s_idx + 1:03d}.jpg"
        canvas.save(out_p, format="JPEG", quality=88)
        sheets.append(str(out_p))
    return sheets


def export_all_visual_audit(
    records: list[dict[str, Any]],
    audit_dir: Path,
    overrides_path: Path | None = None,
    split_assignments: dict[str, str] | None = None,
    max_crop_sheets_per_class: int = 3,
    max_by_class_sheets: int = 5,
) -> dict[str, Any]:
    """Export full Tier-2 visual audit suite (`crop_galleries/` + `contact_sheets/`)."""
    patched = apply_human_audit_overrides(records, overrides_path)
    crop_dir = audit_dir / "crop_galleries"
    cs_dir = audit_dir / "contact_sheets"

    crop_summary = render_crop_galleries(
        patched,
        crop_dir,
        max_sheets_per_class=max_crop_sheets_per_class,
    )

    quarantine_recs = sorted(
        [r for r in patched if r.get("decision") == "QUARANTINE_REVIEW"],
        key=lambda r: float(r.get("min_box_conf", 0.0)),
    )
    q_sheets = render_contact_sheets(quarantine_recs, cs_dir / "quarantine", sheet_prefix="quarantine", max_sheets=25)

    split_sheets: dict[str, list[str]] = {}
    if split_assignments:
        for split_name in ("val_v4_real", "test_v4_gold_real"):
            s_recs = [r for r in patched if split_assignments.get(r["candidate_id"]) == split_name]
            s_recs.sort(key=lambda r: (float(r.get("min_box_conf", 1.0)), r["candidate_id"]))
            split_sheets[split_name] = render_contact_sheets(
                s_recs, cs_dir / split_name, sheet_prefix=split_name, max_sheets=50
            )

    by_class_sheets: dict[str, list[str]] = {}
    for cls_id in range(NUM_CLASSES):
        c_recs = [
            r for r in patched
            if r.get("decision") != "AUTO_REJECT"
            and any(int(b["class_id"]) == cls_id for b in (r.get("boxes") or []))
        ]
        c_recs.sort(key=lambda r: (float(r.get("min_box_conf", 1.0)), r["candidate_id"]))
        if c_recs:
            folder = CLASS_FOLDER_MAP[cls_id]
            by_class_sheets[folder] = render_contact_sheets(
                c_recs,
                cs_dir / "by_class" / folder,
                sheet_prefix=folder,
                max_sheets=max_by_class_sheets,
            )

    # Ensure overrides template exists for easy editing
    ov_template = audit_dir / "v4_human_audit_overrides.json"
    if not ov_template.exists():
        ov_template.write_text(
            json.dumps(
                {
                    "drop_ids": [],
                    "delete_boxes": {},
                    "relabel_boxes": {},
                    "add_boxes": {},
                    "force_decision": {},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "total_records_after_overrides": len(patched),
        "crop_galleries": {k: len(v) for k, v in crop_summary.items()},
        "quarantine_sheets": len(q_sheets),
        "split_sheets": {k: len(v) for k, v in split_sheets.items()},
        "by_class_sheets": {k: len(v) for k, v in by_class_sheets.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Tier-2 Crop Galleries & Contact Sheets for Dataset v4_gold.")
    parser.add_argument(
        "--autolabel-manifest",
        type=Path,
        default=REPO_ROOT / "data" / "v4_staging_by_class" / "manifests" / "autolabel_results.jsonl",
    )
    parser.add_argument("--audit-dir", type=Path, default=REPO_ROOT / "data" / "v4_visual_audit")
    parser.add_argument(
        "--overrides-json",
        type=Path,
        default=REPO_ROOT / "data" / "v4_visual_audit" / "v4_human_audit_overrides.json",
    )
    parser.add_argument("--split-assignments-json", type=Path, default=None)
    parser.add_argument("--max-crop-sheets-per-class", type=int, default=3)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    with args.autolabel_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    split_map = None
    if args.split_assignments_json and args.split_assignments_json.exists():
        split_map = json.loads(args.split_assignments_json.read_text(encoding="utf-8"))

    summary = export_all_visual_audit(
        records=records,
        audit_dir=args.audit_dir,
        overrides_path=args.overrides_json,
        split_assignments=split_map,
        max_crop_sheets_per_class=args.max_crop_sheets_per_class,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
