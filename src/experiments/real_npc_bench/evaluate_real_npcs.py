"""Quantitative Sim-to-Real evaluation & visual comparison table generator for 14 real-human HSRD-100 NPCs.

Evaluates:
  1. SFace (128-D) Real DSLR <-> Godot Portrait/2m facial identity fidelity (+ Real<->Real ceiling)
  2. OSNet x0.25 MSMT17 (512-D) Real/Studio Cover <-> Godot full-body ReID fidelity + Godot cross-view consistency
  3. YuNet face detectability on real DSLR photos, Godot portraits (0.9m), and Godot corridor (2m, 3m)
  4. YOLO26s COCO person detection across 4 distances (2,3,4,5m) x 4 yaws (0,45,90,180 deg)
  5. Hospital YOLO v6 (17-class deployed model) patient/doctor detection & domain gap vs Studio Cover
  6. 3D geometry & Godot deployment readiness (height accuracy vs real person, grounding, tris, GLB MB)
  7. Composite Real-NPC Selection Score (0-100) + Baseline Rocketbox (human_m06) reference

Outputs:
  - experiments/results/real_npc_bench/evaluation_results.json
  - experiments/results/real_npc_bench/evaluation_summary.csv
  - docs/AI-Human-logs/huy/feat/use-exist-npc/images/
      01_real_5photos_part1.jpg, 01_real_5photos_part2.jpg
      02_compare_real_intro_godot_angles_part1.jpg, 02_compare_real_intro_godot_angles_part2.jpg
      03_compare_godot_distances_part1.jpg, 03_compare_godot_distances_part2.jpg
      04_selection_score_chart.png
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Allow importing production identity models (YuNet, SFace, OSNet x0.25)
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "sim_vision" / "python"))

from identity.models import FaceModel, FaceRecognizer, ReidModel  # noqa: E402
from ultralytics import YOLO  # noqa: E402

CANDIDATES_JSON = REPO_ROOT / "experiments/results/real_npc_bench/selected_14_candidates.json"
GLB_META_JSON = REPO_ROOT / "experiments/results/real_npc_bench/glb_meta.json"
CAPTURE_JSON = REPO_ROOT / "experiments/results/real_npc_bench/godot_renders/capture_manifest.json"
OUT_JSON = REPO_ROOT / "experiments/results/real_npc_bench/evaluation_results.json"
OUT_CSV = REPO_ROOT / "experiments/results/real_npc_bench/evaluation_summary.csv"
IMG_OUT_DIR = REPO_ROOT / "docs/AI-Human-logs/huy/feat/use-exist-npc/images"

YOLO_COCO_PT = REPO_ROOT / "yolo26s.pt"
YOLO_HOSP_PT = REPO_ROOT / "models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt"


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def crop_box(bgr: np.ndarray, box: list[float], pad: float = 0.02) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    x1 = max(0, int(x1 - bw * pad))
    y1 = max(0, int(y1 - bh * pad))
    x2 = min(w, int(x2 + bw * pad))
    y2 = min(h, int(y2 + bh * pad))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return bgr[y1:y2, x1:x2]


def best_coco_person(model: YOLO, bgr: np.ndarray, gt_box: list[float] | None = None, conf: float = 0.25, center_only: bool = False) -> dict:
    h, w = bgr.shape[:2]
    res = model.predict(bgr, conf=conf, classes=[0], verbose=False)[0]
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            b = [float(v) for v in xyxy]
            if center_only:
                cx = 0.5 * (b[0] + b[2])
                if not (0.20 * w <= cx <= 0.80 * w):
                    continue
            io = iou_xyxy(b, gt_box) if gt_box else 1.0
            dets.append({"box": b, "conf": float(cf), "iou": float(io)})
    if not dets:
        return {"hit": False, "conf": 0.0, "iou": 0.0, "box": None}
    if gt_box:
        tp = [d for d in dets if d["iou"] >= 0.5]
        best = max(tp, key=lambda d: d["conf"]) if tp else max(dets, key=lambda d: d["iou"])
        return {"hit": best["iou"] >= 0.5, "conf": best["conf"] if best["iou"] >= 0.5 else 0.0, "iou": best["iou"], "box": best["box"], "raw_top_conf": max(d["conf"] for d in dets)}
    best = max(dets, key=lambda d: d["conf"])
    return {"hit": True, "conf": best["conf"], "iou": 1.0, "box": best["box"]}


def best_hosp_v6(model: YOLO, bgr: np.ndarray, gt_box: list[float] | None = None, conf: float = 0.25, center_only: bool = False) -> dict:
    h, w = bgr.shape[:2]
    names = model.names
    res = model.predict(bgr, conf=conf, verbose=False)[0]
    human_labels = {"patient", "doctor", "nurse", "person", "visitor"}
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for xyxy, cf, cid in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
        ):
            lbl = str(names[int(cid)]).lower()
            if lbl not in human_labels:
                continue
            b = [float(v) for v in xyxy]
            if center_only:
                cx = 0.5 * (b[0] + b[2])
                if not (0.20 * w <= cx <= 0.80 * w):
                    continue
            io = iou_xyxy(b, gt_box) if gt_box else 1.0
            dets.append({"box": b, "conf": float(cf), "iou": float(io), "label": lbl})
    if not dets:
        return {"hit_human": False, "hit_patient": False, "hit_doctor": False, "conf": 0.0, "label": "none", "iou": 0.0, "box": None}
    tp = [d for d in dets if (d["iou"] >= 0.5 if gt_box else True)]
    if not tp:
        best = max(dets, key=lambda d: d["iou"])
        return {"hit_human": False, "hit_patient": False, "hit_doctor": False, "conf": 0.0, "label": best["label"], "iou": best["iou"], "box": best["box"]}
    best = max(tp, key=lambda d: d["conf"])
    return {
        "hit_human": True,
        "hit_patient": best["label"] == "patient",
        "hit_doctor": best["label"] == "doctor",
        "conf": best["conf"],
        "label": best["label"],
        "iou": best["iou"],
        "box": best["box"],
    }


def detect_best_face(face_det: FaceModel, bgr: np.ndarray):
    faces = face_det.detect(bgr)
    if not faces:
        return None
    return max(faces, key=lambda f: f.score)


def fit_tile(im: Image.Image, tw: int, th: int, bg=(22, 24, 28)) -> Image.Image:
    canvas = Image.new("RGB", (tw, th), bg)
    c = im.copy()
    c.thumbnail((tw, th), Image.Resampling.LANCZOS)
    canvas.paste(c, ((tw - c.width) // 2, (th - c.height) // 2))
    return canvas


def draw_annotated_frame(img_path: str, coco_d: dict, v6_d: dict, face_score: float, gt_box: list[float] | None = None) -> Image.Image:
    bgr = cv2.imread(img_path)
    if gt_box:
        x1, y1, x2, y2 = [int(v) for v in gt_box]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (180, 180, 180), 1)
    if coco_d.get("box") and coco_d.get("hit"):
        x1, y1, x2, y2 = [int(v) for v in coco_d["box"]]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (60, 220, 90), 2)
    if v6_d.get("box") and v6_d.get("hit_human"):
        x1, y1, x2, y2 = [int(v) for v in v6_d["box"]]
        col = (255, 190, 40) if v6_d["label"] == "patient" else (60, 120, 255)
        cv2.rectangle(bgr, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), col, 2)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    f = load_font(16)
    tag = f"COCO:{coco_d['conf']:.2f} | v6:{v6_d['label'][:3]} {v6_d['conf']:.2f}"
    if face_score > 0:
        tag += f" | F:{face_score:.2f}"
    draw.rectangle([(0, im.height - 24), (im.width, im.height)], fill=(15, 18, 24))
    draw.text((6, im.height - 21), tag, fill=(240, 245, 255), font=f)
    return im


def make_real_5photos_grids(records: list[dict], eval_by_id: dict[str, dict]) -> list[str]:
    """Generate 2 clean grids proving >=5 crisp frontal DSLR real photos for all 14 candidates."""
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    f_hdr = load_font(20)
    f_sub = load_font(15)
    f_lbl = load_font(14)

    tw, th = 220, 260
    left_w = 230
    header_h = 66
    row_h = th + 24

    for part_idx, chunk in enumerate([records[:7], records[7:]], start=1):
        W = left_w + 5 * (tw + 8) + 12
        H = header_h + len(chunk) * row_h + 12
        canvas = Image.new("RGB", (W, H), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (W, header_h)], fill=(28, 34, 46))
        draw.text(
            (14, 10),
            f"Minh chung >=5 anh nguoi that DSLR (HSRD-100, CC BY 4.0) — Phan {part_idx}/2",
            fill=(245, 248, 255),
            font=f_hdr,
        )
        col_titles = ["Cam A05 (Chinh dien)", "Cam A04 (Truoc trai)", "Cam A06 (Truoc phai)", "Cam A03 (3/4 can mat)", "Cam FA02 (Goc 45 phai)"]
        for c_i, ct in enumerate(col_titles):
            cx = left_w + c_i * (tw + 8) + 4
            draw.text((cx, 42), ct, fill=(170, 210, 255), font=f_lbl)

        for r_i, rec in enumerate(chunk):
            pid = rec["pose_id"]
            ev = eval_by_id[pid]
            demo = rec.get("demographics", {})
            y0 = header_h + r_i * row_h + 8
            draw.rectangle([(6, y0), (left_w - 8, y0 + th)], fill=(26, 30, 38), outline=(55, 65, 82))
            lines = [
                f"#{ev['rank']} {pid}",
                f"Person: {rec['person_id']}",
                f"{demo.get('ethnicity','?')} | {demo.get('age','?')}t | {demo.get('height_cm','?')}cm",
                f"Metadata sex: {demo.get('sex','?')}",
                f"Photos: {ev['real_photo_count']} DSLR",
                f"YuNet real: {ev['yunet_real_hits']}/{ev['real_photo_count']}",
                f"Real SFace: {ev['sface_real_to_real']:.2f}",
                f"Score: {ev['selection_score']:.1f}/100",
            ]
            for li, ln in enumerate(lines):
                col = (120, 240, 160) if li in (0, 7) else (220, 226, 236)
                draw.text((14, y0 + 10 + li * 26), ln, fill=col, font=f_sub if li == 0 else f_lbl)

            fdir = Path(rec["frontal_photos_dir"])
            photos = rec.get("frontal_photos", [])[:5]
            for c_i, fn in enumerate(photos):
                im = Image.open(fdir / fn).convert("RGB")
                tile = fit_tile(im, tw, th)
                x0 = left_w + c_i * (tw + 8)
                canvas.paste(tile, (x0, y0))
                draw.rectangle([(x0, y0), (x0 + tw, y0 + th)], outline=(60, 70, 88))

        out_p = IMG_OUT_DIR / f"01_real_5photos_part{part_idx}.jpg"
        canvas.save(out_p, quality=88)
        saved_paths.append(str(out_p))
    return saved_paths


def make_real_intro_godot_angles_grids(records: list[dict], eval_by_id: dict[str, dict], cap_by_id: dict[str, dict]) -> list[str]:
    """Table: Real DSLR | Studio Intro NPC | Godot Portrait 0° | Godot 2m (0°, 45°, 90°, 180°)."""
    saved_paths = []
    f_hdr = load_font(20)
    f_col = load_font(14)
    f_lbl = load_font(13)

    tw, th = 212, 212
    left_w = 216
    header_h = 64
    row_h = th + 18
    cols = [
        "1. Nguoi that (DSLR A05)",
        "2. NPC Studio Cover",
        "3. Godot 0.9m (0°)",
        "4. Godot 2m — 0° (Truoc)",
        "5. Godot 2m — 45° (Cheo)",
        "6. Godot 2m — 90° (Ngang)",
        "7. Godot 2m — 180° (Sau)",
    ]

    for part_idx, chunk in enumerate([records[:7], records[7:]], start=1):
        W = left_w + len(cols) * (tw + 6) + 12
        H = header_h + len(chunk) * row_h + 12
        canvas = Image.new("RGB", (W, H), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (W, header_h)], fill=(26, 32, 46))
        draw.text(
            (14, 10),
            f"So sanh: Nguoi that | NPC Gioi thieu | Godot Deploy theo goc (0°, 45°, 90°, 180° @ 2m) — Phan {part_idx}/2",
            fill=(245, 248, 255),
            font=f_hdr,
        )
        for ci, ct in enumerate(cols):
            draw.text((left_w + ci * (tw + 6) + 4, 40), ct, fill=(165, 215, 255), font=f_col)

        for ri, rec in enumerate(chunk):
            pid = rec["pose_id"]
            ev = eval_by_id[pid]
            cap = cap_by_id[pid]
            y0 = header_h + ri * row_h + 6
            draw.rectangle([(6, y0), (left_w - 6, y0 + th)], fill=(25, 29, 38), outline=(55, 65, 82))
            info = [
                f"#{ev['rank']} {pid}",
                f"Score: {ev['selection_score']:.1f}/100",
                f"SFace R->S: {ev['sface_real_to_sim_portrait']:.3f}",
                f"OSNet R->S: {ev['osnet_real_to_sim']:.3f}",
                f"COCO Rec/Cf: {ev['coco_recall']:.0%} / {ev['coco_mean_conf']:.2f}",
                f"Hosp v6 Rec: {ev['v6_human_recall']:.0%} ({ev['v6_mean_conf']:.2f})",
                f"YuNet 0.9/2m: {ev['yunet_portrait_conf']:.2f} / {ev['yunet_2m_conf']:.2f}",
                f"H={ev['godot_height_m']:.2f}m | {ev['glb_size_mb']:.1f}MB",
            ]
            for li, ln in enumerate(info):
                col = (120, 245, 165) if li in (0, 1) else (225, 230, 240)
                draw.text((12, y0 + 8 + li * 23), ln, fill=col, font=f_col if li < 2 else f_lbl)

            fdir = Path(rec["frontal_photos_dir"])
            real_im = Image.open(fdir / rec["frontal_photos"][0]).convert("RGB")
            cover_im = Image.open(REPO_ROOT / rec["cover_path"]).convert("RGB")
            port_im = Image.open(cap["portraits"][0]["image"]).convert("RGB")
            grid_map = {(g["distance_m"], g["yaw_deg"]): g for g in cap["grid"]}

            tiles = [real_im, cover_im, port_im]
            for yaw in [0.0, 45.0, 90.0, 180.0]:
                g = grid_map[(2.0, yaw)]
                f_ev = ev["frame_evals"][f"d2.0_y{int(yaw)}"]
                tiles.append(draw_annotated_frame(g["image"], f_ev["coco"], f_ev["v6"], f_ev["yunet_conf"], g["gt_box"]))

            for ci, tim in enumerate(tiles):
                x0 = left_w + ci * (tw + 6)
                canvas.paste(fit_tile(tim, tw, th), (x0, y0))
                draw.rectangle([(x0, y0), (x0 + tw, y0 + th)], outline=(58, 68, 86))

        out_p = IMG_OUT_DIR / f"02_compare_real_intro_godot_angles_part{part_idx}.jpg"
        canvas.save(out_p, quality=88)
        saved_paths.append(str(out_p))
    return saved_paths


def make_godot_distances_grids(records: list[dict], eval_by_id: dict[str, dict], cap_by_id: dict[str, dict]) -> list[str]:
    """Table: Real DSLR | Studio Cover | Godot 2m, 3m, 4m, 5m (0° frontal) with COCO + Hospital v6 + YuNet boxes."""
    saved_paths = []
    f_hdr = load_font(20)
    f_col = load_font(14)
    f_lbl = load_font(13)

    tw, th = 225, 200
    left_w = 216
    header_h = 64
    row_h = th + 16
    cols = [
        "1. Nguoi that (A04)",
        "2. NPC Studio Cover",
        "3. Godot 2.0m (0°)",
        "4. Godot 3.0m (0°)",
        "5. Godot 4.0m (0°)",
        "6. Godot 5.0m (0°)",
    ]

    for part_idx, chunk in enumerate([records[:7], records[7:]], start=1):
        W = left_w + len(cols) * (tw + 6) + 12
        H = header_h + len(chunk) * row_h + 12
        canvas = Image.new("RGB", (W, H), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (W, header_h)], fill=(26, 32, 46))
        draw.text(
            (14, 10),
            f"So sanh theo khoang cach trong Godot (2m -> 5m, RobotCamera FOV 70°, h=1.2m) — Phan {part_idx}/2",
            fill=(245, 248, 255),
            font=f_hdr,
        )
        for ci, ct in enumerate(cols):
            draw.text((left_w + ci * (tw + 6) + 4, 40), ct, fill=(165, 215, 255), font=f_col)

        for ri, rec in enumerate(chunk):
            pid = rec["pose_id"]
            ev = eval_by_id[pid]
            cap = cap_by_id[pid]
            y0 = header_h + ri * row_h + 6
            draw.rectangle([(6, y0), (left_w - 6, y0 + th)], fill=(25, 29, 38), outline=(55, 65, 82))
            dc = ev["coco_conf_by_dist"]
            dv = ev["v6_conf_by_dist"]
            info = [
                f"#{ev['rank']} {pid}",
                f"Score: {ev['selection_score']:.1f}/100",
                f"COCO 2/3/4/5m:",
                f"  {dc['2.0']:.2f} / {dc['3.0']:.2f} / {dc['4.0']:.2f} / {dc['5.0']:.2f}",
                f"Hosp v6 2/3/4/5m:",
                f"  {dv['2.0']:.2f} / {dv['3.0']:.2f} / {dv['4.0']:.2f} / {dv['5.0']:.2f}",
                f"OSNet 2m<->4m: {ev['osnet_sim_2m_4m']:.3f}",
                f"Yaw drop dConf: {ev['coco_yaw_drop']:.3f}",
            ]
            for li, ln in enumerate(info):
                col = (120, 245, 165) if li in (0, 1) else (225, 230, 240)
                draw.text((12, y0 + 8 + li * 22), ln, fill=col, font=f_col if li < 2 else f_lbl)

            fdir = Path(rec["frontal_photos_dir"])
            photo_idx = 1 if len(rec["frontal_photos"]) > 1 else 0
            real_im = Image.open(fdir / rec["frontal_photos"][photo_idx]).convert("RGB")
            cover_im = Image.open(REPO_ROOT / rec["cover_path"]).convert("RGB")
            grid_map = {(g["distance_m"], g["yaw_deg"]): g for g in cap["grid"]}

            tiles = [real_im, cover_im]
            for dist in [2.0, 3.0, 4.0, 5.0]:
                g = grid_map[(dist, 0.0)]
                f_ev = ev["frame_evals"][f"d{dist:.1f}_y0"]
                tiles.append(draw_annotated_frame(g["image"], f_ev["coco"], f_ev["v6"], f_ev["yunet_conf"], g["gt_box"]))

            for ci, tim in enumerate(tiles):
                x0 = left_w + ci * (tw + 6)
                canvas.paste(fit_tile(tim, tw, th), (x0, y0))
                draw.rectangle([(x0, y0), (x0 + tw, y0 + th)], outline=(58, 68, 86))

        out_p = IMG_OUT_DIR / f"03_compare_godot_distances_part{part_idx}.jpg"
        canvas.save(out_p, quality=88)
        saved_paths.append(str(out_p))
    return saved_paths


def make_score_bar_chart(eval_rows: list[dict], baseline_row: dict | None) -> str:
    """Clean horizontal stacked-component bar chart comparing all 14 real NPCs + Rocketbox baseline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(eval_rows)
    if baseline_row:
        rows.append(baseline_row)

    labels = [
        f"#{r['rank']} {r['pose_id']} ({r['ethnicity'][:4]}, {r['age']}y)"
        if not r.get("is_baseline")
        else "BASELINE Rocketbox (human_m06)"
        for r in rows
    ][::-1]
    rev = rows[::-1]

    comps = [
        ("SFace Real->Sim (20)", [r["sub_sface"] * 20 for r in rev], "#4C9AFF"),
        ("OSNet ReID (20)", [r["sub_osnet"] * 20 for r in rev], "#36B37E"),
        ("YOLO26s COCO (20)", [r["sub_coco"] * 20 for r in rev], "#FFAB00"),
        ("Hospital YOLO v6 (15)", [r["sub_v6"] * 15 for r in rev], "#FF5630"),
        ("YuNet Face (15)", [r["sub_yunet"] * 15 for r in rev], "#998DD9"),
        ("3D Readiness (10)", [r["sub_asset"] * 10 for r in rev], "#00B8D9"),
    ]

    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=150)
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for name, vals, col in comps:
        arr = np.array(vals)
        ax.barh(y, arr, left=left, label=name, color=col, edgecolor="white", linewidth=0.5)
        left += arr

    for i, tot in enumerate(left):
        ax.text(tot + 0.8, y[i], f"{tot:.1f}", va="center", fontsize=9, fontweight="bold", color="#222")

    ax.axvline(75.0, color="#006644", linestyle="--", linewidth=1.2, alpha=0.8, label="Tier-1 Cutoff (75)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Real-NPC Selection Score (0 - 100)", fontsize=10.5, fontweight="bold")
    ax.set_title("Sim-to-Real Selection Score: 14 HSRD-100 Real Humans vs Rocketbox Baseline", fontsize=12, fontweight="bold", pad=48)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), fontsize=8.5, ncol=4, frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.subplots_adjust(top=0.84, left=0.28, right=0.97, bottom=0.09)
    out_p = IMG_OUT_DIR / "04_selection_score_chart.png"
    fig.savefig(out_p)
    plt.close(fig)
    return str(out_p)


def main() -> None:
    candidates = json.loads(CANDIDATES_JSON.read_text(encoding="utf-8"))
    glb_meta = {m["pose_id"]: m for m in json.loads(GLB_META_JSON.read_text(encoding="utf-8"))}
    captures = json.loads(CAPTURE_JSON.read_text(encoding="utf-8"))
    cap_by_id = {c["pose_id"]: c for c in captures}

    print("Loading evaluation models (YuNet, SFace, OSNet x0.25, YOLO26s COCO, Hospital YOLO v6)...", flush=True)
    face_det = FaceModel(score_threshold=0.5)  # detect down to 0.5, count production hits >= 0.6
    face_rec = FaceRecognizer()
    reid = ReidModel(variant="x0_25", device="cpu")
    yolo_coco = YOLO(str(YOLO_COCO_PT))
    yolo_v6 = YOLO(str(YOLO_HOSP_PT))
    print(f"Hospital YOLO v6 classes: {yolo_v6.names}", flush=True)

    eval_rows = []
    baseline_row = None

    for cap in captures:
        pid = cap["pose_id"]
        is_base = bool(cap.get("is_baseline", False))
        rec = next((c for c in candidates if c["pose_id"] == pid), None)
        meta = glb_meta.get(pid, {})
        demo = rec.get("demographics", {}) if rec else {}

        # --- 1. Real DSLR photos & Studio Cover reference embeddings ---
        real_sface_embs = []
        yunet_real_hits = 0
        real_photo_count = 0
        cover_osnet_emb = None
        cover_v6_conf = 0.0
        cover_v6_label = "none"

        if not is_base and rec:
            fdir = Path(rec["frontal_photos_dir"])
            fphotos = rec.get("frontal_photos", [])
            real_photo_count = len(fphotos)
            for fn in fphotos:
                bgr = cv2.imread(str(fdir / fn))
                if bgr is None:
                    continue
                f = detect_best_face(face_det, bgr)
                if f is not None and f.score >= 0.6:
                    yunet_real_hits += 1
                    real_sface_embs.append(face_rec.embed(bgr, f))
                elif f is not None:
                    real_sface_embs.append(face_rec.embed(bgr, f))

            # Studio Cover full-body ReID & v6 reference — slice Panel 2 (23%..52% width) = guaranteed dead-front view!
            cover_bgr = cv2.imread(str(REPO_ROOT / rec["cover_path"]))
            if cover_bgr is not None:
                cw = cover_bgr.shape[1]
                front_panel = cover_bgr[:, int(cw * 0.23):int(cw * 0.52)]
                c_det = best_coco_person(yolo_coco, front_panel, None, conf=0.25)
                crop = crop_box(front_panel, c_det["box"]) if c_det["box"] else front_panel
                if crop is not None:
                    cover_osnet_emb = reid.embed([crop])[0]
                v6_c = best_hosp_v6(yolo_v6, front_panel, None, conf=0.25)
                cover_v6_conf = v6_c["conf"]
                cover_v6_label = v6_c["label"]

        # Intra-person Real<->Real SFace upper bound
        real_to_real_pairs = []
        for i in range(len(real_sface_embs)):
            for j in range(i + 1, len(real_sface_embs)):
                real_to_real_pairs.append(float(np.dot(real_sface_embs[i], real_sface_embs[j])))
        sface_real_to_real = float(np.mean(real_to_real_pairs)) if real_to_real_pairs else 0.0

        # --- 2. Godot Portrait closeups (0.9m, 0 & 45 deg) ---
        port_yunet_confs = []
        port_sface_sims = []
        port_sface_0_mean = 0.0
        port_sface_0_max = 0.0
        for p_item in cap["portraits"]:
            bgr = cv2.imread(p_item["image"])
            f = detect_best_face(face_det, bgr)
            sc = f.score if (f is not None and f.score >= 0.6) else (f.score if f is not None else 0.0)
            port_yunet_confs.append(sc)
            if f is not None and real_sface_embs:
                emb = face_rec.embed(bgr, f)
                sims = [float(np.dot(emb, re)) for re in real_sface_embs]
                port_sface_sims.extend(sims)
                if p_item["yaw_deg"] == 0.0:
                    port_sface_0_mean = float(np.mean(sims))
                    port_sface_0_max = float(np.max(sims))

        # --- 3. Godot Corridor Grid (4 distances x 4 yaws = 16 frames) ---
        frame_evals = {}
        coco_hits, coco_confs = [], []
        v6_human_hits, v6_pat_hits, v6_doc_hits, v6_confs, v6_pat_confs = [], [], [], [], []
        coco_by_dist: dict[str, list[float]] = {f"{d:.1f}": [] for d in [2.0, 3.0, 4.0, 5.0]}
        v6_by_dist: dict[str, list[float]] = {f"{d:.1f}": [] for d in [2.0, 3.0, 4.0, 5.0]}
        coco_by_yaw: dict[int, list[float]] = {y: [] for y in [0, 45, 90, 180]}
        yunet_2m_confs = []
        yunet_3m_confs = []
        sface_2m_sims = []
        godot_osnet_embs: dict[tuple[float, int], np.ndarray] = {}

        for g in cap["grid"]:
            d = float(g["distance_m"])
            y = int(g["yaw_deg"])
            gt = g["gt_box"]
            bgr = cv2.imread(g["image"])

            # Skinned baseline Rocketbox uses center-corridor matching (no unskinned vertex GT bias);
            # static photogrammetry scans use strict vertex-projected GT IoU >= 0.5
            eval_gt = None if is_base else gt
            cd = best_coco_person(yolo_coco, bgr, eval_gt, conf=0.25, center_only=is_base)
            vd = best_hosp_v6(yolo_v6, bgr, eval_gt, conf=0.25, center_only=is_base)
            coco_hits.append(1.0 if cd["hit"] else 0.0)
            coco_confs.append(cd["conf"])
            coco_by_dist[f"{d:.1f}"].append(cd["conf"])
            coco_by_yaw[y].append(cd["conf"])

            v6_human_hits.append(1.0 if vd["hit_human"] else 0.0)
            v6_pat_hits.append(1.0 if vd["hit_patient"] else 0.0)
            v6_doc_hits.append(1.0 if vd["hit_doctor"] else 0.0)
            v6_confs.append(vd["conf"])
            if vd["hit_patient"]:
                v6_pat_confs.append(vd["conf"])
            v6_by_dist[f"{d:.1f}"].append(vd["conf"])

            # YuNet face on frontal/45 views at 2m & 3m (crop person GT box for cleaner face detection or full frame — use full frame like production!)
            f_sc = 0.0
            if d in (2.0, 3.0) and y in (0, 45):
                f = detect_best_face(face_det, bgr)
                if f is not None:
                    f_sc = f.score
                    if d == 2.0 and y == 0 and real_sface_embs:
                        emb = face_rec.embed(bgr, f)
                        sface_2m_sims = [float(np.dot(emb, re)) for re in real_sface_embs]
                if d == 2.0:
                    yunet_2m_confs.append(f_sc if f_sc >= 0.6 else 0.0)
                else:
                    yunet_3m_confs.append(f_sc if f_sc >= 0.6 else 0.0)

            # OSNet full-body crop on GT box (or detected box for skinned baseline)
            box_for_crop = (cd["box"] if (is_base and cd.get("box")) else gt)
            crop = crop_box(bgr, box_for_crop)
            if crop is not None and (d in (2.0, 3.0, 4.0) and y in (0, 45)):
                godot_osnet_embs[(d, y)] = reid.embed([crop])[0]

            frame_evals[f"d{d:.1f}_y{y}"] = {
                "coco": cd,
                "v6": vd,
                "yunet_conf": round(f_sc, 4),
            }

        # OSNet Real-to-Sim (Studio Cover <-> Godot 2m/3m frontal & 45)
        osnet_r2s_vals = []
        if cover_osnet_emb is not None:
            for k in [(2.0, 0), (3.0, 0), (2.0, 45)]:
                if k in godot_osnet_embs:
                    osnet_r2s_vals.append(float(np.dot(cover_osnet_emb, godot_osnet_embs[k])))
        osnet_real_to_sim = float(np.mean(osnet_r2s_vals)) if osnet_r2s_vals else 0.0
        osnet_2m_4m = (
            float(np.dot(godot_osnet_embs[(2.0, 0)], godot_osnet_embs[(4.0, 0)]))
            if ((2.0, 0) in godot_osnet_embs and (4.0, 0) in godot_osnet_embs)
            else 0.0
        )
        osnet_0_45 = (
            float(np.dot(godot_osnet_embs[(2.0, 0)], godot_osnet_embs[(2.0, 45)]))
            if ((2.0, 0) in godot_osnet_embs and (2.0, 45) in godot_osnet_embs)
            else 0.0
        )

        # Aggregated metrics
        coco_recall = float(np.mean(coco_hits))
        coco_mean_conf = float(np.mean(coco_confs))
        coco_conf_by_dist = {k: round(float(np.mean(v)), 4) for k, v in coco_by_dist.items()}
        coco_conf_by_yaw = {str(k): round(float(np.mean(v)), 4) for k, v in coco_by_yaw.items()}
        coco_yaw_drop = round(max(0.0, coco_conf_by_yaw["0"] - min(coco_conf_by_yaw.values())), 4)

        v6_human_recall = float(np.mean(v6_human_hits))
        v6_patient_recall = float(np.mean(v6_pat_hits))
        v6_doctor_rate = float(np.mean(v6_doc_hits))
        v6_mean_conf = float(np.mean(v6_confs))
        v6_patient_conf = float(np.mean(v6_pat_confs)) if v6_pat_confs else 0.0
        v6_conf_by_dist = {k: round(float(np.mean(v)), 4) for k, v in v6_by_dist.items()}

        yunet_port_conf = float(np.mean(port_yunet_confs)) if port_yunet_confs else 0.0
        yunet_2m_conf = float(np.mean(yunet_2m_confs)) if yunet_2m_confs else 0.0
        yunet_3m_conf = float(np.mean(yunet_3m_confs)) if yunet_3m_confs else 0.0
        yunet_2m_recall = float(np.mean([1.0 if c >= 0.6 else 0.0 for c in yunet_2m_confs])) if yunet_2m_confs else 0.0

        # 3D geometry readiness
        real_h_m = (float(demo.get("height_cm", 0)) / 100.0) if demo.get("height_cm") else cap["godot_height_m"]
        h_err_m = abs(float(cap["godot_height_m"]) - real_h_m)
        y_min_err = abs(float(cap["godot_min_y"]))
        glb_mb = float(meta.get("glb_size_mb", 0.0))
        n_tris = int(meta.get("n_tris", 0))

        # --- 4. Normalized Sub-scores (0..1) & Weighted Selection Score (0..100) ---
        # S1: SFace Real-to-Sim Face Fidelity (weight 20)
        # Official SFace threshold = 0.363; 0.70+ is near real-to-real ceiling
        sub_sface = float(np.clip(port_sface_0_mean / 0.70, 0.0, 1.0)) if not is_base else 0.0

        # S2: OSNet Full-Body ReID Fidelity (weight 20)
        # 70% Real-to-Sim Cover<->Godot + 30% Godot cross-distance/angle stability
        s_osnet_r2s = float(np.clip((osnet_real_to_sim - 0.30) / 0.55, 0.0, 1.0)) if not is_base else 0.0
        s_osnet_stab = float(np.clip((0.5 * (osnet_2m_4m + osnet_0_45) - 0.40) / 0.50, 0.0, 1.0))
        sub_osnet = 0.70 * s_osnet_r2s + 0.30 * s_osnet_stab

        # S3: YOLO26s COCO Multi-Angle/Distance Robustness (weight 20)
        s_yaw_stab = float(np.clip(1.0 - coco_yaw_drop / 0.25, 0.0, 1.0))
        sub_coco = 0.50 * coco_recall + 0.35 * coco_mean_conf + 0.15 * s_yaw_stab

        # S4: Hospital YOLO v6 Domain Readiness (weight 15)
        sub_v6 = 0.60 * v6_human_recall + 0.40 * v6_mean_conf

        # S5: YuNet Face Detectability (weight 15)
        sub_yunet = 0.40 * yunet_port_conf + 0.45 * yunet_2m_conf + 0.15 * yunet_3m_conf

        # S6: 3D Asset & Real-Photo Evidence Readiness (weight 10)
        s_photo_ok = 1.0 if (not is_base and real_photo_count >= 5 and yunet_real_hits >= 5) else 0.0
        s_h_ok = float(np.clip(1.0 - h_err_m / 0.10, 0.0, 1.0))
        s_ground_ok = 1.0 if y_min_err <= 0.015 else 0.5
        s_size_ok = 1.0 if (glb_mb <= 15.0) else max(0.3, 1.0 - (glb_mb - 15.0) / 20.0)
        sub_asset = 0.45 * s_photo_ok + 0.25 * s_h_ok + 0.15 * s_ground_ok + 0.15 * s_size_ok

        selection_score = (
            20.0 * sub_sface
            + 20.0 * sub_osnet
            + 20.0 * sub_coco
            + 15.0 * sub_v6
            + 15.0 * sub_yunet
            + 10.0 * sub_asset
        )

        row = {
            "pose_id": pid,
            "person_id": cap["person_id"],
            "is_baseline": is_base,
            "role_hint": rec["role_hint"] if rec else "Synthetic Rocketbox Baseline",
            "ethnicity": demo.get("ethnicity", "Synthetic"),
            "age": demo.get("age", 0),
            "sex_meta": demo.get("sex", "N/A"),
            "real_height_cm": demo.get("height_cm", 0),
            "godot_height_m": cap["godot_height_m"],
            "height_err_cm": round(h_err_m * 100.0, 1),
            "godot_min_y": cap["godot_min_y"],
            "n_tris": n_tris,
            "glb_size_mb": glb_mb,
            "real_photo_count": real_photo_count,
            "yunet_real_hits": yunet_real_hits,
            "sface_real_to_real": round(sface_real_to_real, 4),
            "sface_real_to_sim_portrait": round(port_sface_0_mean, 4),
            "sface_real_to_sim_portrait_max": round(port_sface_0_max, 4),
            "sface_real_to_sim_2m": round(float(np.mean(sface_2m_sims)), 4) if sface_2m_sims else 0.0,
            "sface_gap": round(max(0.0, sface_real_to_real - port_sface_0_mean), 4) if not is_base else 0.0,
            "osnet_real_to_sim": round(osnet_real_to_sim, 4),
            "osnet_sim_2m_4m": round(osnet_2m_4m, 4),
            "osnet_sim_0_45": round(osnet_0_45, 4),
            "coco_recall": round(coco_recall, 4),
            "coco_mean_conf": round(coco_mean_conf, 4),
            "coco_yaw_drop": coco_yaw_drop,
            "coco_conf_by_dist": coco_conf_by_dist,
            "coco_conf_by_yaw": coco_conf_by_yaw,
            "v6_human_recall": round(v6_human_recall, 4),
            "v6_patient_recall": round(v6_patient_recall, 4),
            "v6_doctor_misclass_rate": round(v6_doctor_rate, 4),
            "v6_mean_conf": round(v6_mean_conf, 4),
            "v6_patient_conf": round(v6_patient_conf, 4),
            "v6_cover_conf": round(cover_v6_conf, 4),
            "v6_cover_label": cover_v6_label,
            "v6_conf_by_dist": v6_conf_by_dist,
            "yunet_portrait_conf": round(yunet_port_conf, 4),
            "yunet_2m_conf": round(yunet_2m_conf, 4),
            "yunet_2m_recall": round(yunet_2m_recall, 4),
            "yunet_3m_conf": round(yunet_3m_conf, 4),
            "sub_sface": round(sub_sface, 4),
            "sub_osnet": round(sub_osnet, 4),
            "sub_coco": round(sub_coco, 4),
            "sub_v6": round(sub_v6, 4),
            "sub_yunet": round(sub_yunet, 4),
            "sub_asset": round(sub_asset, 4),
            "selection_score": round(selection_score, 2),
            "frame_evals": frame_evals,
        }

        if is_base:
            row["rank"] = 0
            baseline_row = row
        else:
            eval_rows.append(row)
        print(
            f"[EVAL] {pid:22s} | Score={row['selection_score']:5.1f} | SFace={row['sface_real_to_sim_portrait']:.3f} | "
            f"OSNet={row['osnet_real_to_sim']:.3f} | COCO={row['coco_recall']:.0%}/{row['coco_mean_conf']:.2f} | "
            f"v6={row['v6_human_recall']:.0%}/{row['v6_mean_conf']:.2f} | YuNet2m={row['yunet_2m_conf']:.2f}",
            flush=True,
        )

    # Rank 14 real-human candidates by composite Selection Score descending
    eval_rows.sort(key=lambda r: r["selection_score"], reverse=True)
    for rank, r in enumerate(eval_rows, start=1):
        r["rank"] = rank
        if r["selection_score"] >= 80.0:
            r["tier"] = "Tier 1 (Chon uu tien)"
        elif r["selection_score"] >= 70.0:
            r["tier"] = "Tier 2 (Chon bo sung / da dang)"
        else:
            r["tier"] = "Tier 3 (Hard-case cho fine-tune)"

    eval_by_id = {r["pose_id"]: r for r in eval_rows}
    ordered_records = sorted(candidates, key=lambda c: eval_by_id[c["pose_id"]]["rank"])

    # Generate visual comparison tables + score bar chart
    print("\nGenerating visual comparison grids...", flush=True)
    p1 = make_real_5photos_grids(ordered_records, eval_by_id)
    p2 = make_real_intro_godot_angles_grids(ordered_records, eval_by_id, cap_by_id)
    p3 = make_godot_distances_grids(ordered_records, eval_by_id, cap_by_id)
    p4 = make_score_bar_chart(eval_rows, baseline_row)

    payload = {
        "real_candidates_ranked": eval_rows,
        "baseline_rocketbox": baseline_row,
        "visual_tables": {
            "real_5photos": p1,
            "real_intro_godot_angles": p2,
            "godot_distances": p3,
            "score_chart": p4,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact CSV summary (without nested frame_evals)
    csv_cols = [
        "rank", "tier", "pose_id", "person_id", "ethnicity", "age", "sex_meta",
        "real_height_cm", "godot_height_m", "glb_size_mb", "n_tris",
        "real_photo_count", "yunet_real_hits",
        "sface_real_to_real", "sface_real_to_sim_portrait", "sface_real_to_sim_portrait_max", "sface_gap",
        "osnet_real_to_sim", "osnet_sim_2m_4m", "osnet_sim_0_45",
        "coco_recall", "coco_mean_conf", "coco_yaw_drop",
        "v6_human_recall", "v6_patient_recall", "v6_doctor_misclass_rate", "v6_mean_conf", "v6_cover_conf",
        "yunet_portrait_conf", "yunet_2m_conf", "yunet_3m_conf",
        "selection_score",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in eval_rows + ([baseline_row] if baseline_row else []):
            w.writerow({k: r.get(k, "") for k in csv_cols})

    print(f"\nEVALUATION COMPLETE -> {OUT_JSON}")
    print(f"CSV summary        -> {OUT_CSV}")
    print(f"Visual tables      -> {IMG_OUT_DIR}")


if __name__ == "__main__":
    main()
