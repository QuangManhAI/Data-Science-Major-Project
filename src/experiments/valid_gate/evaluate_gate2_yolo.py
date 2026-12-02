"""Evaluate Gate 2 Godot corridor renders using pretrained YOLO26s (`person` class 0).

Compares each normalized VALID Asian avatar against the Rocketbox baseline (`human_m06`)
using identical camera, corridor lighting, `--no-face-paste` (original faces), `imgsz=640`, and `iou=0.7`.
Generates metrics JSON, threshold pass/fail verdict (with near-threshold check for 40-image expansion),
comparison plots, and annotated detection montages.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_frames(model: YOLO, manifest_path: Path, out_dir: Path, conf_thresh: float = 0.25, iou_nms: float = 0.7, imgsz: int = 640) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    per_avatar_records: dict[str, list[dict]] = defaultdict(list)

    for rec in frames:
        img_p = Path(rec["image"])
        gt_box = [float(x) for x in rec["approx_bbox_px"]]
        res = model.predict(
            source=str(img_p),
            conf=0.001,
            iou=iou_nms,
            imgsz=imgsz,
            classes=[0],  # COCO 'person'
            verbose=False,
        )[0]
        boxes = res.boxes
        cands = []
        if len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                b_list = [float(x) for x in b]
                iou = box_iou(b_list, gt_box)
                cands.append({"box": b_list, "conf": float(c), "iou": iou})

        # Match against GT box (IoU >= 0.50); also record max raw person confidence (for sanity)
        matched_50 = [c for c in cands if c["iou"] >= 0.50]
        best_match = max(matched_50, key=lambda c: c["conf"]) if matched_50 else None
        top_any = max(cands, key=lambda c: c["conf"]) if cands else None

        rec_out = {
            "distance_m": rec["distance_m"],
            "yaw_deg": rec["yaw_deg"],
            "image": rec["image"],
            "gt_box": gt_box,
            "matched_conf_iou50": best_match["conf"] if best_match else 0.0,
            "matched_iou": best_match["iou"] if best_match else 0.0,
            "matched_box": best_match["box"] if best_match else None,
            "top_any_conf": top_any["conf"] if top_any else 0.0,
            "top_any_iou": top_any["iou"] if top_any else 0.0,
            "top_any_box": top_any["box"] if top_any else None,
        }
        per_avatar_records[rec["avatar"]].append(rec_out)

    # Aggregate stats per avatar
    summaries: dict[str, dict] = {}
    for av, rows in per_avatar_records.items():
        n = len(rows)
        tp_rows = [r for r in rows if r["matched_conf_iou50"] >= conf_thresh]
        tp_any = [r for r in rows if r["top_any_conf"] >= conf_thresh]
        recall_iou50 = len(tp_rows) / n if n else 0.0
        recall_any = len(tp_any) / n if n else 0.0
        mean_tp_conf = float(np.mean([r["matched_conf_iou50"] for r in tp_rows])) if tp_rows else 0.0
        mean_all_conf_iou50 = float(np.mean([r["matched_conf_iou50"] for r in rows])) if rows else 0.0
        mean_all_conf_any = float(np.mean([r["top_any_conf"] for r in rows])) if rows else 0.0

        # Sensitivity at Config.YOLO_CONF (0.40) and detect_gate HIT_CONF (0.50)
        rec_040 = sum(1 for r in rows if r["matched_conf_iou50"] >= 0.40) / n
        rec_050 = sum(1 for r in rows if r["matched_conf_iou50"] >= 0.50) / n

        by_dist = {}
        for d in sorted({r["distance_m"] for r in rows}):
            sub = [r for r in rows if r["distance_m"] == d]
            sub_tp = [r for r in sub if r["matched_conf_iou50"] >= conf_thresh]
            by_dist[str(d)] = {
                "recall": round(len(sub_tp) / len(sub), 4),
                "mean_tp_conf": round(float(np.mean([r["matched_conf_iou50"] for r in sub_tp])), 4) if sub_tp else 0.0,
                "mean_all_conf": round(float(np.mean([r["matched_conf_iou50"] for r in sub])), 4),
            }

        by_yaw = {}
        for y in sorted({r["yaw_deg"] for r in rows}):
            sub = [r for r in rows if r["yaw_deg"] == y]
            sub_tp = [r for r in sub if r["matched_conf_iou50"] >= conf_thresh]
            by_yaw[str(y)] = {
                "recall": round(len(sub_tp) / len(sub), 4),
                "mean_tp_conf": round(float(np.mean([r["matched_conf_iou50"] for r in sub_tp])), 4) if sub_tp else 0.0,
                "mean_all_conf": round(float(np.mean([r["matched_conf_iou50"] for r in sub])), 4),
            }

        summaries[av] = {
            "n_images": n,
            "recall_iou50": round(recall_iou50, 4),
            "recall_any_person": round(recall_any, 4),
            "recall_at_040": round(rec_040, 4),
            "recall_at_050": round(rec_050, 4),
            "mean_tp_conf": round(mean_tp_conf, 4),
            "mean_all_conf_iou50": round(mean_all_conf_iou50, 4),
            "mean_all_conf_any": round(mean_all_conf_any, 4),
            "misses_iou50": [
                {"d": r["distance_m"], "yaw": r["yaw_deg"], "conf": round(r["matched_conf_iou50"], 4), "top_any_conf": round(r["top_any_conf"], 4), "top_any_iou": round(r["top_any_iou"], 4)}
                for r in rows if r["matched_conf_iou50"] < conf_thresh
            ],
            "by_distance": by_dist,
            "by_yaw": by_yaw,
        }

    # Gate 2 Pass/Fail relative to baseline_human_m06
    base = summaries.get("baseline_human_m06")
    if base:
        for av, s in summaries.items():
            if av == "baseline_human_m06":
                s["delta_recall_pp"] = 0.0
                s["delta_mean_tp_conf"] = 0.0
                s["delta_mean_all_conf"] = 0.0
                s["gate2_pass"] = True
                s["near_threshold"] = False
                continue
            d_rec_pp = (s["recall_iou50"] - base["recall_iou50"]) * 100.0
            d_tp_conf = s["mean_tp_conf"] - base["mean_tp_conf"]
            d_all_conf = s["mean_all_conf_iou50"] - base["mean_all_conf_iou50"]
            passed = (d_rec_pp >= -5.0 - 1e-6) and (d_tp_conf >= -0.10 - 1e-6)
            near = (abs(d_rec_pp + 5.0) <= 3.0) or (abs(d_tp_conf + 0.10) <= 0.03) or (not passed)
            s["delta_recall_pp"] = round(d_rec_pp, 2)
            s["delta_mean_tp_conf"] = round(d_tp_conf, 4)
            s["delta_mean_all_conf"] = round(d_all_conf, 4)
            s["gate2_pass"] = passed
            s["near_threshold"] = near

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": "yolo26s.pt",
        "conf_thresh": conf_thresh,
        "imgsz": imgsz,
        "iou_nms": iou_nms,
        "grid": manifest["grid"],
        "face_paste": manifest["face_paste"],
        "bone_compatibility": manifest["bone_compatibility"],
        "summaries": summaries,
        "per_avatar_records": per_avatar_records,
    }
    (out_dir / "gate2_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Plot overview bar chart + distance & yaw curves
    plot_gate2_charts(summaries, out_dir, conf_thresh)
    plot_sample_overlays(per_avatar_records, out_dir, conf_thresh)
    print(f"WROTE {out_dir / 'gate2_eval.json'}")
    return result


def plot_gate2_charts(summaries: dict, out_dir: Path, conf_thresh: float) -> None:
    avatars = ["baseline_human_m06"] + sorted(k for k in summaries if k != "baseline_human_m06")
    labels = ["Baseline\n(human_m06)" if a == "baseline_human_m06" else a for a in avatars]
    recalls = [summaries[a]["recall_iou50"] * 100.0 for a in avatars]
    confs = [summaries[a]["mean_tp_conf"] for a in avatars]
    base_rec = summaries["baseline_human_m06"]["recall_iou50"] * 100.0
    base_conf = summaries["baseline_human_m06"]["mean_tp_conf"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#4c72b0" if a == "baseline_human_m06" else ("#55a868" if summaries[a]["gate2_pass"] else "#c44e52") for a in avatars]

    axes[0].bar(range(len(avatars)), recalls, color=colors)
    axes[0].axhline(base_rec - 5.0, color="#c44e52", linestyle="--", linewidth=1.6, label=f"Pass floor (base - 5pp = {base_rec - 5.0:.1f}%)")
    axes[0].set_xticks(range(len(avatars)))
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Recall@IoU0.5 (%)")
    axes[0].set_title(f"YOLO26s Recall (conf={conf_thresh})")
    for i, v in enumerate(recalls):
        axes[0].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].bar(range(len(avatars)), confs, color=colors)
    axes[1].axhline(base_conf - 0.10, color="#c44e52", linestyle="--", linewidth=1.6, label=f"Pass floor (base - 0.10 = {base_conf - 0.10:.3f})")
    axes[1].set_xticks(range(len(avatars)))
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean TP Confidence")
    axes[1].set_title("YOLO26s Mean Confidence on Matched Persons")
    for i, v in enumerate(confs):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "gate2_overview_bars.png", dpi=150)
    plt.close(fig)

    # Distance & Yaw breakdown
    fig2, (ax_d, ax_y) = plt.subplots(1, 2, figsize=(13, 4.8))
    for a in avatars:
        s = summaries[a]
        ds = sorted(s["by_distance"].keys(), key=float)
        ys = sorted(s["by_yaw"].keys(), key=float)
        lw = 2.6 if a == "baseline_human_m06" else 1.7
        ls = "--" if a == "baseline_human_m06" else "-"
        lbl = "Baseline (human_m06)" if a == "baseline_human_m06" else a
        ax_d.plot([float(d) for d in ds], [s["by_distance"][d]["mean_all_conf"] for d in ds], marker="o", linewidth=lw, linestyle=ls, label=lbl)
        ax_y.plot([float(y) for y in ys], [s["by_yaw"][y]["mean_all_conf"] for y in ys], marker="s", linewidth=lw, linestyle=ls, label=lbl)

    ax_d.set_xlabel("Distance (m)")
    ax_d.set_ylabel("Mean Confidence (0 on miss)")
    ax_d.set_title("Mean Confidence vs Distance")
    ax_d.set_ylim(0, 1.02)
    ax_d.grid(alpha=0.3)

    ax_y.set_xlabel("Yaw Angle (deg)")
    ax_y.set_ylabel("Mean Confidence (0 on miss)")
    ax_y.set_title("Mean Confidence vs Yaw Angle")
    ax_y.set_ylim(0, 1.02)
    ax_y.grid(alpha=0.3)
    ax_y.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(out_dir / "gate2_distance_yaw_curves.png", dpi=150)
    plt.close(fig2)


def plot_sample_overlays(per_avatar_records: dict[str, list[dict]], out_dir: Path, conf_thresh: float) -> None:
    """Create visual detection overlay grid (baseline + VALID avatars at d=3m, yaw=0 & 90)."""
    avatars = ["baseline_human_m06"] + sorted(k for k in per_avatar_records if k != "baseline_human_m06")
    rows_imgs = []
    for av in avatars:
        recs = per_avatar_records[av]
        picks = [
            next((r for r in recs if abs(r["distance_m"] - 3.0) < 0.05 and abs(r["yaw_deg"] - 0.0) < 0.05), recs[0]),
            next((r for r in recs if abs(r["distance_m"] - 4.0) < 0.05 and abs(r["yaw_deg"] - 90.0) < 0.05), recs[-1]),
        ]
        cols = []
        for r in picks:
            im = cv2.imread(r["image"])
            if im is None:
                continue
            gx1, gy1, gx2, gy2 = [int(round(v)) for v in r["gt_box"]]
            cv2.rectangle(im, (gx1, gy1), (gx2, gy2), (255, 200, 0), 2)  # cyan GT
            box = r["matched_box"] or r["top_any_box"]
            conf = r["matched_conf_iou50"] if r["matched_box"] else r["top_any_conf"]
            if box is not None:
                px1, py1, px2, py2 = [int(round(v)) for v in box]
                col = (60, 220, 60) if (r["matched_conf_iou50"] >= conf_thresh) else (40, 60, 240)
                cv2.rectangle(im, (px1, py1), (px2, py2), col, 2)
            lbl = f"{av} d={r['distance_m']:.0f}m y={r['yaw_deg']:.0f} conf={conf:.2f}"
            cv2.putText(im, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3)
            cv2.putText(im, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cols.append(cv2.resize(im, (480, 360)))
        if cols:
            rows_imgs.append(np.hstack(cols))
    if rows_imgs:
        cv2.imwrite(str(out_dir / "gate2_sample_detections.png"), np.vstack(rows_imgs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="yolo26s.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    model = YOLO(args.model)
    evaluate_frames(model, Path(args.manifest), Path(args.out_dir), conf_thresh=args.conf, iou_nms=args.iou, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
