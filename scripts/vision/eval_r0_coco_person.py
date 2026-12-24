"""R0 baseline (docs/VISION_REAL_FIRST_PLAN.md §5): COCO-pretrained YOLO26, no fine-tune.

Question answered: how well does an off-the-shelf COCO detector find PEOPLE in real
hospital images? Ground-truth patient (0) and doctor (1) are merged into one class
"person"; predictions are COCO class 0 (person) only. Role is NOT scored here.

Metrics per subset and pooled: AP50, AP50-95, P/R at conf 0.25, with 95% bootstrap CI
over images (resampling images, not boxes).

Usage:
  .venv/bin/python scripts/vision/eval_r0_coco_person.py \
      --data data/external/hospital-doctor-nurse-yolo26 --models yolo26n.pt yolo26s.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

IOUV = np.linspace(0.5, 0.95, 10)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_gt(label_path: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt -> xyxy pixels for classes 0/1 (merged to person). Polygons use their bbox."""
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            p = line.split()
            if len(p) < 5 or int(float(p[0])) not in (0, 1):
                continue
            v = np.array(p[1:], dtype=float)
            if len(v) == 4:
                cx, cy, bw, bh = v
                x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            else:  # polygon
                xs, ys = v[0::2], v[1::2]
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Ultralytics-style greedy matching. Returns (n_pred, 10) bool TP matrix."""
    tp = np.zeros((len(pred), len(IOUV)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(torch.tensor(gt), torch.tensor(pred)).numpy()  # (n_gt, n_pred)
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            m = np.concatenate([m, iou[m[:, 0], m[:, 1]][:, None]], 1)
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), i] = True
    return tp


def score(recs: list[dict]) -> dict:
    n_gt = sum(r["n_gt"] for r in recs)
    if not recs or n_gt == 0:
        return {"ap50": float("nan"), "ap50_95": float("nan"), "p": float("nan"), "r": float("nan")}
    tp = np.concatenate([r["tp"] for r in recs]) if any(len(r["tp"]) for r in recs) else np.zeros((0, 10), bool)
    conf = np.concatenate([r["conf"] for r in recs]) if len(tp) else np.zeros(0)
    if len(tp) == 0:
        return {"ap50": 0.0, "ap50_95": 0.0, "p": 0.0, "r": 0.0}
    res = ap_per_class(tp, conf, np.zeros(len(tp)), np.zeros(n_gt))
    ap = res[5][0]  # (10,) AP over IoU thresholds
    keep = conf >= 0.25
    tp25 = tp[keep, 0].sum()
    return {
        "ap50": float(ap[0]),
        "ap50_95": float(ap.mean()),
        "p": float(tp25 / max(keep.sum(), 1)),
        "r": float(tp25 / n_gt),
    }


def bootstrap(recs: list[dict], n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vals = {"ap50": [], "ap50_95": []}
    for _ in range(n):
        s = score([recs[i] for i in rng.integers(0, len(recs), len(recs))])
        for k in vals:
            vals[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def collect_images(root: Path) -> dict[str, list[Path]]:
    out = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = []
        for split in ("valid", "test"):
            d = sub / split / "images"
            if d.is_dir():
                imgs += sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        if imgs:
            out[sub.name] = imgs
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["yolo26n.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=Path("experiments/vision_real_first/r0_coco_person.json"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--exclude-from-pooled", nargs="*", default=["doctor_v2_filtered_doctor"],
                    help="subsets left out of POOLED (doctor_v2 labels only 1 person per image)")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    subsets = collect_images(args.data)
    results = {"pooled_excludes": args.exclude_from_pooled, "data": str(args.data), "splits": "valid+test", "imgsz": args.imgsz, "device": device, "models": {}}

    for mname in args.models:
        model = YOLO(mname)
        per_sub: dict[str, list[dict]] = {}
        t0, n_img = time.time(), 0
        for sub, imgs in subsets.items():
            recs = []
            for img in imgs:
                r = model.predict(str(img), imgsz=args.imgsz, conf=0.001, iou=0.7, classes=[0],
                                  device=device, verbose=False, max_det=300)[0]
                h, w = r.orig_shape
                pred = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                gt = load_gt(img.parent.parent / "labels" / (img.stem + ".txt"), w, h)
                recs.append({"tp": match(pred, gt), "conf": conf, "n_gt": len(gt)})
                n_img += 1
            per_sub[sub] = recs
        elapsed = time.time() - t0

        mres = {"sec_per_img": elapsed / max(n_img, 1), "subsets": {}}
        for sub, recs in per_sub.items():
            mres["subsets"][sub] = {"n_img": len(recs), "n_gt": sum(r["n_gt"] for r in recs),
                                    **score(recs), "ci95": bootstrap(recs, args.boot)}
        pooled = [r for sub, recs in per_sub.items() if sub not in args.exclude_from_pooled for r in recs]
        mres["pooled"] = {"n_img": len(pooled), "n_gt": sum(r["n_gt"] for r in pooled),
                          **score(pooled), "ci95": bootstrap(pooled, args.boot)}
        results["models"][mname] = mres

        print(f"\n== {mname}  ({mres['sec_per_img']*1000:.0f} ms/img on {device})")
        print(f"{'subset':40s} {'img':>4s} {'gt':>5s} {'AP50':>6s} {'AP50-95':>8s} {'P@.25':>6s} {'R@.25':>6s}  AP50 CI95")
        for sub, s in list(mres["subsets"].items()) + [("POOLED", mres["pooled"])]:
            ci = s["ci95"]["ap50"]
            print(f"{sub:40s} {s['n_img']:4d} {s['n_gt']:5d} {s['ap50']*100:6.1f} {s['ap50_95']*100:8.1f} "
                  f"{s['p']*100:6.1f} {s['r']*100:6.1f}  [{ci[0]*100:.1f}, {ci[1]*100:.1f}]")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
