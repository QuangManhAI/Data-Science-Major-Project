"""R1 (docs/VISION_REAL_FIRST_PLAN.md §5): COCO person detector + crop role classifier.

Steps
  crops  Cut GT person boxes into an ImageFolder dataset {train,val,test}/{patient,doctor}.
  train  Fine-tune an ImageNet-pretrained YOLO26 classifier on the crops.
  eval   End-to-end on test images: COCO yolo26 finds people -> crop -> classifier gives
         role. Scored as 2-class detection (patient, doctor) with AP50 / AP50-95 and 95%
         bootstrap CI over images. Also reports classifier accuracy on GT crops.

Subsets used (role labels must be trustworthy):
  hospital2_filtered_doctor_nurse, patient_doctor_filtered_doctor : both roles labeled.
  doctor_v2_filtered_doctor : only one doctor per image is labeled; its GT crops are
      still valid doctor examples, so they are used for TRAIN/VAL crops only.
  hospital_person, giam_sat : every person is labeled patient, staff included (BUG-03),
      so they are excluded.

Usage
  .venv/bin/python scripts/vision/r1_role_classifier.py crops
  .venv/bin/python scripts/vision/r1_role_classifier.py train --model yolo26n-cls.pt
  .venv/bin/python scripts/vision/r1_role_classifier.py eval --cls runs/.../best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

sys.path.insert(0, str(Path(__file__).parent))
from eval_r0_coco_person import IMG_EXT, IOUV  # noqa: E402

from ultralytics.utils.metrics import box_iou  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/external/hospital-doctor-nurse-yolo26"
CROPS = ROOT / "data/external/r1_role_crops"
OUT = ROOT / "experiments/vision_real_first"
ROLES = {0: "patient", 1: "doctor"}
BOTH_ROLE = ["hospital2_filtered_doctor_nurse", "patient_doctor_filtered_doctor"]
DOCTOR_ONLY = ["doctor_v2_filtered_doctor"]
PAD = 0.10
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def read_labels(path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5 or int(float(p[0])) not in ROLES:
            continue
        v = np.array(p[1:], dtype=float)
        if len(v) == 4:
            cx, cy, bw, bh = v
            box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        else:
            box = [v[0::2].min(), v[1::2].min(), v[0::2].max(), v[1::2].max()]
        out.append((int(float(p[0])), [box[0] * w, box[1] * h, box[2] * w, box[3] * h]))
    return out


def crop(img: Image.Image, box, pad: float = PAD) -> Image.Image:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    W, H = img.size
    return img.crop((max(0, x1 - pad * bw), max(0, y1 - pad * bh), min(W, x2 + pad * bw), min(H, y2 + pad * bh)))


def images(sub: str, split: str) -> list[Path]:
    d = DATA / sub / split / "images"
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.is_dir() else []


def cmd_crops(_args) -> None:
    if CROPS.exists():
        shutil.rmtree(CROPS)
    counts: dict = {}
    plan = [(s, sp, dst) for s in BOTH_ROLE for sp, dst in (("train", "train"), ("valid", "val"), ("test", "test"))]
    plan += [(s, sp, dst) for s in DOCTOR_ONLY for sp, dst in (("train", "train"), ("valid", "val"))]
    for sub, split, dst in plan:
        for ip in images(sub, split):
            img = Image.open(ip).convert("RGB")
            for k, (c, box) in enumerate(read_labels(ip.parent.parent / "labels" / (ip.stem + ".txt"), *img.size)):
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                d = CROPS / dst / ROLES[c]
                d.mkdir(parents=True, exist_ok=True)
                crop(img, box).save(d / f"{sub[:12]}__{ip.stem}__{k}.jpg", quality=95)
                counts.setdefault(dst, {}).setdefault(ROLES[c], 0)
                counts[dst][ROLES[c]] += 1
    print(json.dumps(counts, indent=2))


def cmd_train(args) -> None:
    model = YOLO(args.model)
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=32, device=DEVICE,
                project=str(OUT / "r1_runs"), name=args.name, exist_ok=True, patience=10,
                seed=0, deterministic=True, plots=True, fliplr=0.5, erasing=0.2)


def classify(cls: YOLO, crops: list[Image.Image], imgsz: int) -> list[tuple[int, float]]:
    """Return (role_id, prob) per crop, role ids in ROLES order."""
    if not crops:
        return []
    names = {v: k for k, v in cls.names.items()}
    res = cls.predict(crops, imgsz=imgsz, device=DEVICE, verbose=False)
    out = []
    for r in res:
        p = r.probs.data.cpu().numpy()
        role = {ROLES[0]: p[names["patient"]], ROLES[1]: p[names["doctor"]]}
        c = 0 if role["patient"] >= role["doctor"] else 1
        out.append((c, float(max(role.values()))))
    return out


def match_cls(pred_box, pred_cls, gt_box, gt_cls) -> np.ndarray:
    tp = np.zeros((len(pred_box), len(IOUV)), dtype=bool)
    if len(pred_box) == 0 or len(gt_box) == 0:
        return tp
    iou = box_iou(torch.tensor(gt_box), torch.tensor(pred_box)).numpy()
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            m = np.concatenate([m, iou[m[:, 0], m[:, 1]][:, None]], 1)
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), i] = True
    return tp


def score2(recs: list[dict]) -> dict:
    tp = np.concatenate([r["tp"] for r in recs])
    conf = np.concatenate([r["conf"] for r in recs])
    pcls = np.concatenate([r["pcls"] for r in recs])
    tcls = np.concatenate([r["tcls"] for r in recs])
    out = {}
    if len(tp) == 0:
        return {"map50": 0.0, "map50_95": 0.0}
    res = ap_per_class(tp, conf, pcls, tcls)
    ap, ucls = res[5], res[6]
    for i, c in enumerate(ucls):
        out[f"ap50_{ROLES[int(c)]}"] = float(ap[i, 0])
        out[f"ap50_95_{ROLES[int(c)]}"] = float(ap[i].mean())
    out["map50"] = float(ap[:, 0].mean())
    out["map50_95"] = float(ap.mean())
    return out


def cmd_eval(args) -> None:
    det = YOLO(args.det)
    cls = YOLO(args.cls)
    subs = BOTH_ROLE
    recs, crop_true, crop_pred, per_sub = [], [], [], {}
    for sub in subs:
        for ip in images(sub, "test"):
            img = Image.open(ip).convert("RGB")
            gt = read_labels(ip.parent.parent / "labels" / (ip.stem + ".txt"), *img.size)
            gt_box = np.array([b for _, b in gt], dtype=float).reshape(-1, 4)
            gt_cls = np.array([c for c, _ in gt], dtype=int)
            # classifier alone on GT crops
            for (c, _), (pc, _) in zip(gt, classify(cls, [crop(img, b) for _, b in gt], args.imgsz)):
                crop_true.append(c)
                crop_pred.append(pc)
            r = det.predict(str(ip), imgsz=640, conf=0.001, iou=0.7, classes=[0], device=DEVICE,
                            verbose=False, max_det=300)[0]
            pb = r.boxes.xyxy.cpu().numpy()
            pconf = r.boxes.conf.cpu().numpy()
            # classify only candidates that could matter; low-conf boxes get role from a cheap pass too
            roles = classify(cls, [crop(img, b) for b in pb], args.imgsz)
            pcls = np.array([c for c, _ in roles], dtype=int)
            pprob = np.array([p for _, p in roles], dtype=float)
            conf = pconf * pprob if args.score == "product" else pconf
            rec = {"tp": match_cls(pb, pcls, gt_box, gt_cls), "conf": conf, "pcls": pcls, "tcls": gt_cls}
            recs.append(rec)
            per_sub.setdefault(sub, []).append(rec)

    rng = np.random.default_rng(0)
    boot = [score2([recs[i] for i in rng.integers(0, len(recs), len(recs))]) for _ in range(args.boot)]
    ci = {k: [float(np.percentile([b.get(k, np.nan) for b in boot], 2.5)),
              float(np.percentile([b.get(k, np.nan) for b in boot], 97.5))] for k in ("map50", "map50_95")}
    ct, cp = np.array(crop_true), np.array(crop_pred)
    crop_stats = {
        "n": int(len(ct)),
        "acc": float((ct == cp).mean()),
        "recall_patient": float((cp[ct == 0] == 0).mean()),
        "recall_doctor": float((cp[ct == 1] == 1).mean()),
        "confusion[true][pred]": [[int(((ct == t) & (cp == p)).sum()) for p in (0, 1)] for t in (0, 1)],
    }
    result = {
        "detector": args.det, "classifier": args.cls, "score": args.score, "test_subsets": subs,
        "n_img": len(recs), "n_gt": int(sum(len(r["tcls"]) for r in recs)),
        "gt_per_role": {ROLES[c]: int(sum((r["tcls"] == c).sum() for r in recs)) for c in ROLES},
        "end_to_end": {**score2(recs), "ci95": ci},
        "per_subset": {s: score2(v) for s, v in per_sub.items()},
        "classifier_on_gt_crops": crop_stats,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"r1_{args.tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("crops")
    t = sp.add_parser("train")
    t.add_argument("--model", default="yolo26n-cls.pt")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--imgsz", type=int, default=224)
    t.add_argument("--name", default="yolo26n_cls")
    t.add_argument("--data", type=Path, default=CROPS)
    e = sp.add_parser("eval")
    e.add_argument("--det", default=str(ROOT / "models/coco/yolo26n.pt"))
    e.add_argument("--cls", required=True)
    e.add_argument("--imgsz", type=int, default=224)
    e.add_argument("--score", choices=["product", "det"], default="product")
    e.add_argument("--tag", default="yolo26n_cls")
    e.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    {"crops": cmd_crops, "train": cmd_train, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
