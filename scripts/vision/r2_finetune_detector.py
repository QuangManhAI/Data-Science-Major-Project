"""R2 (docs/VISION_REAL_FIRST_PLAN.md §5): fine-tune COCO YOLO26 into a 2-class detector
(0 patient, 1 doctor) on real images only. Scored on the same 35 test images as R1.

Train/val sources: hospital2_filtered_doctor_nurse + patient_doctor_filtered_doctor
(both roles labeled on every person). doctor_v2 / hospital_person / giam_sat are left out:
their missing or uniform role labels would teach the wrong thing to a detector.

Usage
  .venv/bin/python scripts/vision/r2_finetune_detector.py build
  .venv/bin/python scripts/vision/r2_finetune_detector.py train --name yolo26n_f10 --freeze 10
  .venv/bin/python scripts/vision/r2_finetune_detector.py eval --weights .../best.pt --tag yolo26n_f10
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from r1_role_classifier import (BOTH_ROLE, DATA, DEVICE, OUT, ROLES, ROOT, images,  # noqa: E402
                                match_cls, read_labels, score2)

DS = ROOT / "data/external/r2_two_class"


def cmd_build(_args) -> None:
    if DS.exists():
        shutil.rmtree(DS)
    n = {}
    for sub in BOTH_ROLE:
        for split, dst in (("train", "train"), ("valid", "val"), ("test", "test")):
            for ip in images(sub, split):
                lp = ip.parent.parent / "labels" / (ip.stem + ".txt")
                (DS / dst / "images").mkdir(parents=True, exist_ok=True)
                (DS / dst / "labels").mkdir(parents=True, exist_ok=True)
                (DS / dst / "images" / ip.name).symlink_to(ip)
                w, h = Image.open(ip).size
                lines = []
                for c, (x1, y1, x2, y2) in read_labels(lp, w, h):
                    lines.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
                (DS / dst / "labels" / (ip.stem + ".txt")).write_text("\n".join(lines))
                n[dst] = n.get(dst, 0) + 1
    (DS / "data.yaml").write_text(
        f"path: {DS}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 2\nnames: [patient, doctor]\n")
    print(n)


def cmd_train(args) -> None:
    YOLO(args.model).train(
        data=str(DS / "data.yaml"), epochs=args.epochs, imgsz=640, batch=16, device=DEVICE,
        freeze=args.freeze, project=str(OUT / "r2_runs"), name=args.name, exist_ok=True,
        patience=args.patience, seed=args.seed, deterministic=True, plots=True, workers=2)


def cmd_eval(args) -> None:
    det = YOLO(args.weights)
    recs, per_sub = [], {}
    for sub in BOTH_ROLE:
        for ip in images(sub, "test"):
            w, h = Image.open(ip).size
            gt = read_labels(ip.parent.parent / "labels" / (ip.stem + ".txt"), w, h)
            r = det.predict(str(ip), imgsz=640, conf=0.001, iou=0.7, device=DEVICE, verbose=False, max_det=300)[0]
            pb = r.boxes.xyxy.cpu().numpy()
            pcls = r.boxes.cls.cpu().numpy().astype(int)
            gt_box = np.array([b for _, b in gt], dtype=float).reshape(-1, 4)
            gt_cls = np.array([c for c, _ in gt], dtype=int)
            rec = {"tp": match_cls(pb, pcls, gt_box, gt_cls), "conf": r.boxes.conf.cpu().numpy(),
                   "pcls": pcls, "tcls": gt_cls}
            recs.append(rec)
            per_sub.setdefault(sub, []).append(rec)
    rng = np.random.default_rng(0)
    boot = [score2([recs[i] for i in rng.integers(0, len(recs), len(recs))]) for _ in range(args.boot)]
    ci = {k: [float(np.percentile([b[k] for b in boot], 2.5)), float(np.percentile([b[k] for b in boot], 97.5))]
          for k in ("map50", "map50_95")}
    res = {"weights": args.weights, "n_img": len(recs), "end_to_end": {**score2(recs), "ci95": ci},
           "per_subset": {s: score2(v) for s, v in per_sub.items()}}
    out = OUT / f"r2_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    e = res["end_to_end"]
    print(f"{args.tag}: mAP50 {e['map50']*100:.1f} [{ci['map50'][0]*100:.1f}, {ci['map50'][1]*100:.1f}] "
          f"mAP50-95 {e['map50_95']*100:.1f} | AP50 patient {e['ap50_patient']*100:.1f} doctor {e['ap50_doctor']*100:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    t = sp.add_parser("train")
    t.add_argument("--model", default=str(ROOT / "models/coco/yolo26n.pt"))
    t.add_argument("--name", default="yolo26n_f10")
    t.add_argument("--freeze", type=int, default=10)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    e = sp.add_parser("eval")
    e.add_argument("--weights", required=True)
    e.add_argument("--tag", required=True)
    e.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
