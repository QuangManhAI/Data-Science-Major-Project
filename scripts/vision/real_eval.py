"""Common evaluator for the Real-first study (docs/VISION_REAL_FIRST_PLAN.md).

Every model is scored on the SAME test sets:
  real : data/external/real_v2_split/test (139 unique images, leak-free, see real_split.py)
  sim  : Godot Sim test (884 images, hospital_env_godot_yolo26/test), classes 0/1 only

Metrics
  person AP  : patient and doctor merged into one class (role ignored)
  role mAP   : 2-class detection (patient, doctor), AP per class
  All with 95% bootstrap CI over images. Real results also per subset and for
  "human" = pooled without the auto-labeled giam_sat subset.

Modes
  det     model outputs classes named patient/doctor (Sim v6, merged E4, R2, R3)
  person  COCO model, class "person" only (R0): person AP only
  detcls  COCO person detector + crop role classifier (R1)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from eval_r0_coco_person import match, score  # noqa: E402
from r1_role_classifier import classify, crop, match_cls, score2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SETS = {
    "real": ROOT / "data/external/real_v2_split/test",
    "sim": Path.home() / "Project/Data-Science-Major-Project/data/hospital_env_godot_yolo26/test",
}
OUT = ROOT / "experiments/vision_real_first/eval"
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
SUBSET_OF = {"hospital2": "hospital2", "patient": "patient_doctor", "hospital": "hospital_person",
             "giam": "giam_sat_auto"}


def gt_of(lp: Path, w: int, h: int):
    box, cls = [], []
    for line in (lp.read_text().splitlines() if lp.exists() else []):
        v = line.split()
        if len(v) < 5 or int(float(v[0])) not in (0, 1):
            continue
        xy = np.array(v[1:], dtype=float)
        if len(xy) == 4:
            cx, cy, bw, bh = xy
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        else:
            x1, y1, x2, y2 = xy[0::2].min(), xy[1::2].min(), xy[0::2].max(), xy[1::2].max()
        box.append([x1 * w, y1 * h, x2 * w, y2 * h])
        cls.append(int(float(v[0])))
    return np.array(box, dtype=float).reshape(-1, 4), np.array(cls, dtype=int)


def boot(fn, recs, n, keys):
    rng = np.random.default_rng(0)
    vals = {k: [] for k in keys}
    for _ in range(n):
        s = fn([recs[i] for i in rng.integers(0, len(recs), len(recs))])
        for k in keys:
            vals[k].append(s.get(k, np.nan))
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def summarize(recs, n_boot):
    prec = [{"tp": r["tp_person"], "conf": r["conf"], "n_gt": len(r["tcls"])} for r in recs]
    out = {"n_img": len(recs), "n_gt": int(sum(len(r["tcls"]) for r in recs))}
    p = score(prec)
    out["person_ap50"], out["person_ap50_95"] = p["ap50"], p["ap50_95"]
    out["person_ci95"] = boot(score, prec, n_boot, ["ap50"])["ap50"]
    if recs and recs[0]["pcls"] is not None:
        out.update(score2(recs))
        out["role_ci95"] = boot(score2, recs, n_boot, ["map50"])["map50"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mode", choices=["det", "person", "detcls"], default="det")
    ap.add_argument("--cls", help="role classifier weights for detcls")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sets", nargs="+", default=["real", "sim"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--exclude", type=Path, help="txt of real test file names to drop (e.g. images E4 trained on)")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    if args.mode == "person":
        keep = {k: 0 for k, v in names.items() if v == "person"}
    elif args.mode == "detcls":
        keep = {k: 0 for k, v in names.items() if v == "person"}
        clsm = YOLO(args.cls)
    else:
        keep = {k: (0 if v == "patient" else 1) for k, v in names.items() if v in ("patient", "doctor")}
    assert keep, f"no usable class in {names}"

    result = {"tag": args.tag, "weights": str(args.weights), "mode": args.mode, "cls": args.cls, "sets": {}}
    for sname in args.sets:
        d = SETS[sname] / "images"
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if args.exclude and sname == "real":
            drop = set(args.exclude.read_text().split())
            imgs = [p for p in imgs if p.name not in drop]
        recs, t_inf = [], 0.0
        for ip in imgs:
            img = ImageOps.exif_transpose(Image.open(ip)).convert("RGB")
            w, h = img.size
            gbox, gcls = gt_of(d.parent / "labels" / (ip.stem + ".txt"), w, h)
            t0 = time.time()
            r = model.predict(img, imgsz=args.imgsz, conf=0.001, iou=0.7, classes=list(keep), device=DEVICE,
                              verbose=False, max_det=300)[0]
            t_inf += time.time() - t0
            pb = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            pcls = np.array([keep[int(c)] for c in r.boxes.cls.cpu().numpy()], dtype=int)
            if args.mode == "detcls":
                roles = classify(clsm, [crop(img, b) for b in pb], 224)
                pcls = np.array([c for c, _ in roles], dtype=int)
                conf = conf * np.array([p for _, p in roles], dtype=float)
            rec = {"sub": SUBSET_OF.get(ip.name.split("__")[0].split("_")[0], "sim") if sname == "real" else "sim",
                   "tp_person": match(pb, gbox), "conf": conf, "tcls": gcls,
                   "pcls": None if args.mode == "person" else pcls}
            if args.mode != "person":
                rec["tp"] = match_cls(pb, pcls, gbox, gcls)
            recs.append(rec)
        sres = {"ms_per_img": 1000 * t_inf / max(len(imgs), 1), "all": summarize(recs, args.boot)}
        if sname == "real":
            for sub in sorted({r["sub"] for r in recs}):
                sres[sub] = summarize([r for r in recs if r["sub"] == sub], args.boot)
            sres["human"] = summarize([r for r in recs if r["sub"] != "giam_sat_auto"], args.boot)
        result["sets"][sname] = sres
        a = sres["all"]
        role = f" role mAP50 {a['map50']*100:.1f} [{a['role_ci95'][0]*100:.1f},{a['role_ci95'][1]*100:.1f}]" \
               f" P {a.get('ap50_patient', float('nan'))*100:.1f} D {a.get('ap50_doctor', float('nan'))*100:.1f}" \
            if "map50" in a else ""
        print(f"[{args.tag}] {sname:4s} n={a['n_img']} person AP50 {a['person_ap50']*100:.1f}{role}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
