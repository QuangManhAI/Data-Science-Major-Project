"""Audit bushle/hospital-real-patient-doctor-v4 before using it to fine-tune N1.

1. integrity: label format, empty files, image sizes
2. leakage (dHash 17x16, Hamming <= 20, as real_split.py): against our real_v2 val/test, real_v2 train,
   Roboflow extra (real_v3_extra), and across its own splits
3. missing labels: COCO yolo26s persons (conf >= 0.5, height >= 15%) not covered by a label box (IoU >= 0.3)
4. role agreement with T2 on its val+test (not truth, only a consistency signal)
Output: experiments/vision_real_first/eval/bushle_v4_audit.json (+ leak lists for filtering)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_split import dhash  # noqa: E402

B = ROOT / "data/external/bushle_v4/04_yolo_dataset_ready"
OUT = ROOT / "experiments/vision_real_first/eval/bushle_v4_audit.json"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
EXT = {".jpg", ".jpeg", ".png"}


def imgs(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in EXT) if d.is_dir() else []


def hashes(paths):
    return np.stack([dhash(p) for p in paths]) if paths else np.zeros((0, 256), bool)


def near(a, b, thr=20):
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), int), np.full(len(a), 999)
    out_i, out_d = [], []
    for i in range(0, len(a), 256):
        d = (a[i:i + 256, None, :] != b[None, :, :]).sum(-1)
        out_i.append(d.argmin(1)); out_d.append(d.min(1))
    return np.concatenate(out_i), np.concatenate(out_d)


def labels(p: Path):
    lp = p.parent.parent / "labels" / (p.stem + ".txt")
    rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else None
    return rows


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    u = a[2] * a[3] + b[2] * b[3] - iw * ih
    return iw * ih / u if u > 0 else 0


def main() -> None:
    rep = {}
    sp = {s: imgs(B / s / "images") for s in ("train", "val", "test")}
    # 1. integrity
    integ = {}
    for s, ps in sp.items():
        c = Counter()
        for p in ps:
            rows = labels(p)
            if rows is None:
                c["no_label_file"] += 1; continue
            if not rows:
                c["empty"] += 1
            for r in rows:
                if len(r) != 5 or r[0] not in ("0", "1") or not all(0 <= float(x) <= 1 for x in r[1:]):
                    c["bad_line"] += 1
                else:
                    c["box_" + ("patient" if r[0] == "0" else "doctor")] += 1
            w, h = Image.open(p).size
            c["portrait"] += h > w
        integ[s] = {"images": len(ps), **c}
    rep["integrity"] = integ
    print("integrity", json.dumps(integ))
    # 2. leakage
    R = ROOT / "data/external/real_v2_split"
    refs = {"our_test": imgs(R / "test/images"), "our_val": imgs(R / "val/images"),
            "our_train": imgs(R / "train/images"), "roboflow_extra": imgs(ROOT / "data/external/real_v3_extra/images")}
    H = {k: hashes(v) for k, v in {**refs, **{f"b_{s}": p for s, p in sp.items()}}.items()}
    leak = {}
    for s in ("train", "val", "test"):
        for k in refs:
            idx, d = near(H[f"b_{s}"], H[k])
            hit = np.where(d <= 20)[0]
            leak[f"{s}_vs_{k}"] = {"n": int(len(hit)), "files": [sp[s][i].name for i in hit][:2000],
                                   "pairs": [(sp[s][i].name, refs[k][idx[i]].name, int(d[i])) for i in hit[:8]]}
    for a, b in (("val", "train"), ("test", "train"), ("test", "val")):
        idx, d = near(H[f"b_{a}"], H[f"b_{b}"])
        hit = np.where(d <= 20)[0]
        leak[f"{a}_vs_own_{b}"] = {"n": int(len(hit)), "files": [sp[a][i].name for i in hit],
                                   "pairs": [(sp[a][i].name, sp[b][idx[i]].name, int(d[i])) for i in hit[:8]]}
    rep["leakage"] = leak
    print("leakage", {k: v["n"] for k, v in leak.items()})
    # 3. missing labels + 4. agreement with T2
    coco = YOLO(str(ROOT / "models/coco/yolo26s.pt"))
    t2 = YOLO(str(ROOT / "experiments/vision_real_first/runs/T2_yolo26s/weights/best.pt"))
    miss, agree = {}, Counter()
    for s, ps in sp.items():
        c = Counter(); missing_files = []
        for p in ps:
            rows = labels(p) or []
            gt = [list(map(float, r[1:])) + [int(r[0])] for r in rows if len(r) == 5]
            r = coco.predict(str(p), imgsz=640, conf=0.5, classes=[0], device=DEVICE, verbose=False)[0]
            m = 0
            for b in r.boxes.xywhn.cpu().numpy():
                if b[3] >= 0.15 and max((iou(b, g[:4]) for g in gt), default=0) < 0.3:
                    m += 1
            c["images_with_missing"] += m > 0; c["missing_persons"] += m
            if m:
                missing_files.append(p.name)
            if s != "train" and gt:
                pr = t2.predict(str(p), imgsz=640, conf=0.25, device=DEVICE, verbose=False)[0]
                pb = [(b, int(k)) for b, k in zip(pr.boxes.xywhn.cpu().numpy(), pr.boxes.cls.cpu().numpy())]
                for g in gt:
                    best = max(pb, key=lambda x: iou(x[0], g[:4]), default=None)
                    if best is None or iou(best[0], g[:4]) < 0.5:
                        agree[f"gt{g[4]}_unmatched"] += 1
                    else:
                        agree[f"gt{g[4]}_pred{best[1]}"] += 1
        miss[s] = {"images": len(ps), **c, "pct_images_missing": round(100 * c["images_with_missing"] / max(1, len(ps)), 1),
                   "files": missing_files}
        print("missing", s, {k: v for k, v in miss[s].items() if k != "files"})
    rep["missing_labels"] = miss
    rep["t2_agreement_valtest"] = dict(agree)
    print("t2 agreement", dict(agree))
    OUT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
