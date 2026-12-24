"""Build extra TRAIN data from Roboflow Universe hospital datasets (all CC BY 4.0), mapped to the 2 classes
(0 patient / non-staff, 1 doctor / staff), with:
  - leak filter: any image whose dHash is within 20 bits of a real_v2_split VAL or TEST image is dropped,
  - label audit: COCO yolo26s persons (conf >= 0.5, height >= 15% of image) not covered by any label box
    (IoU < 0.3) count as missing labels; per dataset rate reported, image dropped if it has any.
Output: data/external/real_v3_extra/{images,labels} + audit json. Val/test of real_v2_split untouched."""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from real_split import dhash  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RF = ROOT / "data/external/roboflow"
SPLIT = ROOT / "data/external/real_v2_split"
OUT = ROOT / "data/external/real_v3_extra"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
STAFF = {"doctor", "nurse", "staff", "medical staff", "medical-staff-ljd9", "doctor 1", "staff interacting with customer"}
OTHER = {"patient", "relatives", "family", "family member", "customer", "visitor", "civilian", "other"}
DROP_IMG = {"person"}  # ambiguous role -> drop the whole image


def read(lbl: Path, names: list[str]):
    boxes, bad = [], False
    for ln in lbl.read_text().split("\n") if lbl.exists() else []:
        v = ln.split()
        if len(v) < 5:
            continue
        n = names[int(v[0])].lower().strip()
        xy = np.array(v[1:], float)
        if len(xy) > 4:  # polygon -> box
            xs, ys = xy[0::2], xy[1::2]
            xy = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min(), ys.max() - ys.min()])
        if n in DROP_IMG:
            bad = True
        elif n in STAFF:
            boxes.append((1, *xy))
        elif n in OTHER:
            boxes.append((0, *xy))
        else:
            bad = True
    return boxes, bad


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    i = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main() -> None:
    held = [dhash(p) for s in ("val", "test") for p in (SPLIT / s / "images").iterdir()]
    held = np.stack(held)
    coco = YOLO(str(ROOT / "models/coco/yolo26s.pt"))
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir(parents=True)
    audit = {}
    for ds in sorted(p for p in RF.iterdir() if p.is_dir()):
        import yaml
        names = yaml.safe_load((ds / "data.yaml").read_text())["names"]
        c = Counter()
        cls = Counter()
        for img in sorted(ds.glob("*/images/*")):
            c["total"] += 1
            boxes, bad = read(img.parent.parent / "labels" / (img.stem + ".txt"), names)
            if bad or not boxes:
                c["drop_unmapped_or_empty"] += 1
                continue
            h = dhash(img)
            if (np.count_nonzero(held != h, axis=1) <= 20).any():
                c["drop_leak"] += 1
                continue
            r = coco.predict(str(img), conf=0.5, classes=[0], device=DEVICE, verbose=False)[0]
            miss = 0
            for b in r.boxes.xywhn.cpu().numpy():
                if b[3] >= 0.15 and max((iou(b, x[1:]) for x in boxes), default=0) < 0.3:
                    miss += 1
            c["coco_persons"] += len(r.boxes)
            c["missing_labels"] += miss
            if miss:
                c["drop_missing"] += 1
                continue
            c["kept"] += 1
            for x in boxes:
                cls[x[0]] += 1
            name = f"{ds.name}__{img.name}"
            shutil.copy(img, OUT / "images" / name)
            (OUT / "labels" / (Path(name).stem + ".txt")).write_text(
                "\n".join(f"{k} {a:.6f} {b:.6f} {w:.6f} {hh:.6f}" for k, a, b, w, hh in boxes) + "\n")
        c["patient_boxes"], c["doctor_boxes"] = cls[0], cls[1]
        audit[ds.name] = dict(c)
        print(ds.name, dict(c), flush=True)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
