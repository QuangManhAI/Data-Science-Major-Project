"""Leak-free 80/20 re-split of HF Hale485/hospital-doctor-nurse-yolo26 @ be89e91 (Real data).

Grouping (a group never straddles two splits):
  1. Roboflow augment copies share a base name (`<name>_jpg.rf.<hash>`) -> same group.
  2. Near-duplicate frames (dHash 256-bit, Hamming <= 20) across ALL images -> same group
     (union-find). This merges consecutive CCTV frames.
Split per subset (stratified): 80% of groups -> trainval (of which 10% of groups -> val),
20% of groups -> test. In test only ONE image per Roboflow base name is kept, so augment
copies never inflate the test count.

Output: data/external/real_v2_split/{train,val,test}/{images,labels} (symlinks + 2-class
labels: 0 patient, 1 doctor), data.yaml (nc 2), data17.yaml (same images, 17-class names,
for fine-tuning a 17-class Sim model without replacing its head), split_manifest.json.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external/hospital-doctor-nurse-yolo26_be89e91"
DST = ROOT / "data/external/real_v2_split"
SUBSETS = ["hospital2_filtered_doctor_nurse", "patient_doctor_filtered_doctor",
           "hospital_person_filtered_patient", "giam_sat_benh_vien_autolabeled_yolo26"]
NAMES17 = ["patient", "doctor", "wheelchair", "queue_kiosk", "reception_counter", "sanitizer_stand",
           "pccc_station", "medical_waste_bin", "water_dispenser", "wc_station", "elevator_doors",
           "hospital_bed", "stretcher_cart", "iv_stand", "medical_trolley", "vital_monitor", "hospital_chair"]
SEED = 0
TEST_FRAC, VAL_FRAC = 0.20, 0.10
HAM = 20


def base(name: str) -> str:
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", "", Path(name).stem)


def dhash(p: Path) -> np.ndarray:
    a = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("L").resize((17, 16)), dtype=float)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main() -> None:
    items = []  # (subset, image_path, label_path)
    for sub in SUBSETS:
        for split in ("train", "valid", "test"):
            d = SRC / sub / split / "images"
            if d.is_dir():
                for p in sorted(d.iterdir()):
                    items.append((sub, p, d.parent / "labels" / (p.stem + ".txt")))

    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_base = defaultdict(list)
    for i, (sub, p, _) in enumerate(items):
        by_base[(sub, base(p.name))].append(i)
    for idx in by_base.values():
        for j in idx[1:]:
            union(idx[0], j)
    H = np.stack([dhash(p) for _, p, _ in items])
    for i in range(len(items)):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.nonzero(d <= HAM)[0]:
            union(i, i + 1 + j)

    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)

    rng = random.Random(SEED)
    assign = {}
    stats = {}
    for sub in SUBSETS:
        gs = sorted({find(i) for i, it in enumerate(items) if it[0] == sub})
        rng.shuffle(gs)
        n_img = lambda g: len({base(items[i][1].name) for i in groups[g]})  # noqa: E731
        total = sum(n_img(g) for g in gs)
        test, acc = [], 0
        for g in gs:
            if acc >= TEST_FRAC * total:
                break
            test.append(g)
            acc += n_img(g)
        rest = [g for g in gs if g not in test]
        nval = max(1, round(VAL_FRAC * len(rest)))
        for g in test:
            assign[g] = "test"
        for g in rest[:nval]:
            assign[g] = "val"
        for g in rest[nval:]:
            assign[g] = "train"
        stats[sub] = {"groups": len(gs), "unique_images": total}

    if DST.exists():
        shutil.rmtree(DST)
    counts = defaultdict(lambda: defaultdict(lambda: {"images": 0, "patient": 0, "doctor": 0}))
    seen_test_base = set()
    manifest = []
    for i, (sub, p, lp) in enumerate(items):
        sp = assign[find(i)]
        if sp == "test":
            key = (sub, base(p.name))
            if key in seen_test_base:
                continue
            seen_test_base.add(key)
        name = f"{sub.split('_')[0]}__{p.name}"
        (DST / sp / "images").mkdir(parents=True, exist_ok=True)
        (DST / sp / "labels").mkdir(parents=True, exist_ok=True)
        (DST / sp / "images" / name).symlink_to(p)
        w, h = ImageOps.exif_transpose(Image.open(p)).size
        out = []
        for line in (lp.read_text().splitlines() if lp.exists() else []):
            v = line.split()
            if len(v) < 5 or int(float(v[0])) not in (0, 1):
                continue
            c, xy = int(float(v[0])), np.array(v[1:], dtype=float)
            if len(xy) == 4:
                cx, cy, bw, bh = xy
            else:
                xs, ys = xy[0::2], xy[1::2]
                cx, cy, bw, bh = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min(), ys.max() - ys.min()
            out.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            counts[sp][sub]["patient" if c == 0 else "doctor"] += 1
        (DST / sp / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(out))
        counts[sp][sub]["images"] += 1
        manifest.append({"split": sp, "subset": sub, "file": name, "group": int(find(i))})

    common = f"path: {DST}\ntrain: train/images\nval: val/images\ntest: test/images\n"
    (DST / "data.yaml").write_text(common + "nc: 2\nnames: [patient, doctor]\n")
    (DST / "data17.yaml").write_text(common + f"nc: 17\nnames: {json.dumps(NAMES17)}\n")
    summary = {"source": "Hale485/hospital-doctor-nurse-yolo26@be89e918", "seed": SEED, "hamming": HAM,
               "subset_groups": stats, "counts": json.loads(json.dumps(counts))}
    (DST / "split_manifest.json").write_text(json.dumps({"summary": summary, "files": manifest}, indent=1))
    for sp in ("train", "val", "test"):
        tot = {k: sum(c[k] for c in counts[sp].values()) for k in ("images", "patient", "doctor")}
        print(sp, tot, {s.split("_")[0]: dict(c) for s, c in counts[sp].items()})
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
