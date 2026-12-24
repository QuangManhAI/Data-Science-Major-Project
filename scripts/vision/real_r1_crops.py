"""R1 on the leak-free Real split: build role crops from
data/external/real_v2_split train/val GT boxes. Train with:
  .venv/bin/python scripts/vision/r1_role_classifier.py train --data data/external/real_v2_crops \
      --model models/coco/yolo26n-cls.pt --name R1_cls_v2
then score end-to-end with scripts/vision/real_eval.py --mode detcls.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r1_role_classifier import crop  # noqa: E402
from real_eval import gt_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/external/real_v2_split"
OUT = ROOT / "data/external/real_v2_crops"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    n = {}
    for sp, dst in (("train", "train"), ("val", "val")):
        for ip in sorted((SPLIT / sp / "images").iterdir()):
            img = Image.open(ip).convert("RGB")
            boxes, cls = gt_of(SPLIT / sp / "labels" / (ip.stem + ".txt"), *img.size)
            for k, (b, c) in enumerate(zip(boxes, cls)):
                if b[2] - b[0] < 8 or b[3] - b[1] < 8:
                    continue
                role = "patient" if c == 0 else "doctor"
                d = OUT / dst / role
                d.mkdir(parents=True, exist_ok=True)
                im = crop(img, b)
                reps = 1  # roles already near-balanced on this split (882 vs 1246)
                for r in range(reps):
                    im.save(d / f"{ip.stem}__{k}__{r}.jpg", quality=95)
                n[(dst, role)] = n.get((dst, role), 0) + reps
    print(n)


if __name__ == "__main__":
    main()
