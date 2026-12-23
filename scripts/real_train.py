"""Fine-tune a detector on the Real split (real_split.py) for the Real-first study.

  --init  COCO yolo26n (R2) or Sim v6 (R3) weights
  --nc    2  -> data.yaml   (new 2-class head; used from COCO)
          17 -> data17.yaml (keeps a 17-class head; used from Sim v6 so its patient/doctor
                             outputs are reused instead of re-initialised)
  --frac  fraction of TRAIN groups to use (data-efficiency curve); groups sampled with seed 0
          so a smaller fraction is always a subset of a larger one. Val and test unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data/external/real_v2_split"
OUT = ROOT / "experiments/vision_real_first/runs"
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def train_list(frac: float) -> Path | None:
    if frac >= 1.0:
        return None
    man = json.loads((SPLIT / "split_manifest.json").read_text())["files"]
    tr = [m for m in man if m["split"] == "train"]
    groups = sorted({(m["subset"], m["group"]) for m in tr})
    random.Random(0).shuffle(groups)
    keep = set()
    for sub in sorted({g[0] for g in groups}):  # stratified by subset
        gs = [g for g in groups if g[0] == sub]
        keep |= set(gs[: max(1, round(frac * len(gs)))])
    files = [str(SPLIT / "train/images" / m["file"]) for m in tr if (m["subset"], m["group"]) in keep]
    lst = SPLIT / f"train_frac{int(frac*100)}.txt"
    lst.write_text("\n".join(files) + "\n")
    print(f"frac {frac}: {len(files)} train images")
    return lst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--nc", type=int, choices=[2, 17], default=2)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", help="override data yaml (e.g. data_plus_extra.yaml)")
    ap.add_argument("--hsv-v", type=float, default=0.4, help="brightness jitter (ultralytics default 0.4)")
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--lr0", type=float, default=0.01, help="only used when --optimizer is not auto")
    args = ap.parse_args()

    base = SPLIT / ("data.yaml" if args.nc == 2 else "data17.yaml")
    data = Path(args.data) if args.data else base
    lst = train_list(args.frac)
    if lst is not None:
        data = SPLIT / f"{base.stem}_frac{int(args.frac*100)}.yaml"
        data.write_text(base.read_text().replace("train: train/images", f"train: {lst}"))
    YOLO(args.init).train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=16,
                          hsv_v=args.hsv_v, optimizer=args.optimizer, lr0=args.lr0, device=DEVICE,
                          freeze=args.freeze, project=str(OUT), name=args.name, exist_ok=True,
                          patience=20, seed=args.seed, deterministic=True, plots=True, workers=2)


if __name__ == "__main__":
    main()
