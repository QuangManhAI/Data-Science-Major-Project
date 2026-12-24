"""Score finished R2 tuning runs on the VAL split only (68 images), so the variant is chosen without
looking at the test set. Usage: real_val_select.py RUN[:imgsz] ..."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/external/real_v2_split/data.yaml"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = ROOT / "experiments/vision_real_first/eval/r2_tune_val.json"

res = json.loads(OUT.read_text()) if OUT.exists() else {}
for arg in sys.argv[1:]:
    name, _, sz = arg.partition(":")
    w = ROOT / "experiments/vision_real_first/runs" / name / "weights/best.pt"
    m = YOLO(str(w)).val(data=str(DATA), split="val", imgsz=int(sz or 640), batch=8, device=DEVICE,
                         conf=0.001, iou=0.7, plots=False, verbose=False,
                         project="/private/tmp/claude-501/s/288383713651/scratchpad/val", name=name, exist_ok=True)
    ap50 = m.box.ap50
    res[name] = {"imgsz": int(sz or 640), "map50": round(100 * float(m.box.map50), 1),
                 "map50_95": round(100 * float(m.box.map), 1),
                 "ap50_patient": round(100 * float(ap50[0]), 1), "ap50_doctor": round(100 * float(ap50[1]), 1)}
    print(name, res[name])
OUT.write_text(json.dumps(res, indent=2))
