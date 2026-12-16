"""Score runs of the Sim-retain study on both VAL splits: Real val (68) and Sim val (655).
Reports mAP50 over classes 0/1 (patient, doctor) for both domains, plus Sim mAP50 over all 17
classes. Usage: sim_retain_select.py NAME=WEIGHTS ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = ROOT / "experiments/vision_real_first/eval/sim_retain_val.json"
SETS = {"real": ROOT / "data/external/real_v2_split/data17.yaml",
        "bushle": ROOT / "data/external/bushle_v4_clean/val17.yaml",
        "sim": ROOT / "data/external/sim_retain/sim17.yaml"}


def score(w: str, data: Path, tag: str) -> dict:
    m = YOLO(w).val(data=str(data), split="val", imgsz=640, batch=8, device=DEVICE, conf=0.001,
                    iou=0.7, plots=False, verbose=False,
                    project="/private/tmp/claude-501/s/288383713651/scratchpad/val", name=tag, exist_ok=True)
    ap = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
    r = {"map50_01": round(50 * (ap.get(0, 0) + ap.get(1, 0)), 1),
         "ap50_patient": round(100 * ap.get(0, 0), 1), "ap50_doctor": round(100 * ap.get(1, 0), 1)}
    if "sim" in str(data):
        r["map50_all17"] = round(100 * float(m.box.map50), 1)
    return r


res = json.loads(OUT.read_text()) if OUT.exists() else {}
for arg in sys.argv[1:]:
    name, _, w = arg.partition("=")
    res[name] = {**res.get(name, {}), **{k: score(w, d, f"{name}_{k}") for k, d in SETS.items()
                                         if k not in res.get(name, {})}}
    print(name, json.dumps(res[name]))
    OUT.write_text(json.dumps(res, indent=2))
