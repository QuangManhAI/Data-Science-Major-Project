"""Build data yamls for the 'Sim-pretrained yolo26s, fine-tuned on Real, keep Sim within 3 points' study.

  sim17.yaml          Godot Sim dataset (3715 train / 655 val / 884 test), 17 classes, for S0
  mix_r1.yaml         Real train (744) + 744 random Sim train images (replay 1:1)
  mix_r25.yaml        Real train (744) + 1858 random Sim train images (replay 1:2.5)
  real17.yaml         Real train only, 17-class head (forgetting baseline)
All fine-tune yamls validate on Real val (68) + 200 random Sim val images, so best.pt is picked
on both domains. Real images carry only classes 0/1; their equipment is unlabeled (background).
"""
from __future__ import annotations

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = Path.home() / "Project/Data-Science-Major-Project/data/hospital_env_godot_yolo26"
REAL = ROOT / "data/external/real_v2_split"
OUT = ROOT / "data/external/sim_retain"
NAMES = ["patient", "doctor", "wheelchair", "queue_kiosk", "reception_counter", "sanitizer_stand",
         "pccc_station", "medical_waste_bin", "water_dispenser", "wc_station", "elevator_doors",
         "hospital_bed", "stretcher_cart", "iv_stand", "medical_trolley", "vital_monitor", "hospital_chair"]


def imgs(d: Path) -> list[str]:
    return sorted(str(p) for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def write_list(name: str, files: list[str]) -> Path:
    p = OUT / f"{name}.txt"
    p.write_text("\n".join(files) + "\n")
    return p


def write_yaml(name: str, train, val) -> None:
    (OUT / f"{name}.yaml").write_text(
        f"train: {train}\nval: {val}\nnc: 17\nnames: {NAMES}\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    sim_tr, sim_va = imgs(SIM / "train/images"), imgs(SIM / "val/images")
    real_tr, real_va = imgs(REAL / "train/images"), imgs(REAL / "val/images")
    write_yaml("sim17", SIM / "train/images", SIM / "val/images")
    shuf = sim_tr[:]
    rng.shuffle(shuf)
    val_mix = write_list("val_mix", real_va + rng.sample(sim_va, 200))
    write_yaml("real17", write_list("train_real", real_tr), val_mix)
    write_yaml("mix_r1", write_list("train_mix_r1", real_tr + shuf[:len(real_tr)]), val_mix)
    write_yaml("mix_r25", write_list("train_mix_r25", real_tr + shuf[:round(2.5 * len(real_tr))]), val_mix)
    print(f"sim train {len(sim_tr)} val {len(sim_va)} | real train {len(real_tr)} val {len(real_va)}")


if __name__ == "__main__":
    main()
