#!/bin/bash
# Sim v6 (yolo26n, 17 classes) fine-tuned on Real while keeping Sim within 3 points (replay + low lr).
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
R=experiments/vision_real_first/runs
T="from ultralytics import YOLO; import sys
a=sys.argv; YOLO(a[1]).train(data=a[2], epochs=int(a[3]), imgsz=640, batch=16, device='mps', freeze=int(a[4]),
 optimizer=a[5], lr0=float(a[6]), project='$PWD/$R', name=a[7], exist_ok=True, patience=20, seed=0,
 deterministic=True, plots=True, workers=2)"
D=data/external/sim_retain
S0=models/sim_ref/sim_v6.pt
echo "=== F start $(date +%H:%M)"
$PY -c "$T" $S0 $D/mix_r1.yaml 30 10 auto 0.01 N1_mix_r1 > $R/N1.log 2>&1
$PY -c "$T" $S0 $D/mix_r1.yaml 30 10 AdamW 0.0005 N3_mix_r1_lowlr > $R/N3.log 2>&1
$PY -c "$T" $S0 $D/mix_r25.yaml 30 10 auto 0.01 N2_mix_r25 > $R/N2.log 2>&1
$PY -c "$T" $S0 $D/mix_r25.yaml 30 10 AdamW 0.0005 N4_mix_r25_lowlr > $R/N4.log 2>&1
echo "=== select $(date +%H:%M)"
$PY scripts/vision/sim_retain_select.py v6=$S0 R3=$R/R3_sim_f10_s0/weights/best.pt \
  N1=$R/N1_mix_r1/weights/best.pt N3=$R/N3_mix_r1_lowlr/weights/best.pt \
  N2=$R/N2_mix_r25/weights/best.pt N4=$R/N4_mix_r25_lowlr/weights/best.pt 2>&1 | grep -E "^(v6|R3|N[0-9]) "
echo "=== done $(date +%H:%M)"
