#!/bin/bash
# N1 fine-tuned on Real (ours 744 + bushle v4 clean 2324) with Sim replay 1:1. Freeze 10 vs freeze 0.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
R=experiments/vision_real_first/runs
T="from ultralytics import YOLO; import sys
a=sys.argv; YOLO(a[1]).train(data=a[2], epochs=int(a[3]), imgsz=640, batch=16, device='mps', freeze=int(a[4]),
 optimizer=a[5], lr0=float(a[6]), project='$PWD/$R', name=a[7], exist_ok=True, patience=15, seed=0,
 deterministic=True, plots=True, workers=2)"
D=data/external/sim_retain
N1=$R/N1_mix_r1/weights/best.pt
echo "=== start $(date +%H:%M)"
$PY -c "$T" $N1 $D/mix_bushle.yaml 30 10 auto 0.01 M1_bushle_f10 > $R/M1.log 2>&1
echo "=== M1 done $(date +%H:%M)"
$PY -c "$T" $N1 $D/mix_bushle.yaml 30 0 auto 0.01 M2_bushle_f0 > $R/M2.log 2>&1
echo "=== select $(date +%H:%M)"
$PY scripts/vision/sim_retain_select.py v6=models/sim_ref/sim_v6.pt N1=$N1 \
  M1=$R/M1_bushle_f10/weights/best.pt M2=$R/M2_bushle_f0/weights/best.pt 2>&1 | grep -E "^(v6|N1|M[0-9]) "
echo "=== done $(date +%H:%M)"
