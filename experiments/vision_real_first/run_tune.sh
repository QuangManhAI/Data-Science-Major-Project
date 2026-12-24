#!/bin/bash
# R2 tuning queue, 2 classes only. Each run changes ONE thing vs R2_coco_f10_s0. Chosen on VAL. Run from repo root.
set -u
PY=.venv/bin/python
LOG=experiments/vision_real_first/logs; mkdir -p $LOG
tr () { local n=$1; shift
  if [ -f experiments/vision_real_first/runs/$n/weights/best.pt ] && grep -q "epochs completed" $LOG/$n.log 2>/dev/null; then echo "skip $n"; return; fi
  echo "=== $n $(date +%H:%M)"; $PY scripts/vision/real_train.py --name $n --nc 2 "$@" > $LOG/$n.log 2>&1; tail -2 $LOG/$n.log; }
tr T1_imgsz960   --init models/coco/yolo26n.pt --freeze 10 --imgsz 960
tr T2_yolo26s    --init models/coco/yolo26s.pt --freeze 10
tr T3_bright     --init models/coco/yolo26n.pt --freeze 10 --hsv-v 0.7
tr T4_stage2     --init experiments/vision_real_first/runs/R2_coco_f10_s0/weights/best.pt --freeze 0 --epochs 30 --optimizer AdamW --lr0 0.0002
$PY scripts/vision/real_val_select.py R2_coco_f10_s0 T1_imgsz960:960 T2_yolo26s T3_bright T4_stage2 2>&1 | grep -E "^(R2|T[0-9])"
echo "=== done $(date +%H:%M)"
