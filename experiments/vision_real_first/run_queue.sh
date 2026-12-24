#!/bin/bash
# Real-first study training queue (see docs/VISION_REAL_FIRST_PLAN.md §8). Run from repo root.
set -u
PY=.venv/bin/python
COCO=models/coco/yolo26n.pt
SIM=models/sim_ref/sim_v6.pt
LOG=experiments/vision_real_first/logs; mkdir -p $LOG
run () { # name init nc frac freeze seed
  local n=$1
  if [ -f experiments/vision_real_first/eval/$n.json ]; then echo "skip $n"; return; fi
  echo "=== $n $(date +%H:%M)"
  $PY scripts/vision/real_train.py --name $n --init $2 --nc $3 --frac $4 --freeze $5 --seed $6 > $LOG/$n.log 2>&1
  $PY scripts/vision/real_eval.py --weights experiments/vision_real_first/runs/$n/weights/best.pt --tag $n 2>&1 | grep -F "["
}
run R2_coco_f10_s0   $COCO 2  1.0  10 0
run R3_sim_f10_s0    $SIM  17 1.0  10 0
for f in 0.1 0.25 0.5; do p=$(python3 -c "print(int($f*100))")
  run R2_coco_f10_p${p} $COCO 2  $f 10 0
  run R3_sim_f10_p${p}  $SIM  17 $f 10 0
done
for s in 1 2; do
  run R2_coco_f10_s$s $COCO 2  1.0 10 $s
  run R3_sim_f10_s$s  $SIM  17 1.0 10 $s
done
run R2_coco_f0_s0 $COCO 2  1.0 0 0
run R3_sim_f0_s0  $SIM  17 1.0 0 0
echo "=== done $(date +%H:%M)"
