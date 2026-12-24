#!/bin/bash
# T5: T2 recipe + Roboflow extra train data (real_extra_build.py). Val/test unchanged. Run from repo root.
set -u
PY=.venv/bin/python; LOG=experiments/vision_real_first/logs
DATA=data/external/real_v2_split/data_plus_extra.yaml
echo "=== T5s $(date +%H:%M)"; $PY scripts/vision/real_train.py --name T5_yolo26s_extra --nc 2 --init models/coco/yolo26s.pt --freeze 10 --epochs 40 --data $DATA > $LOG/T5_yolo26s_extra.log 2>&1
echo "=== T5n $(date +%H:%M)"; $PY scripts/vision/real_train.py --name T5_yolo26n_extra --nc 2 --init models/coco/yolo26n.pt --freeze 10 --epochs 40 --data $DATA > $LOG/T5_yolo26n_extra.log 2>&1
$PY scripts/vision/real_val_select.py R2_coco_f10_s0 T2_yolo26s T5_yolo26s_extra T5_yolo26n_extra 2>&1 | grep -E "^(R2|T[0-9])"
echo "=== done $(date +%H:%M)"
