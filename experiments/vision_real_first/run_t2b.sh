#!/bin/bash
# T2 recipe (yolo26s from COCO, 2 classes, freeze 10) retrained on Real 744 + bushle v4 clean 2324, then scored once.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
R=experiments/vision_real_first/runs
W=$R/T2b_yolo26s_bushle/weights/best.pt
echo "=== start $(date +%H:%M)"
(cd models/coco && ../../$PY ../../scripts/vision/real_train.py --init yolo26s.pt --nc 2 --freeze 10 --epochs 40 \
   --name T2b_yolo26s_bushle --data ../../data/external/bushle_v4_clean/real_plus_bushle2.yaml) > $R/T2b.log 2>&1
echo "=== eval $(date +%H:%M)"
$PY - <<'P' 2>&1 | grep -E "^(T2b|T2|M2) "
from ultralytics import YOLO
import json
R='experiments/vision_real_first/runs'
out={}
for t,w,nc in [('T2b',f'{R}/T2b_yolo26s_bushle/weights/best.pt',2),('T2',f'{R}/T2_yolo26s/weights/best.pt',2),('M2',f'{R}/M2_bushle_f0/weights/best.pt',17)]:
    r={}
    for k,y in [('real_val','data/external/real_v2_split/data.yaml' if nc==2 else 'data/external/real_v2_split/data17.yaml'),('bushle_val',f'data/external/bushle_v4_clean/val{nc}.yaml')]:
        m=YOLO(w).val(data=y,split='val',imgsz=640,batch=8,device='mps',conf=0.001,iou=0.7,plots=False,verbose=False,project='/private/tmp/claude-501/s/288383713651/scratchpad/val',name=f'{t}_{k}',exist_ok=True)
        ap=dict(zip(m.box.ap_class_index.tolist(),m.box.ap50.tolist())); r[k]=round(50*(ap.get(0,0)+ap.get(1,0)),1)
    out[t]=r; print(t,r)
json.dump(out,open('experiments/vision_real_first/eval/t2b_val.json','w'),indent=1)
P
$PY scripts/vision/real_eval.py --weights $W --tag T2b_yolo26s_bushle 2>&1 | grep "^\[T2b"
$PY - <<'P' 2>&1 | grep "^T2b"
import json
from ultralytics import YOLO
m=YOLO('experiments/vision_real_first/runs/T2b_yolo26s_bushle/weights/best.pt').val(data='data/external/bushle_v4_clean/test2.yaml',split='val',imgsz=640,batch=8,device='mps',conf=0.001,iou=0.7,plots=False,verbose=False,project='/private/tmp/claude-501/s/288383713651/scratchpad/val',name='bt_T2b',exist_ok=True)
ap=dict(zip(m.box.ap_class_index.tolist(),m.box.ap50.tolist()))
p='experiments/vision_real_first/eval/bushle_test_baseline.json'; d=json.load(open(p))
d['T2b']={'map50':round(50*(ap[0]+ap[1]),1),'patient':round(100*ap[0],1),'doctor':round(100*ap[1],1)}; json.dump(d,open(p,'w'),indent=1); print('T2b',d['T2b'])
P
$PY scripts/vision/grid_detect_rate.py --models T2b=$W --out experiments/vision_real_first/eval/grid_detect_rate_T2b.json 2>&1 | grep "^T2b"
python3 -c "import json;d=json.load(open('experiments/vision_real_first/eval/grid_detect_rate_T2b.json'))['T2b'];print('T2b grid',d['by_dist'],d['by_angle'])"
echo "=== done $(date +%H:%M)"
