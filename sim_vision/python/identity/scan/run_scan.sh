#!/bin/zsh
# Video quay vòng quanh đầu ➔ đầu 3D topology TU gắn lên NPC Godot (+ ảnh preview). Chạy được dưới nohup.
#   run_scan.sh <video> <tên> <npc> [win] [--eyeballs]
#   Mặc định: vá lỗ mắt khuôn TU bằng mắt thật nhìn thẳng từ bản quét (fix_eyes.py) + --keep-eyes (không nhãn cầu).
#   --eyeballs: cách cũ (khoét lỗ mắt + nhãn cầu tự dựng) — đo kém hơn (data/scans/scan_twins_eval*.md).
#   vd: nohup sim_vision/python/identity/scan/run_scan.sh do_vuong.mp4 do_vuong patient_m05 3 > data/scans/do_vuong.log 2>&1 &
# Ra: data/scans/<tên>/{frames, posed.usdz, posed.json, posed_obj/, tu/} (.gitignore),
#     sim_vision/godot/assets/textures/npc_heads_scan/<npc>.{json,png} (.gitignore),
#     face_versions_preview/<tên>_scan_vs_tu.png
set -e
ROOT=${0:A:h:h:h:h:h}
VIDEO=${1:A}; NAME=$2; NPC=$3; WIN=${4:-8}; EYES=${5:-}
D=$ROOT/data/scans/$NAME
PY=$ROOT/sim_vision/python/.venv/bin/python
mkdir -p $D
cd $ROOT/sim_vision/python
echo "== 1. tách frame"
$PY identity/scan/extract_frames.py $VIDEO $D/frames --win $WIN
echo "== 2. Object Capture (mesh + pose cùng session)"
[[ -x $D/photogrammetry ]] || swiftc -O identity/scan/photogrammetry.swift -o $D/photogrammetry
$D/photogrammetry $D/frames $D/posed.json full | grep -av "tiến độ\|Warning" || true
echo "== 3. usdz ➔ obj"
$PY identity/scan/usdz_to_obj.py $D/posed.usdz $D/posed_obj
echo "== 4. khớp topology TU"
$PY -u -m identity.scan.scan_to_tu $D/posed_obj $D/tu
if [[ $EYES == --eyeballs ]]; then
  echo "== 5. đầu NPC ($NPC, nhãn cầu tự dựng)"
  $PY -m identity.make_npc_heads_tu --scan $D/tu $NPC
else
  echo "== 5a. vá mắt (mắt thật từ bản quét)"
  $PY -m identity.scan.fix_eyes $D/tu $D/posed_obj $D/tu
  echo "== 5b. đầu NPC ($NPC, giữ mắt)"
  $PY -m identity.make_npc_heads_tu --scan $D/tu $NPC --keep-eyes
fi
echo "== 6. preview Godot"
P=$ROOT/face_versions_preview/_tmp_$NAME
rm -rf $P
cd $ROOT/sim_vision/godot
godot --path . --resolution 640x480 -s tools/preview_face3d.gd -- $P $NPC 2>&1 | grep -a "preview" || true
$PY - $P $NPC $ROOT/face_versions_preview/${NAME}_scan_vs_tu.png <<'EOF'
import sys, cv2, numpy as np
P, npc, out = sys.argv[1:]
ims = [cv2.imread(f"{P}/{npc}_{m}_room_v{v:02d}.png")[60:360, 170:470] for m in ("orig", "tu", "scan") for v in (0, 45, 90)]
cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + 3]) for i in (0, 3, 6)]))
EOF
cp $P/${NPC}_grid.png $ROOT/face_versions_preview/${NAME}_scan_5_versions.png
cp $D/tu/views.png $ROOT/face_versions_preview/${NAME}_scan_registration.png
rm -rf $P
echo "XONG ➔ face_versions_preview/${NAME}_*"
