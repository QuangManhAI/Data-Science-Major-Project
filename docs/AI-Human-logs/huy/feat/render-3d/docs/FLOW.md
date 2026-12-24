# FLOW — Quy trình Dựng & Render Digital Twin 3D NPC (`render-3d`)

- **Phạm vi:** Chuyển đổi video quay người thật (`notworLe/thu-video-3d`: `<name>_1.mp4`, `<name>_2.mp4`) thành Digital Twin 3D có xương đi bộ trong Godot (`npc_heads_scan/<name>.{json,png}`, `npc_bodies_scan/<name>.{json,png}`), kèm ảnh preview, video showcase và benchmark Sim↔Real.
- **Tài liệu liên quan:** [RULE.md](../../../RULE.md) · [EVALUATION.md](./EVALUATION.md)

---

[STATUS: ACTIVE]

## 1. Môi trường thực thi & Điều kiện tiên quyết

| Thành phần | Đường dẫn / Cấu hình chuẩn | Lưu ý kỹ thuật |
|---|---|---|
| **Máy chạy 3D** | `Nhus-Mac-mini` (`nhus-mac-mini.tailbb77c5.ts.net`, Apple M4, 16 GB RAM, macOS 26.5.2) | Tài khoản `duchuy` có ACL đọc/ghi trên repo `quangmanh` |
| **Worktree code mới nhất** | `/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity` | Chứa `reconstruct_gaps.py`, `project_frames.py` (4K + lọc chớp mắt), `record_twin_video.tscn` |
| **Python venv (đường dẫn thật)** | `/Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/.venv/bin/python` | **Không** chạy qua symlink `.venv` trong worktree (gây lỗi `ModuleNotFoundError: cv2`) |
| **Godot & FFmpeg** | `/opt/homebrew/bin/godot` (4.7.2) · `/opt/homebrew/bin/ffmpeg` | — |
| **Phiên GUI bắt buộc (RealVNC)** | Nối **RealVNC Viewer** vào `nhus-mac-mini.tailbb77c5.ts.net:5900` bằng user `duchuy` | Bắt buộc mở phiên `gui/502` để `volumeAvailableCapacityForImportantUsage > 0` (tránh lỗi `insufficientStorage` ở SSH `Background`) và để Godot mở cửa sổ render |
| **Giới hạn tài nguyên** | RAM **16 GB**, ổ trống hiện tại **~35 GB** | **Cấm chạy song song >1 job** Object Capture hoặc `project_frames` trên cùng máy |

---

## 2. Sơ đồ Luồng 3 Chặng + Vòng lặp Cải thiện

```mermaid
flowchart TD
    IN1["Video quay mặt (_1.mp4)"] --> A1["A1. extract_frames.py (--win 5)"]
    A1 --> A2["A2. photogrammetry.swift (Object Capture full)"]
    A2 --> A3["A3. usdz_to_obj.py"]
    A3 --> A4["A4. scan_to_tu.py (khớp FaceScape TU)"]
    A4 --> A5["A5. fix_eyes.py (vá mắt thật)"]
    A5 --> A6["A6. project_frames.py (chiếu UV 4K + lọc EAR)"]
    A6 --> A7["A7. make_npc_heads_tu.py --keep-eyes"]
    A7 --> H_OUT["Output Đầu: npc_heads_scan/<name>.{json,png}"]

    IN2["Video toàn thân (_2.mp4)"] --> B1["B1. extract_frames.py (--win 7)"]
    B1 --> B2["B2. person_masks.swift (Apple Vision)"]
    B1 --> B4["B4. photogrammetry.swift (Object Capture full)"]
    RB["B3. export_rb_pose.gd (Godot headless human_m06)"] --> B6
    B4 --> B5["B5. usdz_to_obj.py + carve_body.py (Visual Hull)"]
    B2 --> B5
    B5 --> B6["B6. scan_body.py (CSG đóng vách + skinning 20 xương)"]
    H_OUT --> B6
    B6 --> B_OUT["Output Thân: npc_bodies_scan/<name>.{json,png}"]

    H_OUT --> C1["C1. preview_body.gd + record_twin_video.tscn (chạy trong VNC)"]
    B_OUT --> C1
    C1 --> C2["C2. Đo bộ Metric định lượng (EVALUATION.md)"]
    REAL["Ảnh thật <name>_3a/"] --> C2
    C2 --> GATE{"Đạt 100% Hard Gates?"}
    GATE -- "PASS" --> DONE["Chốt Asset + Ghi log huy/docs/prompts/vXXXX_*.md"]
    GATE -- "FAIL" --> FIX["Truy lỗi theo Metric FAIL -> Tinh chỉnh tham số / inspect_body.tscn"]
    FIX --> B6
```

---

## 3. Bảng Chi tiết Input / Output / Gate từng Bước

*(Ký hiệu: `WT = /Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity`, `PY = /Users/quangmanh/Project/Data-Science-Major-Project/sim_vision/python/.venv/bin/python`)*

| Chặng | Bước | Script / Công cụ | Input | Output | Gate kiểm soát (chi tiết ở `EVALUATION.md`) |
|---|---|---|---|---|---|
| **A. Đầu 3D** | A1 | `identity/scan/extract_frames.py --win 5` | `<name>_1.mp4` | `data/scans/<name>_head/frames/*.jpg` | Số frame giữ lại `≥ 150` |
| | A2 | `identity/scan/photogrammetry.swift` (`full`) | `frames/` | `posed.usdz`, `posed.json` | Không lỗi `insufficientStorage`, pose hợp lệ `≥ 70%` frame |
| | A3 | `identity/scan/usdz_to_obj.py` | `posed.usdz` | `posed_obj/{mesh.obj,tex.png}` | Mesh kín, texture `4096²` |
| | A4 | `python -u -m identity.scan.scan_to_tu` | `posed_obj/` | `tu/{1_neutral.obj,scan_to_tu.npz,views.png}` | `face_tu_median_mm ≤ 0.20`, `p95 ≤ 0.80`, thiếu độ sâu `0/68` |
| | A5 | `python -m identity.scan.fix_eyes` | `tu/`, `posed_obj/` | `tu/1_neutral.{obj,jpg}`, `*_preeye.*` | Đã vá 2 lỗ mắt không còn hốc trắng |
| | A6 | `python -m identity.scan.project_frames` | `tu/`, `frames/` | `tu/1_neutral.jpg` (4K), `1_neutral_oc.jpg` | `UV coverage ≥ 75%`, `lm_reproj_err_px ≤ 10.0`, `hair_glare_pct ≤ 1.0%` |
| | A7 | `python -m identity.make_npc_heads_tu --scan ... --keep-eyes` | `tu/` | `npc_heads_scan/<name>.{json,png}` | File tồn tại, `eye_d` hợp lý (`55–75 mm`) |
| **B. Thân 3D** | B1 | `identity/scan/extract_frames.py --win 7` | `<name>_2.mp4` | `data/scans/<name>_body/frames/*.jpg` | Số frame giữ lại `≥ 150` |
| | B2 | `data/scans/person_masks` (`person_masks.swift`) | `body/frames/` | `body/masks/*.png` | Đủ `100%` mask khớp số lượng frame |
| | B3 | `godot --headless -s tools/export_rb_pose.gd -- human_m06` | `human.tscn` | `body/rb_human_m06.json` | Đủ `4,433` đỉnh, `81` xương |
| | B4 | `photogrammetry` (`full`) | `body/frames/` | `body/posed.{usdz,json}` | Pose hợp lệ `≥ 75%` frame |
| | B5 | `usdz_to_obj.py` + `identity.scan.carve_body` | `posed.*`, `frames/`, `masks/` | `posed_obj/`, `carve.npz`, `carve_check.png` | `silhouette_err_px ≤ 5.0 px` |
| | B6 | `identity.scan.scan_body ... --carve carve.npz` *(hoặc wrapper tinh chỉnh riêng)* | `posed_obj/`, `rb_human_m06.json`, `carve.npz`, `npc_heads_scan/<name>` | `npc_bodies_scan/<name>.{json,png}`, `body_check.png` | `connected_components == 1`, `arm_sym_ratio ≥ 0.70`, `leg_sym_ratio ≥ 0.80`, `ICP ≤ 5.0 mm` |
| **C. Render & Đo** | C1a | `godot -s tools/preview_body.gd` *(chạy trong RealVNC)* | `npc_{heads,bodies}_scan/<name>` | `face_versions_preview/<name>_preview.png` | Đủ 10 panel (`idle`/`walk` × 4 góc + 2 cận mặt) |
| | C1b | `godot --fixed-fps 30 res://tools/record_twin_video.tscn` + `ffmpeg` *(trong RealVNC)* | `npc_{heads,bodies}_scan/<name>` | `face_versions_preview/<name>_3d_godot.mp4` | Đủ `450/450` frame (`15.0s`, 1280×720, 30fps — **không đóng cửa sổ sớm**) |
| | C2 | `capture_benchmark.gd` + `eval_huy_real.py` + script đo Geometric/Visual | Ảnh Sim Godot + ảnh thật `<name>_3a/` | Báo cáo số liệu JSON/MD | Đạt `100%` **Hard Gates** trong [EVALUATION.md](./EVALUATION.md) |

---

## 4. Quy trình Vòng lặp Cải thiện Model (Improvement Loop)

Khi bất kỳ metric nào trong [EVALUATION.md](./EVALUATION.md) báo **`FAIL`**, thực hiện đúng 5 bước (không nhảy cóc):

1. **Chốt số liệu Baseline:** Lưu toàn bộ metric trước khi sửa vào file prompt log `vXXXX`.
2. **Khoanh vùng nguyên nhân theo Metric FAIL:**
   - `neck_gap_mm` / `neck_hole_px_pct` / `neck_skin_deltaE` FAIL → chỉnh `y_cut_0`, `y_cut_slope`, ICP đầu–cổ trong `scan_body.py` hoặc tinh chỉnh trực quan có lưu JSON bằng `godot --path sim_vision/godot --resolution 1440x900 res://tools/inspect_body.tscn -- <name>`.
   - `hair_glare_pct` FAIL → tinh chỉnh bộ lọc khử chói tóc trong `project_frames.py` (mở rộng ngưỡng `HSV` hoặc inpaint vùng đỉnh đầu/gáy) rồi xuất lại `make_npc_heads_tu.py`.
   - `arm_sym_ratio` / `connected_components` FAIL → tạo wrapper riêng (như `thuan_body/run_scan_body_thuan.py`) điều chỉnh ngưỡng `vh_arm_gap`, `vh_outer`, và bán kính `binary_opening`.
   - `edge_stretch_p95` / `trunk_arm_pull_mm` FAIL → kiểm tra phân vùng giải phẫu và trọng số FK skinning trong `scan_body.py` / `reconstruct_gaps.py`.
   - `SFace` / `OSNet` / `LPIPS` FAIL ở góc cụ thể → đối chiếu cặp ảnh `Real vs Sim` tại đúng `(khoảng cách, góc)` bị tụt điểm.
3. **Chạy lại đúng chặng bị ảnh hưởng** (không chạy lại Object Capture nếu `posed.usdz` đã đạt chuẩn).
4. **Đo lại toàn bộ bộ metric** (bao gồm kiểm tra không regression các metric vốn đã `PASS`).
5. **Ghi nhận kết quả so sánh `Trước vs Sau`** vào `docs/AI-Human-logs/huy/docs/prompts/vXXXX_*.md`.
