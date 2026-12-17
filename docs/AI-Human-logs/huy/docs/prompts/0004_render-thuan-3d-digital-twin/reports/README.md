# Báo cáo Quy trình, Phương pháp & Tracking Render Digital Twin 3D — Thuận (`thuan`)

- **Ngày thực hiện:** 2026-12-05
- **Prompt log:** [raw_prompt.md](../raw_prompt.md) · **Nhật ký lỗi & khắc phục:** [error/README.md](../error/README.md)
- **Máy thực thi:** `Nhus-Mac-mini` (`nhus-mac-mini.tailbb77c5.ts.net` — Apple M4, 16 GB RAM, macOS 26.5.2, tài khoản `duchuy`)
- **Worktree pipeline mới nhất (bản Dec 4):** `/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity`
- **Nguồn dữ liệu:** `Thuận_1.mp4` (91,642,615 bytes · 42.5s · 1080×1920 · 1,273 frame) và `Thuận_2.mp4` (119,619,630 bytes · 55.5s · 1080×1920 · 1,662 frame) — đã đối chiếu khớp chính xác từng byte với Hugging Face [`notworLe/thu-video-3d/thuan`](https://huggingface.co/datasets/notworLe/thu-video-3d/tree/main/thuan).

---

## 1. Kiến trúc Pipeline & Phương pháp kỹ thuật (3 chặng)

### Chặng A — Dựng ĐẦU 3D sắc nét (`thuan_head` → `npc_heads_scan/thuan.{json,png}`)
1. **Tách & lọc frame sắc nét (`identity/scan/extract_frames.py --win 5`):**
   - Đọc luồng video (tự xoay theo metadata), chia cửa sổ 5 frame, chấm độ nét bằng phương sai **Laplacian** vùng trung tâm, chọn 1 frame nét nhất mỗi cửa sổ và loại frame nhòe (`< 0.35 × median`).
   - Kết quả Thuận: **`224 / 1,273`** frame (trung vị độ nét cửa sổ = `58`).
2. **Dựng lưới 3D + tư thế camera (`identity/scan/photogrammetry.swift`):**
   - Chạy **Apple Object Capture (`RealityKit PhotogrammetrySession`, detail = `full`, `featureSensitivity = .high`, `sampleOrdering = .sequential`, `isObjectMaskingEnabled = true`)** trên GPU Apple M4.
   - Xuất đồng thời mesh 3D (`posed.usdz`) và pose camera bundle-adjusted (`posed.json`) trên cùng hệ tọa độ.
   - Kết quả Thuận: **187 pose camera** hợp lệ + `posed.usdz`.
3. **Giải nén USDZ (`identity/scan/usdz_to_obj.py`):**
   - Chuyển `posed.usdz` thành `posed_obj/mesh.obj` + texture gốc.
4. **Khớp topology khuôn chuẩn FaceScape TU (`identity/scan/scan_to_tu.py`):**
   - Dò 68 facial landmarks trên góc nhìn chuẩn hóa, căn chỉnh cứng (Procrustes) rồi biến dạng non-rigid giảm dần độ cứng ($\alpha: 30 \to 0.5$, $\beta: 60 \to 2$) để đưa mesh quét về đúng topology đỉnh/UV chuẩn **FaceScape TU-Model** (tương thích xương đầu/mắt Godot).
   - Kết quả Thuận: `scale = 547.0 mm/đơn vị`, thiếu độ sâu **`0/68`**, khớp **`86.1%`** đỉnh, khoảng cách trung vị **`0.05 mm`**, p95 **`0.34 mm`**.
5. **Vá mắt thật (`identity/scan/fix_eyes.py`):**
   - Vá 2 lỗ khe mí mặc định của khuôn TU bằng hình học + màu mắt thật chiếu thẳng từ bản quét gốc (tránh lỗi mắt trắng / nhãn cầu giả).
   - Kết quả Thuận: **`+372 đỉnh`** vá lỗ mắt, dời `z` trung bình `0.06 mm`, **`328,708 texel`** vùng mắt từ texture quét 4096×4096.
6. **Chiếu texture 4K từ frame video gốc (`identity/scan/project_frames.py`):**
   - Dò 68 landmark trên 224 frame, khớp pose camera Object Capture, **lọc frame chớp mắt** (`EAR ≥ 0.82 × median`), khử chói đèn trắng trên tóc, chiếu màu đa góc (trọng số $\cos^K \times \text{sharpness} / (1 + \text{err})$) lên UV **4096×4096**.
   - Kết quả Thuận: phát hiện mặt trên `167/224` frame, giữ **`112/167`** frame (`EAR ≥ 0.243`), độ phủ **`83.5%`** trên 11,011,584 texel → ghi đè `tu/1_neutral.jpg`.
7. **Xuất asset đầu cho Godot (`identity/make_npc_heads_tu.py --scan ... thuan --keep-eyes`):**
   - Chuẩn hóa hệ tọa độ theo khoảng cách giữa 2 mắt (`eye_d = 70.6 mm`), giữ mắt thật (`--keep-eyes`), xuất:
     - `sim_vision/godot/assets/textures/npc_heads_scan/thuan.json` (**3.8 MB**, `27,349` đỉnh, `53,954` tam giác)
     - `sim_vision/godot/assets/textures/npc_heads_scan/thuan.png` (**2.3 MB**)

### Chặng B — Dựng TOÀN THÂN 3D có xương đi bộ (`thuan_body` → `npc_bodies_scan/thuan.{json,png}`)
1. **Tách frame nét (`extract_frames.py --win 7`):** Thu **`206 / 1,662`** frame sắc nét từ `Thuận_2.mp4` (trung vị độ nét = `72`).
2. **Tách mask người bằng Apple Vision (`person_masks.swift`):** Tạo **`206 / 206`** ảnh mask xám (`VNGeneratePersonSegmentationRequest`, mức `.accurate`) tại `thuan_body/masks/`.
3. **Xuất tư thế đứng khung xương Rocketbox (`tools/export_rb_pose.gd -- human_m06`):** Chạy Godot `--headless` xuất **4,433 đỉnh, 81 xương** của `human_m06` (`rb_human_m06.json`, 459 KB) làm khung đích để chuyển trọng số skin.
4. **Object Capture toàn thân (`photogrammetry.swift` + `usdz_to_obj.py`):** Dựng mesh toàn thân `posed.usdz` + `posed.json` + `posed_obj/`.
5. **Khắc màng lấp Visual Hull (`identity/scan/carve_body.py`):** Chiếu ngược đỉnh mesh 3D vào 206 mask người bằng pose camera `posed.json`; mọi đỉnh thuộc "màng ảo" lấp giữa khe tay–thân hoặc giữa hai chân sẽ chiếu ra nền ở nhiều góc nhìn → đánh dấu vào `carve.npz` + xuất `carve_check.png`.
6. **Remesh tách khe + Gắn skin đi bộ (`identity/scan/scan_body.py`, `remesh_body.py`, `reconstruct_gaps.py`):**
   - Cắt đầu mờ dưới cằm (nhường vị trí khớp cổ cho đầu nét Chặng A).
   - Gọt khối voxel / marching cubes & đóng vách kín vùng khe tay–hông và hai chân.
   - Phân tách đỉnh **tay** vs **thân** bằng khoảng cách trắc địa (**Dijkstra trên mặt lưới**) để khi vung tay không kéo lõm áo, rồi truyền trọng số skin 4 xương gần nhất từ `rb_human_m06.json` → xuất `npc_bodies_scan/thuan.{json,png}` + `body_check.png`.

### Chặng C — Kiểm định & Render trong Godot (`face_versions_preview/thuan_*`)
1. **Kiểm định trực quan từng chặng:** Kiểm tra `thuan_head/tu/views.png`, `thuan_body/carve_check.png`, `thuan_body/body_check.png`.
2. **Render ảnh preview toàn thân (`tools/preview_body.gd`):** Gắn `npc_heads_scan/thuan` + `npc_bodies_scan/thuan` lên `human.tscn` trong `room.tscn`, chụp đứng/đi × 4 góc (`0°, 45°, 90°, 180°`) + 2 ảnh cận đầu → `face_versions_preview/thuan_preview.png`.
3. **Quay video showcase 360° + đi bộ (`tools/record_twin_video.tscn` + `ffmpeg`):** Quay 450 frame (15s, 1280×720, 30 FPS: 0–6s xoay 360° kèm khung PiP cận đầu–cổ, 6–15s đi bộ trong hành lang bệnh viện) → nén H.264 `face_versions_preview/thuan_3d_godot.mp4`.

---

## 2. Minh chứng trực quan

### 2.1. Chặng A — Kiểm tra đầu 3D (`thuan_head/tu/views.png`)
![Đầu 3D Thuận 4 góc (TU fit vs Object Capture)](../images/thuan_head_views.png)

### 2.2. Chặng B — Khắc khe Visual Hull & Toàn thân sau tinh chỉnh (`carve_check.png`, `body_check.png`)
![Kiểm tra Visual Hull carve_check](../images/carve_check.png)

![Toàn thân 3D Thuận khớp khung xương Rocketbox (đã fix cẳng tay trái)](../images/body_check.png)

### 2.3. Chặng C — Ảnh Preview Godot Toàn thân (`thuan_preview.png`)
![Preview Digital Twin 3D Thuận trong hành lang bệnh viện Godot](../images/thuan_preview.png)

- **Video showcase hiện có:** [thuan_3d_godot.mp4](../images/thuan_3d_godot.mp4) *(1280×720, H.264, 30 FPS — bản vừa chạy mới quay được `143/450` frame = `4.77s`, dừng ở góc `286°` do đóng cửa sổ Godot sớm trước đoạn đi bộ `6s→15s`; chạy lại không đóng cửa sổ sẽ đủ trọn `15.0s` / `450` frame).*

---

## 3. Bảng Tracking Tiến độ

| Chặng | Bước | Trạng thái | Đầu ra / Số liệu |
|---|---|---|---|
| **A. Đầu 3D** | A1. Tách frame `Thuận_1.mp4` | ✅ Hoàn thành | `224/1,273` frame nét |
| | A2. Apple Object Capture | ✅ Hoàn thành | `187` pose + `thuan_head/posed.usdz` |
| | A3. `usdz_to_obj` | ✅ Hoàn thành | `thuan_head/posed_obj/` |
| | A4. Khớp topology TU (`scan_to_tu`) | ✅ Hoàn thành | Khớp `86.1%`, trung vị **`0.05 mm`**, p95 **`0.34 mm`** |
| | A5. Vá mắt thật (`fix_eyes`) | ✅ Hoàn thành | `+372` đỉnh, `328,708` texel vùng mắt |
| | A6. Chiếu texture 4K (`project_frames`) | ✅ Hoàn thành | `112/167` frame (`EAR ≥ 0.243`), phủ **`83.5%`** |
| | A7. Xuất đầu Godot (`make_npc_heads_tu`) | ✅ Hoàn thành | `npc_heads_scan/thuan.json` (3.8 MB) + `.png` (2.3 MB) |
| **B. Thân 3D** | B1. Tách frame `Thuận_2.mp4` | ✅ Hoàn thành | `206/1,662` frame nét |
| | B2. Mask người Apple Vision (`person_masks`) | ✅ Hoàn thành | `206/206` mask PNG |
| | B3. Xuất xương Rocketbox (`export_rb_pose`) | ✅ Hoàn thành | `rb_human_m06.json` (`4,433` đỉnh, `81` xương) |
| | B4. Object Capture toàn thân | ✅ Hoàn thành | `191/206` pose, `posed.usdz` (49 MB), `31,938` đỉnh |
| | B5. `usdz_to_obj` + `carve_body` | ✅ Hoàn thành | Lệch bóng trung bình `3.71 px`, `6,884` đỉnh màng nền |
| | B6. `scan_body` (remesh + skin + fix `armL`) | ✅ Hoàn thành | `57,458` đỉnh, `93,902` tam giác, `20` xương chính (`armL=4,700`, `armR=4,114`, `legL=14,118`, `legR=13,561`) → `npc_bodies_scan/thuan.{json,png}` (15 MB + 9.2 MB) |
| **C. Render** | C1. Kiểm định trực quan (`views`, `carve_check`, `body_check`) | ✅ Hoàn thành | Đã sửa sạch lỗi đứt cẳng tay trái, 2 tay & 2 chân tách đẹp |
| | C2. Render `thuan_preview.png` | ✅ Hoàn thành | `face_versions_preview/thuan_preview.png` (1.0 MB) — mặt, kính, áo Lotso, 2 tay & dáng đi rất mượt |
| | C3. Render `thuan_3d_godot.mp4` | ⚠️ Mới đủ 4.77s | `143/450` frame (dừng ở góc 286°, chưa tới đoạn đi bộ 6–15s — cần chạy lại không đóng cửa sổ Godot) |

---

## 4. Script tái lập trọn gói trên Mac mini
Đã lưu sẵn script tự động chạy lại an toàn (bỏ qua các bước đã có file đầu ra):
```zsh
/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/data/scans/run_thuan_gui.sh
```
