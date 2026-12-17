# Báo cáo Đánh giá Đưa Avatar VALID vào Sim (`Cổng 1 → Cổng 2`)

## 1. Bước 0 — Chuẩn bị & Lựa chọn Avatar

- **Nguồn**: [xrtlab/Validated-Avatar-Library-for-Inclusion-and-Diversity---VALID](https://github.com/xrtlab/Validated-Avatar-Library-for-Inclusion-and-Diversity---VALID) (MIT License — đã sao chép vào `sim_vision/godot/assets/models/valid/LICENSE` và ghi trích dẫn bài báo Do et al., *Frontiers in Virtual Reality* 2023 trong `sim_vision/godot/assets/models/valid/SOURCE.md`).
- **Lọc từ 6 avatar Asian trong VALID (`All Models.pdf` + `Asian.xlsx`)**:
  - **Giữ 5 avatar (Casual + Medical)** phù hợp nét người Việt và đa dạng vai trò bệnh viện + độ dài tóc:
    1. `Asian_M_1_Casual` — Nam thường phục (áo polo tối màu, quần short), Asian agreement 0.86 overall / 0.90 within-Asian.
    2. `Asian_M_2_Casual` — Nam thường phục (áo thun trắng, quần jean), Asian agreement 0.98 overall / 1.00 within-Asian.
    3. `Asian_M_2_Medi` — Nam bác sĩ (áo blouse trắng + thẻ tên), Asian agreement 0.98 overall / 1.00 within-Asian.
    4. `Asian_F_1_Medi` — Nữ điều dưỡng (scrubs xanh dương, tóc búi gọn), Asian agreement 0.98 overall / 1.00 within-Asian.
    5. `Asian_F_3_Casual` — Nữ thường phục (áo thun xám, tóc dài thẳng `h_wig`), Asian agreement 0.95 overall / 1.00 within-Asian.
  - **Loại khỏi đợt 1**: `Asian_F_2` (cấu trúc gò má/nét ít thuần Việt hơn, 0.20 AIAN trong đánh giá nội nhóm `Asian.xlsx`, tóc lượn sóng pha xám) và `Asian_M_3` (tóc xoăn ít phổ biến hơn M1/M2).
- **Baseline Rocketbox cho Cổng 2**: `human_m06` (`Male_Adult_06.fbx`, scene `sim_vision/godot/scenes/human.tscn`, baseline gốc của `tools/detect_gate.gd`).

## 2. Bước 1 — Kiểm tra FBX gốc & Chuẩn hoá bằng script `bpy` cố định

Script đọc thông số: `src/experiments/valid_gate/inspect_fbx.py`. Phát hiện cấu trúc FBX gốc của VALID:
- Cả 5 FBX đều chứa cụm đèn/node thừa (`Lights`, `spotLight1..4`) và node bọc `master` (`scale = 0.01`, `rot = +90° X`) → `Reference` (`rot = -90° X`) → Mesh (`rot = +90° X`).
- Chiều cao thế giới ban đầu: **1.7276 – 1.8123 m** (`Asian_M_1_Casual` và `Asian_M_2_Medi` hơi vượt ngưỡng `1.80 m` của Cổng 1), unit scale `1.0`, hướng mặt `-Y` trong Blender (`+Z` trong glTF/Godot).
- **Khác biệt rig so với Rocketbox**: VALID dùng chuẩn **Unity Humanoid** (`Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `LeftEye`, `RightEye`, ... — 84 xương ở Nam, 114 xương ở Nữ do thêm các xương lá `_end`), **không dùng** tên `Bip01 Head` / `Bip01 LEye` / `Bip01 REye` như Rocketbox (`Male_Adult_06.fbx`).
- **Material**: VALID chỉ có **Base Color (`*_color.jpg`) + Normal (`*_high_nm.jpg`)** 2048×2048 24-bit RGB (không có texture Roughness riêng); trình nhập FBX của Blender đặt nhầm `_Body`/`Hair` thành `HASHED/DITHERED` thay vì `OPAQUE` và bật backface culling trên `Hair` (trái với `HairShader.shader` dùng `Cull off`).

| Avatar | Raw H (m) | Norm H (m) | Xương gốc → chuẩn hoá | Shape keys | Texture nhúng | GLB (MB) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `Asian_M_1_Casual` | 1.8123 | 1.72 | 84 → 69 | Giữ nguyên (66+32) | 2K Color + Normal | 13.20 |
| `Asian_M_2_Casual` | 1.7968 | 1.72 | 84 → 69 | Giữ nguyên (66+32) | 2K Color + Normal | 13.31 |
| `Asian_M_2_Medi` | 1.8028 | 1.72 | 84 → 69 | Giữ nguyên (66+32) | 2K Color + Normal | 12.89 |
| `Asian_F_1_Medi` | 1.7302 | 1.65 | 114 → 69 | Giữ nguyên (66+32) | 2K Color + Normal | 13.36 |
| `Asian_F_3_Casual` | 1.7276 | 1.65 | 114 → 69 | Giữ nguyên (66+32) | 2K Color + Normal + Wig Color/Normal | 15.93 |

**Script `bpy` cố định tái sử dụng**: `src/experiments/valid_gate/normalize_valid_avatar.py` (chạy hàng loạt qua `batch_normalize.py`), lưu checkpoint `.blend` tại `experiments/results/valid_gate_v1/blend/*.blend` và xuất `.glb` tại `sim_vision/godot/assets/models/valid/<avatar>/<avatar>.glb` với:
- Gỡ `Lights`/`spotLight*` và `master`, apply transform sạch (`scale = 1`, `rot = 0`, `z_min = 0.000 m`), chuẩn hoá chiều cao **1.72 m** (Nam) / **1.65 m** (Nữ).
- Sửa `_Body` thành `OPAQUE` (`roughness=0.72`, `specular=0.35`) và `Hair` thành `OPAQUE` + `doubleSided` (`Cull Disabled`, `roughness=0.58`).
- Retarget `idle` (`m_idle_neutral_01` / `f_idle_neutral_01`) và `walk` in-place (`m_walk_neutral`, đã khử root XZ drift) sang khung xương giải phẫu Humanoid và nhúng thành NLA tracks trong `.glb`.

## 3. Bước 2 — Kết quả Cổng 1 (Dự án Godot 4.7.2 rỗng độc lập)

Dự án rỗng tại `experiments/results/valid_gate_v1/godot_empty_gate1/` (Forward+, FOV dọc `70°`, camera cao `1.2 m`, khoảng cách `2.5 m`).

| Mục kiểm tra | Tiêu chí | `Asian_F_1_Medi` | `Asian_F_3_Casual` | `Asian_M_1_Casual` | `Asian_M_2_Casual` | `Asian_M_2_Medi` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Scale** | Cao 1.5–1.8 m, đứng sàn `y=0` | Đạt (1.65m, y0=0.000) | Đạt (1.65m, y0=-0.000) | Đạt (1.72m, y0=-0.000) | Đạt (1.72m, y0=0.000) | Đạt (1.72m, y0=0.000) |
| **Hướng + trục** | Quay mặt `+Z`, đứng thẳng | Đạt (dZ=+0.058) | Đạt (dZ=+0.059) | Đạt (dZ=+0.067) | Đạt (dZ=+0.068) | Đạt (dZ=+0.068) |
| **Texture** | Color + Normal + PBR Roughness, không hồng/trắng | Đạt* | Đạt* | Đạt* | Đạt* | Đạt* |
| **Tóc, lông mi** | Không răng cưa / lỗi thứ tự vẽ | Đạt (tóc khối liền) | Đạt (tóc dài 2 mặt Opaque) | Đạt (tóc khối liền) | Đạt (tóc khối liền) | Đạt (tóc khối liền) |
| **Rig** | `idle` & `walk` không méo mesh | Đạt (sải=0.64m) | Đạt (sải=0.68m) | Đạt (sải=0.68m) | Đạt (sải=0.70m) | Đạt (sải=0.63m) |
| **So với Blender** | Màu & vật liệu khớp cùng camera | Đạt (ΔL*=7.4, Δab=1.0) | Đạt (ΔL*=7.9, Δab=0.9) | Đạt (ΔL*=7.5, Δab=0.7) | Đạt (ΔL*=7.2, Δab=0.9) | Đạt (ΔL*=7.2, Δab=0.8) |

\* Ghi chú Texture: VALID gốc chỉ có map Color và Normal (không kèm texture map Roughness rời); giá trị Roughness chuẩn hoá được gán qua scalar PBR (`0.72` thân/da, `0.58` tóc) thay thế nên bề mặt không bóng nhựa và không có vùng hồng/trắng thiếu texture.

- **Ảnh đối chiếu cạnh nhau (`Blender | Godot`)**: [gate1_summary_grid.png](./gate1_renders/gate1_summary_grid.png)
- **Ảnh cận mặt & tóc (kiểm tra alpha/culling)**: [gate1_head_grid.png](./gate1_renders/gate1_head_grid.png)
- **Ảnh animation `walk` (`Blender | Godot`)**: [gate1_walk_grid.png](./gate1_renders/gate1_walk_grid.png)

## 4. Bước 3 — Kết quả Cổng 2 (Dự án robot `sim_vision/godot` + YOLO26s)

### 4.1. Kiểm tra tương thích xương Rocketbox

- Kết quả probe thực tế trong `sim_vision/godot` (`gate2_eval.json -> bone_compatibility`):
  - Baseline `human_m06`: có `Bip01 Head`, `Bip01 LEye`, `Bip01 REye`, `Bip01 Pelvis`.
  - Toàn bộ 5 avatar VALID: **KHÔNG có** `Bip01 *` (`has_bip01_head = false`); thay vào đó dùng `Head`, `LeftEye`, `RightEye`, `Hips`.
  - **Ảnh hưởng tới pipeline hiện tại**: `hospital_npc.gd` (`_attach_nurse_cap`) và `npc_face.gd` (`attach` / `attach_3d`) đều tìm cứng chuỗi `"Bip01 Head"` / `"Bip01 LEye"` / `"Bip01 REye"` (và định vị mũ y tá theo trục +X cục bộ của 3dsMax Biped). Cần bổ sung hàm tìm xương theo danh sách bí danh `["Bip01 Head", "Head"]` (và chỉnh trục hướng lên của mũ theo hướng xương) nếu muốn gắn mũ y tá hoặc face-paste lên avatar VALID.

### 4.2. Định lượng YOLO26s (`--no-face-paste`, mặt nguyên bản VALID)

- **Cấu hình cố định**: `model = yolo26s.pt` (COCO class `0 = person`), `conf = 0.25`, `imgsz = 640`, `NMS iou = 0.7`, lưới `20_standard` (`2, 3, 4, 5 m × 0°, 45°, 90°, 135°, 180°` = 20 ảnh/avatar trong `room.tscn` với camera `1.2 m`, `fov = 70°`, `640×480`).
- **Ngưỡng đạt**: `Recall@IoU0.5 ≥ baseline − 5 điểm %` và `Mean TP Conf ≥ baseline − 0.10`.

| Avatar | N | Recall (conf≥0.25) | Δ Recall (pp) | Mean TP Conf | Δ Conf | Recall@0.40 | Recall@0.50 | Kết luận Cổng 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_human_m06` (Baseline) | 20 | 100.0% | +0.0 | 0.9102 | +0.0000 | 100.0% | 100.0% | Baseline |
| `Asian_F_1_Medi` | 20 | 100.0% | +0.0 | 0.8992 | -0.0110 | 100.0% | 100.0% | **Đạt** |
| `Asian_F_3_Casual` | 20 | 100.0% | +0.0 | 0.8786 | -0.0316 | 100.0% | 100.0% | **Đạt** |
| `Asian_M_1_Casual` | 20 | 100.0% | +0.0 | 0.8992 | -0.0110 | 100.0% | 100.0% | **Đạt** |
| `Asian_M_2_Casual` | 20 | 100.0% | +0.0 | 0.9041 | -0.0061 | 100.0% | 100.0% | **Đạt** |
| `Asian_M_2_Medi` | 20 | 100.0% | +0.0 | 0.9019 | -0.0083 | 100.0% | 100.0% | **Đạt** |

### 4.3. Phân rã theo khoảng cách (`2..5 m`) và góc quay (`0..180°`)

| Avatar | Conf @ 2m | Conf @ 3m | Conf @ 4m | Conf @ 5m | Conf @ 0° | Conf @ 90° | Conf @ 180° |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_human_m06` | 0.929 | 0.911 | 0.901 | 0.899 | 0.925 | 0.883 | 0.927 |
| `Asian_F_1_Medi` | 0.916 | 0.899 | 0.892 | 0.889 | 0.903 | 0.876 | 0.914 |
| `Asian_F_3_Casual` | 0.917 | 0.870 | 0.853 | 0.875 | 0.898 | 0.805 | 0.909 |
| `Asian_M_1_Casual` | 0.922 | 0.890 | 0.892 | 0.892 | 0.908 | 0.880 | 0.910 |
| `Asian_M_2_Casual` | 0.920 | 0.894 | 0.904 | 0.898 | 0.915 | 0.885 | 0.912 |
| `Asian_M_2_Medi` | 0.905 | 0.902 | 0.904 | 0.897 | 0.902 | 0.900 | 0.907 |

- **Biểu đồ tổng hợp Cổng 2**: [gate2_overview_bars.png](./gate2_renders/gate2_overview_bars.png)
- **Đường cong theo khoảng cách & góc quay**: [gate2_distance_yaw_curves.png](./gate2_renders/gate2_distance_yaw_curves.png)
- **Ảnh mẫu kèm BBox GT & YOLO26s**: [gate2_sample_detections.png](./gate2_renders/gate2_sample_detections.png)

## 5. Kết luận & Quy trình lặp lại cho avatar mới

- **Avatar VALID ĐẠT cả Cổng 1 & Cổng 2 (5/5)**: `Asian_F_1_Medi`, `Asian_F_3_Casual`, `Asian_M_1_Casual`, `Asian_M_2_Casual`, `Asian_M_2_Medi`.
- **Quy trình lặp lại cho avatar VALID mới**:
  1. Kiểm tra metadata `inspect_fbx.py` (không sửa FBX gốc).
  2. Chạy `normalize_valid_avatar.py` với `--target-height` (`1.72` nam / `1.65` nữ), `--idle-fbx`, `--walk-fbx` để xuất `.blend` + `.glb` sạch.
  3. Chạy Cổng 1 (`godot_empty_gate1`) + `evaluate_gate1_compare.py` kiểm tra 6 tiêu chí + ảnh `Blender | Godot`.
  4. Chạy Cổng 2 (`sim_vision/godot/tools/valid_gate2_capture.gd`) + `evaluate_gate2_yolo.py` so với baseline `human_m06`.
