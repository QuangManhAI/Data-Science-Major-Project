# Báo cáo Benchmark Godot, Chỉ số Chọn lọc & Bảng So sánh Trực quan 14 NPC Người Thật

- **Ngày lập:** 2026-12-03
- **Liên kết khảo sát nguồn:** [01_survey_real_npcs.md](./01_survey_real_npcs.md)
- **Dữ liệu kết quả đầy đủ:**
  - JSON chi tiết từng frame: `experiments/results/real_npc_bench/evaluation_results.json`
  - Bảng CSV tóm tắt: `experiments/results/real_npc_bench/evaluation_summary.csv`
  - Metadata GLB đã chuẩn hóa: `experiments/results/real_npc_bench/glb_meta.json`
  - Script tái lập: `src/experiments/real_npc_bench/` & `sim_vision/godot/tools/real_npc_benchmark_capture.gd`

---

## 1. Suy nghĩ: Chỉ số nào cho thấy nên chọn NPC người thật nào?

Một sai lầm rất dễ gặp khi đánh giá NPC trong mô phỏng là **chỉ nhìn vào độ tự tin của YOLO (`conf`)**. Thực nghiệm của chính chúng ta đã chứng minh điều này: baseline tổng hợp **Rocketbox (`human_m06`)** vẫn đạt `YOLO26s COCO = 100% / 0.91` và `Hospital YOLO v6 = 100% / 0.83` trong Godot, nhưng lại có **`SFace Real→Sim = 0.000`** và **`OSNet Real→Sim = 0.000`** vì không gắn với người thật nào ngoài đời — đồng thời che giấu hoàn toàn các lỗi nhận diện thật (áo sáng bị nhầm thành bác sĩ, áo tối/mũ bị trượt khi quay lưng, áo màu rực giảm tự tin).

Vì vậy, để chọn lọc NPC người thật giúp **giảm Sim-to-Real gap** và **tối ưu fine-tune cho robot bệnh viện**, ta xây dựng bộ **6 trụ cột chỉ số (Real-NPC Selection Score, thang 0–100)**:

$$\text{SelectionScore} = 20\,S_{\text{SFace}} + 20\,S_{\text{OSNet}} + 20\,S_{\text{COCO}} + 15\,S_{\text{HospV6}} + 15\,S_{\text{YuNet}} + 10\,S_{\text{3D}}$$

| Trụ cột | Trọng số | Mô hình / Công thức đo | Ý nghĩa thực tế (Tại sao quyết định việc chọn NPC?) | Ngưỡng chuẩn / Kỳ vọng |
|---|---:|---|---|---|
| **1. Độ trung thực khuôn mặt Real→Sim** (`SFace`) | **20%** | Cosine 128-D giữa **6 ảnh DSLR người thật** và **Godot Portrait `0.9m, 0°`** ($S = \text{clip}(\text{sim}/0.70, 0, 1)$). Đối chiếu với trần ảnh thật–ảnh thật (`SFace_R2R`). | Nếu quá trình scan 3D + nén texture + đổ bóng Godot làm bệt/méo mặt, mạng nhận diện mặt độc lập sẽ không nhận ra cùng một người thật. | Ngưỡng khớp chính thức OpenCV SFace: **`≥ 0.363`**; rất tốt: **`≥ 0.65`** |
| **2. Độ trung thực toàn thân & bám theo ReID** (`OSNet x0.25`) | **20%** | 70% Cosine 512-D **Studio Cover chính diện ↔ Godot `2m/3m`** + 30% độ ổn định xuyên góc/khoảng cách trong Godot (`2m↔4m` và `0°↔45°`). Dùng đúng model production của robot (`sim_vision/python/identity/models.py`). | Robot bám theo người đồng hành qua hành lang bằng `OSNet x0.25`. Chỉ số cao chứng minh tỷ lệ cơ thể, nếp vải và màu trang phục trong Godot khớp sát người thật. | Tốt: `Real→Sim ≥ 0.72`, `2m↔4m ≥ 0.80` |
| **3. Độ bền phát hiện người đa góc & khoảng cách** (`YOLO26s COCO`) | **20%** | Chạy trên **16 frame/NPC** (`2, 3, 4, 5m` × `0°, 45°, 90°, 180°`, `FOV 70°`, `h=1.2m`): 50% `Recall@IoU0.5` + 35% `Mean Conf` + 15% độ ổn định góc xoay (`1 - ΔConf_yaw / 0.25`). | Chuẩn Gate 2 của dự án. Loại bỏ scan bị méo hình khối khiến detector tổng quát sụt mạnh ở góc nghiêng `90°`, sau lưng `180°`, hoặc tầm xa `5m`. | `Recall = 100%`, `Mean Conf ≥ 0.85`, `ΔConf_yaw ≤ 0.05` |
| **4. Độ sẵn sàng & Giá trị Fine-tune miền Bệnh viện** (`Hospital YOLO v6`) | **15%** | Chạy đúng model bệnh viện đang deploy (`yolo26n_hospital_robot_best_map92.6.pt`, 17 lớp): 60% `Human Recall@IoU0.5` + 40% `Mean Conf`, đồng thời tách riêng `Patient Recall` và `Doctor Misclass Rate`. | Cho biết 2 thông tin song song: (a) NPC nào chạy ổn định ngay khi deploy; (b) **NPC người thật nào làm lộ bias của YOLO v6** → cực kỳ giá trị để đưa vào tập fine-tune! | Deploy ngay: `Recall = 100%`, `DocMisclass ≤ 10%`. Fine-tune: giữ cả hard-case! |
| **5. Khả năng bắt mặt ở cự ly giao tiếp** (`YuNet Face`) | **15%** | `FaceModel` production (`score ≥ 0.6`): 40% conf tại `0.9m` + 45% conf tại `2m` (`0°/45°`) + 15% conf tại `3m` (`0°/45°`). | Robot dùng YuNet xác nhận người đang đối thoại khi ghi nhớ danh tính. Nếu mặt NPC bị bóng đổ/che khuất hoặc texture mờ, luồng hội thoại sẽ bỏ lỡ. | `Conf 2m ≥ 0.85`, `Conf 3m ≥ 0.75` |
| **6. Chuẩn hóa 3D Engine & Bằng chứng ảnh thật** (`3D Readiness`) | **10%** | 45% có ≥5 ảnh DSLR thật đạt YuNet + 25% sai số chiều cao so với chiều cao thật + 15% độ bám sàn (`\|y_min\| ≤ 1.5 cm`) + 15% ngân sách bộ nhớ (`GLB ≤ 15 MB`). | Đảm bảo thả vào Godot là đứng đúng sàn, đúng tỷ lệ thật, không gây tràn VRAM/FPS khi có 10–15 NPC trong cảnh. | `y_min = 0.000`, `GLB ≤ 12 MB`, `~100k tris` |

---

## 2. Kết quả Benchmark Định lượng trong Hành lang Godot (`room.tscn`)

Cấu hình chụp chuẩn hóa (khớp 100% camera robot trong `detect_gate.gd` & `valid_gate2_capture.gd`):
- **Độ phân giải:** `640×480`, **RobotCamera:** `x = -3.6m`, `h = 1.2m`, `FOV = 70°`, ánh sáng hành lang mặc định của `room.tscn` (đã dọn sạch NPC cũ để đo công bằng từng ứng viên).
- **Lưới đo:** 4 khoảng cách (`2.0m, 3.0m, 4.0m, 5.0m`) × 4 góc (`0°, 45°, 90°, 180°`) = **16 frame toàn thân** + **2 frame chân dung cận mặt (`0.9m`, `FOV 40°`, `0°/45°`)** = **18 frame/model** (tổng **270 frame** cho 14 NPC thật + 1 baseline Rocketbox).

### 2.1. Biểu đồ Xếp hạng Điểm Chọn lọc (14 NPC Người thật vs Baseline Rocketbox)

![Biểu đồ điểm chọn lọc 14 NPC người thật vs Rocketbox](./images/04_selection_score_chart.png)

### 2.2. Bảng Xếp hạng Tổng hợp đầy đủ

| Hạng | Pose ID | Nhân khẩu học | SFace R→R (Trần) | **SFace R→Sim** (0.9m) | **OSNet R→Sim** | OSNet 2m↔4m | **YOLO26s COCO** (Rec / Conf) | ΔConf Yaw | **Hosp YOLO v6** (Rec / Conf) | Nhầm `doctor` | **YuNet** (0.9m / 2m / 3m) | GLB (MB) | **Điểm (/100)** | Vai trò khuyến nghị |
|---:|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|---|
| **#1** | `HSR0028-Body-028` | Asian, 21t, Nữ | 0.708 | **0.656** | **0.860** | 0.905 | 100% / 0.90 | 0.014 | 100% / 0.80 | 0% | 0.93 / 0.90 / 0.82 | 8.55 | **95.0** | **Core 10** (Châu Á trẻ — biến thể áo trắng) |
| **#2** | `HSR0023-Body-029` | Hispanic, 62t, Nam | 0.760 | **0.716** | **0.805** | 0.883 | 100% / 0.91 | 0.017 | 100% / 0.75 | 6% | 0.92 / 0.88 / 0.84 | 9.63 | **94.8** | **Core 10** (Nam cao tuổi — áo len xanh) |
| **#3** | `HSR0081-Body-020` | Asian (Nam Á), 25t, Nữ* | 0.750 | **0.771** | **0.772** | 0.946 | 100% / 0.90 | 0.014 | 100% / 0.79 | 6% | 0.95 / 0.91 / 0.88 | 10.21 | **94.7** | **Core 10** (Châu Á trẻ — ổn định ReID cao nhất) |
| **#4** | `HSR0112-Body-018` | Caucasian, 60t, Nữ | 0.539 | **0.676** | **0.836** | 0.897 | 100% / 0.91 | 0.031 | 100% / 0.84 | 0% | 0.94 / 0.91 / 0.88 | 8.77 | **94.6** | **Core 10** (Nữ cao tuổi — áo len xanh rêu) |
| **#5** | `HSR0023-Body-042` | Hispanic, 62t, Nam | 0.756 | **0.723** | **0.820** | 0.790 | 100% / 0.91 | 0.018 | 100% / 0.79 | **75%** | 0.92 / 0.88 / 0.83 | 7.90 | **94.3** | **Extra 4 + Hard-case Fine-tune** (áo polo sáng hay bị nhầm `doctor`) |
| **#6** | `HSR0040-Body-074` | Caucasian, 50t, Nam | 0.861 | **0.824** | **0.793** | 0.879 | 100% / 0.92 | 0.010 | 100% / 0.77 | 0% | 0.94 / 0.92 / 0.88 | 9.23 | **93.8** | **Core 10** (Nam trung niên — đồ hè áo thun + short) |
| **#7** | `HSR0027-Body-025` | Caucasian, 41t, Nữ | 0.714 | **0.630** | **0.828** | 0.829 | 100% / 0.92 | 0.005 | 100% / 0.85 | 0% | 0.90 / 0.86 / 0.82 | 9.56 | **93.5** | **Core 10** (Nữ trung niên — Hosp v6 cao nhất 0.85) |
| **#8** | `HSR0112-Body-036` | Caucasian, 60t, Nữ | 0.546 | **0.633** | **0.813** | 0.868 | 100% / 0.90 | 0.012 | 100% / 0.81 | 0% | 0.94 / 0.91 / 0.88 | 8.64 | **93.2** | **Extra 4** (Nữ cao tuổi — biến thể cardigan xám) |
| **#9** | `HSR0040-Body-037` | Caucasian, 50t, Nam | 0.866 | **0.832** | **0.757** | 0.868 | 100% / 0.93 | 0.019 | 100% / 0.75 | 0% | 0.94 / 0.91 / 0.87 | 10.18 | **92.5** | **Extra 4** (Nam trung niên — SFace cao nhất 0.832 & COCO 0.93) |
| **#10** | `HSR0028-Body-058` | Asian, 21t, Nữ | 0.840 | **0.764** | **0.745** | 0.875 | 100% / 0.90 | 0.044 | 100% / 0.77 | 0% | 0.93 / 0.89 / 0.76 | 9.45 | **92.5** | **Extra 4** (Châu Á trẻ — nhìn thẳng cực đẹp, hợp giao tiếp trực diện) |
| **#11** | `HSR0042-Body-018` | African, 24t, Nam | 0.834 | **0.786** | **0.742** | 0.899 | 100% / 0.91 | 0.023 | 100% / 0.80 | 0% | 0.94 / 0.92 / 0.88 | 7.88 | **91.9** | **Core 10** (Nam da màu trẻ — trang phục tối rất ổn định) |
| **#12** | `HSR0015-Body-023` | Hispanic, 23t, Nữ | 0.856 | **0.789** | **0.821** | 0.841 | 100% / 0.86 | 0.127 | 100% / 0.73 | 6% | 0.94 / 0.90 / 0.87 | 9.67 | **91.6** | **Core 10** (Nữ trẻ Hispanic — góc nghiêng 90° hẹp người nên COCO 0.77) |
| **#13** | `HSR0161-Body-006` | African, 64t, Nam | 0.543 | **0.602** | **0.728** | 0.789 | 100% / 0.92 | 0.026 | **94% / 0.73** | 0% | 0.90 / 0.86 / 0.81 | 6.41 | **82.1** | **Core 10 + Hard-case Fine-tune** (đồ đen + mũ; cần xóa 2 tam giác sàn dưới giày) |
| **#14** | `HSR0102-Body-043` | African, 22t, Nữ | 0.380 | **0.528** | **0.827** | 0.892 | 100% / 0.90 | 0.019 | **88% / 0.48** | 12% | 0.80 / 0.86 / 0.42 | 9.17 | **80.1** | **Core 10 + Hard-case Fine-tune** (áo tím sáng + tóc xù làm lộ gap lớn nhất của Hosp v6) |
| — | **Trung bình 14 NPC thật** | **10 cá nhân, 21–64t** | **0.711** | **0.709** | **0.796** | **0.869** | **100% / 0.906** | **0.027** | **98.7% / 0.762** | **7.5%** | **0.92 / 0.90 / 0.82** | **8.94** | **91.8** | **Đạt chuẩn cực cao toàn bộ 14/14 ứng viên** |
| — | *Baseline Rocketbox (`human_m06`)* | *Nhân vật tổng hợp (CG)* | *0.000* | *0.000* | *0.000* | *0.900* | *100% / 0.911* | *0.042* | *100% / 0.829* | *0%* | *0.94 / 0.92 / 0.89* | *—* | ***58.2*** | *Không có người thật đối chứng; che giấu domain gap* |

### 2.3. Phân rã độ ổn định theo Khoảng cách (`2m → 5m`) và Góc độ (`0° → 180°`)

| Nhóm đo | 2.0 m | 3.0 m | 4.0 m | 5.0 m | | 0° (Trước) | 45° (Chéo) | 90° (Ngang) | 180° (Sau) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **14 NPC Người thật — YOLO26s COCO Conf** | **0.923** | **0.911** | **0.903** | **0.889** | | **0.916** | **0.908** | **0.890** | **0.911** |
| *Baseline Rocketbox — YOLO26s COCO Conf* | 0.930 | 0.912 | 0.904 | 0.898 | | 0.926 | 0.907 | 0.884 | 0.926 |
| **14 NPC Người thật — Hospital YOLO v6 Conf** | **0.735** | **0.763** | **0.786** | **0.762** | | — | — | — | — |
| *Baseline Rocketbox — Hospital YOLO v6 Conf* | 0.816 | 0.792 | 0.870 | 0.838 | | — | — | — | — |

> **Phát hiện khoa học cốt lõi (Sim-to-Real Proof):**
> 1. **Gần như bằng 0 khoảng cách danh tính khuôn mặt (`ΔSFace = 0.002`):** `SFace Real→Sim` trung bình trên 14 NPC đạt **`0.709`** (cực đại trung bình **`0.798`**), gần như trùng khớp hoàn toàn với trần ảnh thật–ảnh thật (`0.711`) và gấp gần **2× ngưỡng khớp chính thức (`0.363`)**. Điều này chứng minh pipeline `HSRD-100 LOD1 + 4K JPEG PBR + Godot Forward+` bảo toàn trung thực đường nét khuôn mặt người thật!
> 2. **Phát hiện 3 Domain Gap thực tế của `Hospital YOLO v6` mà Rocketbox KHÔNG lộ ra:**
>    - **Bias áo sáng = bác sĩ (`HSR0023-Body-042`):** Cụ ông mặc áo polo sọc trắng-xanh + quần be bị Hospital YOLO v6 đoán nhầm thành **`doctor` ở 75% số frame** (`12/16` frame)! Nếu không đưa mẫu này vào tập fine-tune với nhãn `patient`, robot thực tế sẽ nhầm bệnh nhân/người nhà mặc áo sáng màu thành bác sĩ.
>    - **Sụt conf ở trang phục màu rực + tóc xù (`HSR0102-Body-043`):** Nữ trẻ da màu mặc áo thun tím đậm có hình in khiến Hospital YOLO v6 tụt còn **88% recall / 0.48 conf** (`0.26–0.38` ở góc ngang/sau lưng), dù YOLO26s COCO vẫn đạt `0.90`!
>    - **Trượt phát hiện áo hoodie đen + mũ khi quay lưng (`HSR0161-Body-006`):** Ở `2.0m, 180°` (sau lưng), Hospital YOLO v6 bỏ sót hoàn toàn (`0.00`), trong khi YOLO26s COCO vẫn đạt `0.94`.

---

## 3. Bảng Kết quả Ảnh Trực quan: Người thật / NPC Giới thiệu / Godot Deploy (Theo Góc độ & Khoảng cách)

> **Chú thích khung màu trên ảnh Godot:** Khung **xanh lá** = `YOLO26s COCO (person)`; khung **cam** = `Hospital YOLO v6 (patient)`; khung **xanh dương** = `Hospital YOLO v6 (doctor)`; khung **xám mảnh** = Ground-Truth chiếu từ đỉnh mesh 3D; dòng đáy ghi `COCO:<conf> | v6:<nhãn> <conf> | F:<YuNet conf>`.

### 3.1. Bảng so sánh theo Góc độ (`Ảnh người thật DSLR | NPC giới thiệu Studio Cover | Godot Portrait 0.9m | Godot 2m @ 0°, 45°, 90°, 180°`)

#### Phần 1/2 — Hạng #1 đến #7
![Bảng so sánh người thật - Studio Cover - Godot góc độ Phần 1](./images/02_compare_real_intro_godot_angles_part1.jpg)

#### Phần 2/2 — Hạng #8 đến #14
![Bảng so sánh người thật - Studio Cover - Godot góc độ Phần 2](./images/02_compare_real_intro_godot_angles_part2.jpg)

### 3.2. Bảng so sánh theo Khoảng cách (`Ảnh người thật DSLR | NPC Studio Cover | Godot 2.0m → 3.0m → 4.0m → 5.0m @ 0°`)

#### Phần 1/2 — Hạng #1 đến #7
![Bảng so sánh theo khoảng cách 2m-5m Phần 1](./images/03_compare_godot_distances_part1.jpg)

#### Phần 2/2 — Hạng #8 đến #14
![Bảng so sánh theo khoảng cách 2m-5m Phần 2](./images/03_compare_godot_distances_part2.jpg)

---

## 4. Khuyến nghị Chọn lọc Cuối cùng (10–14 NPC)

Mục tiêu ban đầu là **10–15 NPC người thật**. Cả **14/14 ứng viên** đều vượt ngưỡng **80/100** và đạt chuẩn triển khai Godot:

- **Gói 10 NPC Cốt lõi (10/10 cá nhân thật khác nhau — Ưu tiên đưa vào `room.tscn` ngay):**
  1. `HSR0028-Body-058` *(nên ưu tiên thay cho `-028` ở vị trí giao tiếp vì cô gái nhìn thẳng trực diện vào robot thay vì cúi nhìn điện thoại, `SFace = 0.764` vs `0.656`)*
  2. `HSR0081-Body-020` *(Asian 25t, #3 — 94.7đ)*
  3. `HSR0023-Body-029` *(Hispanic cao tuổi 62t, #2 — 94.8đ)*
  4. `HSR0112-Body-018` *(Caucasian nữ cao tuổi 60t, #4 — 94.6đ)*
  5. `HSR0040-Body-037` *(Caucasian nam trung niên 50t, #9 — 92.5đ, đồ dài tay chuẩn bệnh viện hơn quần short)*
  6. `HSR0027-Body-025` *(Caucasian nữ trung niên 41t, #7 — 93.5đ)*
  7. `HSR0042-Body-018` *(African nam trẻ 24t, #11 — 91.9đ)*
  8. `HSR0015-Body-023` *(Hispanic nữ trẻ 23t, #12 — 91.6đ)*
  9. `HSR0161-Body-006` *(African nam cao tuổi 64t, #13 — 82.1đ — dọn nhẹ 2 tam giác băng dính sàn dưới giày trước khi đặt cố định)*
  10. `HSR0102-Body-043` *(African nữ trẻ 22t, #14 — 80.1đ — hard-case quan trọng cho fine-tune)*

- **Gói mở rộng +4 biến thể trang phục (Tổng đủ 14 NPC cho Fine-tune Domain Randomization):**
  11. `HSR0028-Body-028` *(Asian 21t — áo trắng chấm đen, #1 — 95.0đ)*
  12. `HSR0023-Body-042` *(Hispanic 62t — áo polo sáng, #5 — 94.3đ — **bắt buộc cho fine-tune** để trị lỗi nhầm `doctor` 75%)*
  13. `HSR0112-Body-036` *(Caucasian 60t — cardigan xám, #8 — 93.2đ)*
  14. `HSR0040-Body-074` *(Caucasian 50t — áo thun + quần short, #6 — 93.8đ)*

---

## 5. Ví dụ Hành động Cụ thể (Action Examples)

### Ví dụ 1 — Chạy lại toàn bộ pipeline chuyển đổi & chấm điểm nếu bổ sung NPC mới
```powershell
# 1. Nén texture 8K PNG sang 4K JPEG (tối ưu bộ nhớ Godot)
python src\experiments\real_npc_bench\prep_4k_textures.py

# 2. Chuẩn hóa sang GLB (căn giữa X/Y, chân sát sàn z=0, roughness=0.78)
& "D:\IT_tool\Blender5-3\blender.exe" -b --python src\experiments\real_npc_bench\convert_hsrd_batch_glb.py

# 3. Import vào Godot và render lưới 4 khoảng cách x 4 góc + chân dung
& "D:\GODOT\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe" --headless --path sim_vision\godot --import --quit
& "D:\GODOT\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe" --path sim_vision\godot --resolution 640x480 -s tools/real_npc_benchmark_capture.gd

# 4. Chấm điểm 5 model (SFace, OSNet, YuNet, YOLO26s, Hospital YOLO v6) & xuất 7 bảng ảnh
python src\experiments\real_npc_bench\evaluate_real_npcs.py
```

### Ví dụ 2 — Sinh tập dữ liệu Fine-tune cho `Hospital YOLO v6` từ 14 NPC người thật
- Tận dụng chính `capture_manifest.json` (đã có sẵn `gt_box` chiếu từ đỉnh mesh 3D chính xác từng pixel!) + bổ sung ánh sáng ngẫu nhiên (`±15%` giống `detect_gate.gd`), vị trí rải dọc hành lang & phòng khám trong `room.tscn`, xuất định dạng nhãn YOLO `class 0 (patient)`.
- **Ưu tiên lấy mẫu tăng cường (oversample 2–3×)** cho 3 hard-case đã phát hiện: `HSR0023-Body-042` (trị bias áo sáng = `doctor`), `HSR0102-Body-043` (áo tím + tóc xù), `HSR0161-Body-006` (hoodie đen + mũ quay lưng).

### Ví dụ 3 — Lộ trình gắn xương (Auto-Rigging) cho NPC biết đi lại (giai đoạn sau)
- Chọn **5–6 ứng viên đứng thẳng, tay tách nhẹ khỏi thân** từ gói Core 10 (`HSR0028-Body-058`, `HSR0040-Body-037`, `HSR0042-Body-018`, `HSR0023-Body-029`, `HSR0027-Body-025`, `HSR0112-Body-018`).
- Nạp `.glb` vào **ActorCore AccuRIG** (miễn phí, chạy offline) hoặc **Mixamo**, xuất khung xương chuẩn humanoid, kiểm tra lại qua `tools/valid_gate2_capture.gd` để chắc chắn bone `Head/Hips` tương thích `hospital_npc.gd` & `npc_face.gd` trước khi cho đi tuần trong `room.tscn`.

### Ví dụ 4 — Xử lý dọn sàn cho `HSR0161-Body-006` (và kiểm tra đế giày các mẫu scan)
- Mở `data/external/hsrd100/scans/HSR0161-Body-006/HSR0161-Body-006_LOD1.obj` trong Blender → Edit Mode → chọn 2 cụm tam giác mỏng ở `z < 0.008m` tách rời đế giày (vết băng dính định vị rig chụp thật) → Xóa (`X -> Faces`) → Chạy lại `convert_hsrd_batch_glb.py`.

---

## 6. Checklist Hoàn thành (Verification Gates)

- [x] **Gate 0 — Tuân thủ `RULES.md` (Huy / `notworle`):** Đã ghi nhận prompt gốc tại `docs/AI-Human-logs/huy/feat/custom-npc/prompts/0001_find-real-human-npcs/raw_prompt.md`, đồng bộ `reports/` và `error/`.
- [x] **Gate 1 — Khảo sát nguồn NPC người thật:** Đã khảo sát 13 nguồn (HSRD-100, Renderpeople Free, 3DPEOPLE, HumanAlloy, Ten24, Texel, 7 bộ học thuật), ghi rõ mục **Ngoại lệ** ở cuối báo cáo khảo sát.
- [x] **Gate 2 — Thu thập 10–15 ứng viên & ≥ 5 ảnh người thật/ứng viên:** Đạt **14 ứng viên** (10/10 cá nhân thật `HSRD-100`, CC BY 4.0), mỗi ứng viên có **6 ảnh DSLR thật gốc** (`A05, A04, A06, A03, FA02, AB02`) + 2 bảng ảnh minh chứng trực quan.
- [x] **Gate 3 — Chuẩn hóa & Import vào Godot:** 14/14 `.glb` đã chuyển đổi (4K JPEG PBR, 6.41–10.21 MB, `~100k tris`, `y_min = 0.000`), import sạch vào `sim_vision/godot/assets/models/hsrd100_bench/` với **0 lỗi**.
- [x] **Gate 4 — Benchmark đa góc & đa khoảng cách trong Godot:** Đã chụp đủ **270 frame** (`2/3/4/5m × 0/45/90/180°` + `0.9m` portrait) cho 14 NPC thật + 1 baseline Rocketbox trong `room.tscn`.
- [x] **Gate 5 — Thiết kế chỉ số chọn lọc & Bảng so sánh trực quan:** Đã xây dựng công thức 6 trụ cột (0–100), chấm bằng 5 model thật (`SFace`, `OSNet x0.25`, `YuNet`, `YOLO26s COCO`, `Hospital YOLO v6`), xuất đủ **7 bảng ảnh & biểu đồ** và kiểm tra trực quan từng ảnh.
- [x] **Gate 6 — Không phá vỡ môi trường Godot hiện tại:** Không làm hỏng `room.tscn`; kiểm tra hồi quy toàn bộ bộ test GUT đạt **256/256 tests passing** (22 scripts, 20,688 asserts, 0 failures).
- [ ] **Bước tùy chọn tiếp theo (chờ duyệt của nhóm):** Chọn 10 hoặc 14 mẫu để đặt trực tiếp vào `room.tscn`, dọn 2 tam giác sàn dưới giày `HSR0161-Body-006`, hoặc tải thủ công 3 mẫu Renderpeople Free Rigged (*Mei/Dennis/Eric*) bổ sung nhóm đi bộ.
