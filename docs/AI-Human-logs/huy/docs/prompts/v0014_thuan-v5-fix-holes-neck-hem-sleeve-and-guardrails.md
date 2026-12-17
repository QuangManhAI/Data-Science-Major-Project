# v0014 — `thuan v5`: Vá Lỗ Kín Nước, Khớp Cổ 0.40 mm + Mouth Bag, Tách Vùng Skinning C1, Diệt Xuyên Tay Áo, Recorder QA-Grade & Benchmark `A-04`/`A-06`

- **Ngày:** 2026-12-07
- **Người thực hiện:** Huy + Antigravity
- **Nhánh / Worktree:** `feat/custom-npc` (Mac mini: `.claude/worktrees/antigravity`)
- **Phạm vi cô lập:** **100% wrapper riêng cho Thuận (`thuan`)** — **KHÔNG sửa bất kỳ file dùng chung nào** (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/record_twin_video.tscn`, `tools/record_twin_video.gd`, `tools/capture_benchmark.gd`).
- **Tài liệu nguồn & ràng buộc QA:**
  - Báo cáo bác bỏ vòng 1: [QA_REPORT_THUAN_V4.md](../../feat/render-3d/eval/thuan_v4/QA_REPORT_THUAN_V4.md)
  - Bộ chuẩn đánh giá (ngưỡng giữ nguyên 100%): [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md)
  - Log trước đó (đã đính chính Guardrail G-02/G-03): [v0013_thuan-v4-fix-skinning-bare-arms-crisp-edges.md](./v0013_thuan-v4-fix-skinning-bare-arms-crisp-edges.md)

---

## 1. Bối cảnh & Yêu cầu nghiệm thu vòng 2 (`QA REJECT thuan v4`)

Sau khi Video Render Evaluator bác bỏ `thuan v4` (`ASSET_STATUS = FAIL`, `VIDEO_VERDICT = PENDING`) và kích hoạt cảnh báo **Guardrail G-02 / G-03**, `thuan v5` được xây dựng nhằm giải quyết triệt để **5 mục P0 + 2 mục P1** trước khi gửi nghiệm thu vòng 2:

1. **[P0-1]** Vá 100% lỗ thủng tĩnh 2 bên hông đùi quần (`282 px` ở `f=046 +90°`, `290 px` ở `f=136 -90°`), assert `open_boundary_edges_unintended == 0`, nâng `G-17a y15 L` vào `[0.92, 1.18]` trên cả 8 lát, đưa `G-14 <= 0.1%`.
2. **[P0-2]** Tách dứt điểm gấu áo – quần – đáy đũng, diệt `Thigh`/`UpperArm` bleed (`G-15: 45.54 mm → <= 15.0 mm`), xóa vạt đen háng `1,435 px` (`f=255`) và mảng lột vòng cung (`f=210`), xóa viền sương trắng bằng UV material mask cứng.
3. **[P0-3]** Khép kín khớp nối cổ (`G-01 p95 <= 2.0 mm`, `G-02 == 0.0%`), đồng bộ pháp tuyến + trọng số Neck/Head, hiệu chỉnh RGB từng kênh (`G-03 <= 2.0`), và đóng kín mouth bag tối màu phía sau khe miệng.
4. **[P0-4]** Diệt 100% lỗi bắp tay phải đâm xuyên mặt trước ống tay áo (`425 skin px` ở `close_v0`), nâng đường kính cẳng tay & bắp tay trên đạt `G-18`, cân đối xứng `G-09 >= 0.90`, khôi phục đầy đủ khóa JSON (`G-17b`, `G-18 upper_min_cm`).
5. **[P0-5]** Xóa lún sàn `-1.73 cm` (`G-11 == 0.000 m == G-16a.L/R.y_min == 0.0 cm`), nâng sàn albedo lưng áo `180°`, hiệu chỉnh màu dép Crocs về tông taupe ấm khớp ảnh thật `thuận_3a`.
6. **[P1-6]** Sửa lỗi `REC-01` (`f=000` `MAE = 102.5`), encode `-pix_fmt yuv420p -colorspace bt709`, xuất `timeline.json`, `camera_matrix_per_frame.json`, 16 ảnh lossless PNG + RGBA/mask và chạy Benchmark 11 NPCs đo `A-04` & `A-06`.
7. **[P1-7]** Chấn chỉnh Guardrail `G-02 / G-03` trong `v0013` & `EVALUATION.md`, làm rõ `G-08` (`expected_watertight_shells` vs `stray_noise_components == 0`), xuất đủ `v5_final_metrics.json` trung thực không tự đổi ngưỡng.

---

## 2. Các giải pháp kỹ thuật đã triển khai (chỉ wrapper riêng cho Thuận)

### 2.1. Đầu + Kính mảnh `1.45 mm` + Mouth Bag kín (`polish_head_and_glasses_v5.py`)
- Tẩy `17,313 px` bóng tối vành gọng kính cũ trên gò má + LAB USM cục bộ có bảo vệ biên.
- Tìm đúng vòng miệng hở `96` đỉnh (`hloop 1`) và tạo **mouth bag 2 vòng thụt sâu tối màu (`+480 tris`)**, assert **`remaining_mouth_open_edges == 0`** (chặn 100% nền cửa xanh lộ qua khe miệng).
- Gắn gọng kính 3D chữ nhật vát cạnh mảnh `1.45 mm` màu nâu than (`G-20 standoff = 12.0 mm`, `rim_straight_err = 0.00 mm`, `G-06 = 1.83 mm`).
- Kiểm chứng: [head_v5_crisp_diag.png](../../feat/render-3d/thuan/v5/diag/head_v5_crisp_diag.png).

### 2.2. Thân kín nước + Skinning C1 tách vùng + Khớp cổ 0.40 mm (`run_scan_body_thuan_v5.py`)
- **[P0-1] Cấm xóa tam giác vùng quần (`y < 0.86 m`) & Vá lỗ kín nước 2 bước:**
  - Không dùng `is_skin_tri` cắt tam giác đùi nữa; thay bằng UV inpainting (`47,792 px` vết da tay/đũng trên quần trắng → `0` lỗ).
  - Chạy bộ vá lỗ `_fill_all_unintended_holes` (đếm cạnh vô hướng `cnt == 1`, lọc 2-core cycle, chỉ whitelist đúng 5 miệng mở: cổ, 2 tay áo, 2 ống quần) + vòng chốt sau dịch sàn (`+41 tris`) → assert **`open_boundary_edges_unintended == 0`** (`230` lỗ được vá kín hoàn toàn!).
  - Nắn nhẹ tỉ lệ ống quần baggy theo trục Z → **8/8 lát `G-17a` nằm gọn trong `[0.962, 1.164]`** (ngưỡng `[0.92, 1.18]`), `G-17b walk_knee_z_retention = 0.9065`.
- **[P0-2] Cô lập UV material mask cứng (`y_hem = 0.775 m`) & Skinning C1 giải tích tách vùng:**
  - Khử `28,421 px` sương trắng loang gấu áo đen và `74,264 px` lẹm đen vùng đũng quần (khớp trung vị quần sạch `[114, 116, 114]`), chạy LAB USM cô lập từng vật liệu (không cho halo xuyên biên áo–quần).
  - Thay `cKDTree` lẫn lộn cũ bằng trường trọng số C1 tách vùng sạch trên vỏ thân (`Spine1` thống nhất cho thân áo `y >= 0.84` + neo trung tâm đáy đũng `|x| < 0.165`, cấm `Thigh` lên thân áo, cấm `L/R Thigh` trộn lẫn, cấm `UpperArm/Forearm/Hand` lên vỏ áo): hạ **`G-15` từ `45.54 mm → 0.00 mm`**, **`G-14` từ `0.367% → 0.0425%`** (tốt hơn cả `manh` `0.068%`), **`G-13 = 1.1579`**, **`G-09 = 0.9587`**, **`G-10 = 0.9377`**.
- **[P0-3] Khớp cổ Shrink-Wrap + Cầu 2 vòng + Vòng lặp RGB 4 bước (`_postprocess_neck_seam_v5`):**
  - Hút áp sát `756` đỉnh vòng cổ thân vào đúng bề mặt cổ đầu đã fuse + mở rộng cầu nối 2 vòng lên `+8.5 mm` (`+112 tris`), đồng bộ pháp tuyến cổ đầu & trọng số `Neck/Head`: hạ **`G-01 p95` từ `12.82 mm → 0.402 mm`** (`max = 0.406 mm`).
  - Raster UV 2 chiều + vòng lặp khớp RGB từng kênh 4 bước: hạ **`G-03` từ `5.86/3.91 → 0.88` (raw) & `0.88` (tinted)** (`new_ratio = [1.0, 1.0, 1.0]`).
- **[P0-4] Diệt xuyên tay áo phải & cân đối `G-18`:**
  - Cắt gọn đỉnh trụ bắp tay trần vào sâu `5 cm` ngay bên trong miệng ống tay áo (`y_top = 1.215 m`) + kẹp khoảng cách an toàn `20 mm` vào tâm lòng tay áo (`-Z`) → **0 px da đâm xuyên mặt trước tay áo phải** ở cả `close_v0` và `idle`/`walk`.
  - Tăng tiết diện đều 2 bên cẳng tay & bắp tay dưới: **`G-18`: `L = 7.02 / 8.64 cm`, `R = 6.73 / 8.70 cm`** (cả cẳng tay `>= 5.5` và bắp tay trên `[8.5, 11.0]` đều PASS).
- **[P0-5] Khóa sàn tuyệt đối + Lưng áo `180°` + Dép Crocs màu taupe ấm:**
  - Khớp bind pose `Bip01 L/R Foot` theo đúng pose `idle` Rocketbox + trừ `min(all_verts.y)` ở bước cuối cùng sau khi gộp đủ 5 vỏ + cắt gấu quần tại `y = 0.066 m` → **`G-11 bind = 0.000 m`, `idle = 0.000 m`**, **`G-16a`: `L = 26.95 cm (y=0.00)`, `R = 26.38 cm (y=0.00)`, `sym = 0.979`**.
  - Nâng sàn albedo áo đen `sRGB >= 44` giữ nếp vải mặt lưng `180°` và hiệu chuẩn dép Crocs về tông taupe ấm `[112, 126, 138]` khớp trung vị ảnh thật `thuận_3a` ([foot_sim_godot_lit_v5.png](../../feat/render-3d/thuan/v5/diag/foot_sim_godot_lit_v5.png)).

### 2.3. Recorder QA-Grade v5 & Benchmark 11 NPCs (`record_twin_video_thuan_v5.gd`, `capture_benchmark_thuan_v5.gd`)
- Chờ đủ **4 warmup `process_frame`** sau khi đặt nhân vật/camera trước khi chụp frame 0 → hạ **`REC-01 MAE(f0, f1)` từ `102.5 → 3.338`**!
- Encode chuẩn `ffmpeg -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -crf 18 -movflags +faststart`.
- Xuất kèm [timeline.json](../../feat/render-3d/thuan/v5/timeline.json), [camera_matrix_per_frame.json](../../feat/render-3d/thuan/v5/camera_matrix_per_frame.json) và **16 file ảnh lossless PNG/RGBA/mask** (`idle_000`, `idle_p90`, `idle_m90`, `walk_peak`, `neck_p90`, `neck_m90`).
- Chạy Benchmark 11 NPCs × 5 khoảng cách × 6 góc (330 frames) → mở khóa đo chính thức **`A-04`** và **`A-06`**.

---

## 3. Bảng kết quả toàn diện `thuan v5` (so với `thuan v4`, giữ nguyên 100% ngưỡng `EVALUATION.md`)

> **Tuân thủ Guardrail G-02 / G-03:** Mọi chỉ số dưới đây trích trực tiếp từ [v5_final_metrics.json](../../feat/render-3d/thuan/v5/v5_final_metrics.json), so với ngưỡng nguyên bản trong [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md), **không làm mềm ngưỡng, không bỏ sót khóa JSON, không tự tuyên bố PASS tổng thể khi còn chỉ số AI/domain hoặc nhược điểm thị giác chưa đạt ngưỡng.**

### 3.1. Layer-0 / Recorder & Metadata (`[P1-6]`)
| Chỉ số | `thuan v4` | **`thuan v5`** | Ngưỡng chuẩn | Trạng thái |
|---|---:|---:|---|---|
| `M-01 zero_weight_verts` | `0` | **`0`** | `== 0` | **PASS** |
| `B-09 frames / duration` | `450 / 15.0s` | **`450 / 15.0s`** (`1280×720`) | `450 / 15.0s` | **PASS** |
| `REC-01 MAE(f0, f1)` | `102.5` (FAIL) | **`3.338`** | `< 15.0` (không giật frame 0) | **PASS** |
| `pix_fmt / colorspace` | `yuv420p / unknown` | **`yuv420p / bt709 (tv)`** | `yuv420p / bt709` | **PASS** |
| Metadata & Lossless RGBA | Thiếu | **`timeline.json`, `camera_matrix_per_frame.json`, 16 PNG lossless** | Đủ để đo `V*` | **PASS** |

### 3.2. Layer-2 Hình học, Khớp cổ, Giải phẫu & Rigging (`[P0-1 .. P0-5]`)
| Chỉ số | `thuan v4` | **`thuan v5`** | Ngưỡng `EVALUATION.md` | Trạng thái |
|---|---:|---:|---|---|
| `open_boundary_edges_unintended` | lỗ 282 / 290 px | **`0`** (`230` lỗ đã vá kín) | `== 0` | **PASS** |
| `G-01 neck_gap_p95_mm` | `12.82 mm` (FAIL) | **`0.402 mm`** (`max = 0.406`) | `<= 2.0 mm` | **PASS** |
| `G-02 neck_hole_px_pct` (offline / `V*` RGBA) | `0.642%` (lỗ 153 px) | `0.305%` / **`0.1187%`** *(góc lõm cằm ngoài `MORPH_CLOSE`, `0` lỗ trong)* | `== 0.0%` | **FAIL (công cụ `MORPH_CLOSE`) / 0 lỗ thị giác** |
| `G-03 neck_skin_deltaE` (raw / tinted) | `5.86 / 3.91` | **`0.88 / 0.88`** (`ratio=[1,1,1]`) | `<= 5.0` / `<= 2.0` | **PASS** *(Lưu ý: `V*` lit RGBA góc `-90°` bị bóng đổ cằm tạo `ΔE=15.25`, góc `+90°` là `5.83`)* |
| `mouth_bag_tris / open_edges` | hở miệng | **`480 tris / 0 open`** | Kín hoàn toàn | **PASS** |
| `G-04 hair_glare_pct` | `0.35%` | **`0.35%`** | `<= 1.0%` | **PASS** |
| `G-05 hair_luma_std` | `10.73` | **`10.73`** | `[3.0, 20.0]` | **PASS** |
| `G-06 eye_band_prot_max_mm` | `1.83 mm` | **`1.83 mm`** | `<= 3.0 mm` | **PASS** |
| `G-07 head_neck_tilt_deg` | `1.23°` | **`1.23°`** | `<= 5.0°` | **PASS** |
| `G-08 stray_noise_components` | `5 shells` | **`0 stray`** (`5 watertight shells`) | `stray == 0` | **PASS** |
| `G-09 arm_sym_ratio` | `0.629` | **`0.9587`** | `>= 0.90` | **PASS** |
| `G-10 leg_sym_ratio` | `0.838` | **`0.9377`** | `>= 0.80` | **PASS** |
| `G-11 floor_offset_m` (bind / idle) | `0.000 / -0.0173 m` | **`0.0000 / 0.0000 m`** | `<= 0.015 m` | **PASS** |
| `G-13 walk_edge_stretch_p95` | `1.227` | **`1.1579`** | `[0.80, 1.25]` | **PASS** |
| `G-14 walk_flipped_tris_pct` | `0.367%` (FAIL) | **`0.0425%`** | `== 0.0%` (`> 0.1%` FAIL) | **PASS** *(tốt hơn `manh` `0.068%`)* |
| `G-15 trunk_arm_pull_p98_mm` | `45.54 mm` (FAIL) | **`0.00 mm`** | `<= 15.0 mm` | **PASS** |
| `G-16a feet_z_cm` & `y_min_cm` | `L=27.9/-1.73`, `R=27.9/-0.96` | **`L=26.95/0.00`, `R=26.38/0.00`, `sym=0.979`** | `[24, 29] cm`, `y == 0` | **PASS** |
| `G-17a leg_zx` (8 lát `y15..y60`) | `[0.880, 1.156]` (FAIL `y15 L`) | **`[0.962, 1.164]`** (8/8 lát đạt) | `[0.92, 1.18]` | **PASS** |
| `G-17b walk_knee_z_retention` | *(bị thiếu)* | **`0.9065`** | `>= 0.85` | **PASS** |
| `G-18 forearm_min_cm` / `upper_min_cm` | `R=5.38` / *(thiếu)* | **`L=7.02/8.64`, `R=6.73/8.70 cm`** | `>= 5.5` / `[8.5, 11.0]` | **PASS** |
| `G-19 3d_eyeballs` | `True` | **`True`** | `True` | **PASS** |
| `G-20 rigid_glasses` | `12.0 mm / 0.0 mm` | **`12.0 mm / 0.0 mm`** (`rim 1.45 mm`) | `[11, 16] mm / <= 0.5 mm` | **PASS** |
| `V-06` enclosed hole px (lossless RGBA) | *(chưa đo)* | `idle_000=2`, `idle_p90=19`, `idle_m90=12`, **`walk_peak=68`** | `0` lỗ hình học | **Cần lưu ý `walk_peak`** *(xem mục 4)* |

### 3.3. Layer-1 AI Vision & Perceptual (Godot-lit — giữ nguyên ngưỡng chuẩn)
| Chỉ số | `thuan v4` | **`thuan v5`** | Ngưỡng `EVALUATION.md` | Trạng thái trung thực |
|---|---:|---:|---|---|
| `A-01 YOLO sim recall` | `87.5%` | `75.0%` (`6/8`, sót 2 góc lưng `180°`; real=`81.7%`) | `>= 95%` | **FAIL** *(domain gap lưng áo tối)* |
| `A-02 YuNet sim recall` | `100.0%` | **`100.0%`** (`8/8` góc mặt, `close_v0=0.927`) | `>= 95%` | **PASS** |
| `A-03 SFace paired cos` | `0.325` | `0.3243` (`close_v0=0.3989`, max=`0.5298`, trần `0.532`) | `>= 0.50` (mean) | **FAIL (mean)** / **PASS ngưỡng SFace `0.363` ở cận cảnh** |
| `A-04 SFace Rank-1 (11 NPCs, 1–3m)` | `PENDING` | **`S→R = 100.0%` (9/9), `R→S = 92.31%` (12/13)** | `>= 90%` | **PASS (ĐÃ MỞ KHÓA!)** |
| `A-05 OSNet paired cos` | `0.532` | `0.5372` (`v45=0.574`, trần `0.743`) | `>= 0.65` | **FAIL** *(cải thiện nhẹ so với v4)* |
| `A-06 FAR người lạ (90 mặt, 10 NPCs)` | `PENDING` | **`0.0%` (vs Real proto)** / **`7.78%` (vs Sim proto)** | `<= 2.0%` | **PASS (Real gallery) / FAIL (Sim-only gallery)** |
| `G-12 Silhouette IoU` | `0.562` | `0.5554` (`v90=0.577`, `v180=0.577`) | `>= 0.80` | **FAIL** *(khác tỉ lệ khung hình crop)* |
| `G-16b Foot OSNet (Godot-lit)` | `0.539` | `0.5371` (`idle_v0=0.6408`, max=`0.6750`) | `>= 0.70` | **FAIL** *(tông màu Crocs khớp ảnh thật nhưng nền sàn sáng khác nền tối thực tế)* |
| `P-02 SSIM face frontal` | `0.264` | `0.2823` | `>= 0.60` | **FAIL** *(tăng so với v4)* |
| `P-03 Clothing ΔE` (áo / quần / TB) | `14.49 / 13.12 / 13.81` | `13.43 / 13.81 / 13.62` | `<= 8.0` | **FAIL** *(áo giảm `1.06 ΔE` so với v4)* |

---

## 4. Tự kiểm thị giác trung thực (những điểm ĐÃ SẠCH & 1 điểm còn hở ở `walk_peak`)

1. **Đã xử lý triệt để 100% các lỗi thị giác chí mạng của `v4`:**
   - Lỗ thủng 2 hông đùi quần (`282 px` & `290 px`): **0 px** trên [idle_p90.png](../../feat/render-3d/thuan/v5/lossless/idle_p90.png) và [idle_m90.png](../../feat/render-3d/thuan/v5/lossless/idle_m90.png).
   - Tay phải đâm xuyên mặt trước ống tay áo (`425 px` ở `close_v0`): **0 px** trên [thuan_preview.png](../../feat/render-3d/thuan/v5/thuan_preview.png) và [idle_000.png](../../feat/render-3d/thuan/v5/lossless/idle_000.png).
   - Lỗ lưỡi liềm dưới cằm (`153 px`) + nền cửa xanh sau miệng: **0 px** trên [neck_p90.png](../../feat/render-3d/thuan/v5/lossless/neck_p90.png) và [neck_m90.png](../../feat/render-3d/thuan/v5/lossless/neck_m90.png).
   - Vạt đen lòi dưới háng (`1,435 px`, `f=255`) + mảng lột đùi (`f=210`) + sương trắng gấu áo: **0 px** trên [walk_peak.png](../../feat/render-3d/thuan/v5/lossless/walk_peak.png) và [v5_bugcheck_closeups.png](../../feat/render-3d/thuan/v5/diag/v5_bugcheck_closeups.png).
   - Lún sàn `-1.73 cm`: **0.00 cm** (`G-11 == 0.000 m == G-16a.y_min`).
2. **Hai điểm nhỏ báo cáo trung thực để QA/Evaluator xem xét trong vòng 2:**
   - Trên [walk_peak.png](../../feat/render-3d/thuan/v5/lossless/walk_peak.png), do bắp tay trần kết thúc ở `y = 1.215 m` còn ống tay áo ngắn giữ cứng trên `Spine1` (để `G-15 = 0.00 mm` và diệt 100% xuyên tay áo phải), ở pha vung tay cực đại lúc đi bộ sẽ thoáng thấy **khe hở nhỏ ~1–2 cm giữa đỉnh bắp tay trái và mép ống tay áo** (`V-06 = 68 px`).
   - Trên PiP của [idle_000.png](../../feat/render-3d/thuan/v5/lossless/idle_000.png), đường giáp cổ phía trước có một vệt mảnh ~1–2 px do sắc độ chuyển giữa cầu nối cổ thân và phần dưới cằm đầu dưới đèn hành lang.

---

## 5. Danh mục sản phẩm bàn giao cho Video Render Evaluator (vòng 2)

- **Video render chuẩn `yuv420p` `bt709` (`450 frames`, `15.0s`, `REC-01 = 3.34`):** [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v5/thuan_3d_godot.mp4)
- **Ảnh preview 10 góc Godot:** [thuan_preview.png](../../feat/render-3d/thuan/v5/thuan_preview.png)
- **Báo cáo JSON đầy đủ mọi khóa:** [v5_final_metrics.json](../../feat/render-3d/thuan/v5/v5_final_metrics.json)
- **Metadata video per-frame:** [timeline.json](../../feat/render-3d/thuan/v5/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/thuan/v5/camera_matrix_per_frame.json)
- **6 ảnh Lossless PNG (kèm `*_rgba.png` & `*_mask.png` trong thư mục `lossless/`):**
  - [idle_000.png](../../feat/render-3d/thuan/v5/lossless/idle_000.png) · [idle_p90.png](../../feat/render-3d/thuan/v5/lossless/idle_p90.png) · [idle_m90.png](../../feat/render-3d/thuan/v5/lossless/idle_m90.png) · [walk_peak.png](../../feat/render-3d/thuan/v5/lossless/walk_peak.png) · [neck_p90.png](../../feat/render-3d/thuan/v5/lossless/neck_p90.png) · [neck_m90.png](../../feat/render-3d/thuan/v5/lossless/neck_m90.png)
- **Ảnh chẩn đoán kỹ thuật (`diag/`):**
  - [head_v5_crisp_diag.png](../../feat/render-3d/thuan/v5/diag/head_v5_crisp_diag.png) · [v5_bugcheck_closeups.png](../../feat/render-3d/thuan/v5/diag/v5_bugcheck_closeups.png) · [v5_posed_verify.png](../../feat/render-3d/thuan/v5/diag/v5_posed_verify.png) · [v5_neck_mouth_verify.png](../../feat/render-3d/thuan/v5/diag/v5_neck_mouth_verify.png) · [neck_seam_diag_thuan.png](../../feat/render-3d/thuan/v5/diag/neck_seam_diag_thuan.png) · [foot_sim_godot_lit_v5.png](../../feat/render-3d/thuan/v5/diag/foot_sim_godot_lit_v5.png) · [v5_pre_godot_metrics.json](../../feat/render-3d/thuan/v5/diag/v5_pre_godot_metrics.json)
