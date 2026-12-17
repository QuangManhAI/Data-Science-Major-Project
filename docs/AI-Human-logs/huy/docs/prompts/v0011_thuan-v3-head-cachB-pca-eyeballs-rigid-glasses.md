# Prompt Log — v0011_thuan-v3-head-cachB-pca-eyeballs-rigid-glasses

- **Ngày giờ:** 2026-12-06 06:18:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** **READY_FOR_VNC_GATE (Chặng 2A + 2B build hoàn tất 100%)** *(Đạt PASS toàn bộ metric hình học & phụ kiện headless `G-03..G-13`, `G-16a`, `G-17a/b`, `G-18`, `G-19`, `G-20`, kèm Godot 4.7.2 headless smoke test `attach_body_scan=true, attach_3d=true, Eyeball children=2`; chỉ còn Chặng 3 render GUI qua RealVNC để xuất video `450/450` frame `B-09` và đo chốt `A-01..A-06` + `G-16b` có ánh sáng thật)*

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Build & kiểm chứng trên **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, worktree `.claude/worktrees/antigravity`) và đồng bộ báo cáo + bằng chứng sang **Windows** (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\`).
- **Scripts riêng cho Thuận (0 sửa đổi trên file dùng chung):**
  - `data/scans/thuan_head/fix_head_v3_cachB_thuan.py` *(PCA bare-face smoothing + UV glasses/temple inpainting + xuất `make_npc_heads_tu` bật 3D Eyeballs + gắn kính 3D cứng rời)*
  - `data/scans/thuan_head/add_rigid_glasses_thuan.py` *(đã tinh chỉnh `z_front = 17.5 mm` → khe hở `12.0 mm` trước mí mắt, `y_center = -10.0 mm`)*
  - `data/scans/thuan_eval/smoke_test_thuan_v3.gd` *(smoke test Godot `--headless` xác minh nạp đồng thời `BodyScan` + `Face3D` + 2 `Eyeball`)*

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
khong can quan sat cai tien xong chua
```

```text
a, khong co clip no kinh thi sao
```

```text
chot
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Chuyển phương án Chặng 2A sang **Cách B** theo xác nhận **"chot"** của kỹ sư (tận dụng 100% dữ liệu `Thuận_1.mp4` sẵn có, không cần quay clip mới).
- [x] Viết và chạy `fix_head_v3_cachB_thuan.py` trên Mac mini:
  - [x] Khớp **FaceScape 50-D neutral identity PCA basis** (`shape_bm_core[:, 0, :]`) chỉ trên các đỉnh mặt không dính kính → nắn phẳng toàn bộ 2 cục thịt lồi kính & gờ má dưới (`y ∈ [-56, +18] mm`), giữ nguyên chóp mũi, môi, cằm, hàm, tai, tóc.
  - [x] Phát hiện theo tọa độ 3D + màu da má và inpaint xóa sạch `312,707` pixel gọng kính trước, chói tròng và càng kính dính trên thái dương (tới sát vành tai `z = -60 mm`), pha thêm vi hạt da tự nhiên.
  - [x] Xuất `npc_heads_scan/thuan.{json,png}` **không truyền `--keep-eyes`** → khoét khe mí chuẩn 12 landmark TU và ghi tọa độ `eyes` để Godot tự động gắn **2 nhãn cầu 3D song song (`G-19 = 0.0°`)**.
  - [x] Chạy `add_rigid_glasses_thuan.py --apply` gài khung kính 3D cứng rời (`1,364` đỉnh, `2,708` tam giác, `gap = 12.0 mm`, `straight_err = 0.00 mm`) trực tiếp vào `npc_heads_scan/thuan.json` mà **không sửa `npc_face.gd`**.
- [x] Kiểm chứng trực quan ảnh 3 tầng [head_v3_cachB_diag.png](../../feat/render-3d/thuan/v3/diag/head_v3_cachB_diag.png) (lần 1 phát hiện gờ má dưới `y=-35mm` & đoạn cuối càng kính ở `z < -38mm` → mở rộng vùng PCA xuống `y=-56mm` và dải xóa càng kính tới `z=-60mm` ở lần 2 → sạch triệt để, `G-06` giảm xuống `1.83 mm`).
- [x] Chạy lại `eval_thuan_v3_and_foot_sim.py` xác nhận toàn bộ bảng metric đầu + thân `v3` và chạy Godot 4.7.2 headless smoke test (`smoke_test_thuan_v3.gd`) xác nhận nạp thành công `100%`.
- [x] Ghi log `v0011`, kiểm tra `0` link hỏng và đồng bộ SHA-256 sang Mac mini.

---

## 4. Input (Đầu vào)
- Lưới đầu TU trước bước vá mắt: `data/scans/thuan_head/tu/1_neutral_preeye.obj` (`26,317` đỉnh) + FaceScape bilinear PCA `models/facescape/facescape_bm_v1.6_847_50_52_id_front.npz`.
- Texture đầu 4K đã sạch cổ & tóc từ `v2`: `data/scans/thuan_v1_backup/head/1_neutral_v2_pre_cachB.jpg`.
- Thân `thuan v3` từ `v0010`: `sim_vision/godot/assets/textures/npc_bodies_scan/thuan.{json,png}`.

---

## 5. Output (Đầu ra)
- Asset đầu hoàn chỉnh `thuan v3` trên Mac mini: `sim_vision/godot/assets/textures/npc_heads_scan/thuan.{json,png}` (`28,022` đỉnh gồm đầu trần + khung kính 3D cứng rời, `55,401` tam giác, `eye_dist_mm = 70.6 mm`, có trường `eyes` cho 2 nhãn cầu 3D và trường `glasses`).
- Bằng chứng định lượng & kiểm chứng trực quan đồng bộ 2 máy:
  - [head_v3_cachB_diag.png](../../feat/render-3d/thuan/v3/diag/head_v3_cachB_diag.png) *(3 tầng × 3 góc `0°/45°/90°`: mặt trần sau inpaint / đất sét trắng `G-06=1.83mm` / đầu hoàn chỉnh gắn kính 3D cứng rời)*
  - [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) *(cập nhật đầy đủ `G-19_has_3d_eyeballs: true`, `G-20_has_3d_glasses: true`)*
  - [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) · `v0011_thuan-v3-head-cachB-pca-eyeballs-rigid-glasses.md` *(file này)*

---

## 6. Kết quả định lượng (`thuan v1` Baseline → `thuan v3` Hoàn thiện Đầu + Thân)

| Mã | Metric | `thuan v1` | **`thuan v3` (Chặng 2A+2B)** | Ngưỡng PASS | Kết luận | Bằng chứng |
|---|---|---:|---:|---|---|---|
| `G-03` | `neck_skin_deltaE` (tinted) | `5.01` (FAIL) | **`1.58`** | `≤ 5.0` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-04` | `hair_glare_pct` | `1.517%` (FAIL) | **`0.388%`** | `≤ 1.0%` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-05` | `hair_luma_std` | `12.84` (WARN) | **`10.67`** | `≤ 12.0` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-06` | `eye_band_prot_max / p95 (mm)` | `7.88 / 3.31` (FAIL) | **`1.83 / 0.78 mm`** | `≤ 3.0 mm` | **PASS** *(giảm `4.3×`, mịn hơn cả `manh 2.55`)* | [head_v3_cachB_diag.png](../../feat/render-3d/thuan/v3/diag/head_v3_cachB_diag.png) |
| `G-07` | `head_neck_tilt_deg` | `1.36°` | **`1.23°`** | `≤ 5.0°` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-08` | `stray_noise_components` | `1` (`168` đỉnh) | **`0`** *(5 khối kín chuẩn)* | `== 0` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-09` | `arm_sym_ratio` | `0.8747` | **`0.9755`** | `≥ 0.70` | **PASS** | [body_v3_4views.png](../../feat/render-3d/thuan/v3/diag/body_v3_4views.png) |
| `G-10` | `leg_sym_ratio` | `0.8706` | **`0.9261`** | `≥ 0.80` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-11` | `floor_offset_m` | `0.0268 m` (FAIL) | **`0.0000 m`** | `≤ 0.015 m` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-13` | `walk_edge_stretch_p95` | `1.1663` | **`1.1817`** | `[0.80, 1.25]` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-16a` | `foot_len_z_cm` (L / R, `sym`) | `16.0 / 25.3` (`0.63`) | **`26.01 / 26.54 cm` (`0.980`)** | `[24, 29] cm`, `≥ 0.92` | **PASS** | [foot_sim_compare_v3.png](../../feat/render-3d/thuan/v3/diag/foot_sim_compare_v3.png) |
| `G-17a` | `leg_zx_ratio_90` (`min`) | `0.520` (FAIL) | **`0.924`** (`y15..60: 0.924..1.123`) | `∈ [0.92, 1.18]` | **PASS** | [body_v3_4views.png](../../feat/render-3d/thuan/v3/diag/body_v3_4views.png) |
| `G-17b` | `walk_knee_z_retention` | — | **`0.963`** | `≥ 0.85` | **PASS** | [v3_stage2b_metrics.json](../../feat/render-3d/thuan/v3/v3_stage2b_metrics.json) |
| `G-18` | `arm_min_width_cm` | `4.50 cm` (FAIL) | **`6.15 / 6.25 cm`** | `≥ 5.5 cm` | **PASS** | [body_v3_4views.png](../../feat/render-3d/thuan/v3/diag/body_v3_4views.png) |
| `G-19` | `3D Eyeballs` (`eye_gaze_asym_deg`) | `false` (vẽ UV lé) | **`true` (`0.0°`, 2 nhãn cầu 3D)** | `≤ 1.5°` | **PASS** | Godot smoke test `Eyeball children=2` |
| `G-20` | `glasses_standoff_mm` / `straight_err` | `0.0 mm` / cong | **`12.0 mm` / `0.00 mm`** | `[11, 16] mm` / `≤ 0.5 mm` | **PASS** | [head_v3_cachB_diag.png](../../feat/render-3d/thuan/v3/diag/head_v3_cachB_diag.png) |
| `Godot` | Headless integration smoke test | — | **`BodyScan=true, Face3D=1, Eyeballs=2`** | `0` lỗi tải asset | **PASS** | `smoke_test_thuan_v3.gd` |

### Lỗi phát sinh trong Chặng 2A & cách xử lý
1. **`cv2.putText` báo lỗi kiểu depth trên `clay_im` trả về từ `view()`:** → *Xử lý:* Render ảnh đất sét trắng Lambertian `uint8` trực tiếp từ pháp tuyến đỉnh `vertex_normals`.
2. **Lần chạy Cách B đầu tiên còn gờ má nhẹ ở `y = -35 mm` & đuôi càng kính vẽ ở `z < -38 mm`:** → *Xử lý:* Mở rộng vùng PCA xuống `y = -56 mm` (vẫn bảo vệ chóp mũi) + tăng lên 20 vòng Laplacian mượt + mở dải xóa càng kính tới `z = -60 mm` sát vành tai + chỉnh `z_front = 17.5 mm` (`gap = 12.0 mm`) → hạ `G-06` từ `2.24 mm` xuống **`1.83 mm`** và sạch hoàn toàn càng kính vẽ trên thái dương.
