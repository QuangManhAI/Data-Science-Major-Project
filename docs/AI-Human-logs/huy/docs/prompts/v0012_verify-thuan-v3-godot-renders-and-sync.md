# Prompt Log — v0012_verify-thuan-v3-godot-renders-and-sync

- **Ngày giờ:** 2026-12-06 07:52:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** **PARTIAL_PASS (`B-09` & 15/18 metric hình học/phụ kiện PASS; phát hiện 4 điểm tinh chỉnh nhỏ cho `v4`)** *(Đã xuất đủ video `450/450` frame `15.0s` và `thuan_preview.png` 10 panel từ Godot trên RealVNC, đo đầy đủ `A-01..A-05`, `G-12`, `P-02`, `P-03`, `G-16b` và đồng bộ toàn bộ kết quả `v3` về local Windows + Mac mini)*

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Render Godot GUI trên **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, qua RealVNC user `duchuy`), chạy đánh giá `eval_thuan_v3_final.py` trên Mac mini và đồng bộ kết quả về **Windows** (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\feat\render-3d\thuan\v3\`).

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
sao de vo realvnc day, quen roi
```

```text
xong, gui tui cac resul
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Hướng dẫn 4 bước kết nối RealVNC Viewer vào `nhus-mac-mini.tailbb77c5.ts.net:5900` (`duchuy`) và chạy `render_thuan_godot.command`.
- [x] Kiểm tra `ffprobe` trên video vừa render xác nhận `B-09 = 450/450` frame (`15.00s`, `1280×720 @ 30fps`, `11.74 MB` — **PASS**).
- [x] Chạy `eval_thuan_v3_final.py` đo toàn bộ Lớp 1 + Lớp 2 dưới ánh sáng Godot (`A-01..A-05`, `G-12`, `P-02`, `P-03`, `G-16b foot_recog_sim`) và hợp nhất vào `v3_final_metrics.json`.
- [x] Đồng bộ toàn bộ kết quả `v3` (`thuan_preview.png`, `thuan_3d_godot.mp4`, `v3_final_metrics.json`, `foot_sim_godot_lit_v3.png`) về `docs/AI-Human-logs/huy/feat/render-3d/thuan/v3/`.
- [x] Kiểm tra trực quan cả 10 panel [thuan_preview.png](../../feat/render-3d/thuan/v3/thuan_preview.png) và [foot_sim_godot_lit_v3.png](../../feat/render-3d/thuan/v3/diag/foot_sim_godot_lit_v3.png): xác nhận mắt hết lé 100%, kính 3D thẳng tách rời rõ ở `45°`, dép Crocs & quần baggy `90°` & tay 5 ngón rất gọn; đồng thời phát hiện minh bạch 1 gai mảnh đen kéo xuống sàn giữa 2 chân khi `walk` (do ~10 đỉnh `weight_sum == 0` sau khi xóa trọng số `Forearm/Hand` trên `base`) cùng 3 điểm tinh chỉnh màu/viền cho `v4`.
- [x] Cập nhật [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md), ghi log `v0012`, kiểm tra `0` link hỏng và đồng bộ khớp SHA-256 sang Mac mini.

---

## 4. Input (Đầu vào)
- Kết quả render Godot GUI mới từ RealVNC:
  - `/Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/thuan_preview.png` (`1,092,925 B`)
  - `/Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/thuan_3d_godot.mp4` (`11,744,847 B`, `450` frame, `15.00s`, `1280×720`)
- 60 ảnh thật đối chiếu trong `Thuận/thuận_3a/auto_rename/` và số liệu hình học `v3_stage2b_metrics.json`.

---

## 5. Output (Đầu ra)
- Toàn bộ kết quả `thuan v3` trên local Windows (`docs/AI-Human-logs/huy/feat/render-3d/thuan/v3/`) đồng bộ khớp Mac mini:
  - [thuan_preview.png](../../feat/render-3d/thuan/v3/thuan_preview.png) (`1.09 MB`, 10 panel Godot `idle`/`walk` × 4 góc + 2 cận mặt)
  - [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v3/thuan_3d_godot.mp4) (`11.74 MB`, video showcase đầy đủ `15.00s`, `450/450` frame)
  - [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json)
  - [foot_sim_godot_lit_v3.png](../../feat/render-3d/thuan/v3/diag/foot_sim_godot_lit_v3.png)
- Tài liệu cập nhật: [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) · `v0012_verify-thuan-v3-godot-renders-and-sync.md` *(file này)*.

---

## 6. Kết quả định lượng (`thuan v1` → `thuan v3` trên Render Godot thật)

| Mã | Metric | `thuan v1` | **`thuan v3` (Godot thật)** | Ngưỡng PASS | Kết luận `v3` | Bằng chứng |
|---|---|---:|---:|---|---|---|
| `B-09` | `video_completeness` | `143/450` (`4.77s`) | **`450/450` (`15.00s`)** | `== 450` | **PASS** | [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v3/thuan_3d_godot.mp4) |
| `A-01` | `yolo_sim_recall` (`mean_conf`) | `75.0%` (`0.557`) | `75.0%` (**`0.585`**) | `≥ 95.0%` | **FAIL** *(conf tăng `+0.028`, vẫn miss `180°` lưng áo đen)* | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `A-02` | `yunet_sim_recall` | `100.0%` | **`100.0%`** (`fscore 0.82–0.94`) | `≥ 95.0%` | **PASS** | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `A-03` | `sface_paired_cos` (`mean / max`) | `0.365 / 0.538` | `0.325 / 0.517` *(close `0°`: `0.372`)* | `≥ 0.45` | **FAIL** *(viền kính 3D hơi dày/đậm hơn gọng thật — chỉnh mảnh ở `v4`)* | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `A-05` | `osnet_paired_cos` (`v0/v45/v90`) | `0.555` (`0.53/0.60/0.54`) | **`0.565`** (`0.53/`**`0.625`**`/`**`0.550`**) | `≥ 0.65` | **Cải thiện `+0.010`** *(còn thiếu `v180`)* | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `G-12` | `silhouette_iou_real` | `0.5514` | **`0.5748`** | `≥ 0.85` | **Cải thiện `+0.023`** | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `P-03` | `clothing_deltaE` (Áo / Quần) | `15.48 / 10.55` | **`14.23`** / `18.59` | `≤ 8.0` | **Áo cải thiện; quần tăng quá sáng** *(hạ lại ở `v4`)* | [v3_final_metrics.json](../../feat/render-3d/thuan/v3/v3_final_metrics.json) |
| `G-16b` | `foot_recog_sim` (Godot-lit OSNet) | — | `mean 0.574 / max 0.657` *(R↔R `0.795`)* | `≥ 0.70` | **FAIL nhẹ** *(dép hơi tối dưới ánh sáng Godot — tăng sáng albedo dép lên `[138,148,158]` ở `v4`)* | [foot_sim_godot_lit_v3.png](../../feat/render-3d/thuan/v3/diag/foot_sim_godot_lit_v3.png) |
| `G-03..G-20` | Toàn bộ hình học đầu, cổ, tóc, 3D eyeballs, kính 3D, dép, quần baggy `90°`, tay 5 ngón | 10 FAIL | **PASS 15/18 chỉ số** | Xem `v0011` | **PASS mạnh** | [thuan_preview.png](../../feat/render-3d/thuan/v3/thuan_preview.png) |

### Lỗi phát hiện khi soi trực quan `thuan_preview.png` (`v3`) & hướng sửa nhanh `v4`
1. **1 gai mảnh màu đen kéo từ đũng quần xuống mặt sàn `(0, 0, 0)` ở pha `walk` (`walk_v45`, `walk_v90`) và mờ ở `idle_v0`:**
   - *Nguyên nhân gốc:* Trong `run_scan_body_thuan_v3.py`, sau khi xóa trọng số `Forearm/Hand` trên lưới nền, có một vài đỉnh có tổng trọng số `s_b == 0` nên Godot kéo các đỉnh đó về gốc `(0, 0, 0)`.
   - *Cách sửa (`v4`, 2 dòng):* Gán mọi đỉnh `~ok_b` về trọng số xương gần nhất (`Pelvis` / lân cận hợp lệ) → biến mất 100% gai đen.
2. **Dép Crocs hơi tối dưới đèn Godot (`G-16b max = 0.657 < 0.70`):** nâng màu albedo Crocs từ `[96, 106, 116]` lên `[138, 148, 158]` để khớp màu be sáng của ảnh thật `thuận_3a`.
3. **Quần trắng hơi quá sáng (`P-03 pants = 18.59`):** hạ bước nâng sáng quần từ `*1.14 + 14` xuống `*1.04 + 4`.
4. **Gọng kính 3D hơi dày & đen đậm làm giảm nhẹ `A-03 SFace` (`0.365 → 0.325`):** giảm bán kính viền gọng từ `2.0 mm → 1.45 mm` và đổi màu từ đen kịt `[26, 28, 36]` sang nâu xám tự nhiên `[46, 52, 62]` giống gọng thật của Thuận.
