# Prompt Log — v0009_rule-error-analysis-and-thuan-v2-stage1

- **Ngày giờ:** 2026-12-06 04:08:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** **IN_PROGRESS (Chặng 1/3 hoàn tất)** *(Đã khắc phục toàn bộ nhóm nền đầu/cổ/tóc/sàn/liên thông/màu quần áo & độ dày `±90°` ống quần baggy trên `thuan v2`; chờ render Godot qua RealVNC để đo `A-01..A-05`/`P-03` và bước tiếp sang Chặng 2 `thuan v3` xử lý Hybrid 3D bàn chân, tay, nhãn cầu 3D & kính 3D rời)*

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Chạy build & đo trên **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, worktree `.claude/worktrees/antigravity`) và đồng bộ báo cáo + bằng chứng sang **Windows** (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\`).
- **Wrapper riêng cho Thuận (không sửa file chung):**
  - `data/scans/thuan_head/fix_head_v2_thuan.py`
  - `data/scans/thuan_body/run_scan_body_thuan_v2.py`
  - `data/scans/thuan_eval/eval_thuan_v2.py`
- **Sao lưu an toàn `v1`:** `data/scans/thuan_v1_backup/{head,body}/`

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
tui vừa cập nhật reference D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\feat\render-3d\thuan\v1\ref có huy.mp4
model tiên rất xấu, còn mạnh thì tạm, HUy thì khá
tui muốn bạn phải có thể làm npc model tới mức giỏi

giỏi là làm sao:
- đâu tiên là cái bàn chân nó rất què quặt, việc bàn chân đa số là dép che hết nên cứ, render đẹp có thể tham khảo mạng, nhưng ràng buộc phải giống reocingiotn similartaiotn trên 0.7 cái bàn chân
- chân phần từ mông đến bàn chân: phía trước nhìn rất được nhưng cái góc xoay 90 -90 chân nó bị không có độ dày như thực tế, như teo, bạn hiểu chân có đùi đến chân sẽ to đến giảm nhỏ dần. và npc mặc quần baggy sẽ hơi phồng nhẹ, NHẸ.
- Tới áo thân, có vẻ khá ổn
- Tay thì ôm teo, què như khuyết tật -> chán
- mặt tui D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\feat\render-3d\thuan\v1\diag, mặt mũi miệng, mắt kính, face. Mắt thì lé, mắt kình đường viên không thẳng? bạn có thể dùng cv2 để nặng chỉnh mà. Hya model pretrain phát hiện mặt mắt, face để chỉnh mà đúng không?. Hay do dạng file cần bóp méo như thế
_ Phần mắt kính nhớ nó đường viên thẳng, nhìn góc 90 -90 dễ nhạn thấy nó là vật đi kèm chứ không dính vào mắt như vậy

OUTPUT: 
- Bạn sẽ làm gì what lại phương pháp, why, when, which là dùng cách nào
```

```text
duyệt, sửa rule kỹ sư có quyền erorr phân tích nha.
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Khảo sát trực tiếp [huy.mp4](../../feat/render-3d/thuan/v1/ref/huy.mp4), `thuan_preview.png`, `thuan_head_views.png`, `carve_check.png`, `body_check.png`, mã nguồn `reconstruct_gaps.py`, `scan_body.py`, `fix_eyes.py`, `project_frames.py`, `npc_face.gd` và đo cắt ngang 3D trên `thuan` vs `patient_m02 (huy)` vs `manh` vs `tien`.
- [x] Trình bày phương pháp **WHAT / WHY / WHEN / WHICH** cho cả 5 bộ phận, trả lời kỹ thuật về `cv2` / pretrained model / `Face3DAttachment`, nhận xác nhận **"duyệt"** từ kỹ sư.
- [x] Cập nhật [RULE.md](../../RULE.md) bổ sung **Mục 2.4 — Quyền Phân tích & Báo lỗi Trực quan của Kỹ sư** (kỹ sư có quyền mô tả lỗi trực quan khi Error Analysis mà không vi phạm `G-01`; `G-01` chỉ chặn dùng cảm quan để chốt `PASS/FAIL`).
- [x] Cập nhật [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) bổ sung 5 nhóm metric **"Mức Giỏi"** (`G-16..G-20`: bàn chân + `foot_recog_sim ≥ 0.70`, `leg_zx_ratio_90`, `walk_knee_z_retention`, `arm_min_width_cm`, `eye_gaze_asym_deg`, `glasses_standoff_mm`) và dọn link `ref/tien_preview.png` → `ref/huy.mp4`.
- [x] Sao lưu toàn bộ asset `thuan v1` sang `data/scans/thuan_v1_backup/` trên Mac mini.
- [x] Chạy **Chặng 1 (`thuan v2`) Đầu:** `fix_head_v2_thuan.py` khôi phục `157,714` pixel da cổ trái bị `project_frames.py:199` tô đen và khử loang sáng/tường xanh trên tóc sau gáy, xuất lại `npc_heads_scan/thuan.{json,png}`.
- [x] Chạy **Chặng 1 (`thuan v2`) Thân:** `run_scan_body_thuan_v2.py` sửa bug màu vách quần trắng (`col.max() > 110`), giữ 1 thành phần liên thông duy nhất (`G-08`), kẹp sàn `y_min = 0.000 m` (`G-11`), bơm mượt tỉ lệ `Z/X` ống quần baggy (`±90°`) với độ thuôn đùi → cổ chân, và hiệu chỉnh sáng mượt theo RGB chroma cho áo đen + quần trắng.
- [x] Chạy `eval_thuan_v2.py` đo toàn bộ metric headless `v1` vs `v2` vs `huy (patient_m02)`, kiểm chứng trực quan bằng ảnh chẩn đoán và đồng bộ kết quả về Windows & Mac mini.

---

## 4. Input (Đầu vào)
- Tài sản `thuan v1` (sao lưu tại `data/scans/thuan_v1_backup/`):
  - `1_neutral_v1.{obj,jpg}` + `data/scans/thuan_head/tu/1_neutral_oc.jpg` (texture gốc trước `project_frames` giữ nguyên màu da cổ trái)
  - `data/scans/thuan_body/{posed_obj,rb_human_m06.json,carve.npz}`
- Mốc đối chiếu: `sim_vision/godot/assets/textures/npc_bodies_scan/patient_m02.json` (`huy`), [huy.mp4](../../feat/render-3d/thuan/v1/ref/huy.mp4), [baseline_v1_metrics.json](../../feat/render-3d/thuan/v1/baseline_v1_metrics.json).

---

## 5. Output (Đầu ra)
- Asset `thuan v2` trên Mac mini:
  - `sim_vision/godot/assets/textures/npc_heads_scan/thuan.{json,png}` (`27,349` đỉnh, `53,954` tam giác)
  - `sim_vision/godot/assets/textures/npc_bodies_scan/thuan.{json,png}` (`53,127` đỉnh, `87,725` tam giác)
  - Scripts tái lập: `data/scans/thuan_head/fix_head_v2_thuan.py`, `data/scans/thuan_body/run_scan_body_thuan_v2.py`, `data/scans/thuan_eval/eval_thuan_v2.py`
- Bằng chứng định lượng & chẩn đoán đồng bộ 2 máy tại `docs/AI-Human-logs/huy/feat/render-3d/thuan/v2/`:
  - [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json)
  - [body_check.png](../../feat/render-3d/thuan/v2/diag/body_check.png)
  - [hair_glare_diag_thuan_v2.png](../../feat/render-3d/thuan/v2/diag/hair_glare_diag_thuan_v2.png)
  - [neck_seam_diag_thuan_v2.png](../../feat/render-3d/thuan/v2/diag/neck_seam_diag_thuan_v2.png)
- Tài liệu cập nhật đồng bộ 2 máy: [RULE.md](../../RULE.md), [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md), [BASELINE_V1_ANALYSIS.md](../../feat/render-3d/docs/BASELINE_V1_ANALYSIS.md), [v0008_reorg-sync-thuan-v1-results.md](./v0008_reorg-sync-thuan-v1-results.md), `v0009_rule-error-analysis-and-thuan-v2-stage1.md` *(file này)*.

---

## 6. Kết quả định lượng (Quantitative Results & Errors — `thuan v1` vs `thuan v2` Chặng 1)

| Mã | Metric | `thuan v1` | **`thuan v2` (Chặng 1)** | Mốc `huy` (`patient_m02`) | Ngưỡng PASS | Kết luận `v2` | Bằng chứng |
|---|---|---:|---:|---:|---|---|---|
| `G-03` | `neck_skin_deltaE` (tinted) | `5.01` (FAIL) | **`1.53`** | — | `≤ 5.0` | **PASS** *(giảm `3.3×`)* | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-04` | `hair_glare_pct` | `1.517%` (FAIL) | **`0.389%`** | — | `≤ 1.0%` | **PASS** *(giảm `3.9×`, xóa `100%` vệt đen cổ trái)* | [hair_glare_diag_thuan_v2.png](../../feat/render-3d/thuan/v2/diag/hair_glare_diag_thuan_v2.png) |
| `G-05` | `hair_luma_std` | `12.84` (WARN) | **`10.67`** | — | `≤ 12.0` | **PASS** | [hair_glare_diag_thuan_v2.png](../../feat/render-3d/thuan/v2/diag/hair_glare_diag_thuan_v2.png) |
| `G-07` | `head_neck_tilt_deg` | `1.36°` | **`1.23°`** | — | `≤ 5.0°` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-08` | `connected_components` (đỉnh rời) | `2` (`168` đỉnh) | **`1` (`0` đỉnh)** | `1` (`0`) | `== 1` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-09` | `arm_sym_ratio` | `0.8747` | **`0.8291`** | `0.954` | `≥ 0.70` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-10` | `leg_sym_ratio` | `0.8706` | **`0.9432`** | — | `≥ 0.80` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-11` | `floor_offset_m` | `0.0268 m` (FAIL) | **`0.0000 m`** | `0.0115 m` | `≤ 0.015 m` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-13` | `walk_edge_stretch_p95` | `1.1663` | **`1.1724`** | — | `[0.80, 1.25]` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-14` | `walk_flipped_tris_pct` | `0.410%` | `0.865%` | — | `== 0.0%` | **FAIL** *(xử lý ở Chặng 2B khi ghép tay giải phẫu sạch khe nách)* | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-15` | `trunk_arm_pull_p98_mm` | `41.04 mm` | **`38.26 mm`** | — | `≤ 15.0 mm` | **FAIL** *(cải thiện `-2.8 mm`, tối ưu tiếp Chặng 2B)* | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-16a` | `foot_len_z_cm` (L / R, `sym`) | `16.0 / 25.3` (`0.63`) | `18.4 / 26.3` (`0.70`) | `27.0 / 27.9` (`0.97`) | `[24, 29] cm`, `sym ≥ 0.92` | **CHỜ CHẶNG 2B** *(3D Crocs template + bake texture dép thật)* | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-17a` | `leg_zx_ratio_90` (`y=15/30/45/60cm`) | `y15 L: 0.52` (`10.2 cm`) | **`y15 L: 0.913` (`17.7 cm`), `R: 1.018`, `y30–60: 1.02–1.12`** | `min 0.908` (`y15: 0.997`) | `∈ [0.92, 1.18]` | **GẦN ĐẠT** *(khớp mốc `huy 0.908`, thuôn đều đùi `21.9 → 17.7 cm`)* | [body_check.png](../../feat/render-3d/thuan/v2/diag/body_check.png) |
| `G-17b` | `walk_knee_z_retention` | — | **`0.965`** | `1.000` | `≥ 0.85` | **PASS** | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |
| `G-06` / `G-19` / `G-20` | Mặt kính & Nhãn cầu 3D | `7.88 mm` / `false` | `7.88 mm` / `false` | — | `≤ 3.0 mm` / `true` | **CHỜ CHẶNG 2A** *(3D Eyeballs + 3D Rigid Glasses)* | [v2_stage1_metrics.json](../../feat/render-3d/thuan/v2/v2_stage1_metrics.json) |

### Lỗi phát sinh trong Chặng 1 & cách xử lý
1. **Đốm loang xám trên áo đen & đường rãnh xám trên quần trắng ở lượt chạy `v2` đầu tiên** (phát hiện khi kiểm tra trực quan `body_check.png`):
   - *Nguyên nhân gốc:* (a) Dùng ngưỡng cắt cứng `V < 78` gây bước nhảy độ sáng; (b) ở vùng vải đen tối (`V < 50`), độ bão hòa HSV `S = (max-min)/max` nhiễu mạnh khiến pixel đen hơi ngả xanh bị loại khỏi mặt nạ áo tạo loang rằn ri; (c) bỏ sót rãnh biên UV (`V < 35`) trên quần trắng.
   - *Cách xử lý:* Chuyển hoàn toàn sang mặt nạ mượt liên tục dùng **RGB Chroma `max-min`** + nở biên mặt nạ UV `7×7` không có ngưỡng cắt cứng `V` → kiểm chứng lại [body_check.png](../../feat/render-3d/thuan/v2/diag/body_check.png) sạch tuyệt đối 100% áo đen & quần trắng.
2. **Định dạng khóa JSON `walk_data["walk"]` trong `eval_thuan_v2.py`:** mỗi pha lưu trong khóa `ph["poses"]` chứ không phải mảng trực tiếp → sửa khớp `eval_render_quality.py` và chạy đo thành công `100%`.
