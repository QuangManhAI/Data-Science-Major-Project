# Prompt Log — v0017_benchmark-thuan-sim2real-manh-method

- **Ngày giờ:** 2026-12-10 14:22:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS *(hoàn tất bộ benchmark Sim↔Real chuẩn phương pháp QuangManhAI cho `thuan v7`, kiểm toán & sửa ánh xạ 59/60 nhãn trượt, đồng bộ SHA-256 2 máy)*

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Cả hai — Mac mini (`duchuy@nhus-mac-mini.tailbb77c5.ts.net`) & Windows (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project`)
- **Nhánh Git & Worktree:**
  - Mac mini: `antigravity` · `/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity` (đọc tham chiếu từ `/Users/quangmanh/Project/Data-Science-Major-Project`)
  - Windows: `feat/custom-npc` · `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project`

## 2. Raw Prompt của kỹ sư (nguyên văn)
```text
Yêu cầu
- Dựa vào cách bencmakr đó, làm benmark cho model thuận

Output
- lưu ra docs metdata artifact,... rõ ràng
- Đồng bộ cả window

Ràng buộc:
- Ngắn gọn, kết luận 1-3 dòng.
```

## 3. Quy trình thực thi của Agent (Agent Workflow)
1. Nghiên cứu toàn bộ code & báo cáo benchmark Sim↔Real do Mạnh (`QuangManhAI`) xây dựng trên Mac mini (`eval_huy_real.py` commit `6449a02`, `eval_capture.py`, `eval_scan_twins.py`, `huy_sim_real_gap_ss4.md`, `manh_sim2real_benchmark.md`, `identity_eval.md`).
2. Checklist thực hiện:
   - `[x]` Kiểm tra tập ảnh thật `Thuận/thuận_3a/auto_rename` (60 ảnh) và tập render Godot `data/scans/thuan_eval/bench_v5` (330 frame = `thuan v7` + 10 NPC lạ, `1–5 m × 6 góc`, `SS=2`).
   - `[x]` Kiểm toán trực quan lưới `Real vs Sim` → phát hiện 59/60 file trong `thuận_3a/auto_rename` bị trượt nhãn `(distance, angle)` do 3 burst cách `3.0s > 2.5s` trong `rename_manifest.csv` → khôi phục ánh xạ đúng `5×6×2` từ `rename_manifest.csv` (không đụng file gốc).
   - `[x]` Chạy đủ 3 module theo khoảng cách & góc nhìn: `YOLO robot v6` đối chứng `YOLOv8n COCO`, `YuNet + SFace`, `OSNet x0.25` (11-way Rank-1, 4 chiều `R→R / S→R / R→S / S→S`, Đầu-cuối vs Có điều kiện tại ngưỡng `p99 FAR ≤ 1%`, 1-frame vs 2-frame enroll).
   - `[x]` Xuất trọn bộ báo cáo Markdown, `metadata.json`, `metrics.json`, `per_frame_results.csv`, script tái lập và 4 biểu đồ/lưới chẩn đoán; kiểm tra 0 broken links và đồng bộ khớp SHA-256 giữa Mac mini & Windows.

## 4. Input (Đầu vào)
- **Model NPC `thuan v7` (Mac mini worktree `antigravity`):**
  - `sim_vision/godot/assets/textures/npc_heads_scan/thuan.json` (`4,097,422 B`, SHA-256 `c87e4781...`) & `thuan.png` (`3,098,518 B`, SHA-256 `618c7959...`)
  - `sim_vision/godot/assets/textures/npc_bodies_scan/thuan.json` (`15,560,016 B`, SHA-256 `53e5c04b...`) & `thuan.png` (`11,769,546 B`, SHA-256 `fa5b5acb...`)
- **Dữ liệu Real:** `/Users/quangmanh/Project/Data-Science-Major-Project/Thuận/thuận_3a/auto_rename/` (`60` PNG `3000×4000` + `rename_manifest.csv`).
- **Dữ liệu Sim:** `data/scans/thuan_eval/bench_v5/` (`330` PNG `640×480`, `SS=2`, `11` identities × `5` khoảng cách × `6` góc + `frames.jsonl`).
- **Weights Vision:** `yolo26n_hospital_robot_best_map92.6.pt`, `yolov8n.pt` (COCO), `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`, `osnet_x0_25_msmt17.pth`.

## 5. Output (Đầu ra)
Đồng bộ trên cả Windows và Mac mini tại `docs/AI-Human-logs/huy/feat/render-3d/benchmark/thuan_v7/` (kèm bản sao báo cáo & hình tại `face_versions_preview/` trên Mac mini):
- Báo cáo v1 (bản đầy đủ lưu lịch sử audit): [THUAN_SIM2REAL_BENCHMARK_v1.md](../../feat/render-3d/benchmark/thuan_v7/THUAN_SIM2REAL_BENCHMARK_v1.md)
- Báo cáo v2 (bản rút gọn chuẩn `manh_sim2real_benchmark.md`): [THUAN_SIM2REAL_BENCHMARK_v2.md](../../feat/render-3d/benchmark/thuan_v7/THUAN_SIM2REAL_BENCHMARK_v2.md)
- Metadata & Số liệu: [metadata.json](../../feat/render-3d/benchmark/thuan_v7/metadata.json) · [metrics.json](../../feat/render-3d/benchmark/thuan_v7/metrics.json) · [per_frame_results.csv](../../feat/render-3d/benchmark/thuan_v7/per_frame_results.csv)
- Script tái lập: [run_manh_style_benchmark_thuan.py](../../feat/render-3d/benchmark/thuan_v7/run_manh_style_benchmark_thuan.py)
- 4 Artifact hình ảnh:
  - [thuan_sim2real_heatmaps.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_sim2real_heatmaps.png)
  - [thuan_real_vs_sim_grid_2m.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_real_vs_sim_grid_2m.png)
  - [thuan_gap_curves_by_distance.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_gap_curves_by_distance.png)
  - [thuan_yolo_vs_coco_diagnosis.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_yolo_vs_coco_diagnosis.png)

## 6. Kết quả định lượng (Quantitative Results & Errors)
| Metric (chuẩn Mạnh) | Nhãn lệch cũ (`auto_rename`) | Đã căn chuẩn (`5×6×2`) | Mốc tham chiếu (`manh` / `huy`) | Bằng chứng |
|---|---:|---:|---|---|
| **Module 1: YOLO Robot Recall (`Real / Sim`)** | `81.7% / 90.0%` | **`81.7% / 90.0%`** *(COCO: `100% / 100%`)* | `manh`: `71.7% / 96.7%`, `huy`: `59% / 100%` | [thuan_yolo_vs_coco_diagnosis.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_yolo_vs_coco_diagnosis.png) |
| **Module 2: YuNet Mặt (`Real / Sim`, `0/±45°`)** | `59.3% / 100%` | **`93.3% / 100.0%`** *(`1–3m`: `100%/100%`)* | `manh`: `83.3% / 100%` | [metrics.json](../../feat/render-3d/benchmark/thuan_v7/metrics.json) |
| **Module 2: SFace Paired Cos & Gap `≤3m`** | `0.3169` | **`0.3164`** *(`1–3m`: `0.373–0.409`, `+45° 2m`: `0.532`, Gap `+0.301`)* | `manh`: `0.473`, `huy` gap `+0.10` | [thuan_sim2real_heatmaps.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_sim2real_heatmaps.png) |
| **Module 3: OSNet Paired Cos & Gap** | `0.5355` | **`0.5665`** *(Oracle `0.5751`, `2m`: `0.659`, Gap **`+0.146`**)* | `manh`: `0.666`, `huy` gap `+0.21` | [thuan_gap_curves_by_distance.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_gap_curves_by_distance.png) |
| **OSNet 11-way Rank-1 (`Sim→Real / Real→Sim`)** | `70.5% / 7.7%` | **`65.3%`** *(`2m: 87.5%`, `3m: 77.8%`)* / **`19.2%`** | `manh`: `91.7% / 17.2%` | [metrics.json](../../feat/render-3d/benchmark/thuan_v7/metrics.json) |
| **FAR Người lạ (10 NPC, `Mặt / Thân`)** | `0.0% / 0.67%` | **`0.0% / 0.0%`** | `≤ 1.0%` (`manh`: `0.0% / 0.0%`) | [metrics.json](../../feat/render-3d/benchmark/thuan_v7/metrics.json) |

- **Lỗi phát sinh & cách xử lý:** Phát hiện lỗi dữ liệu `WARN: Burst size 1 != expected 2` tại 3 cặp ảnh trong `Thuận/thuận_3a/auto_rename/rename_manifest.csv` làm trượt nhãn 59/60 ảnh; đã sửa bộ đọc ánh xạ theo thứ tự thời gian chuẩn `5×6×2` trong `run_manh_style_benchmark_thuan.py` và kiểm chứng khớp 6/6 góc trên [thuan_real_vs_sim_grid_2m.png](../../feat/render-3d/benchmark/thuan_v7/artifacts/thuan_real_vs_sim_grid_2m.png).
