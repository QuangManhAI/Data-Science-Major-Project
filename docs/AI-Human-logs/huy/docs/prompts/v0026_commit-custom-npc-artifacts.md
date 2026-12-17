# Prompt Log — v0026_commit-custom-npc-artifacts

- **Ngày giờ:** 2026-12-17 16:16:13 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS *(đã chốt phạm vi với kỹ sư, tách sạch dữ liệu `feat/custom-npc` khỏi `render-3d`/dữ liệu riêng tư/cache nặng, tạo 2 commit local trên `feat/custom-npc`, 0 file vượt ngưỡng 15 MB, 0 file `.mp4`)*

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Windows
- **Nhánh Git & Worktree:** `feat/custom-npc` · `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project`

## 2. Raw Prompt của kỹ sư (nguyên văn)
```text
commmit những thứ cần thiết, thuộc về branch custom-npc, nghĩa bối cảnh làm, thử nghiệm các npc, nhớ log AI-human
```

## 3. Quy trình thực thi của Agent (Agent Workflow)
1. **Xác nhận hiểu bài & chốt phạm vi với kỹ sư (`ask_question`):**
   - Phân loại toàn bộ thay đổi trên working tree (~3.5 GB), đối chiếu lịch sử `feat/custom-npc` (base `3583f21`) và `origin/antigravity` (`93703c0`, `b699df2`, `d2007cc` đã chứa `feat/render-3d/` cho `thuan v7` và `lam v8`, đồng thời `.gitignore` trên `antigravity` chặn `models/facescape/`, `thu-video-3d/`, `npc_faces_3d/`, `npc_heads_tu/`, `**/*.mp4`).
   - Kỹ sư xác nhận phương án khuyến nghị: **Commit Core (`sim_vision` + `src/experiments/real_npc_bench`) + AI-Human logs (`feat/custom-npc` & `feat/use-exist-npc`, không gồm `bad_walk_animation.mp4`) + kết quả tóm tắt `experiments/results/{real_npc_bench,valid_gate_v1}`**, và **chỉ commit local trên `feat/custom-npc` (chưa `git push`)**.
2. **Checklist thực hiện:**
   - `[x]` Kiểm kê file, kích thước, liên kết Markdown và chính sách `.gitignore` trên các nhánh (`feat/custom-npc`, `origin/antigravity`).
   - `[x]` Chốt phạm vi & danh sách loại trừ với kỹ sư trước khi chạy lệnh git thay đổi trạng thái.
   - `[x]` Commit 1 (`e4f954e`): 3 model `.glb` HSRD-100 đã rig mocap Rocketbox, 4 scene Godot (`npc_real_hsr023/028/081.tscn`, `room.tscn`), test `test_room.gd`, tool `real_npc_benchmark_capture.gd` (+ `.uid`), `test_npc_face.gd.uid` và 10 script `src/experiments/real_npc_bench/*.py`.
   - `[x]` Tạo prompt log `v0026_commit-custom-npc-artifacts.md` tuân thủ đủ 6 mục của [RULE.md](../../RULE.md).
   - `[x]` Commit 2: kết quả tóm tắt `experiments/results/real_npc_bench/` & `experiments/results/valid_gate_v1/`, quy chuẩn `RULE.md`/`RULES.md`, báo cáo `feat/use-exist-npc/` (không gồm `.mp4`), prompt logs `0001..0003`, `0005` và `v0026`.
   - `[x]` Kiểm toán sau commit (`git status`, `git log`, kích thước file lớn nhất, xác nhận 0 file ngoài phạm vi lọt vào commit).
3. **Các lệnh kỹ thuật đã thực thi:**
   - `git status`, `git diff`, `git ls-tree origin/antigravity -- docs/AI-Human-logs/huy`, `git check-ignore -v`.
   - `git add` & `git commit` cho nhóm Core (`e4f954e`).
   - `git add` (+ `git add -f` cho 2 file CSV tóm tắt `evaluation_summary.csv`, `hsrd_files.csv` bị chặn bởi rule `*.csv` trong `.gitignore`) & `git commit` cho nhóm Docs, Experiment Summaries & AI-Human logs.

## 4. Input (Đầu vào)
- **Commit gốc trên `feat/custom-npc`:** `3583f21` (`docs(custom-npc): organize face-plate logs under dan-face-ao`).
- **Trạng thái working tree trước khi commit:**
  - `8` file tracked bị chỉnh sửa (`sim_vision/godot/assets/models/hsrd100_samples/*/*.glb`, `npc_real_hsr*.tscn`, `room.tscn`, `test_room.gd`).
  - `17` nhóm file/thư mục untracked trên đĩa (~`3,530 MB`), gồm cả dữ liệu thuộc `feat/custom-npc`, dữ liệu `feat/render-3d` (thuộc `antigravity`), cache dựng lại được và dữ liệu riêng tư/NC-license.
- **Tham chiếu phân tách nhánh:** `origin/antigravity` (`93703c0`, `b699df2`, `d2007cc`) và `.gitignore` trên `origin/antigravity`.

## 5. Output (Đầu ra)
### 5.1. Commit 1 — `e4f954e` (`feat(sim_vision): rig HSRD-100 real-human NPCs with Rocketbox mocap and add benchmark scripts`)
- **Số lượng & dung lượng:** `21` file (`2,903` dòng thêm, `9` dòng xóa), tổng dung lượng file hiện trạng **`33.29 MB`**:
  - `sim_vision/godot/assets/models/hsrd100_samples/HSR0023-Body-029/HSR0023-Body-029.glb` (`10.85 MiB`)
  - `sim_vision/godot/assets/models/hsrd100_samples/HSR0028-Body-058/HSR0028-Body-058.glb` (`10.76 MiB`)
  - `sim_vision/godot/assets/models/hsrd100_samples/HSR0081-Body-020/HSR0081-Body-020.glb` (`11.47 MiB`)
  - `sim_vision/godot/scenes/props/npc_real_hsr{023,028,081}.tscn`, `sim_vision/godot/scenes/room.tscn`
  - `sim_vision/godot/tests/test_room.gd`, `sim_vision/godot/tests/test_npc_face.gd.uid`
  - `sim_vision/godot/tools/real_npc_benchmark_capture.gd` (+ `.uid`)
  - `src/experiments/real_npc_bench/*.py` (`10` file, `0.11 MB`)

### 5.2. Commit 2 — `docs(custom-npc): add NPC experiment summaries, survey reports, and AI-Human logs`
- **Số lượng & dung lượng:** `59` file, tổng dung lượng **`~11.16 MB`**:
  - `experiments/results/real_npc_bench/`: `12` file JSON/CSV/JSONL/MD cấp trên (`evaluation_results.json`, `evaluation_summary.csv`, `glb_meta.json`, `hsrd100_catalog.json`, `hsrd_files.csv`, `hsrd_inventory.json`, `hsrd_persons.jsonl`, `hsrd_poses.jsonl`, `hsrd_README.md`, `renderpeople_free_catalog.json`, `renderpeople_inspect.json`, `selected_14_candidates.json`) + `2` ảnh `cover_sheets/hsrd_all_subjects_sheet_{1,2}.jpg` (`14` file, `1.37 MB`).
  - `experiments/results/valid_gate_v1/`: `report.md` + `9` file JSON (`gate1_summary.json`, `meta_*.json`, `step1_*.json`, `gate1_renders/gate1_metrics.json`, `gate2_renders/gate2_eval.json`) + `6` ảnh tổng hợp được dẫn trong `report.md` (`gate1_{summary,head,walk}_grid.png`, `gate2_{overview_bars,distance_yaw_curves,sample_detections}.png`) (`17` file, `5.08 MB`).
  - `docs/AI-Human-logs/huy/RULE.md`, `docs/AI-Human-logs/huy/feat/custom-npc/RULES.md` (`2` file, `0.01 MB`).
  - `docs/AI-Human-logs/huy/feat/use-exist-npc/`: `01_survey_real_npcs.md`, `02_godot_benchmark_and_selection.md`, `images/*` (`9` file, `3.88 MB`; không bao gồm `error/bad_walk_animation.mp4`).
  - `docs/AI-Human-logs/huy/docs/prompts/`: `0001_find-real-human-npcs/`, `0002_make-real-npcs-move/`, `0003_fix-real-npc-walk-animation/`, `0005_explain-robot-still-and-rl-v3/`, và `v0026_commit-custom-npc-artifacts.md` (`17` file, `0.81 MB`).

### 5.3. Thành phần chủ động loại trừ khỏi `feat/custom-npc` (giữ nguyên local, không commit)
- Thuộc nhánh `antigravity` / `render-3d`: `docs/AI-Human-logs/huy/feat/render-3d/` (`428.24 MB`), `docs/prompts/0004_*` & `v0006..v0025`, `rules/render-evaluator.md`, `media/`, `feat/custom-npc/error/*`, `feat/custom-npc/1796462715920_*.jpg`, `exports/` (`207.85 MB`).
- Dữ liệu riêng tư / NC-license (bị chặn trên `origin/antigravity:.gitignore`): `models/facescape/` (`770.82 MB`), `thu-video-3d/` (`1,235.89 MB`), `sim_vision/godot/assets/textures/npc_faces_3d/` (`20.06 MB`), `sim_vision/godot/assets/textures/npc_heads_tu/` (`84.13 MB`).
- Cache / tài sản benchmark nặng có thể tái tạo từ script: `sim_vision/godot/assets/models/hsrd100_bench/` (`172.64 MB`), `experiments/results/valid_gate_v1/{godot_empty_gate1,blend,angle_previews,extracted_textures,hsrd_*,raw renders}` (`~432.8 MB`), `experiments/results/real_npc_bench/{godot_renders,cam_probe,rig_verify}` (`~111.1 MB`), `docs/AI-Human-logs/huy/feat/use-exist-npc/error/bad_walk_animation.mp4` (`20.21 MB`), `docs/AI-Human-logs/huy/docs/temp/promt.txt` (`0 B`).

## 6. Kết quả định lượng (Quantitative Results & Errors)
| Metric | Baseline (trước) | Giá trị mới (sau) | Ngưỡng PASS | Kết luận | Bằng chứng (file/log/ảnh) |
|---|---:|---:|---|---|---|
| Số file tracked bị chỉnh sửa chưa commit | `8` | `0` | `0` | PASS | `git status --short` |
| Tổng số file đưa vào 2 commit trên `feat/custom-npc` | `0` | `80` (`21 + 59`) | Đúng checklist đã duyệt | PASS | `git show --stat e4f954e` & Commit 2 |
| Tổng dung lượng tập file commit | `0 MB` | `44.45 MB` | `≤ 100 MB` | PASS | PowerShell audit & `git diff --cached` |
| Kích thước file đơn lẻ lớn nhất trong commit | `0 MiB` | `11.47 MiB` (`HSR0081-Body-020.glb`) | `≤ 50 MiB` (tránh cảnh báo GitHub) | PASS | PowerShell size check |
| Số file `.mp4` / FaceScape / `render-3d` / `.godot` cache lọt commit | — | `0` | `0` | PASS | `git diff --name-only 3583f21..HEAD` |
| Liên kết ảnh/báo cáo chính trong `use-exist-npc` & `valid_gate_v1/report.md` tồn tại trong git | `0/13` | `13/13` (`100%`) | `100%` (trừ `.mp4` loại trừ có chủ đích) | PASS | `git ls-files` audit |
| Đẩy lên remote (`git push`) | `0` commit ahead | `2` commit ahead (chưa push theo yêu cầu) | Chưa push | PASS | `git status -sb` |

- **Lỗi phát sinh & cách xử lý:**
  - `.gitignore` dòng 10 có quy tắc `*.csv` chặn 2 file tóm tắt `experiments/results/real_npc_bench/evaluation_summary.csv` (`3.5 KB`, được dẫn trực tiếp ở dòng 7 của `02_godot_benchmark_and_selection.md`) và `hsrd_files.csv` (`47.4 KB`). Đã dùng `git add -f` cho đúng 2 file này theo tiền lệ `experiments/results/asr_benchmark_70_samples.csv` đang được track trong repo.
  - Không phát sinh lỗi git khác.
