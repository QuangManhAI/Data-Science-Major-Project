# Prompt Log — v0027_commit-prompt-logs-and-existing-npc-guide

- **Ngày giờ:** 2026-12-17 16:27:53 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS *(đã commit đủ 27/27 prompt logs `0001..0005` + `v0006..v0027`, lưu trọn phương pháp & artifact kiểm chứng cho giải pháp NPC có sẵn, và lập quy chuẩn 4 tầng gom/lưu asset nặng ngoài Git)*

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Windows
- **Nhánh Git & Worktree:** `feat/custom-npc` · `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project`

## 2. Raw Prompt của kỹ sư (nguyên văn)
```text
vậy còn lại các prompt log hả, cũng cần commit, và giải pháp thay thế là lấy npc có sẵn thì cần lưu các artifact và phương pháp. Các asset nặng thì bạn chỉ mình cách gom, có chỗ lưu hợp lý
```

## 3. Quy trình thực thi của Agent (Agent Workflow)
1. **Kiểm tra đối chiếu toàn bộ prompt log còn lại & các artifact giải pháp NPC có sẵn:**
   - Xác minh 10/10 file `v0015`, `v0016`, `v0018..v0025` đang nằm trên đĩa khớp **100% SHA-1 blob (`IDENTICAL`)** với `origin/antigravity` → commit toàn bộ `v0006..v0025` (`164.1 KB`) không gây merge conflict và đảm bảo chuỗi đánh số `0001..0005` → `v0006..v0027` liền mạch theo [RULE.md](../../RULE.md).
   - Kiểm kê các artifact kiểm chứng còn untracked của giải pháp NPC có sẵn (`real_npc_bench/rig_verify/`, `cam_probe/probe_sheet.jpg`, 11 bảng ảnh so sánh trong `valid_gate_v1/`).
   - Đo chính xác dung lượng toàn bộ asset nặng cục bộ trên đĩa (`~5.9 GB`, gồm `data/external/hsrd100` `2.82 GB`, `thu-video-3d` `1.24 GB`, `models/facescape` `770.8 MB`, `exports` `207.9 MB`, `hsrd100_bench` `172.6 MB`, v.v.) và đối chiếu chuẩn lưu trữ hiện hành của nhóm trong [SETUP_FROM_HF.md](../../../../../../SETUP_FROM_HF.md) và [NPC_EXPORT_IMPORT_GUIDE.md](../../feat/render-3d/docs/NPC_EXPORT_IMPORT_GUIDE.md).
2. **Checklist thực hiện:**
   - `[x]` Viết tài liệu tổng hợp phương pháp, danh mục artifact và hướng dẫn gom/lưu asset nặng 4 tầng tại [03_existing_npc_methodology_and_storage.md](../../feat/use-exist-npc/03_existing_npc_methodology_and_storage.md).
   - `[x]` Commit `b731c27`: tài liệu phương pháp + `28` artifact kiểm chứng (`rig_verify/` 16 file, `cam_probe/probe_sheet.jpg`, `valid_gate_v1` 11 ảnh đối chiếu Blender/Godot/Real/Online).
   - `[x]` Tạo prompt log `v0027_commit-prompt-logs-and-existing-npc-guide.md`.
   - `[x]` Commit toàn bộ prompt log còn lại (`0004_render-thuan-3d-digital-twin/` + `wait-connect.png` được dẫn từ `0004/error/README.md`, `v0006..v0025`, và `v0027`).
   - `[x]` Chạy kiểm toán định lượng cuối cùng (`git status`, `git log`, số file, tổng dung lượng, file lớn nhất, 0 file asset nặng/NC/riêng tư lọt vào Git).
3. **Các lệnh kỹ thuật đã thực thi:**
   - `git hash-object` vs `git rev-parse origin/antigravity:<path>` xác minh 10/10 file trùng tên là byte-identical.
   - `git add` & `git commit` tạo `b731c27` và commit prompt logs tiếp nối.

## 4. Input (Đầu vào)
- **Commit trước phiên này trên `feat/custom-npc`:** `2bcc095` (tiếp sau `e4f954e` và `3583f21`).
- **Prompt logs chưa commit:** `0004_render-thuan-3d-digital-twin/` (`8` file, `4.66 MB`) + `v0006..v0025` (`20` file, `164.1 KB`) + `feat/custom-npc/error/wait-connect.png` (`20 KB`).
- **Artifact giải pháp NPC có sẵn chưa commit:** `experiments/results/real_npc_bench/rig_verify/` (`16` file, `4.81 MB`), `cam_probe/probe_sheet.jpg` (`265 KB`), `experiments/results/valid_gate_v1/` (`11` bảng ảnh đối chiếu, `17.59 MB`).
- **Tham chiếu cấu trúc lưu trữ nhóm:** `SETUP_FROM_HF.md`, `exports/npc_bundles/{thuan_v7,lam_v8}/{manifest.json,README_IMPORT.md}`, kiểm kê dung lượng `data/external/`, `models/facescape/`, `thu-video-3d/`, `sim_vision/godot/assets/models/hsrd100_bench/`.

## 5. Output (Đầu ra)
### 5.1. Commit `b731c27` (`docs(use-exist-npc): add existing-NPC methodology, storage guide, and verification artifacts`)
- **Số lượng & dung lượng:** `29` file, tổng dung lượng **`~22.68 MB`** (file lớn nhất `valid_vs_godot_portrait_angles.png`: `3.34 MiB`):
  - [03_existing_npc_methodology_and_storage.md](../../feat/use-exist-npc/03_existing_npc_methodology_and_storage.md) (phương pháp 3 nhánh NPC có sẵn, bảng định lượng, danh mục artifact và quy trình 3 bước gom + đẩy HF Private cho 4 tầng asset nặng).
  - `experiments/results/real_npc_bench/rig_verify/` (`rig_report.json` + `15` ảnh kiểm chứng dáng đi `idle`/`walk` của `HSR0023/028/081`, `4.81 MB`).
  - `experiments/results/real_npc_bench/cam_probe/probe_sheet.jpg` (`265 KB`).
  - `experiments/results/valid_gate_v1/` (`11` bảng ảnh đối chiếu: `hsrd_{asian,male}_covers.png`, `real_vs_online_vs_godot_{body,portrait}.png`, `valid_vs_godot_{body,portrait}_angles.png`, `gate1_renders/compare_Asian_*_blender_godot.png`, `17.59 MB`).

### 5.2. Commit Prompt Logs (`docs(ai-human-logs): commit remaining prompt logs 0004, v0006-v0025, and v0027`)
- **Số lượng & dung lượng:** `30` file, tổng dung lượng **`~4.86 MB`** (file lớn nhất `thuan_3d_godot.mp4` trong `0004`: `1.67 MiB`):
  - `docs/AI-Human-logs/huy/docs/prompts/0004_render-thuan-3d-digital-twin/` (`8` file) + `docs/AI-Human-logs/huy/feat/custom-npc/error/wait-connect.png` (`1` file, `20 KB`).
  - `docs/AI-Human-logs/huy/docs/prompts/v0006_*.md` .. `v0025_*.md` (`20` file, `164.1 KB`).
  - `docs/AI-Human-logs/huy/docs/prompts/v0027_commit-prompt-logs-and-existing-npc-guide.md` (`1` file).

## 6. Kết quả định lượng (Quantitative Results & Errors)
| Metric | Baseline (trước phiên) | Giá trị mới (sau phiên) | Ngưỡng PASS | Kết luận | Bằng chứng (file/log/ảnh) |
|---|---:|---:|---|---|---|
| Độ phủ Prompt Logs trong `docs/AI-Human-logs/huy/docs/prompts/` | `5/26` (`0001..0003, 0005, v0026`) | **`27/27`** (`0001..0005` + `v0006..v0027`) | `100%` (không bỏ số) | PASS | `git ls-files docs/AI-Human-logs/huy/docs/prompts/` |
| Số file `v0015..v0025` sai khác với `origin/antigravity` | — | **`0/10`** (`10/10 IDENTICAL`) | `0` xung đột merge | PASS | `git hash-object` vs `origin/antigravity` |
| Tổng số file commit thêm trong phiên này | `0` | **`59`** (`29 + 30`) | Đúng phạm vi yêu cầu | PASS | `git show --stat b731c27` & Commit 4 |
| Tổng dung lượng 2 commit phiên này | `0 MB` | **`27.54 MB`** | `≤ 100 MB` | PASS | PowerShell size audit |
| Kích thước file lớn nhất trong phiên này | `0 MiB` | **`3.34 MiB`** (`valid_vs_godot_portrait_angles.png`) | `≤ 50 MiB` | PASS | PowerShell size audit |
| Số asset nặng (> 15 MB) / FaceScape / `thu-video-3d` / `hsrd100_bench` / `.godot` cache lọt Git | — | **`0`** | `0` | PASS | `git diff --name-only 3583f21..HEAD` |

- **Lỗi phát sinh & cách xử lý:** Không phát sinh lỗi.
