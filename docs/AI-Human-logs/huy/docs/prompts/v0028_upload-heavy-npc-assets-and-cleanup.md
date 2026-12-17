# Prompt Log — v0028_upload-heavy-npc-assets-and-cleanup

- **Ngày giờ:** 2026-12-17 16:43:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS *(upload thành công 2 bộ asset nặng lên 2 repo Hugging Face `private=True`, dọn sạch `683` file cache/rác/trùng lặp giải phóng `773.97 MB`, cập nhật `.gitignore` và tài liệu lưu trữ)*

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Windows
- **Nhánh Git & Worktree:** `feat/custom-npc` · `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project`

## 2. Raw Prompt của kỹ sư (nguyên văn)
```text
bạn thực hiện luôn đi
```

## 3. Quy trình thực thi của Agent (Agent Workflow)
1. **Kiểm tra trạng thái thực tế trước khi thao tác:**
   - `git status -sb`: nhánh `feat/custom-npc` đã đồng bộ `origin/feat/custom-npc` tại `498dd00` (kỹ sư đã push trước đó). Phát hiện thêm 1 bản sao trùng lặp `bad_walk_animation.mp4` ở thư mục gốc (SHA-256 `7b1944de...` khớp 100% với `docs/AI-Human-logs/huy/feat/use-exist-npc/error/bad_walk_animation.mp4`), và thư mục `thu-video-3d/` đã được xóa trước đó.
   - `hf auth whoami`: đã đăng nhập sẵn tài khoản `notworLe`.
   - **Kiểm tra bảo mật HF (`HfApi().list_datasets(author='notworLe')`):** phát hiện `notworLe/thu-video-3d` đang đặt **`private=False` (Public)** → chủ động tách gói Digital Twin riêng tư (`exports/npc_bundles/`) sang repo mới **`notworLe/hospital-npc-twins-private`** với `private=True` (tuyệt đối không đẩy dữ liệu sinh trắc học lên repo public).
2. **Checklist thực hiện:**
   - `[x]` Gom staging Tầng 1 (`347` file, `381.65 MB`) khớp 1:1 đường dẫn repo + sinh `manifest_sha256.json` + `README.md`.
   - `[x]` Tạo & upload `notworLe/hospital-npc-existing-assets` (`private=True`, commit `744166a`, xác nhận `350` file remote).
   - `[x]` Tạo & upload `notworLe/hospital-npc-twins-private` (`private=True`, commit `bffcd7b`, xác nhận `21` file remote).
   - `[x]` Xóa thư mục staging tạm, bản sao `bad_walk_animation.mp4` ở root, file nháp `docs/temp/`, 2 ảnh chụp rời không dẫn chiếu, `godot_empty_gate1/` (`262.7 MB`), `*.blend1`, và các ảnh đơn lẻ đã ghép vào grid (`683` file, giải phóng `773.97 MB`, `0` file tracked bị ảnh hưởng).
   - `[x]` Cập nhật `.gitignore` (chặn FaceScape, texture mặt riêng tư, `exports/`, `hsrd100_bench/`, `blend/`, `godot_renders/`, `bad_walk_animation.mp4`, giữ nguyên `feat/render-3d/` không ignore để tránh ảnh hưởng nhánh `antigravity`).
   - `[x]` Cập nhật link HF Private thực tế vào [03_existing_npc_methodology_and_storage.md](../../feat/use-exist-npc/03_existing_npc_methodology_and_storage.md) và ghi prompt log `v0028`.
3. **Các lệnh kỹ thuật đã thực thi:**
   - `robocopy` + `Get-FileHash -Algorithm SHA256` tạo `exports/hf_existing_npc_stage/manifest_sha256.json`.
   - `huggingface_hub.HfApi.create_repo(..., private=True)` + `upload_folder(...)` + `list_repo_files(...)` xác minh remote.
   - `Remove-Item` dọn đúng danh sách cache/trùng lặp/staging, đối chiếu `git diff --name-only` = rỗng.

## 4. Input (Đầu vào)
- **Commit trước phiên trên `feat/custom-npc`:** `498dd00` (khớp `origin/feat/custom-npc`).
- **Tầng 1 cần gom & lưu:** `data/external/valid/`, `sim_vision/godot/assets/models/hsrd100_bench/`, `experiments/results/real_npc_bench/godot_renders/`, `experiments/results/valid_gate_v1/blend/*.blend`, `docs/AI-Human-logs/huy/feat/use-exist-npc/error/bad_walk_animation.mp4` (`347` file, `381.65 MB`).
- **Tầng 2 cần lưu riêng tư:** `exports/npc_bundles/` (`20` file, `207.85 MB`).
- **Tài khoản HF đang đăng nhập:** `notworLe`.

## 5. Output (Đầu ra)
- **Hugging Face Dataset Private #1:** [`notworLe/hospital-npc-existing-assets`](https://huggingface.co/datasets/notworLe/hospital-npc-existing-assets/commit/744166a95682cf115dfc2a46ecc3a6ee91158a48) (`private=True`, `350` file remote, `381.65 MB`).
- **Hugging Face Dataset Private #2:** [`notworLe/hospital-npc-twins-private`](https://huggingface.co/datasets/notworLe/hospital-npc-twins-private/commit/bffcd7bf165d82609046653896cdf3b785cca409) (`private=True`, `21` file remote, `207.85 MB`).
- **Thay đổi trong Git (commit trên `feat/custom-npc`):**
  - `.gitignore` (bổ sung 15 dòng chặn tài sản nặng/riêng tư/NC-license).
  - `docs/AI-Human-logs/huy/feat/use-exist-npc/03_existing_npc_methodology_and_storage.md` (cập nhật đúng 2 repo HF Private và commit hash).
  - `docs/AI-Human-logs/huy/docs/prompts/v0028_upload-heavy-npc-assets-and-cleanup.md` (file này).

## 6. Kết quả định lượng (Quantitative Results & Errors)
| Metric | Baseline (trước) | Giá trị mới (sau) | Ngưỡng PASS | Kết luận | Bằng chứng (file/log/ảnh) |
|---|---:|---:|---|---|---|
| Upload Tầng 1 (`notworLe/hospital-npc-existing-assets`) | `0` file | **`350` file** (`private=True`, `381.65 MB`) | `private=True` & đủ `347` asset + manifest | PASS | HF commit `744166a9` |
| Upload Tầng 2 (`notworLe/hospital-npc-twins-private`) | `0` file | **`21` file** (`private=True`, `207.85 MB`) | `private=True` & đủ `20` file bundle | PASS | HF commit `bffcd7bf` |
| Dung lượng đĩa đã dọn sạch (staging + cache + rác + file trùng) | `0 MB` | **`773.97 MB`** (`683` file) | `0` file tracked bị ảnh hưởng | PASS | PowerShell cleanup & `git diff` |
| Số mục untracked `??` còn lại trong `git status -s` | `56` dòng | **`3` thư mục** (`feat/render-3d`, `media`, `rules` thuộc `antigravity`) | `0` rác / asset nặng `feat/custom-npc` | PASS | `git status -s` |
| Số file tracked bị sửa/xóa ngoài ý muốn | — | **`0`** | `0` | PASS | `git diff --name-only` |

- **Lỗi phát sinh & cách xử lý:**
  - Phát hiện `notworLe/thu-video-3d` trên Hugging Face đang ở trạng thái **Public (`private=False`)**. Đã chủ động tạo repo mới `notworLe/hospital-npc-twins-private` với cờ `private=True` (có `assert info.private is True` trước khi upload) để bảo vệ dữ liệu sinh trắc học 3D của Thuận & Lâm. Khuyến nghị kỹ sư kiểm tra lại cài đặt riêng tư của `notworLe/thu-video-3d` trên web Hugging Face nếu không muốn công khai video gốc.
