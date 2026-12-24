# Tổng hợp Toàn bộ Hội thoại & Prompt Logs AI Agent — Dự án `Data-Science-Major-Project` (`notworLe` / Huy)

- **Motivation/Background**: Tổng hợp duy nhất tại 1 nơi toàn bộ quá trình kỹ sư **Huy (`notworLe`)** tương tác, thiết kế quy tắc, debug, dựng Digital Twin 3D, chạy benchmark Sim-to-Real, quản trị Git/Hugging Face và ôn bảo vệ môn học bằng AI Agent (Antigravity IDE & Antigravity CLI) cho dự án GitHub **`QuangManhAI/Data-Science-Major-Project`** (*Hospital Helper Robot*).
- **Purpose**: Làm hồ sơ minh bạch AI–Human đầy đủ xuyên suốt toàn bộ dự án (`2026-11-09 → 2026-12-24`), phục vụ truy vết lỗi, tổng kết đóng góp cá nhân và đối chiếu khi báo cáo môn học.
- **Phạm vi lọc dữ liệu**: Đã quét toàn bộ 49 phiên Antigravity CLI, các phiên Antigravity IDE, lịch sử Git trên tất cả nhánh (`feat/fine-tuning`, `feat/data`, `feat/custom-npc`, `antigravity`, `main`) và **loại bỏ 100% hội thoại ngoài dự án** (Football/SoccerNet, RL_COURSE, Mario, Bosch CV, edge_ai, gia sư...).
- **Thống kê tổng hợp (`2026-11-09 → 2026-12-24`, 46 ngày)**:
  - **Phiên hội thoại Agent cục bộ còn lưu transcript:** **`12` phiên** (`2` Antigravity IDE + `10` Antigravity CLI), tổng **`265` lượt prompt** *(chưa tính giai đoạn tiền khởi đầu 09–12/11 đã lưu trực tiếp trong `Huy.md`)*.
  - **Tài liệu Prompt Log & Decision Log:** **`4` Decision Logs** (`D-045`, `D-074`–`D-076`) + **`1` prompt thử nghiệm VALID** (`V1.md`) + **`29` Prompt Logs đánh số** (`0001..0005` & `v0006..v0029`) + **`1` bộ Q&A vấn đáp** ([NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md), `Q1..Q7`).
  - **Quy tắc quản trị Agent do Huy thiết kế:** **`4` bộ rule** (`feat/custom-npc/RULES.md`, `huy/RULE.md`, [render-evaluator.md](../../rules/render-evaluator.md), [note-question/SKILL.md](../../rules/note-question/SKILL.md)).
  - **Đóng góp mã nguồn & tài liệu:** **`19` Git commits** của tác giả `notworLe` trên 4 nhánh (`feat/fine-tuning`, `feat/data`, `feat/custom-npc`, `antigravity`).
- **Created**: 2026-12-24T17:18:00+07:00
- **Last Updated**: 2026-12-24T20:23:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Dòng thời gian 7 Giai đoạn làm việc với AI Agent](#1-dòng-thời-gian-7-giai-đoạn-làm-việc-với-ai-agent)
- [2. Danh mục & Nhật ký 12 Phiên Hội thoại AI Agent cục bộ](#2-danh-mục--nhật-ký-12-phiên-hội-thoại-ai-agent-cục-bộ)
- [3. Bảng Tra cứu Toàn bộ Prompt Logs & Decision Logs trên Git](#3-bảng-tra-cứu-toàn-bộ-prompt-logs--decision-logs-trên-git)
- [4. Phương pháp Human-in-the-Loop & Hệ thống Rule Huy đã xây dựng](#4-phương-pháp-human-in-the-loop--hệ-thống-rule-huy-đã-xây-dựng)
- [5. Toàn bộ 19 Git Commits của `notworLe` trong dự án](#5-toàn-bộ-19-git-commits-của-notworle-trong-dự-án)

---

## 1. Dòng thời gian 7 Giai đoạn làm việc với AI Agent

| Giai đoạn | Thời gian | Trọng tâm kỹ thuật | Nguồn / Phiên chính | Đầu ra nổi bật |
| :--- | :--- | :--- | :--- | :--- |
| **GĐ 1 — Onboarding Vision & Benchmark ASR Epoch 1** | `09/11 – 12/11` | Khảo sát toàn bộ kiến trúc đa tầng repo; sửa lỗi `KeyError: 'val_wer_n'` trong `train_asr_finetune.py`; benchmark PhoASR Epoch 1 trên `1.726` câu real voice | `Huy.md` (`D-045`, `D-074..076`), nhánh `feat/fine-tuning` | `khao_sat_vision/0001.md`, `test-fine-tune-voice/README.md`, 3 commits (`6ecdbc4`, `85d7ce4`, `c438c82`) |
| **GĐ 2 — Setup Godot & Thử nghiệm NPC 2D / Có sẵn** | `16/11 – 18/11` | Cài Godot 4.7.2 trên Windows, xử lý LF/CRLF, tải weight RL/voice; nghiên cứu cơ chế UV/texture NPC và gắn biển ảnh mặt 2D trước/sau áo (`dan-face-ao`) | `dcf3a04e` (IDE), `04f0dd33` (IDE) | Commit `9749805` (2D face plates), `target.png`, `dan-face-ao` |
| **GĐ 3 — Chuẩn hóa Data Voice & Data Video 3D (HF)** | `01/12 – 04/12` | Chuẩn hóa audio `.wav` + `metadata.json` (`feat/data`); đồng bộ video `"THU VIDEO 3D"` từ Google Drive lên Hugging Face (`notworLe/thu-video-3d`); kiểm định cấu trúc 42/42 ảnh `3a/3b` | `dcf3a04e`, `ee904e45`, `16def49c`, `76a9f5c3` | Commit `b339f28`, dataset HF `notworLe/thu-video-3d`, tool kiểm kê cấu trúc `3a/3b` |
| **GĐ 4 — Thử nghiệm NPC Có sẵn (`VALID` & `HSRD-100`)** | `02/12 – 05/12` | Đưa avatar `VALID` (MIT) & 3 NPC người thật `HSRD-100` vào `room.tscn`; auto-rig 22 bone rồi nâng cấp retarget mocap thật từ Rocketbox; lập `RULES.md` & log `0001..0005` | `dcf3a04e`, `2d497b91` | Commits `5347f4d`, `6dd3c3c`, `866d585`, `3583f21`, `e4f954e`; `0001..0005` |
| **GĐ 5 — Dựng Digital Twin 3D Thuận (`v1 → v7`) & QA Độc lập** | `05/12 – 11/12` | Setup SSH/RealVNC Mac mini M4; viết `FLOW.md`, `EVALUATION.md`, `RULE.md`; chạy vòng lặp sửa **Thuận `v1 → v7`** song song phiên **QA Evaluator độc lập** (`6b279fdf`); benchmark Sim-to-Real chuẩn Mạnh (`f004ce2e`) | `65684909`, `6b279fdf`, `7eade08a`, `6748fdd6`, `f004ce2e` | `v0006..v0017`, `QA_REPORT_THUAN_V3/V4/V5.md`, `render-evaluator.md` v2.0, commit `93703c0`, gói Drive `thuan_v7` |
| **GĐ 6 — Dựng Digital Twin 3D Lâm (`v1 → v8`) & Đóng gói Git/HF** | `09/12 – 17/12` | Tải `Thanh/Lạc/Lâm/Nhật` lên Mac mini; đánh giá chọn **Lâm**; dựng lặp **Lâm `v1 → v8`** theo cơ chế kỹ sư chấm trực quan (bỏ gate cứng); xuất Drive `lam_v8` & dọn/commit `feat/custom-npc` | `65684909`, `9198e443` | `v0018..v0029`, commits `b699df2`, `d2007cc`, `2bcc095..cf4842f`, gói Drive `lam_v8`, 2 repo HF private |
| **GĐ 7 — Đồng bộ Nhánh `antigravity` & Ôn Bảo vệ Môn học** | `20/12 – 24/12` | Rà soát commit mới nhất toàn nhóm theo từng mảng (Vision/Voice/RL/Render3D); học nhanh Git (`--ff-only`); đọc `main.pdf` Chương 3 + Vision (`YOLO26/YuNet/OSNet`) + Voice (`ASR/NLU/Dialogue/TTS`) + RL Policy vs Dialogue Policy → xuất note vấn đáp | `65684909` | [NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md) (`Q1..Q7`, 11 bẫy vấn đáp) & file tổng hợp này |

---

## 2. Danh mục & Nhật ký 12 Phiên Hội thoại AI Agent cục bộ

### 2.1. Bảng tổng quan 12 phiên hội thoại (`265` lượt prompt)

| # | Conversation ID | Nền tảng | Thời gian (UTC) | Số lượt | Chủ đề chính | Log / Kết quả gắn liền |
| :-: | :--- | :---: | :--- | :-: | :--- | :--- |
| 1 | [`dcf3a04e`](conversation://dcf3a04e-ac7d-41fe-9ce5-7131d7fd25c2) | Antigravity IDE | `2026-11-16 → 12-05` | `78` | Setup Godot/Git LF, Voice HF (`feat/data`), `VALID` & `HSRD-100` NPC + retarget mocap | `V1.md`, `0001..0003`, `0005`, commits `b339f28..e4f954e` |
| 2 | [`04f0dd33`](conversation://04f0dd33-6eac-440a-be55-787e418441d2) | Antigravity IDE | `2026-11-17` | `13` | Cơ chế NPC Godot & dán biển ảnh mặt 2D trước/sau áo (`dan-face-ao`) | Commit `9749805`, `3583f21` |
| 3 | [`2d497b91`](conversation://2d497b91-f80e-4b4a-a835-35475aa1a4ad) | Antigravity CLI | `2026-12-02` | `2` | Chạy Godot với cờ `--headless` & `run.ps1` | Quy trình chạy headless test |
| 4 | [`ee904e45`](conversation://ee904e45-0884-4272-8df1-956c774a0f68) | Antigravity CLI | `2026-12-03` | `3` | Sync thư mục `"THU VIDEO 3D"` từ Google Drive chia sẻ lên Hugging Face | `notworLe/thu-video-3d` |
| 5 | [`16def49c`](conversation://16def49c-3361-4064-891b-7c3a7d4c9a38) | Antigravity CLI | `2026-12-04` | `2` | Script kiểm tra cấu trúc đúng/sai và thống kê dataset quay 3D | Audit dataset `thu-video-3d` |
| 6 | [`76a9f5c3`](conversation://76a9f5c3-91c6-48a1-a503-0f01c4067aba) | Antigravity CLI | `2026-12-04` | `12` | Gán nhãn & kiểm chuẩn 42/42 ảnh thật `3a/3b` (`<tên>_d<mức>_v<góc>`), up `thanh` lên HF | Dữ liệu chuẩn benchmark `3a` |
| 7 | [`65684909`](conversation://65684909-4456-4c37-9dc9-2e239c585021) | Antigravity CLI | `2026-12-05 → 12-24` | `117` | **Phiên chủ lực:** Render 3D **Thuận `v1→v7`** & **Lâm `v1→v8`**, Git sync, ôn bảo vệ | `0004`, `v0006..v0016`, `v0018..v0025`, [NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md) |
| 8 | [`6b279fdf`](conversation://6b279fdf-9de9-487a-b33b-f503e88206bf) | Antigravity CLI | `2026-12-06 → 12-07` | `4` | **QA Evaluator độc lập:** kiểm duyệt render Thuận `v3/v4/v5`, nâng cấp rule kiểm duyệt | [render-evaluator.md](../../rules/render-evaluator.md), `QA_REPORT_THUAN_V3..V5.md` |
| 9 | [`7eade08a`](conversation://7eade08a-caf7-4269-a188-cb1e4484ad2e) | Antigravity CLI | `2026-12-06` | `2` | Script cron SSH kiểm tra kết nối Mac mini & báo về Zalo Bot | Tự động canh máy render |
| 10 | [`6748fdd6`](conversation://6748fdd6-f9cd-4b85-836a-96ac16771eaf) | Antigravity CLI | `2026-12-08` | `1` | Cấu hình allow lệnh `scp` tự động cho phiên `65684909` | Đồng bộ nhanh Mac ↔ Windows |
| 11 | [`f004ce2e`](conversation://f004ce2e-0860-4edc-8da6-a2d70410908f) | Antigravity CLI | `2026-12-10 → 12-11` | `25` | Benchmark Sim-to-Real cho **Thuận `v7`** theo chuẩn Quang Mạnh + hiểu sâu `YOLO26/Re-ID` | `v0017`, `benchmark/thuan_v7/` |
| 12 | [`9198e443`](conversation://9198e443-4140-4b32-b6e1-f54e588a635d) | Antigravity CLI | `2026-12-17` | `6` | Dọn rác, upload asset nặng lên 2 repo HF private, commit sạch nhánh `feat/custom-npc` | `v0026..v0029`, commits `2bcc095..cf4842f` |

---

### 2.2. Nhật ký cốt lõi theo từng phiên hội thoại

#### Phiên 1 — [`dcf3a04e`](conversation://dcf3a04e-ac7d-41fe-9ce5-7131d7fd25c2) (`2026-11-16 → 2026-12-05`, 78 lượt — Antigravity IDE)
- **`16–17/11` (Setup & Khởi chạy):** Fix lỗi không tìm thấy `Godot_v4.7.2` trên Windows (`GODOT_BIN`), tìm hiểu & khắc phục toàn bộ lỗi dòng `LF vs CRLF` trên file `.import`, bật face NPC, tra cứu nơi tải voice & RL checkpoint (`PPOHospital-EngageV3`), commit lần đầu trên `feat/custom-npc`.
- **`01–02/12` (Voice Dataset `feat/data`):** Pull `feat/data`, chuyển đổi audio về `.wav` chuẩn + xuất `metadata.json` ánh xạ ID/path/transcript, đẩy dataset lên Hugging Face (`b339f28`).
- **`02/12` (Avatar `VALID` & `HSRD-100`):** Chạy `minecraft-npc/prompt/V1.md` đưa avatar **VALID** (MIT) vào Godot (`5347f4d`, `6dd3c3c`); sau đó chuyển hướng tìm mẫu scan từ **người thật** (`HSRD-100`), tích hợp 3 `RealVisitor_01..03` vào `room.tscn` (`866d585`); yêu cầu Agent phân tích insight cách `QuangManhAI` prompt & làm việc với AI Agent (*What / Why / How*).
- **`03–05/12` (Chuẩn hóa Rule & Sửa Animation NPC thật):** Áp dụng `feat/custom-npc/RULES.md` sinh log `0001` (khảo sát 10–15 NPC người thật), `0002` (auto-rig cho 3 NPC HSRD-100 biết đi), `0003` (retarget animation mocap thật từ Rocketbox khi phát hiện hoạt ảnh đi bộ bị dị dạng), và `0005` (giải thích vì sao chạy Godot lẻ robot đứng yên & chỉ vị trí weight RL V3).

#### Phiên 2 — [`04f0dd33`](conversation://04f0dd33-6eac-440a-be55-787e418441d2) (`2026-11-17`, 13 lượt — Antigravity IDE)
- Hỏi nhanh cơ chế UV/texture của NPC trong Godot → đề xuất giải pháp nhanh **dán ảnh mặt 2D người thật trực tiếp lên mặt trước/sau áo NPC** (theo ảnh mẫu `target.png`), tắt hộp mặt vuông cũ, cấp quyền chạy Godot để lấy tọa độ UV & nghiệm thu (`9749805`, `3583f21`).

#### Phiên 3, 4, 5, 6 — Hạ tầng Godot Headless & Chuẩn hóa Dữ liệu Video 3D (`02/12 – 04/12`, 19 lượt — CLI)
- [`2d497b91`](conversation://2d497b91-f80e-4b4a-a835-35475aa1a4ad) (`02/12`, 2 lượt): Hỏi cách chạy Godot với cờ `--headless` và tích hợp `run.ps1`.
- [`ee904e45`](conversation://ee904e45-0884-4272-8df1-956c774a0f68) (`03/12`, 3 lượt): Đồng bộ dữ liệu quay 3D (`"THU VIDEO 3D"`) từ Google Drive được chia sẻ lên Hugging Face (`sync_to_hf.py`).
- [`16def49c`](conversation://16def49c-3361-4064-891b-7c3a7d4c9a38) (`04/12`, 2 lượt): Kiểm tra folder nào đúng/sai cấu trúc trong dataset và thống kê số lượng ảnh/video.
- [`76a9f5c3`](conversation://76a9f5c3-91c6-48a1-a503-0f01c4067aba) (`04/12`, 12 lượt): Viết script gán nhãn ảnh thật giai đoạn `3a/3b` theo mẫu `<tên>_d<mức>_v<góc>`, kiểm tra chặt ngưỡng đủ `42/42` ảnh (`huy_3a/`), sửa lỗi label và hướng dẫn upload riêng nhân vật `thanh` + thống kê cấu trúc trên Hugging Face.

#### Phiên 7 — [`65684909`](conversation://65684909-4456-4c37-9dc9-2e239c585021) (`2026-12-05 → 2026-12-24`, 117 lượt — Phiên chủ lực CLI)
- **`05/12` (Remote Mac mini & Baseline Thuận `v1`):** Thiết lập SSH key tới `nhus-mac-mini.tailbb77c5.ts.net`, xử lý lỗi Object Capture báo `0 GB` qua SSH thuần → bật RealVNC Viewer; chạy dựng **Thuận `v1`** (`0004`); tìm hiểu SSH port forwarding `8099`; yêu cầu xây bộ tài liệu chuẩn [FLOW.md](../../feat/render-3d/docs/FLOW.md), [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) & `RULE.md` (`v0006`); đo baseline `v1` phát hiện **10 Hard Gate FAIL** (`v0007`) và đồng bộ về Windows (`v0008`).
- **`06–08/12` (Vòng lặp Phẫu thuật Thuận `v2 → v7`):**
  - Bổ sung video tham chiếu `huy.mp4` + quyền phân tích lỗi của kỹ sư (`v0009`), triển khai hybrid Crocs/cánh tay & blueprint kính 3D (`v0010`), đầu Cách B + nhãn cầu 3D + kính cứng `12 mm` (`v0011`), xác minh video `450/450` (`v0012`), sửa skinning & cạnh sắc nét (`v0013`).
  - Tiếp nhận **QA REJECT từ Agent kiểm duyệt (`6b279fdf`)** → vá kín lỗ quần, khớp cổ `0.402 mm`, mouth bag, recorder `yuv420p bt709` ở `v5` (`v0014`); nhận phản hồi tay lìa ở `v5.1` → chốt chiến lược quay về khung animation mượt của `v4` để vá kín lỗ thành `v6` (`v0015`); Huy chụp ảnh khoanh lỗi **tay zíc-zắc** → sửa dứt điểm thành **tay 2 đoạn thẳng giải phẫu** `Vai → Khuỷu → Bàn tay` + tay áo đối xứng ở **`thuan v7`** (`v0016`).
  - Viết [NPC_EXPORT_IMPORT_GUIDE.md](../../feat/render-3d/docs/NPC_EXPORT_IMPORT_GUIDE.md), push toàn bộ artifact `thuan v7` lên `origin/antigravity` (`93703c0`) và xuất gói `exports/npc_bundles/thuan_v7` up Drive.
- **`09–12/12` (Dựng & Lặp Lâm `v1 → v8` theo phản hồi trực quan):**
  - Tải data `Thanh`, `Lạc`, `Lâm`, `Nhật` lên Mac mini; phân tích *What/Why/Kết luận* chọn **Lâm** dễ dựng & dễ sửa nhất; đặt nguyên tắc **bỏ chặn bằng metric cứng (chỉ lưu `reference_only`), kỹ sư Huy tự nghiệm thu bằng mắt**.
  - Lặp 8 phiên bản siêu nhanh theo đúng từng góp ý mắt thường của Huy: `v1` baseline (`v0018`) → `v2` thu nhỏ đầu, khớp cổ, mắt có hồn không lòi (`v0019`) → `v3` chỉnh đúng tỉ lệ thân (`v0020`) → `v4` hạ vai chểnh & vá kín lỗ quần (`v0021`) → `v5` sửa 5 vùng khoanh tròn & nới nhẹ áo (`v0022`) → `v6` làm mượt mạn áo 2 bên 1:1 & thay quần ống rộng cao thẳng đứng mượt (`v0023`) → `v7` nâng texture mặt lên 4K gốc `4096×4096` & bỏ chỏm "mũ nồi đen" (`v0024`) → `v8` bỏ qua sửa mắt, sửa đúng 2 vùng khoanh vàng sau lưng khi đi bộ: bịt kín lỗ nách, xóa dải xám phẳng & nắn thẳng 2 mạn áo (`v0025`).
  - Push `lam v8` + video lên `origin/antigravity` (`b699df2`, `d2007cc`) và đóng gói `exports/npc_bundles/lam_v8/` (khớp 100% SHA-256 Mac ↔ Win) để up Drive.
- **`20–24/12` (Rà soát GitHub & Ôn Vấn đáp Môn học):**
  - Kiểm tra & thống kê toàn bộ commit mới trên GitHub theo từng mảng (Vision, Voice, RL, Render3D, Benchmark); hỏi hướng dẫn Git từng bước + giải thích cờ `--ff-only` & cheat-sheet Git ngắn gọn.
  - Áp dụng skill [note-question/SKILL.md](../../rules/note-question/SKILL.md) đọc [main.pdf](../../../../../latex/main.pdf) Chương 3 + [05_vision.tex](../../../../../latex/chapters/05_vision.tex) + [06_stt.tex](../../../../../latex/chapters/06_stt.tex) + [07_nlu.tex](../../../../../latex/chapters/07_nlu.tex) để tạo [NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md) (`Q1..Q7`: nắm chắc Chương 3, phạm vi lý thuyết NPC, 6 câu xoáy vấn đáp, `YOLO26 + YuNet + OSNet`, chuỗi `ASR → NLU → Dialogue → TTS`, và lý do tách `RL Policy` vs `Dialogue Policy`).

#### Phiên 8, 9, 10 — QA Evaluator Độc lập & Tiện ích Mac mini (`06/12 – 08/12`, 7 lượt — CLI)
- [`6b279fdf`](conversation://6b279fdf-9de9-487a-b33b-f503e88206bf) (`06–07/12`, 4 lượt): Huy tách hẳn một phiên Agent đóng vai **người kiểm duyệt độc lập** (`Video Render Evaluator`), rà soát ảnh/video `thuan v3`, `v4`, `v5`, phát hiện lỗi tự nới ngưỡng metric & lỗi tay lìa khi walk ở `v5`, từ đó cập nhật [render-evaluator.md](../../rules/render-evaluator.md) v2.0 chuyển trọng tâm sang kiểm tra trực quan đa khoảng cách `1–5 m` so với ảnh người thật.
- [`7eade08a`](conversation://7eade08a-caf7-4269-a188-cb1e4484ad2e) (`06/12`, 2 lượt): Viết script cron SSH kiểm tra Mac mini và gửi cảnh báo về Zalo Bot.
- [`6748fdd6`](conversation://6748fdd6-f9cd-4b85-836a-96ac16771eaf) (`08/12`, 1 lượt): Hỏi cấu hình cho phép toàn bộ lệnh `scp` tự động cho phiên render.

#### Phiên 11 — [`f004ce2e`](conversation://f004ce2e-0860-4edc-8da6-a2d70410908f) (`2026-12-10 → 2026-12-11`, 25 lượt — CLI)
- Học kỹ phương pháp benchmark Sim-to-Real của `QuangManhAI` (`manh_sim2real_benchmark.md`) → chạy lại bộ benchmark chuẩn cho **`thuan v7`** (`v0017`), rà soát sửa lỗi ánh xạ `59/60` nhãn trượt, yêu cầu viết báo cáo ngắn gọn đi kèm từng biểu đồ, và truy vấn sâu về bản chất Digital Twin, `YOLO26n v6` vs COCO pretrained, `YuNet`, `SFace` và `OSNet`.

#### Phiên 12 — [`9198e443`](conversation://9198e443-4140-4b32-b6e1-f54e588a635d) (`2026-12-17`, 6 lượt — CLI)
- Chốt phạm vi commit sạch nhánh `feat/custom-npc`: tách riêng artifact phương pháp NPC có sẵn (`VALID`/`HSRD-100`), commit trọn `29` prompt logs (`v0026`, `v0027`), upload 2 bộ asset nặng lên 2 repo Hugging Face `private=True` và dọn `683` file cache/trùng lặp giải phóng `~773 MB` (`v0028`, `v0029`).

---

## 3. Bảng Tra cứu Toàn bộ Prompt Logs & Decision Logs trên Git

> **Ghi chú nhánh:** Trên nhánh hiện tại (`antigravity`) có sẵn link trực tiếp tới `v0015`, `v0016`, `v0018..v0025` và [NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md). Các log sớm hơn (`D-045..D-076`, `V1.md`, `0001..0005`, `v0006..v0014`, `v0017`, `v0026..v0029`) nằm trên nhánh `origin/feat/fine-tuning` và `origin/feat/custom-npc` (xem nhanh bằng `git show <nhánh>:<đường_dẫn>`).

| Mã Log | Ngày | Nhánh chứa file | Nội dung / Mục tiêu chính | Kết quả / Gate |
| :--- | :--- | :--- | :--- | :--- |
| `D-045` (`Huy.md`) | `2026-11-09` | `feat/fine-tuning` | Onboarding Module Vision & khảo sát toàn bộ kiến trúc hệ thống (`khao_sat_vision/0001.md`) | Accepted |
| `D-074..D-076` (`Huy.md`) | `2026-11-12` | `feat/fine-tuning` | Fix `KeyError: 'val_wer_n'`, khung phương pháp & full benchmark PhoASR Epoch 1 (`1.726` câu) | Accepted (`c438c82`) |
| `minecraft-npc/V1.md` | `2026-12-02` | `feat/custom-npc` | Đưa avatar `VALID` (FBX, MIT) vào Godot & test YOLO26s | Hoàn tất (`5347f4d`) |
| `0001_find-real-human-npcs` | `2026-12-03` | `feat/custom-npc` | Tìm 10–15 nguồn NPC người thật (`HSRD-100`, `VALID`...), đề xuất chỉ số chọn lọc Sim2Real | Hoàn tất (`866d585`) |
| `0002_make-real-npcs-move` | `2026-12-05` | `feat/custom-npc` | Auto-rig 22 bone + tạo animation `walk`/`idle` cho 3 `RealVisitor` (`HSRD-100`) | Hoàn tất (phát hiện lỗi đi) |
| `0003_fix-real-npc-walk-animation` | `2026-12-05` | `feat/custom-npc` | Retarget trực tiếp motion-capture thật của Rocketbox sang 3 NPC `HSRD-100` | PASS (`e4f954e`) |
| `0004_render-thuan-3d-digital-twin` | `2026-12-05` | `feat/custom-npc` | Dựng Digital Twin 3D đầu tiên cho **Thuận (`v1`)** qua SSH/RealVNC Mac mini M4 | Hoàn tất bản dựng đầu |
| `0005_explain-robot-still-and-rl-v3` | `2026-12-05` | `feat/custom-npc` | Giải thích robot đứng yên khi mở Godot lẻ & chỉ đường dẫn weight RL V3 mới nhất | Đã giải đáp |
| `v0006_render3d-flow-eval-rule-docs` | `2026-12-05` | `feat/custom-npc` | Chuẩn hóa [FLOW.md](../../feat/render-3d/docs/FLOW.md), [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) & `RULE.md` | PASS |
| `v0007_measure-thuan-v1-baseline` | `2026-12-05` | `feat/custom-npc` | Đo toàn bộ metric baseline `thuan v1` ([BASELINE_V1_ANALYSIS.md](../../feat/render-3d/docs/BASELINE_V1_ANALYSIS.md)) | FAIL (10 Hard Gate) |
| `v0008_reorg-sync-thuan-v1-results` | `2026-12-06` | `feat/custom-npc` | Tổ chức thư mục `feat/render-3d/thuan/v1/` & đồng bộ kết quả nhẹ về Windows | PASS |
| `v0009_rule-error-analysis-and-thuan-v2-stage1` | `2026-12-06` | `feat/custom-npc` | Bổ sung quyền phân tích lỗi kỹ sư + dựng `thuan v2` chặng 1 (đầu/cổ/tóc/sàn/quần) | IN_PROGRESS (Chặng 1/3) |
| `v0010_thuan-v3-hybrid-crocs-arms-and-glasses-blueprint` | `2026-12-06` | `feat/custom-npc` | Hybrid dép Crocs, cánh tay & blueprint kính 3D cho `thuan v3` | Chặng 2B hoàn tất |
| `v0011_thuan-v3-head-cachB-pca-eyeballs-rigid-glasses` | `2026-12-06` | `feat/custom-npc` | Đầu Cách B + nhãn cầu 3D + kính cứng `12 mm` cho `thuan v3` | READY_FOR_VNC |
| `v0012_verify-thuan-v3-godot-renders-and-sync` | `2026-12-06` | `feat/custom-npc` | Xác minh render Godot `450/450` khung `thuan v3` & đồng bộ | PARTIAL_PASS (15/18) |
| `v0013_thuan-v4-fix-skinning-bare-arms-crisp-edges` | `2026-12-07` | `feat/custom-npc` | Sửa skinning tay trần & cạnh sắc nét cho `thuan v4` | QA REJECT (`QA_REPORT_THUAN_V4`) |
| `v0014_thuan-v5-fix-holes-neck-hem-sleeve-and-guardrails` | `2026-12-07` | `feat/custom-npc` | Vá lỗ kín nước, cổ `0.40 mm`, mouth bag, tách skinning, recorder `yuv420p bt709` | QA REJECT (tay lìa ở `v5`) |
| [v0015_thuan-v6-v4-rig-watertight-clothing.md](../prompts/v0015_thuan-v6-v4-rig-watertight-clothing.md) | `2026-12-08` | `antigravity`, `feat/custom-npc` | Giữ animation mượt của `v4` + vá kín lỗ áo quần + xuất 5 lưới `1–5 m` (`thuan v6`) | Phát hiện tay zíc-zắc |
| [v0016_thuan-v7-2seg-straight-arms-and-sleeves.md](../prompts/v0016_thuan-v7-2seg-straight-arms-and-sleeves.md) | `2026-12-08` | `antigravity`, `feat/custom-npc` | Sửa dứt điểm tay zíc-zắc thành **tay 2 đoạn thẳng** `Vai → Khuỷu → Bàn tay` (**`thuan v7`**) | **PASS** (`93703c0`) |
| `v0017_benchmark-thuan-sim2real-manh-method` | `2026-12-10` | `feat/custom-npc` | Benchmark Sim-to-Real cho `thuan v7` theo đúng chuẩn Mạnh (`YOLO26n/YuNet/SFace/OSNet`) | **PASS** |
| [v0018_lam-v1-build-and-render-3d-npc.md](../prompts/v0018_lam-v1-build-and-render-3d-npc.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Dựng & render **Lâm (`lam v1`)** theo quy trình Thuận (kỹ sư đánh giá trực quan) | `reference_only` |
| [v0019_lam-v2-fix-head-scale-neck-eyes-body.md](../prompts/v0019_lam-v2-fix-head-scale-neck-eyes-body.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Thu nhỏ đầu (`70.5 mm`), khớp cổ trơn, mắt thụt có hồn không lòi (`lam v2`) | `reference_only` |
| [v0020_lam-v3-true-body-proportions.md](../prompts/v0020_lam-v3-true-body-proportions.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Cân lại toàn bộ tỉ lệ thân khớp thước đo ảnh thật `Real 2m/3m` (`lam v3`) | `reference_only` |
| [v0021_lam-v4-smooth-shoulders-and-watertight-pants.md](../prompts/v0021_lam-v4-smooth-shoulders-and-watertight-pants.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Hạ vai chểnh trước–sau & vá kín 100% lỗ quần ống rộng (`lam v4`) | `reference_only` |
| [v0022_lam-v5-circled-fixes-and-looser-shirt.md](../prompts/v0022_lam-v5-circled-fixes-and-looser-shirt.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Sửa đúng 5 vùng Huy khoanh tròn, bỏ viền vai đậm, nới nhẹ form áo (`lam v5`) | `reference_only` |
| [v0023_lam-v6-smooth-side-shirt-and-tailored-culottes.md](../prompts/v0023_lam-v6-smooth-side-shirt-and-tailored-culottes.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Mạn áo 2 bên mượt 1:1 acid-wash & thay quần ống rộng cắt may thẳng mượt (`lam v6`) | `reference_only` |
| [v0024_lam-v7-4k-lifelike-face-and-natural-hair.md](../prompts/v0024_lam-v7-4k-lifelike-face-and-natural-hair.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Nâng texture mặt lên 4K gốc `4096×4096`, xóa khối "mũ nồi đen" thành vòm tóc tròn (`lam v7`) | `reference_only` |
| [v0025_lam-v8-watertight-side-back-shirt.md](../prompts/v0025_lam-v8-watertight-side-back-shirt.md) | `2026-12-11` | `antigravity`, `feat/custom-npc` | Khép kín lỗ nách, xóa dải xám phẳng sau lưng & nắn thẳng 2 mạn áo (**`lam v8`**) | **Chốt giao** (`d2007cc`) |
| `v0026_commit-custom-npc-artifacts` | `2026-12-17` | `feat/custom-npc` | Tách & commit sạch mã nguồn/artifact của riêng nhánh `feat/custom-npc` | PASS (`e4f954e`, `2bcc095`) |
| `v0027_commit-prompt-logs-and-existing-npc-guide` | `2026-12-17` | `feat/custom-npc` | Commit đủ 27/27 prompt log + tài liệu phương pháp giải pháp NPC có sẵn | PASS (`b731c27`, `498dd00`) |
| `v0028_upload-heavy-npc-assets-and-cleanup` | `2026-12-17` | `feat/custom-npc` | Upload 2 bộ asset nặng lên 2 repo HF `private=True`, dọn `683` file (`-773 MB`) | PASS (`eee2aa8`) |
| `v0029_cleanup-render3d-and-commit-media-rules` | `2026-12-17` | `feat/custom-npc` | Xác minh `thuan/v7` trùng `antigravity`, giữ `benchmark/thuan_v7/` & `render-evaluator.md` | PASS (`cf4842f`) |
| [NOTE_QUESTIONS.md](../NOTE_QUESTIONS.md) | `2026-12-23 → 24` | `antigravity` | Ghi chú Q&A vấn đáp Chương 3, lý thuyết NPC, `YOLO26/YuNet/OSNet`, `ASR/NLU/Dialogue/TTS`, `RL vs Dialogue Policy` | ACTIVE (`Q1..Q7`, 11 bẫy) |

---

## 4. Phương pháp Human-in-the-Loop & Hệ thống Rule Huy đã xây dựng

Điểm nổi bật trong cách Huy làm việc với AI Agent xuyên suốt đồ án là **chuyển từ "prompt đơn lẻ" sang "quản trị hệ thống có luật, có phiên bản và có kiểm duyệt chéo"**:

1. **Tiến hóa hệ thống Rule quản trị Agent (4 phiên bản):**
   - `feat/custom-npc/RULES.md` (`03/12`): Khởi tạo lưu `raw_prompt.md`, `reports/`, `error/` theo mã `0001..0005`.
   - `huy/RULE.md` (`05/12`): Chuẩn hóa thành 1 file log tuần tự `v0006..v0029`, bắt buộc đồng bộ Windows ↔ Mac mini và kiểm tra link Markdown hỏng.
   - [render-evaluator.md](../../rules/render-evaluator.md) (`06–07/12`, v1 → v2.0): Ngăn Agent tự nới ngưỡng metric, bắt buộc nhìn trực tiếp video + lưới đa khoảng cách `1–5 m` so với ảnh người thật.
   - [note-question/SKILL.md](../../rules/note-question/SKILL.md) (`23/12`): Biến thắc mắc ôn thi thành Q&A chống wall-of-text, bắt buộc gắn link mã nguồn `#L...` và mục bẫy dễ nhầm.
2. **Mô hình Đa Agent Tách vai (Separation of Duties):**
   - **Builder Agent (`65684909`)** chuyên chạy script dựng hình/rigging trên Mac mini; **QA Evaluator Agent (`6b279fdf`)** đứng độc lập kiểm lỗi trên ảnh/video để bác bỏ "PASS ảo"; **Benchmark Agent (`f004ce2e`)** đo Sim-to-Real theo chuẩn nhóm.
3. **Kỹ thuật Cô lập & Khóa Mốc (`Scope Isolation` + `Anchor Lock`):**
   - Toàn bộ script cải tiến cho **Thuận (`v2..v7`)** và **Lâm (`v1..v8`)** đều chạy **wrapper riêng, idempotent từ `backup_v1/`, 0 sửa file dùng chung** (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`).
   - Từ `lam v3 → v8`, mỗi vòng sửa đều khóa cứng 100% các bộ phận đã đạt ở phiên bản trước (*Anchor Lock*) và sửa phẫu thuật đúng vùng Huy khoanh trên ảnh → hội tụ nhanh chỉ trong 1 ngày (`10–11/12`).

---

## 5. Toàn bộ 19 Git Commits của `notworLe` trong dự án

| Ngày | Mã Commit | Nhánh | Mô tả Commit |
| :--- | :---: | :--- | :--- |
| `2026-11-11` | `6ecdbc4` | `feat/fine-tuning` | `docs(vision): complete phase 1 codebase audit and onboard vision module` |
| `2026-11-11` | `85d7ce4` | `feat/fine-tuning` | `fix(asr): update gitignore for notebook runs and allow flexible data path in train script` |
| `2026-11-11` | `f8fe36b` | `feat/fine-tuning` | `Merge branch 'quang-manh'` |
| `2026-11-12` | `c438c82` | `feat/fine-tuning` | `feat(asr): add comprehensive evaluation benchmark and report for epoch 1` |
| `2026-11-18` | `9749805` | `feat/custom-npc` | `feat(sim_vision): attach flat 2D face plates to NPC front/back torso` |
| `2026-12-02` | `b339f28` | `feat/data` | `feat(data): add unified metadata.json and Hugging Face dataset exporter` |
| `2026-12-02` | `5347f4d` | `feat/custom-npc` | `feat(sim_vision): integrate normalized VALID avatars into hospital NPCs` |
| `2026-12-02` | `6dd3c3c` | `feat/custom-npc` | `fix(sim_vision): support VALID torso bone names in NpcFace` |
| `2026-12-02` | `866d585` | `feat/custom-npc` | `feat(sim_vision): add 3 real-human HSRD-100 visitor NPCs to hospital scene` |
| `2026-12-03` | `3583f21` | `feat/custom-npc` | `docs(custom-npc): organize face-plate logs under dan-face-ao` |
| `2026-12-08` | `93703c0` | `antigravity` / `main` | `docs(render-3d): add thuan v7 artifacts, metrics, Real-vs-Sim grids, and export/import docs` |
| `2026-12-12` | `b699df2` | `antigravity` / `main` | `docs(render-3d): add lam v8 artifacts, Real-vs-Sim grids, back-walk check, and v1-v8 logs` |
| `2026-12-12` | `d2007cc` | `antigravity` / `main` | `docs(render-3d): include lam v8 Godot corridor video (lam_3d_godot.mp4)` |
| `2026-12-17` | `e4f954e` | `feat/custom-npc` | `feat(sim_vision): rig HSRD-100 real-human NPCs with Rocketbox mocap and add benchmark scripts` |
| `2026-12-17` | `2bcc095` | `feat/custom-npc` | `docs(custom-npc): add NPC experiment summaries, survey reports, and AI-Human logs` |
| `2026-12-17` | `b731c27` | `feat/custom-npc` | `docs(use-exist-npc): add existing-NPC methodology, storage guide, and verification artifacts` |
| `2026-12-17` | `498dd00` | `feat/custom-npc` | `docs(ai-human-logs): commit remaining prompt logs 0004, v0006-v0025, and v0027` |
| `2026-12-17` | `eee2aa8` | `feat/custom-npc` | `chore(custom-npc): ignore heavy local NPC assets, record private HF mirrors, and add v0028 log` |
| `2026-12-17` | `cf4842f` | `feat/custom-npc` | `docs(ai-human-logs): add error/benchmark media, render-evaluator rule, and v0029 log` |
