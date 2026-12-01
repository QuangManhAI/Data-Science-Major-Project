# AUDIO_DATA_STATE_SUMMARY.md — Hiện trạng Dữ liệu Âm thanh & Kiểm toán Nhãn trên `feat/data`

- **Motivation/Background**: Công việc đã chuyển sang nhánh dữ liệu chuẩn `feat/data` (`ebb8e1c` + tái cấu trúc Medallion `D-080`), nơi toàn bộ tệp thu âm và manifest được quản lý tập trung dưới kiến trúc **Domain-First Medallion** (`data/audio/{bronze,silver,gold,quarantine,artifacts}/`), `1,832` tệp cục bộ cũ ngoài Git đã được nén sang [data/external/README.md](../data/external/README.md), và `37` báo cáo lịch sử đã được gom về [docs/data_reports/audio_history/README.md](data_reports/audio_history/README.md). Bất kỳ agent nào thực thi Giai đoạn III làm sạch dữ liệu hoặc fine-tuning ASR đều cần bản đồ chính xác tài nguyên hiện hành, các lô chưa giải mã và toàn bộ lỗi audio–nhãn đã kiểm chứng.
- **Purpose**: Cung cấp báo cáo hiện trạng chuẩn xác nhất cho nhánh `feat/data` sau tái cấu trúc `D-080`, liệt kê số lượng tệp từng tầng Medallion, trạng thái các manifest tầng Silver/Gold/Quarantine, 179 tệp chưa chuyển WAV và 6 nhóm lỗi nội dung/nhãn đang chặn fine-tuning ASR.
- **Overview Pipeline**: Tổng hợp kết quả kiểm toán 1.553 bản ghi thô bằng PyAV + GPU `PhoASR-whisper-small`, đối chiếu với `origin/feat/fine-tuning` (`c438c82`), rà soát manifest sau tái cấu trúc `D-080` và kiểm định toàn vẹn bằng [validate_dataset.py](../src/data/stt/validate_dataset.py).
- **Detailed Plan**: §1 Hiện trạng nhánh & Tài sản vật lý sau `D-080`; §2 Bảng kiểm kê 26 thư mục gốc & Khoảng trống tiền xử lý; §3 Hiện trạng Manifest & Công cụ STT (`data/audio/{silver,gold,quarantine}` & `src/data/stt/`); §4 Sáu nhóm lỗi Audio–Nhãn đang chặn Fine-Tuning; §5 Lộ trình ưu tiên cho Giai đoạn III.
- **References**: [MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../agents/rules/NAMING_CONVENTION.md), [data/README.md](../data/README.md), [data/audio/README.md](../data/audio/README.md), [audio_history/README.md](data_reports/audio_history/README.md), [GITHUB_DATA_BRANCH_REPORT.md](data_reports/audio_history/GITHUB_DATA_BRANCH_REPORT.md), [LE_HA_U50_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_U50_IMPORT_REPORT.md), [REPORT_DATA_20261101.md](data_reports/audio_history/REPORT_DATA_20261101.md), [audio_inventory.csv](../data/audio/silver/manifests/audio_inventory.csv), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [SCRIPT_MAPPING_AUDIT.md](data_reports/audio_history/SCRIPT_MAPPING_AUDIT.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [02_DATA_UNDERSTANDING.md](progress/audio_data_mining/02_DATA_UNDERSTANDING.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [validate_dataset.py](../src/data/stt/validate_dataset.py).
- **Created**: 2026-11-30T22:07:00+07:00
- **Last Updated**: 2026-12-01T08:42:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Hiện trạng Nhánh & Tài sản Vật lý sau Tái cấu trúc `D-080`](#1-hiện-trạng-nhánh--tài-sản-vật-lý-sau-tái-cấu-trúc-d-080)
- [2. Bảng Kiểm kê 26 Thư mục Thu thập & Khoảng trống Xử lý](#2-bảng-kiểm-kê-26-thư-mục-thu-thập--khoảng-trống-xử-lý)
- [3. Hiện trạng Manifest & Công cụ `src/data/stt/`](#3-hiện-trạng-manifest--công-cụ-srcdatastt)
- [4. Sáu Nhóm Lỗi Audio–Nhãn Đang Chặn Fine-Tuning](#4-sáu-nhóm-lỗi-audionhãn-đang-chặn-fine-tuning)
- [5. Kế hoạch Hành động Ưu tiên cho Giai đoạn III](#5-kế-hoạch-hành-động-ưu-tiên-cho-giai-đoạn-iii)

---

## 1. Hiện trạng Nhánh & Tài sản Vật lý sau Tái cấu trúc `D-080`

- **Nhánh Git hiện hành:** `feat/data` (gốc dữ liệu từ commit `ebb8e1c`, kết hợp không gian khai phá `audio_data_mining` tại `8326ae9` và tái cấu trúc Medallion `D-080`).
- **Trạng thái Git LFS:** **100% tệp nhị phân âm thanh đã tải cục bộ đầy đủ** (`0` pointer stub trong [data/audio/bronze/](../data/audio/bronze/README.md) và [data/audio/silver/](../data/audio/silver/README.md)).
- **Dọn dẹp tệp thừa & sao lưu:** `1,832` tệp cục bộ cũ không theo dõi đã được nén gọn vào [data/external/](../data/external/README.md) (`legacy_local_backup_20261130/legacy_local_files_20261130.zip`, bị `.gitignore` bỏ qua); thư mục sao lưu trước Git `data/raw/_backup_f30_reimport_2026-10-30/` (`289` tệp) và `28` CSV `.pre_*_backup`/`.backup` thừa đã được gỡ bỏ sạch; `37` báo cáo lịch sử đã quy hoạch về [docs/data_reports/audio_history/](data_reports/audio_history/README.md).

### 1.1 Phân bổ Tài sản Trên Đĩa theo Tầng Medallion (`data/audio/`)

| Tầng & Đường dẫn | Thành phần | Số lượng sau `D-080` | Vai trò & Chính sách |
| :--- | :--- | :---: | :--- |
| [data/audio/bronze/real_voice/](../data/audio/bronze/real_voice/) | Ghi âm giọng người thật gốc (`24` thư mục hoạt động) | **1,466 âm thanh** + `17 metadata.json` (`1,483`) | Nguồn thô bất biến (gồm `179` tệp chưa giải mã WAV ở `B7, B8, M50, F50`). |
| [data/audio/bronze/synthetic_voice/giong_clone/](../data/audio/bronze/synthetic_voice/giong_clone/) | Giọng nhân bản (`Phương Uyên/Giọng clone`) | **7 âm thanh** | Chỉ dùng tăng cường `Train` nếu cần; **cấm** vào `Val`/`Test`. |
| [data/audio/bronze/archives/](../data/audio/bronze/archives/) | Kho `.zip` gốc theo cây `Lê Hà/<nhóm tuổi>/` | **17 `.zip`** | Lưu trữ nguồn gốc (`F30_05.zip` đã tách sang `quarantine/`). |
| [data/audio/silver/wav/real_voice/](../data/audio/silver/wav/real_voice/) | WAV chuẩn hóa `16 kHz / mono / PCM-16` | **1,287 `.wav`** | Giọng thật đã giải mã; còn thiếu `179` WAV của `B7, B8, M50, F50`. |
| [data/audio/silver/wav/synthetic_voice/giong_clone/](../data/audio/silver/wav/synthetic_voice/giong_clone/) | WAV tổng hợp `16 kHz / mono / PCM-16` | **7 `.wav`** | Tương ứng `7` tệp giọng nhân bản ở Bronze. |
| [data/audio/silver/manifests/](../data/audio/silver/manifests/) | Manifest rà soát & bảng kiểm kê | **8 `.csv`** | Gồm `pending_review` (`90`), `pending_transcripts` (`80`), `unannotated` (`1,117`) và `5` bảng kiểm kê. |
| [data/audio/gold/](../data/audio/gold/README.md) | Kịch bản chuẩn & tập split chính thức | `annotations.{json,csv}` (`180`) + `3` split (`0` dòng) | Nguồn duy nhất cho huấn luyện sau khi hậu kiểm hoàn tất. |
| [data/audio/quarantine/](../data/audio/quarantine/README.md) | `withdrawn/F30_05/` (`72`), `duplicates/` (`20` `Nu_C`), `excluded/` (`1`) | **93 tệp** (`10` dòng excluded) | **Cách ly vĩnh viễn** — nghiêm cấm đưa vào train/val/test. |
| [data/audio/artifacts/](../data/audio/artifacts/README.md) | `evaluation/` (`10`), `triage/` (`3`), `tts_cache/` (`46` cục bộ) | **59 tệp** | Kết quả benchmark lịch sử, hàng đợi triage & cache TTS (ignored). |

### 1.2 Tài sản Chỉ Nằm Trên `origin/feat/fine-tuning` (`c438c82`)

Các tài nguyên sau chưa hợp nhất trực tiếp thành tệp huấn luyện trên `feat/data`:
- **`origin/feat/fine-tuning:configs/voice_scripts.json`** (**110 prompt** gồm `COMMON:10`, `K:15`, `A:30`, `B:30`, `T:25`, `N:25`, `G:20` — `19` intent): bản trích xuất chỉ đọc đã được lưu sẵn tại [voice_scripts_ref.json](progress/audio_data_mining/cache/voice_scripts_ref.json).
- **`origin/feat/fine-tuning:data/raw/minio_app_voice/`**: `7` người nói web app (`APP_*`; `296` clip dùng được + `13` clip test).
- **Các script huấn luyện ASR hiện đại:** `prepare_voice_dataset.py`, `build_dataset_v2.py`, `train_asr_finetune.py`, `eval_asr_comprehensive.py` và bảng dự đoán 1.726 câu Epoch-1.

---

## 2. Bảng Kiểm kê 26 Thư mục Thu thập & Khoảng trống Xử lý

Tổng tập thu thập ban đầu gồm **1.553 tệp âm thanh thô** (`1,856 giờ`) nay được phân bổ rõ giữa [bronze/real_voice/](../data/audio/bronze/real_voice/) (`1,466` âm thanh), [bronze/synthetic_voice/](../data/audio/bronze/synthetic_voice/) (`7`), [quarantine/withdrawn/](../data/audio/quarantine/withdrawn/) (`70` âm thanh `F30_05`) và [quarantine/duplicates/](../data/audio/quarantine/duplicates/) (`10` `Nu_C`):

| # | Nhóm thu (theo thư mục thu thập gốc) | Thô (`1,553`) | WAV Silver/Quarantine | Phân bổ Manifest | Bộ kịch bản đúng | Container gốc | Hiện trạng & Hành động |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| 1–3 | `Lê Hà/Nam 20/{A, A2, A3}` | 80 × 3 = **240** | **240** | `240` (`unannotated`) | `A` + `COMMON` | WebM/Opus (`.wav`) | Đã có WAV; `A3` nhiễu nặng (`SNR ~23 dB`). |
| 4 | `Lê Hà/Nam 20/A4` | **1** | **1** | `1` (`unannotated`) | `A` (`A_01_r`) | WebM/Opus (`.wav`) | Phiên thu dở (`1/80` câu), chỉ xếp `Train` nếu dùng. |
| 5 | `Lê Hà/Nam 30/M30` | **70** | **70** | `70` (`unannotated`) | `T` + `COMMON` | WebM/Opus (`.wav`) | Đã có WAV; `50` dòng `M30_T*` bị **trống `script_reference`**. |
| 6 | `Lê Hà/Nam 50/M50` *(mới `ebb8e1c`)* | **10** | **0** | **0** *(chưa vào manifest)* | `N` + `COMMON` | WebM/Opus (`.wav`) | **CHƯA CONVERT:** `M50_C01..05_r`, `M50_N01..05_r` (tuổi 50, Bắc / Quảng Ninh). |
| 7–10 | `Lê Hà/Nữ 20/{B, B1, B2, B3}` | 80 × 4 = **320** | **320** | `320` (`unannotated`) | `B` + `COMMON` | Opus (`B,B3`) / AAC (`B1,B2`) | Đã có WAV; `B2` giọng Bắc (Hải Phòng); `B3` thiếu `20` nhãn `C*`. |
| 11 | `Lê Hà/Nữ 20/B7` | **80** | **0** | **0** *(chưa vào manifest)* | `B` + `COMMON` | WebM/Opus (`.wav`) | **CHƯA CONVERT:** bản thô + `metadata.json` + `B7.zip` sẵn sàng. |
| 12 | `Lê Hà/Nữ 20/B8` | **79** | **0** | **0** *(chưa vào manifest)* | `B` + `COMMON` | WebM/Opus (`.wav`) | **CHƯA CONVERT:** thiếu `B_B_08_n.wav`; **`B_B_09_r.wav` đọc câu `B_08`**. |
| 13–16 | `Lê Hà/Nữ 30/{F30_01..F30_04}` | 70 × 4 = **280** | **280** | `280` (`unannotated`) | `T` + `COMMON` | WebM/Opus (`.wav`) | Đã có WAV; `200` dòng `T*` **trống**; `F30_04` bị **cắt cuối 81%**. |
| 17 | `Lê Hà/Nữ 30/F30_05` *(đã tách sang `quarantine/`)* | **70** | **0** | **0** *(cách ly)* | `T` + `COMMON` | WebM/Opus (`.wav`) | **RÚT QUYỀN (`withdrawn_subject`)**: nằm tại [quarantine/withdrawn/F30_05/](../data/audio/quarantine/withdrawn/F30_05/); **cấm xử lý/huấn luyện**. |
| 18 | `Lê Hà/Nữ 50/F50` *(mới `ebb8e1c`)* | **10** | **0** | **0** *(chưa vào manifest)* | `N` + `COMMON` | WebM/Opus (`.wav`) | **CHƯA CONVERT:** **`realAge: 62`** (Bắc / Quảng Ninh); `F50_C01_n`, `C02..05_r`, `N01..05_r`. |
| 19 | `Female 30` (`X_F30`) | **71** | **71** | `71` (`unannotated`) | `T` + `COMMON` | AAC/M4A | Gồm `F30_T08_n_wrong-order.m4a`; `51` `T*` **trống**; 31 ca ồn `<30 dB`. |
| 20 | `Male 30` (`X_M30`) | **25** | **25** | `25` (`unannotated`) | `T` (`T01..T25`) | AAC/M4A | Tên `Mơ Nướng.m4a`…`25.m4a`; `script_reference` **trống** dù khớp `T01..T25`. |
| 21 | `Hoàng Tuấn/Nam 20 tuổi` | **70** | **70** | `30 r` (`pending_review`) + `30 n` (`pending_transcripts`) + `10` (`Nam_C`) | `A` + `COMMON` | `.aac` (48 kHz) | Đã có trong `annotations.json`; 36 ca cắt cụt cuối; 1 gói ADTS cắt cụt ở mỗi tệp. |
| 22 | `Hoàng Tuấn/Nữ 20 tuổi` *(tách sang `quarantine/`)* | **10** | **10** | `10` (`quarantine/excluded`) | `COMMON` | `.m4a` (AAC) | **Trùng lặp MD5:** y hệt từng byte PCM với `Phương Uyên/Nữ 20 tuổi/B_C01..10_r`. |
| 23 | `Phương Uyên/Nữ 20 tuổi` | **160** | **160** | `50 r` + `50 n` + `60 (1)` (`unannotated`) | `A` (60) + `B` (100) | `.m4a` (AAC) | `B` trong benchmark; `A_*_(1)` là lượt thu riêng (68% cắt cuối); khả năng cao **cùng 1 người nói** (`F0 ~211 Hz`). |
| 24–25 | `Phương Uyên/Trẻ con/{Nam 10, Nữ 10}` | 25 + 25 = **50** | **50** | `50` (`unannotated` dạng `KID_*`) | **`K`** + `COMMON` | `.m4a` (AAC) | **NGHIÊM TRỌNG:** `A_01..15_r` thực chất đọc **Kịch bản `K`**, nhưng manifest gắn sai **30 dòng là `A`**. |
| 26 | `Phương Uyên/Giọng clone` *(tách `synthetic_voice/`)* | **7** | **7** | **0** *(synthetic pool)* | Tổng hợp | WAV + M4A | Giọng nhân bản (`Trường Giang`, `Trần Thành`); **chỉ augment Train, cấm Val/Test**. |
| **Tổng** | **26 thư mục nguồn (`1,466` thật hợp lệ)** | **1,553** | **1,304** (`1,287`+`7`+`10`) | `90 + 80 + 10 + 1,117 = 1,297` | — | — | Đạt **`1,466` clip giọng thật hợp lệ** sau khi convert `B7, B8, M50, F50` (`+179`) vào `silver/wav/real_voice/`. |

*(Lưu ý: [audio_inventory.csv](../data/audio/silver/manifests/audio_inventory.csv) là ảnh chụp trước `ebb8e1c` nên chưa ghi nhận `+20` tệp `M50`/`F50` và `2` gói `.zip` mới, sẽ được làm mới cuối Giai đoạn III.)*

---

## 3. Hiện trạng Manifest & Công cụ `src/data/stt/`

Toàn bộ manifest và dữ liệu đã tách khỏi `src/data/stt/` sang `data/audio/`:

- **Các bảng kiểm kê tầng Silver (`data/audio/silver/manifests/`):**
  - [stt_dataset_manifest.csv](../data/audio/silver/manifests/stt_dataset_manifest.csv): **1,304 dòng** khớp `1,304` WAV chuyển đổi đợt trước (chưa có `B7`, `B8`, `M50`, `F50`).
  - [download_manifest.csv](../data/audio/silver/manifests/download_manifest.csv): **1,867 dòng** ghi nguồn Drive/cục bộ, MD5 và thời lượng (trước `M50`/`F50` — xem [LE_HA_U50_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_U50_IMPORT_REPORT.md)).
  - [proposed_finetune_splits.csv](../data/audio/silver/manifests/proposed_finetune_splits.csv): **180 dòng** đề xuất chia tập ban đầu.
- **Các tập rà soát & split (`gold/`, `silver/manifests/`, `quarantine/excluded/`):**
  - [train/metadata.csv](../data/audio/gold/splits/train/metadata.csv), [validation/metadata.csv](../data/audio/gold/splits/validation/metadata.csv), [test/metadata.csv](../data/audio/gold/splits/test/metadata.csv): **0 dòng** — cố ý giữ trống cho tới khi hậu kiểm con người hoàn tất.
  - [pending_review/metadata.csv](../data/audio/silver/manifests/pending_review/metadata.csv): **90 dòng** (`_r` + `Nam_C`, `verification_status=pending_review`).
  - [pending_transcripts/metadata.csv](../data/audio/silver/manifests/pending_transcripts/metadata.csv): **80 dòng** (lượt nói tự nhiên `_n` của `A`/`B`, `transcript_status=pending_transcription`).
  - [excluded/metadata.csv](../data/audio/quarantine/excluded/metadata.csv): **10 dòng** (`Nu_C01..10`, lý do `excluded_duplicate` của `B_C01..10_r`).
  - [unannotated/metadata.csv](../data/audio/silver/manifests/unannotated/metadata.csv): **1,117 dòng** (`Female 30`, `Male 30`, `Trẻ con`, `A`, `A2–A4`, `B`, `B1–B3`, `M30`, `F30_01–04`, `PU (1)`), **đều đang `pending_transcription`**. Nhóm `B7, B8, M50, F50` (`179` tệp) chưa có trong CSV này.
- **Công cụ mã nguồn thuần Python (`src/data/stt/`):**
  - [validate_dataset.py](../src/data/stt/validate_dataset.py): Bộ kiểm định chỉ đọc kiểm tra đường dẫn, chuẩn `16 kHz mono WAV`, độ duy nhất MD5 liên tập và điều kiện duyệt. **Kết quả chạy hiện tại trên Windows sau `D-080`:** **PASS (`0 errors`, `1 warning` do 3 tập Gold đang trống)** với **`1,297/1,297` đường dẫn âm thanh hợp lệ** (toàn bộ `25` đường dẫn `Male 30` đã chuẩn hóa NFC thành công).
  - [review_tool.py](../src/data/stt/review_tool.py): Công cụ CLI rà soát nhãn (`--set r/n/u`). Trên Windows / làm việc nhóm, dùng quy trình HTML SPA tại [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md).

---

## 4. Sáu Nhóm Lỗi Audio–Nhãn Đang Chặn Fine-Tuning

Kết hợp kiểm toán toàn bộ `1,553` bản ghi trong [02_DATA_UNDERSTANDING.md](progress/audio_data_mining/02_DATA_UNDERSTANDING.md) và đối chiếu suy luận `PhoASR-whisper-small` trên GPU `RTX 4060` cho thấy **6 nhóm lỗi nội dung/tín hiệu còn tồn đọng**:

1. **Sai & Trống `script_reference` trong [unannotated/metadata.csv](../data/audio/silver/manifests/unannotated/metadata.csv) (`376` dòng):**
   - `30` dòng `Phương Uyên/Trẻ con` (`KID_M10/F10_A_01..15_r`) bị gắn nhầm kịch bản người lớn **`A`** thay vì kịch bản trẻ em **`K01..K15`** (`WER` giảm từ `66–73%` xuống `12,5–20,2%` khi sửa đúng).
   - `301` dòng tuổi 30 mã `T01..T25` (`Female 30`, `M30`, `F30_01..04`) và **`25` tệp `Male 30` (`Mơ Nướng 1..25` khớp đúng `T01..T25`)** đang trống `script_reference`.
   - `20` dòng `Lê Hà/Nữ 20/B3` (`C01..C10`) bị trống `script_reference`, cộng `179` tệp `B7, B8, M50, F50` chưa đưa vào manifest.
2. **Độ lệch diễn đạt ở chế độ tự nhiên (`_n`):** Ở chế độ nói tự nhiên (`681` câu hợp lệ), người nói chèn từ đệm và biến thể nên `mean WER = 19,97%`, `25,4%` (`173` tệp) lệch `>= 30%`; tổng cộng **`445` ca hợp lệ (`256 _n + 179 _r + 10 _u`) có `word_sim < 0,85`** cần nghe rà soát nguyên văn.
3. **Đọc nhầm / Đổi trật tự câu (`_r` / `_n`):** `Lê Hà/Nữ 20/B8/B_B_09_r.wav` thực chất đọc câu **`B_08`**; `Female 30/F30_T08_n_wrong-order.m4a` bị đảo trật tự mệnh đề.
4. **Cắt cụt biên câu (`~18%` số clip):** `266` ca (`18,1%`) có khoảng lặng đầu `< 0,1 s` và `257` ca (`17,5%`) có khoảng lặng cuối `< 0,1 s`, tập trung ở `LH_F30_04` (`81,4%` cắt cuối), `LH_F50` (`70,0%`), `PU_F20_A` (`67,5%`), `HT_M20` (`51,4%`) và `LH_B3` (`87,5%` cắt đầu).
5. **Nhiễu nền `< 30 dB`, mất dải cao & chênh âm lượng:** `139` tệp (`9,5%`) có SNR `< 30 dB` (như `LH_A3` ~23 dB), `210` tệp (`14,3%`) suy hao băng thông `< 7 kHz`, biên độ trải rộng `43,56 dB` (`Skew = -0,946`) và `8` tệp `LH_B1` có clipping `> 0,1%`.
6. **Chính tả chữ số & Rò rỉ nhân khẩu học:** `76` câu chứa chữ số (`304`, `205`, `112`), `PU_F20_A` & `PU_F20_B` trùng cao độ `F0` (`210–213 Hz`, nghi cùng một người nói), và `LH_F50` ghi `realAge = 62` trong `metadata.json`. *(Lưu ý: `25` đường dẫn NFD `Male 30` và phân tách `F30_05`/`Nu_C`/`Giọng clone` đã được khắc phục ở tầng cấu trúc trong `D-080`.)*

---

## 5. Kế hoạch Hành động Ưu tiên cho Giai đoạn III

Thực hiện tuần tự theo đặc tả 7 lớp `C1`–`C7` trong [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md):

1. **Giải mã `179` tệp mới (`B7`, `B8`, `M50`, `F50`) bằng PyAV:** Xuất `16 kHz / Mono / PCM-16` WAV vào [data/audio/silver/wav/real_voice/](../data/audio/silver/wav/real_voice/) (tuyệt đối không giải mã `F30_05` trong `quarantine/`).
2. **Xử lý biên & chuẩn hóa âm lượng có trần (`C3`–`C4`):** Cắt im lặng dư thừa chừa đệm Collar VAD `0,25 s`, gắn cờ 3 cấp cho `523` ca cắt sát biên, chuẩn hóa RMS `-23 dBFS` kèm trần khuếch đại `+20 dB` với mẫu ồn `< 35 dB SNR` và dither `-65 dBFS` cho cụm AGC tuyệt đối.
3. **Vá sạch `376` nhãn xác định + hợp nhất danh tính (`C5`–`C6`):** Khôi phục `KID -> K`, `T01..T25`, `Mơ Nướng -> T01..T25`, `B3 C*`, dịch `B8/B_09_r -> B_08`, gộp `SPK_PU_F20`, chuẩn hóa song song chính tả chữ số.
4. **Rà soát HTML cho `445` ca lệch (`word_sim < 0,85`) & toàn bộ `Val`/`Test` ([ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md)):** Áp dụng quyết định `keep` / `edit` / `drop` theo người nghe thực tế.
5. **Chia tập chống rò rỉ (`C7`) & Cổng kiểm định [validate_dataset.py](../src/data/stt/validate_dataset.py):** Đẩy dữ liệu đã xác nhận vào [data/audio/gold/splits/](../data/audio/gold/README.md) bảo toàn nhóm thiểu số (`Bắc`, `Trẻ em`, `50+/62`, `Nam 30`), làm mới [audio_inventory.csv](../data/audio/silver/manifests/audio_inventory.csv) và xác nhận `0 errors` trước khi fine-tune.
