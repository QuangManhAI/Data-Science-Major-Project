# AUDIO_DATA_STATE_SUMMARY.md — Hiện trạng Dữ liệu Âm thanh & Kiểm toán Nhãn trên `feat/data`

- **Motivation/Background**: Công việc đã chuyển sang nhánh dữ liệu chuẩn `feat/data` (`ebb8e1c` + tái cấu trúc Medallion `D-080`), nơi toàn bộ tệp thu âm và manifest được quản lý tập trung dưới kiến trúc **Domain-First Medallion** (`data/audio/{bronze,silver,gold,quarantine,artifacts}/`), `1,832` tệp cục bộ cũ ngoài Git đã được nén sang [data/external/README.md](../data/external/README.md), và `37` báo cáo lịch sử đã được gom về [docs/data_reports/audio_history/README.md](data_reports/audio_history/README.md). Bất kỳ agent nào thực thi Giai đoạn III làm sạch dữ liệu hoặc fine-tuning ASR đều cần bản đồ chính xác tài nguyên hiện hành, các lô chưa giải mã và toàn bộ lỗi audio–nhãn đã kiểm chứng.
- **Purpose**: Cung cấp báo cáo hiện trạng chuẩn xác nhất cho nhánh `feat/data` sau tái cấu trúc `D-080`, liệt kê số lượng tệp từng tầng Medallion, trạng thái các manifest tầng Silver/Gold/Quarantine, 179 tệp chưa chuyển WAV và 6 nhóm lỗi nội dung/nhãn đang chặn fine-tuning ASR.
- **Overview Pipeline**: Tổng hợp kết quả kiểm toán 1.553 bản ghi thô bằng PyAV + GPU `PhoASR-whisper-small`, đối chiếu với `origin/feat/fine-tuning` (`c438c82`), rà soát manifest sau tái cấu trúc `D-080` và kiểm định toàn vẹn bằng [validate_dataset.py](../src/data/stt/validate_dataset.py).
- **Detailed Plan**: §1 Hiện trạng nhánh & Tài sản vật lý sau `D-080`; §2 Bảng kiểm kê 26 thư mục gốc & Khoảng trống tiền xử lý; §3 Hiện trạng Manifest & Công cụ STT (`data/audio/{silver,gold,quarantine}` & `src/data/stt/`); §4 Sáu nhóm lỗi Audio–Nhãn đang chặn Fine-Tuning; §5 Lộ trình ưu tiên cho Giai đoạn III.
- **References**: [MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../agents/rules/NAMING_CONVENTION.md), [data/README.md](../data/README.md), [data/audio/README.md](../data/audio/README.md), [audio_history/README.md](data_reports/audio_history/README.md), [GITHUB_DATA_BRANCH_REPORT.md](data_reports/audio_history/GITHUB_DATA_BRANCH_REPORT.md), [LE_HA_U50_IMPORT_REPORT.md](data_reports/audio_history/LE_HA_U50_IMPORT_REPORT.md), [REPORT_DATA_20261101.md](data_reports/audio_history/REPORT_DATA_20261101.md), [silver_master_manifest.csv](../data/audio/silver/manifests/silver_master_manifest.csv), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [SCRIPT_MAPPING_AUDIT.md](data_reports/audio_history/SCRIPT_MAPPING_AUDIT.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [02_DATA_UNDERSTANDING.md](progress/audio_data_mining/02_DATA_UNDERSTANDING.md), [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [03_DATA_PREPARATION.md](progress/audio_data_mining/03_DATA_PREPARATION.md), [validate_dataset.py](../src/data/stt/validate_dataset.py), [build_silver_dataset.py](../src/data/stt/build_silver_dataset.py).
- **Created**: 2026-11-30T22:07:00+07:00
- **Last Updated**: 2026-12-01T09:35:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Hiện trạng Nhánh & Tài sản Vật lý sau Tái cấu trúc `D-080`](#1-hiện-trạng-nhánh--tài-sản-vật-lý-sau-tái-cấu-trúc-d-080)
- [2. Bảng Kiểm kê 26 Thư mục Thu thập & Khoảng trống Xử lý](#2-bảng-kiểm-kê-26-thư-mục-thu-thập--khoảng-trống-xử-lý)
- [3. Hiện trạng Manifest & Công cụ `src/data/stt/`](#3-hiện-trạng-manifest--công-cụ-srcdatastt)
- [4. Những Lỗi Đã Sửa vs. Phần Nhãn Còn Chờ Thẩm định (`C6.3`–`C7`)](#4-những-lỗi-đã-sửa-vs-phần-nhãn-còn-chờ-thẩm-định-c63c7)
- [5. Kế hoạch Hành động Tiếp theo (Lên Tầng Gold & Fine-Tuning)](#5-kế-hoạch-hành-động-tiếp-theo-lên-tầng-gold--fine-tuning)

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
| [data/audio/silver/wav/real_voice/](../data/audio/silver/wav/real_voice/) | WAV chuẩn hóa `16 kHz / mono / PCM-16` qua **5 bước DSP** | **1,466 `.wav`** (`24` thư mục ASCII) | Đã nạp đủ `179` tệp `B7, B8, M50, F50`, đặt tên ASCII không dấu (`D-081`). |
| [data/audio/silver/wav/synthetic_voice/giong_clone/](../data/audio/silver/wav/synthetic_voice/giong_clone/) | WAV tổng hợp `16 kHz / mono / PCM-16` qua 5 bước DSP | **7 `.wav`** (`Giong_Clone__*`) | Tương ứng `7` tệp giọng nhân bản ở Bronze (Train-only). |
| [data/audio/silver/manifests/](../data/audio/silver/manifests/) | Manifest hợp nhất tầng Silver | **2 `.csv`** (`1,466` + `7`) | [silver_master_manifest.csv](../data/audio/silver/manifests/silver_master_manifest.csv) và [silver_synthetic_manifest.csv](../data/audio/silver/manifests/silver_synthetic_manifest.csv) (manifest cũ đã chuyển sang `artifacts/legacy_manifests/`). |
| [data/audio/gold/](../data/audio/gold/README.md) | Kịch bản chuẩn & tập split chính thức | `annotations.{json,csv}` (`180`) + `3` split (`0` dòng) | Nguồn duy nhất cho huấn luyện sau khi hậu kiểm hoàn tất. |
| [data/audio/quarantine/](../data/audio/quarantine/README.md) | `withdrawn/F30_05/` (`72`), `duplicates/` (`20` `Nu_C`), `excluded/` (`1`) | **93 tệp** (`10` dòng excluded) | **Cách ly vĩnh viễn** — nghiêm cấm đưa vào train/val/test. |
| [data/audio/artifacts/](../data/audio/artifacts/README.md) | `evaluation/` (`10`), `triage/` (`4`), `legacy_manifests/` (`8`), `tts_cache/` (`46` cục bộ) | Lịch sử & bộ test | Bao gồm bộ 20 mẫu test Gemini ([gemini_relabel_benchmark_20.csv](../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)). |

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

*(Lưu ý: Bảng [audio_inventory.csv](../data/audio/artifacts/legacy_manifests/audio_inventory.csv) cùng các manifest cũ trước `D-081` đã được lưu trữ trong `data/audio/artifacts/legacy_manifests/`; manifest hiện hành là [silver_master_manifest.csv](../data/audio/silver/manifests/silver_master_manifest.csv).)*

---

## 3. Hiện trạng Manifest & Công cụ `src/data/stt/`

Sau tái cấu trúc `D-080` và làm sạch tín hiệu `D-081`, toàn bộ manifest tầng Silver đã được hợp nhất:

- **Bộ kịch bản chuẩn đầy đủ ([configs/voice_scripts.json](../configs/voice_scripts.json)):** `110` prompt (`COMMON:10`, `K:15`, `A:30`, `B:30`, `T:25`, `N:25`, `G:20`) với `19` intents đã được đưa chính thức lên `configs/`.
- **Các tập rà soát & split hiện hành (`gold/`, `silver/manifests/`, `quarantine/excluded/`):**
  - [train/metadata.csv](../data/audio/gold/splits/train/metadata.csv), [validation/metadata.csv](../data/audio/gold/splits/validation/metadata.csv), [test/metadata.csv](../data/audio/gold/splits/test/metadata.csv): **0 dòng** — cố ý giữ trống cho tới khi thẩm định nhãn (`human_verified=1`) hoàn tất.
  - [silver_master_manifest.csv](../data/audio/silver/manifests/silver_master_manifest.csv): **`1,466` dòng giọng thật** (đã có đủ `B7`, `B8`, `M50`, `F50`, tên tệp ASCII không dấu, `0` dòng trống `script_reference`, kèm chỉ số DSP trước/sau, `transcript_spoken_draft`, `phoasr_prediction`, `qa_flags`, `auto_triage` gồm `980 likely_clean`, `484 needs_relabel`, `2 suspect_corrupt`).
  - [silver_synthetic_manifest.csv](../data/audio/silver/manifests/silver_synthetic_manifest.csv): **`7` dòng** `Giong_Clone__*` (dành riêng cho tăng cường `Train`).
  - [excluded/metadata.csv](../data/audio/quarantine/excluded/metadata.csv): **`10` dòng** (`Nu_C01..10`, lý do `excluded_duplicate` của `B_C01..10_r`).
  - *Các CSV phân mảnh cũ* (`pending_review`, `pending_transcripts`, `unannotated`, `download_manifest`, `stt_dataset_manifest`, `proposed_finetune_splits`, `audio_inventory`) đã được lưu trữ ở [artifacts/legacy_manifests/](../data/audio/artifacts/legacy_manifests/).
- **Công cụ mã nguồn thuần Python (`src/data/stt/`):**
  - [build_silver_dataset.py](../src/data/stt/build_silver_dataset.py): Tái tạo tầng Silver 5 bước DSP, đặt tên ASCII, vá nhãn xác định, suy luận `PhoASR` hậu DSP và tạo bộ test 20 mẫu Gemini.
  - [validate_dataset.py](../src/data/stt/validate_dataset.py): Bộ kiểm định chỉ đọc. **Kết quả sau `D-081`:** **PASS (`0 errors`, `1 warning` do 3 tập Gold đang trống)** với **`1,483/1,483` đường dẫn hợp lệ (`1,466` Silver thật + `7` tổng hợp + `10` Quarantine)**, `100%` ASCII ở Silver/Gold và `0` dòng trống `script_reference`.
  - [review_tool.py](../src/data/stt/review_tool.py): Công cụ CLI đa nền tảng duyệt trực tiếp `silver_master_manifest.csv` (`--set s`). Quy trình HTML SPA nếu cần duyệt tay xem [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md).

---

## 4. Những Lỗi Đã Sửa vs. Phần Nhãn Còn Chờ Thẩm định (`C6.3`–`C7`)

1. **Đã xử lý triệt để ở `D-081` (Signal & Deterministic Manifest):**
   - `179` tệp `B7, B8, M50, F50` đã được giải mã vào Silver; `70` gói ADTS lỗi ở `Hoang_Tuan_Nam_20` được cứu nguyên vẹn; `0` tệp clipping (`peak <= -1,00 dBFS`); độ lệch chuẩn âm lượng `speech_rms_dbfs` giảm `10×` (`8,07 -> 0,81 dB`); `102` ca nền AGC `-120 dBFS` đã dither `-65 dBFS`; `210` ca cắt đầu & `182` ca cắt cuối `< 0,10 s` đã được đệm `0,20 s` room-tone.
   - Đã vá sạch `376` nhãn trống/sai (`30 KID -> K`, `301 T*`, `25 Mơ Nướng -> T01..T25`, `20 B3 C*`, `Le_Ha_Nu_20_B8__B08_r_take2`, `Khac_Nu_30_F30__T08_n_take2`) và gộp `physical_speaker_id = Phuong_Uyen_Nu_20` cho `PU_F20_A/B`.
2. **Phần nhãn còn chờ thẩm định trước khi đưa vào Gold (`484 needs_relabel` + `2 suspect_corrupt`):**
   - Lời nói tự nhiên (`_n`) thêm từ đệm/biến thể, ca ồn nặng (`LH_A3`), ca cắt sát biên bị mất chữ thực tế, và đồng bộ cách đọc chữ số (`304`, `205`, `112`, `410`) cần điền chuẩn `transcript_final` và xác nhận `human_verified=1` (thử nghiệm benchmark Gemini trên [gemini_relabel_benchmark_20.csv](../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv) hoặc duyệt thủ công).

---

## 5. Kế hoạch Hành động Tiếp theo (Lên Tầng Gold & Fine-Tuning)

Thực hiện theo đặc tả Giai đoạn III còn lại (`C6.3`–`C7`) trong [03_DATA_CLEANING_PLAN.md](progress/audio_data_mining/03_DATA_CLEANING_PLAN.md) và [03_DATA_PREPARATION.md](progress/audio_data_mining/03_DATA_PREPARATION.md):

1. **Thử nghiệm Gemini gán nhãn tự động trên 20 mẫu khó ([gemini_relabel_benchmark_20.csv](../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)):** Dùng Gemini Hydrogen làm baseline, so sánh với Neon và Carbon; nếu độ chính xác đạt yêu cầu thì nhân rộng điền `transcript_final` cho nhóm `needs_relabel`, nếu chưa đạt thì chuyển sang rà soát thủ công theo [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md).
2. **Phân loại các ca `suspect_corrupt` / cắt mất âm tiết:** Chuyển các mẫu không thể phục hồi (`drop`) sang `data/audio/quarantine/`, còn mẫu nghe rõ `>= 3` từ bị thiếu biên chỉ cho phép vào `Train` (cấm `Val`/`Test`).
3. **Nâng cấp lên tầng Gold (`C7`) & Cổng kiểm định:** Nâng cấp `annotations.{json,csv}` theo full 110 câu từ [configs/voice_scripts.json](../configs/voice_scripts.json), chia tập `train` / `validation` / `test` tách biệt `physical_speaker_id` lẫn `heldout_text` (`test_newtext`) bảo toàn nhóm thiểu số (`Bắc`, `Trẻ em`, `50+/62`, `Khac_Nam_30`), và xác nhận [validate_dataset.py](../src/data/stt/validate_dataset.py) đạt **`0 errors` và `0 warnings`** trước khi fine-tune `PhoASR-whisper-small`.
