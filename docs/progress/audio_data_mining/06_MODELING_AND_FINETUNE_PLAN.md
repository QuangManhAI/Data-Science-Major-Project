# 06_MODELING_AND_FINETUNE_PLAN.md — Kiến trúc Chia Gold Chống Rò rỉ, Baseline `PhoASR-whisper-small` & Kế hoạch Fine-Tune LoRA + Optuna trên Google Colab

- **Motivation/Background**: Toàn bộ `1,466` tệp âm thanh giọng thật tầng Silver đã hoàn tất cả hai khâu: xử lý tín hiệu 5 bước DSP (`D-081`) và chuẩn hóa 100% nhãn `transcript_final` (`95` con người kiểm định + `671` Gemini `+1.0s` pad + `700` đồng thuận `WER=0`, `D-084`). Trước khi tinh chỉnh mô hình nhận dạng giọng nói cho robot lễ tân bệnh viện trên Google Colab GPU, cần chốt: (1) kiến trúc chia tập `Train / Validation / Test` **tách tuyệt đối theo người nói** (`physical_speaker_id`) để không bị rò rỉ dữ liệu, (2) **điểm chuẩn Baseline thực tế** trước và sau làm sạch, và (3) **quy trình Fine-tune LoRA + Optuna HPO + Early Stopping** đồng bộ qua Google Drive.
- **Purpose**: Tổng hợp đối chiếu trực quan **Trước vs. Sau Làm sạch** (3 biểu đồ), công bố bộ chia **Gold `946 / 255 / 265`** không rò rỉ người nói, ghi nhận **Baseline Zero-Shot `PhoASR-whisper-small`** trên `Validation` (`15.43%` WER) và `Test` (`8.22%` WER), đồng thời hướng dẫn vận hành notebook Colab [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb).
- **Overview Pipeline**: `1,466` Silver (`transcript_final`) -> chia Gold tách người nói (`946 Train` / `255 Val` / `265 Test`) -> chấm Zero-Shot Baseline trên RTX 4060 -> đóng gói `gold_asr_colab_bundle.zip` (`107.3 MB`) -> tải lên Google Drive -> Colab giải nén ra SSD cục bộ -> **Optuna HPO chỉ trên Validation WER** -> **Final LoRA + Early Stopping** -> **đánh giá 1 lần duy nhất trên `Test` (`265` mẫu)** -> tải checkpoint/kết quả về từ Drive.
- **Detailed Plan**: §1 So sánh Trước vs. Sau Làm sạch (Tín hiệu & Nhãn); §2 Thiết kế Chia Gold Tách Người nói (Chống Rò rỉ & Xử lý `95` Mẫu Con người); §3 Điểm chuẩn Baseline Zero-Shot `PhoASR-whisper-small` (RTX 4060); §4 Kế hoạch Fine-Tune LoRA + Optuna HPO + Early Stopping (Google Colab + Drive); §5 Hướng dẫn Tải lên / Tải về Google Drive & Bước tiếp theo.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md), [05_GEMINI_SILVER_RELABELING.md](05_GEMINI_SILVER_RELABELING.md), [build_gold_splits_and_colab_bundle.py](../../../src/data/stt/build_gold_splits_and_colab_bundle.py), [evaluate_gold_baseline.py](../../../src/data/stt/evaluate_gold_baseline.py), [generate_before_after_viz.py](../../../src/data/stt/generate_before_after_viz.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [phoasr_baseline_gold_val_test.json](../../../data/audio/artifacts/evaluation/phoasr_baseline_gold_val_test.json), [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb).
- **Created**: 2026-12-01T22:38:00+07:00
- **Last Updated**: 2026-12-21T09:30:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. So sánh Trước vs. Sau Làm sạch (Tín hiệu & Nhãn)](#1-so-sánh-trước-vs-sau-làm-sạch-tín-hiệu--nhãn)
- [2. Thiết kế Chia Gold Tách Người nói (Chống Rò rỉ & Xử lý 95 Mẫu Con người)](#2-thiết-kế-chia-gold-tách-người-nói-chống-rò-rỉ--xử-lý-95-mẫu-con-người)
- [3. Điểm chuẩn Baseline Zero-Shot PhoASR-whisper-small (RTX 4060)](#3-điểm-chuẩn-baseline-zero-shot-phoasr-whisper-small-rtx-4060)
- [4. Kế hoạch Fine-Tune LoRA + Optuna HPO + Early Stopping (Google Colab + Drive)](#4-kế-hoạch-fine-tune-lora--optuna-hpo--early-stopping-google-colab--drive)
- [5. Hướng dẫn Tải lên / Tải về Google Drive & Bước tiếp theo](#5-hướng-dẫn-tải-lên--tải-về-google-drive--bước-tiếp-theo)

---

## 1. So sánh Trước vs. Sau Làm sạch (Tín hiệu & Nhãn)

Quá trình làm sạch hai tầng (`DSP tín hiệu 5 bước` + `Gemini phân tầng +1.0s pad & kiểm định con người`) tạo ra sự khác biệt rõ rệt cả ở mức sóng âm lẫn độ chính xác nhãn huấn luyện:

1. **Làm sạch tín hiệu (`Bronze -> Silver DSP`):**
   - Chuẩn hóa âm lượng `speech_rms_dbfs` về `-23.0 dBFS`, giảm độ lệch chuẩn biên độ giữa các mic xuống **10 lần** (`8.075 dB -> 0.809 dB`).
   - Giới hạn đỉnh sóng dưới ngưỡng `-1.0 dBFS` (`0` mẫu cắt xén / clipping) và cắt khoảng lặng dư ở hai đầu kèm `0.20s` nhiễu nền tự nhiên OLA.

   ![So sánh tín hiệu Trước và Sau xử lý DSP](figures/05_before_after_cleaning/01_signal_before_after.png)

2. **Làm sạch nhãn (`1,553` thô -> `1,466` Silver chuẩn hóa) & Ảnh hưởng tới WER thật:**
   - Loại bỏ `80` mẫu rủi ro/trùng lặp (`70 F30_05`, `10 Nu_C`) và tách riêng `giong_clone` (`7` mẫu đầu + `344` tệp nhân bản pipeline trong `synthetic_voice/`).
   - Xử lý triệt để nhãn sai lệch bằng `Neon -> Carbon (+1.0s pad)` giúp giảm **"nhiễu nhãn giả" trên baseline `PhoASR-whisper-small`**:
     - Trên `human_gold_95`: WER đo theo nhãn kịch bản cũ là **`38.22%`**, sau khi sửa đúng lời người nói thật (`transcript_final`) chỉ còn **`19.05%`** (**giảm 19.17 điểm phần trăm** sai số giả do nhãn bẩn!).
     - Trên `Gold Validation (N=255)`: `18.49% -> 15.43%` (**-3.06 pp**).
     - Trên `Gold Test (N=265)`: `11.57% -> 8.22%` (**-3.35 pp**).

   ![So sánh làm sạch nhãn và Baseline WER Trước vs Sau](figures/05_before_after_cleaning/02_label_cleaning_and_baseline_wer.png)

---

## 2. Thiết kế Chia Gold Tách Người nói (Chống Rò rỉ & Xử lý 95 Mẫu Con người)

### Tại sao KHÔNG lấy nguyên `95` mẫu `human_verified=1` làm tập `Test`?

- Kiểm tra phân bố thực tế cho thấy **`95` mẫu được con người kiểm định (`human_gold_20` + `human_qa_50` + `human_spotcheck_30`) rải đều trên `22 / 23` người nói vật lý**.
- Nếu lấy `95` mẫu này làm `Test` và đưa `1,371` mẫu còn lại vào `Train/Val`, **`22 / 22` giọng nói trong `Test` sẽ xuất hiện đồng thời trong `Train`**, vi phạm nghiêm trọng nguyên tắc đánh giá tổng quát hóa giọng người lạ (*unseen-speaker leakage*) và bị [validate_dataset.py](../../../src/data/stt/validate_dataset.py) chặn ngay lập tức.

### Bảng chia Gold Chuẩn hóa (`946 / 255 / 265` — `0` Rò rỉ Người nói)

Sinh tự động bằng [build_gold_splits_and_colab_bundle.py](../../../src/data/stt/build_gold_splits_and_colab_bundle.py) (`synthetic_voice/` được giữ ngoài `v1` để làm baseline giọng thật thuần túy):

| Tập Gold | Số mẫu (`%`) | Số người nói | Danh sách `physical_speaker_id` | Độ phủ Vùng miền (`Nam / Trung / Bắc / Chưa rõ`) | Chế độ (`_r / _n`) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **Train** | **`946` (`64.5%`)** | **`13`** | `Phuong_Uyen_Nu_20`, `Le_Ha_Nam_18_A2`, `Le_Ha_Nam_20_A3`, `Le_Ha_Nu_19_B3`, `Le_Ha_Nu_20_B`, `Le_Ha_Nu_20_B2`, `Le_Ha_Nu_20_B8`, `Khac_Nu_30_F30`, `Hoang_Tuan_Nam_20`, `Le_Ha_Nu_28_F30_02`, `Le_Ha_Nu_30_F30_03`, `Khac_Nam_30_M30`, `Le_Ha_Nam_20_A4` | `460 / 80 / 80 / 326` | `491 / 455` |
| **Validation** | **`255` (`17.4%`)** | **`5`** | `Le_Ha_Nu_20_B1` (80), `Le_Ha_Nam_30_M30` (70), `Le_Ha_Nu_30_F30_01` (70), `Phuong_Uyen_Nam_10` (25), `Le_Ha_Nam_50_M50` (10) | `140 / 80 / 10 / 25` | `145 / 110` |
| **Test** | **`265` (`18.1%`)** | **`5`** | `Le_Ha_Nam_20_A` (80), `Le_Ha_Nu_20_B7` (80), `Le_Ha_Nu_30_F30_04` (70), `Phuong_Uyen_Nu_10` (25), `Le_Ha_Nu_62_F50` (10) | `160 / 70 / 10 / 25` | `149 / 116` |
| *Tổng cộng* | **`1,466` (`100%`)** | **`23`** | *Rời rạc 100% (`0` giao giữa Train/Val/Test)* | *Đủ 3 miền + giọng trẻ em (10) & cao tuổi (50–62)* | `785 / 681` |

- Nhóm `95` mẫu do con người audit (`69` thuộc Train, `16` thuộc Validation, `10` thuộc Test) vẫn được giữ nguyên cờ `human_verified=1` và lưu bản trích riêng tại [human_gold_95_manifest.csv](../../../data/audio/artifacts/evaluation/human_gold_95_manifest.csv) để làm **thước đo chẩn đoán phụ trợ**.

![Kiểm định phân chia Gold Train/Val/Test không rò rỉ người nói](figures/05_before_after_cleaning/03_gold_speaker_disjoint_split.png)

---

## 3. Điểm chuẩn Baseline Zero-Shot PhoASR-whisper-small (RTX 4060)

> **Lưu ý chọn đúng mô hình:** Trong `models/`, `PhoBert-base-v2` là mô hình văn bản cho **NLU phân loại ý định (Intent)**, còn bài toán chuyển giọng nói thành chữ (**ASR / STT**) sử dụng **`Qualcomm-AI-Research/PhoASR-whisper-small`** (`244M` tham số — bản cục bộ tại `models/PhoASR-whisper-small`).

Kết quả chạy baseline trực tiếp bằng [evaluate_gold_baseline.py](../../../src/data/stt/evaluate_gold_baseline.py) trên GPU **NVIDIA GeForce RTX 4060 Laptop (FP16)**:

| Tập đánh giá | Số mẫu | Verified-GT WER (%) | Verified-GT CER (%) | Exact Match (%) | Pre-Clean Raw WER (%) | Chênh lệch nhiễu nhãn | RTF trung bình |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gold Validation** | `255` | **`15.43%`** | **`8.00%`** | `43.92%` | `18.49%` | `-3.06 pp` | `0.0272` |
| **Gold Test (Chính thức)** | **`265`** | **`8.22%`** | **`4.45%`** | **`61.13%`** | `11.57%` | `-3.35 pp` | `0.0368` |
| **Human Gold 95 (Chẩn đoán)** | `95` | **`19.05%`** | **`11.13%`** | `45.26%` | `38.22%` | `-19.17 pp` | `0.0403` |

### Phân tích điểm nghẽn của Baseline trên tập `Validation` & `Test`

- **Theo chế độ nói (`recording_mode`):** Câu tự nhiên (`_n`) khó hơn câu đọc (`_r`) ở cả Validation (`18.07%` vs `13.41%`) lẫn Test (`8.91%` vs `7.67%`).
- **Theo nhóm giọng đặc thù (`by_speaker` / `by_region`):**
  - Tập Validation có ca khó giọng miền Trung (`Le_Ha_Nu_20_B1`: `24.06%` WER) và giọng trẻ em 10 tuổi (`Phuong_Uyen_Nam_10`: `13.16%`).
  - Tập Test có giọng trẻ em 10 tuổi (`Phuong_Uyen_Nu_10`: **`18.32%` WER**) và giọng miền Nam/Trung tự nhiên (`Le_Ha_Nu_20_B7`: `11.58%`, `Le_Ha_Nu_30_F30_04`: `8.58%`). Đây chính là những khoảng trống mà Fine-tune LoRA cần kéo giảm mạnh.

---

## 4. Kế hoạch Fine-Tune LoRA + Optuna HPO + Early Stopping (Google Colab + Drive)

### Nguyên tắc chống rò rỉ nghiêm ngặt (Strict HPO Hygiene)

- **Optuna Trial & Early Stopping chỉ nhìn `Validation WER` (`255` mẫu).**
- **Tuyệt đối không dùng `Test` (`265` mẫu)** để chọn siêu tham số, dừng sớm hay chọn checkpoint. Tập `Test` chỉ chạy đúng 2 lần: trước khi train (`8.22%` WER) và sau khi chốt mô hình cuối (`merge_and_unload`).

### Cấu hình Fine-Tune (`Qualcomm-AI-Research/PhoASR-whisper-small` + PEFT LoRA)

- **Lý do chọn LoRA thay vì Full Fine-Tune ở v1:** Tập Train v1 có `946` mẫu (`~45` phút âm thanh); LoRA (`r ∈ {8, 16, 32}`) chỉ cập nhật `< 2%` tham số (`q_proj`, `k_proj`, `v_proj`, `out_proj`), tránh quên thảm họa (*catastrophic forgetting*) tiếng Việt phổ thông của PhoASR, chạy nhanh trên Colab T4 (`~2–3 phút/trial`), và mỗi checkpoint chỉ nặng `~15 MB` trên Google Drive.
- **Điều chuẩn chống Overfitting:** Bật **SpecAugment** chỉ trên encoder khi train (`mask_time_prob = 0.05`, `mask_feature_prob = 0.04`) + `weight_decay` + nạp trọng số nền FP32 với `fp16=True` + `gradient_checkpointing=True` + `eff_batch_size = 16` (`8 × 2`).
- **Không gian tìm kiếm Optuna (`study` lưu SQLite `optuna_phoasr_lora.db` trực tiếp trên Drive để chống rớt mạng Colab):**
  - `learning_rate`: `1e-4` $\rightarrow$ `1e-3` (log-uniform)
  - `lora_r`: `{8, 16, 32}`
  - `lora_alpha`: `{16, 32, 64}`
  - `lora_dropout`: `0.05` $\rightarrow$ `0.15`
  - `weight_decay`: `0.0` $\rightarrow$ `0.05`
  - `warmup_ratio`: `0.05` $\rightarrow$ `0.15`
  - **Cắt tỉa & Dừng sớm:** `MedianPruner(n_startup_trials=3, n_warmup_steps=2)` + `EarlyStoppingCallback(patience=3)` ở pha Optuna (`max 10 epochs/trial`), và `EarlyStoppingCallback(patience=4)` ở pha train cuối (`max 15 epochs`).

---

## 5. Hướng dẫn Tải lên / Tải về Google Drive & Bước tiếp theo

1. **Tải dữ liệu lên Google Drive (1 lần duy nhất):**
   - Tạo thư mục `MyDrive/robo_hospital_asr/` trên Google Drive của bạn.
   - Upload tệp gói sẵn [gold_asr_colab_bundle.zip](../../../data/audio/artifacts/colab/gold_asr_colab_bundle.zip) (`107.3 MB` — đã chứa đủ `1,466` WAV Silver + `splits/{train,validation,test}/metadata.csv`) vào `MyDrive/robo_hospital_asr/gold_asr_colab_bundle.zip`.
2. **Mở & chạy Notebook trên Google Colab:**
   - Upload hoặc mở [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb) trong Colab, chọn **Runtime -> Change runtime type -> T4 GPU** (hoặc L4/A100).
   - Chạy lần lượt từ Cell 1 đến Cell 7:
     - Cell 3 tự giải nén sang `/content/dataset/` (SSD nội bộ Colab, tốc độ đọc nhanh gấp ~10× Drive trực tiếp) và chạy `assert` 0 rò rỉ người nói.
     - Cell 5 lưu DB Optuna liên tục về Drive (`outputs/optuna/`), nếu Colab ngắt kết nối giữa chừng chỉ cần chạy lại Cell 5 là tự động chạy tiếp từ trial đang dở.
3. **Tải kết quả từ Google Drive về máy cục bộ:**
   - Sau khi Cell 7 hoàn tất, tải thư mục `MyDrive/robo_hospital_asr/outputs/` gồm:
     - `best_lora_adapter/` (`~15 MB`) và `merged_phoasr_whisper_small/` (dùng thay thế/triển khai ngoại tuyến)
     - `test_results_summary.json`, `test_predictions_compare.csv`, `training_curves.png`
4. **Mở rộng v2 (Ablation sau baseline v1):** Sau khi có kết quả v1 thuần giọng thật (`946` Train), thử nghiệm thêm `synthetic_voice/` (`~250` WAV clone từ `bronze/synthetic_voice/`) vào riêng `Train` để kiểm định xem giọng tổng hợp có giúp giảm thêm WER trên giọng trẻ em (`Phuong_Uyen_Nu_10`) và miền Trung (`Le_Ha_Nu_30_F30_04`) hay không.