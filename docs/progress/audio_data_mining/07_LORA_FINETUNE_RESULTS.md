# 07_LORA_FINETUNE_RESULTS.md — Kết quả Huấn luyện & Kiểm định LoRA PhoASR (`1.96%` WER Trên Người Nói Lạ)

- **Motivation/Background**: Sau khi chốt `1,466/1,466` nhãn tầng Silver (`D-084`) và xây dựng bộ chia Gold tách tuyệt đối người nói `946 Train / 255 Val / 265 Test` (`D-085`), mô hình gốc zero-shot `Qualcomm-AI-Research/PhoASR-whisper-small` vẫn đạt `15.43%` WER trên tập `Validation` (gồm giọng miền Trung `24.06%`) và `8.22%` WER trên `Test` (lệch thuật ngữ bệnh viện, từ đệm tự nhiên `_n` và giọng trẻ em). Nhóm triển khai tinh chỉnh **PEFT LoRA + SpecAugment + Optuna HPO + Early Stopping** trên GPU **Google Colab Tesla T4** để tối ưu hóa nhận dạng miền bệnh viện mà không đánh mất năng lực tiếng Việt phổ thông.
- **Purpose**: Ghi nhận toàn bộ quy trình huấn luyện thực tế trên Google Colab, cấu hình Optuna (`6` trials hoàn tất), các bản vá hiệu năng & chống rớt mạng (`KV-cache +10x` tăng tốc, lưu checkpoint `best + last` trên Drive), quá trình hội tụ `13` epochs, **kết quả đối chiếu chéo trên cả Colab T4 lẫn RTX 4060 ngoại tuyến (`8.22% -> 1.96%` Test WER)**, phân tích chi tiết theo từng người nói, vùng miền, đóng gói phát hành lên Hugging Face và kết quả **4-Fold Speaker-Grouped CV (`4.38% ± 2.37%` WER / `80.3%` EM trên `18` người nói lạ)**.
- **Overview Pipeline**: `Gold (946/255/265)` -> đóng gói `gold_asr_colab_bundle.zip` (`107.3 MB`) lên Drive -> Colab T4 giải nén SSD -> chạy Optuna (`6` trials trên `Val`, Trial 0 `r=32, a=64, lr=5.13e-4` đạt `6.11%`) -> Final Run `13` epochs (Best Epoch 9 `4.93%` Val WER, Early Stop Epoch 13) -> tải `best_lora_adapter` (`27.0 MB`) về [models/PhoASR-whisper-small-hospital-lora/](../../../models/PhoASR-whisper-small-hospital-lora/) -> kiểm chứng ngoại tuyến RTX 4060 FP16 (**`1.96%` Test WER / `88.7%` EM**, `57×` real-time) -> trộn trọng số xuất [models/PhoASR-whisper-small-hospital-merged/](../../../models/PhoASR-whisper-small-hospital-merged/README.md) & đẩy lên Hugging Face [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi) -> hoàn tất **4-Fold Speaker-Grouped CV (`4.38% ± 2.37%` WER)**.
- **Detailed Plan**: §1 Tổng quan Pipeline Huấn luyện & Kiến trúc LoRA; §2 Tối ưu Siêu tham số Optuna (6 Trials) & Vá Hiệu năng Colab; §3 Tiến trình Huấn luyện Chính thức (13 Epochs, Early Stopping); §4 Kết quả Kiểm định Độc lập trên Tập Test (`265` Mẫu) & RTX 4060; §5 Phân tích Theo Người nói, Vùng miền & Lỗi Thực tế; §6 Lưu trữ Adapter, Trộn Trọng số & Phát hành Hugging Face; §7 Kiểm định Chéo 4-Fold Speaker-Grouped CV (`18` Người Nói Lạ).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md), [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb), [evaluate_gold_baseline.py](../../../src/data/stt/evaluate_gold_baseline.py), [evaluate_gold_lora.py](../../../src/data/stt/evaluate_gold_lora.py), [generate_lora_training_viz.py](../../../src/data/stt/generate_lora_training_viz.py), [phoasr_baseline_gold_val_test.json](../../../data/audio/artifacts/evaluation/phoasr_baseline_gold_val_test.json), [phoasr_lora_gold_val_test.json](../../../data/audio/artifacts/evaluation/phoasr_lora_gold_val_test.json), [phoasr_lora_cv_4fold_summary.json](../../../data/audio/artifacts/evaluation/phoasr_lora_cv_4fold_summary.json), [phoasr_lora_test_predictions_compare.csv](../../../data/audio/artifacts/evaluation/phoasr_lora_test_predictions_compare.csv).
- **Created**: 2026-12-02T18:20:00+07:00
- **Last Updated**: 2026-12-02T23:12:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tổng quan Pipeline Huấn luyện & Kiến trúc LoRA](#1-tổng-quan-pipeline-huấn-luyện--kiến-trúc-lora)
- [2. Tối ưu Siêu tham số Optuna (6 Trials) & Vá Hiệu năng Colab](#2-tối-ưu-siêu-tham-số-optuna-6-trials--vá-hiệu-năng-colab)
- [3. Tiến trình Huấn luyện Chính thức (13 Epochs, Early Stopping)](#3-tiến-trình-huấn-luyện-chính-thức-13-epochs-early-stopping)
- [4. Kết quả Kiểm định Độc lập trên Tập Test (265 Mẫu) & RTX 4060](#4-kết-quả-kiểm-định-độc-lập-trên-tập-test-265-mẫu--rtx-4060)
- [5. Phân tích Theo Người nói, Vùng miền & Lỗi Thực tế](#5-phân-tích-theo-người-nói-vùng-miền--lỗi-thực-tế)
- [6. Lưu trữ Adapter, Trộn Trọng số & Phát hành Hugging Face](#6-lưu-trữ-adapter-trộn-trọng-số--phát-hành-hugging-face)
- [7. Kiểm định Chéo 4-Fold Speaker-Grouped CV (18 Người Nói Lạ)](#7-kiểm-định-chéo-4-fold-speaker-grouped-cv-18-người-nói-lạ)

---

## 1. Tổng quan Pipeline Huấn luyện & Kiến trúc LoRA

Toàn bộ luồng huấn luyện giữ nghiêm ngặt ranh giới **tách người nói (`0` speaker leakage)** và **tách Optuna (`0` nhìn tập Test)**:

```mermaid
flowchart TD
    G["Gold Splits Tách Người nói (946 Train / 255 Val / 265 Test)"] --> Z["Đóng gói gold_asr_colab_bundle.zip (107.3 MB) -> Google Drive"]
    Z --> C1["Colab Tesla T4: Giải nén ra /content/dataset/ (SSD nội bộ)"]
    C1 --> B["Baseline Zero-Shot: Qualcomm-AI-Research/PhoASR-whisper-small"]
    C1 --> O["Optuna HPO (Chỉ tối ưu Val WER, SQLite trên Drive): 6/6 Trials hoàn tất"]
    O -->|"Trial 0 thắng: r=32, alpha=64, lr=5.13e-4 (Val WER 6.11%)"| F["Final Training Run (Max 15 Epochs, Patience=4, Drive Best+Last Ckpt)"]
    F -->|"Best Checkpoint ở Epoch 9 (Val WER 4.93%), Early Stop Epoch 13"| M["Xuất best_lora_adapter (27.0 MB) & Merged Weights -> Drive"]
    M --> L["Tải về models/PhoASR-whisper-small-hospital-lora/ -> Đánh giá Ngoại tuyến RTX 4060"]
    L --> RES["Test 265 Người nói Lạ: 8.22% -> 1.96% WER (Exact Match 61.1% -> 88.7%, RTF 0.0176)"]
    F -->|"Cell 8 hoàn tất"| CV["4-Fold Speaker-Grouped CV (18 người, 1,201 mẫu): WER 4.38% ± 2.37% | EM 80.3%"]
    L --> HF["Merge FP32 -> PhoASR-whisper-small-hospital-merged & Push HF TDV/PhoASR-whisper-small-hospital-vi"]
```

- **Mô hình nền chính xác:** Sử dụng `Qualcomm-AI-Research/PhoASR-whisper-small` (`244M` tham số — khớp 1-1 với bản cục bộ [models/PhoASR-whisper-small/](../../../scripts/setup/download_phoasr.py)) thay cho `vinai/PhoWhisper-small` (vốn chỉ đạt `21.99%` Val / `13.20%` Test zero-shot khi chạy thử Cell 4 ban đầu).
- **Cấu hình PEFT LoRA & Regularization:** Áp dụng lên 4 phép chiếu attention (`q_proj`, `k_proj`, `v_proj`, `out_proj`), kết hợp **SpecAugment** chỉ bật khi train (`mask_time_prob=0.05`, `mask_feature_prob=0.04`), `batch_size=8 × grad_accum=2 = 16`, FP32 base + FP16 mixed-precision `Seq2SeqTrainer`.

---

## 2. Tối ưu Siêu tham số Optuna (6 Trials) & Vá Hiệu năng Colab

### Bảng kết quả Optuna HPO (chỉ chấm trên `Validation N = 255`)

| Trial | Trạng thái | Validation WER | `lora_r` | `lora_alpha` | `learning_rate` | `lora_dropout` | `weight_decay` | `warmup_ratio` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 (Chọn)** | `COMPLETE` | **`6.11%`** | **`32`** | **`64`** | **`5.13e-4`** | `0.109` | `0.022` | `0.078` |
| 5 | `COMPLETE` | `6.46%` | `16` | `16` | `9.74e-4` | `0.110` | `0.006` | `0.055` |
| 1 | `COMPLETE` | `7.74%` | `8` | `32` | `4.40e-4` | `0.123` | `0.024` | `0.065` |
| 4 | `COMPLETE` | `8.43%` | `8` | `16` | `5.20e-4` | `0.133` | `0.009` | `0.053` |
| 3 | `COMPLETE` | `9.86%` | `8` | `16` | `3.36e-4` | `0.120` | `0.044` | `0.065` |
| 6 | `COMPLETE` | `10.60%` | `8` | `16` | `2.64e-4` | `0.143` | `0.046` | `0.078` |
| *2* | *`FAIL`* | *—* | *`16`* | *`32`* | *`8.93e-4`* | *`0.143`* | *`0.027`* | *`0.059`* |

### Các bản vá kỹ thuật quan trọng trong quá trình vận hành Colab

1. **Sửa lỗi `TypeError: WhisperForConditionalGeneration.forward() got an unexpected keyword argument 'input_ids'`:** Bỏ `task_type=TaskType.SEQ_2_SEQ_LM` khỏi `LoraConfig(...)` để PEFT không tiêm `input_ids` văn bản vào `Whisper` (vốn dùng `input_features`), kèm `remove_unused_columns=False` và `label_names=["labels"]`.
2. **Sửa lỗi AMP FP16 `GradScaler`:** Nạp trọng số nền ở **FP32** trong `build_lora_model(...)` để `Seq2SeqTrainer(fp16=True)` quản lý mixed-precision sạch sẽ.
3. **Tăng tốc `~10×` Validation & Training:** Ban đầu `Optuna` chạy mất ~`300` phút do `use_cache=False` (tắt KV-cache khi `generate()` đánh giá `255` câu $\times$ `128` token) và `gradient_checkpointing=True` thừa thãi. Đã bật `model.generation_config.use_cache = True`, giảm `generation_max_length=64`, tăng `per_device_eval_batch_size=32`, tắt `gradient_checkpointing=False` và thêm `OptunaPruningCallback`.
4. **Chống mất dữ liệu khi rớt Colab:** Lưu DB Optuna + `final_run_checkpoints/` (`save_total_limit=2` giữ cả **best** và **last**), tích hợp `DriveBestLastBackupCallback` đẩy `best_lora_adapter/` & `last_lora_adapter/` trực tiếp về Drive sau mỗi epoch cùng `get_last_checkpoint(...)` để tự chạy tiếp.

---

## 3. Tiến trình Huấn luyện Chính thức (13 Epochs, Early Stopping)

Sử dụng bộ siêu tham số tốt nhất từ **Trial 0** (`lora_r=32`, `lora_alpha=64`, `lr=5.13e-4`, `dropout=0.109`, `weight_decay=0.022`, `warmup_ratio=0.078`), chạy tối đa `15` epochs với `EarlyStoppingCallback(patience=4)`:

| Epoch | Global Step | Validation WER | Ghi chú Checkpoint (Drive) |
| :---: | :---: | :---: | :--- |
| `1.0` | `60` | `10.80%` | `[NEW BEST]` (vượt xa zero-shot `15.43%` ngay epoch đầu) |
| `2.0` | `120` | `9.27%` | `[NEW BEST]` |
| `3.0` | `180` | `7.25%` | `[NEW BEST]` |
| `4.0` | `240` | `7.50%` | Lưu `last_lora_adapter` |
| `5.0` | `300` | `7.35%` | Lưu `last_lora_adapter` |
| `6.0` | `360` | `6.56%` | `[NEW BEST]` |
| `7.0` | `420` | `6.02%` | `[NEW BEST]` |
| `8.0` | `480` | `5.42%` | `[NEW BEST]` |
| **`9.0`** | **`540`** | **`4.93%`** | **`[NEW BEST]` — Checkpoint Tốt Nhất Được Chọn (`best_lora_adapter`)** |
| `10.0` | `600` | `5.47%` | Lưu `last_lora_adapter` |
| `11.0` | `660` | `5.13%` | Lưu `last_lora_adapter` |
| `12.0` | `720` | `5.08%` | Lưu `last_lora_adapter` |
| `13.0` | `780` | `4.93%` | **Dừng sớm (`Early Stopping`, patience=4 không vượt < 4.93%)** |

![Biểu đồ Optuna 6 trials và Tiến trình Validation WER 13 epochs](figures/07_lora_training_results/01_optuna_and_training_curve.png)

---

## 4. Kết quả Kiểm định Độc lập trên Tập Test (265 Mẫu) & RTX 4060

Tải adapter [models/PhoASR-whisper-small-hospital-lora/](../../../models/PhoASR-whisper-small-hospital-lora/) về máy cục bộ, trộn `merge_and_unload()` với [models/PhoASR-whisper-small/](../../../scripts/setup/download_phoasr.py) và chạy kiểm chứng độc lập bằng [evaluate_gold_lora.py](../../../src/data/stt/evaluate_gold_lora.py) trên **NVIDIA GeForce RTX 4060 Laptop GPU (FP16)**:

| Tập Đánh Giá | Số mẫu | Baseline WER $\rightarrow$ LoRA WER | $\Delta$ WER | Baseline CER $\rightarrow$ LoRA CER | Exact Match (%) | RTF (RTX 4060) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gold Validation** | `255` | `15.43%` $\rightarrow$ **`5.23%`** *(4.93% trên Colab)* | **`-10.20 pp`** | `8.00%` $\rightarrow$ **`3.29%`** | `43.9%` $\rightarrow$ **`74.9%`** | `0.0157` |
| **Gold Test (Chính thức — 5 Người lạ)** | **`265`** | `8.22%` $\rightarrow$ **`1.96%`** *(khớp 100% Colab)* | **`-6.26 pp`** | `4.45%` $\rightarrow$ **`1.21%`** | `61.1%` $\rightarrow$ **`88.7%`** | **`0.0176`** (`~57×`) |
| *Diagnostic: Human-95 (`human_verified=1`)* | `95` | `19.05%` $\rightarrow$ **`1.94%`** | **`-17.11 pp`** | `11.13%` $\rightarrow$ **`1.43%`** | `45.3%` $\rightarrow$ **`91.6%`** | `0.0233` |

*(Ghi chú: Độ lệch nhỏ `4.93%` vs `5.23%` trên Validation đến từ bước `generate()` chuẩn hóa độ dài tối đa `64` và suy luận `FP16` sau `merge_and_unload()` trên RTX 4060; trên tập `Test` chính thức kết quả tái lập chính xác **`1.96%` WER / `1.21%` CER / `88.7%` Exact Match** ở cả Colab T4 và RTX 4060.)*

![So sánh Baseline vs LoRA trên Val, Test, Human-95 và theo Chế độ/Vùng miền](figures/07_lora_training_results/02_baseline_vs_lora_overall_and_mode.png)

---

## 5. Phân tích Theo Người nói, Vùng miền & Lỗi Thực tế

### Hiệu quả theo từng người nói & vùng miền trên `Test` (`265` mẫu)

| Phân nhóm / Người nói (`Test`) | Số mẫu | Baseline WER | LoRA WER | $\Delta$ WER | LoRA Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chế độ tự nhiên (`_n`)** | `116` | `8.91%` | **`1.24%`** | `-7.67 pp` | **`90.52%`** |
| **Chế độ đọc (`_r`)** | `149` | `7.67%` | **`2.53%`** | `-5.14 pp` | `87.25%` |
| **Miền Nam (`Nam`)** | `160` | `6.75%` | **`0.80%`** | `-5.95 pp` | **`93.75%`** |
| **Miền Trung (`Trung` — `Le_Ha_Nu_30_F30_04`)** | `70` | `8.58%` | **`0.93%`** | `-7.65 pp` | **`92.86%`** |
| **Miền Bắc (`Bac` — `Le_Ha_Nu_62_F50`, tuổi 62)** | `10` | `6.98%` | **`3.49%`** | `-3.49 pp` | `80.00%` |
| `Le_Ha_Nam_20_A` (Nam, 20t) | `80` | `1.64%` | **`0.60%`** | `-1.04 pp` | **`95.00%`** |
| `Le_Ha_Nu_20_B7` (Nữ, 20t) | `80` | `11.58%` | **`0.99%`** | **`-10.59 pp`** | **`92.50%`** |
| `Phuong_Uyen_Nu_10` (**Trẻ em 10 tuổi**) | `25` | `18.32%` | **`12.57%`** | `-5.75 pp` | `48.00%` |

### Thống kê chuyển biến từng câu (`265` mẫu `Test`) & Ví dụ Thực tế ([phoasr_lora_test_predictions_compare.csv](../../../data/audio/artifacts/evaluation/phoasr_lora_test_predictions_compare.csv))

- **`160 / 265` (`60.4%`)** giữ nguyên chính xác (`0 -> 0` WER).
- **`75 / 265` (`28.3%`)** được **sửa từ sai thành đúng 100%** (tổng cộng **`235 / 265 = 88.7%`** đúng tuyệt đối từng chữ).
- **`13 / 265` (`4.9%`)** giảm được một phần lỗi WER (tổng cộng **`88 / 265 = 33.2%`** câu cải thiện rõ rệt).
- **`13 / 265` (`4.9%`)** giữ nguyên lỗi; chỉ **`4 / 265` (`1.5%`)** tăng nhẹ lỗi.

**Một số ca sửa tiêu biểu trên người nói lạ:**
- `Le_Ha_Nu_30_F30_04__T06_n` *(Miền Trung, tự nhiên)*: `'Tam tán màng lại QR được không?'` $\rightarrow$ **`'Thanh toán bằng mã QR được không?'`**
- `Le_Ha_Nu_30_F30_04__C05_n` *(Miền Trung, tự nhiên)*: `'Quầy thuốc ngưng ở đâu?'` $\rightarrow$ **`'Quầy thu ngân ở đâu?'`**
- `Le_Ha_Nu_20_B7__B05_n` *(Miền Nam, tự nhiên)*: `'Khoa tan mũi họng đi lấy đào về.'` $\rightarrow$ **`'Khoa tai mũi họng, đi lối nào vậy ạ?'`**
- `Le_Ha_Nu_20_B7__C01_r` *(Miền Nam)*: `'Cho tôi hỏi Khuâ Thi Mạnh ở đâu?'` $\rightarrow$ **`'Cho tôi hỏi khoa tim mạch ở đâu?'`**
- `Phuong_Uyen_Nu_10__C02_r` *(Trẻ em 10 tuổi)*: `'Mai Nhi ở Toàn Máy.'` $\rightarrow$ **`'Khoa nhi ở tầng mấy?'`**

**Khoảng trống còn lại (`30 / 265` câu còn WER > 0):** Tập trung mạnh ở giọng trẻ em 10 tuổi `Phuong_Uyen_Nu_10` phát âm biến âm với từ khóa `"robot"` (như `'rủ báo'` / `'Cô bối'` ở `K04_r`, `K05_r` hay `'Chào ô nhé!'` ở `C10_r`). Đây là ứng cử viên số 1 cho thử nghiệm **v2 tăng cường `synthetic_voice/` giọng trẻ em** ở bước sau.

![Phân tích từng người nói Held-Out và Thống kê Chuyển biến 265 mẫu Test](figures/07_lora_training_results/03_unseen_speaker_breakdown_and_errors.png)

---

## 6. Lưu trữ Adapter, Trộn Trọng số & Phát hành Hugging Face

- Toàn bộ `10` tệp trọng số và tokenizer của adapter tốt nhất đã lưu cục bộ tại [models/PhoASR-whisper-small-hospital-lora/](../../../models/PhoASR-whisper-small-hospital-lora/) (`adapter_model.safetensors`: `27,687.9 KB` = `27.0 MB`, cấu hình `r=32`, `lora_alpha=64`, `target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]`).
- Trọng số LoRA đã được trộn vĩnh viễn ở `FP32` qua `PeftModel.merge_and_unload()` vào bản cục bộ [models/PhoASR-whisper-small-hospital-merged/](../../../models/PhoASR-whisper-small-hospital-merged/README.md) (`model.safetensors`: `966,995,080` bytes, chạy độc lập không cần `peft`), kiểm chứng suy luận CUDA `FP16` và phát hành công khai lên Hugging Face Hub tại [**`TDV/PhoASR-whisper-small-hospital-vi`**](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi).
- Khi triển khai ngoại tuyến trên robot, có thể nạp trực tiếp thư mục đã merge (`AutoModelForSpeechSeq2Seq.from_pretrained`) hoặc nạp `models/PhoASR-whisper-small` kết hợp `PeftModel.from_pretrained(..., "models/PhoASR-whisper-small-hospital-lora").merge_and_unload()` theo [evaluate_gold_lora.py](../../../src/data/stt/evaluate_gold_lora.py) — đạt tốc độ suy luận **`0.0176` RTF (`~57×` nhanh hơn thời gian thực)** trên RTX 4060.
- *(Lưu ý Git: Hiện các tệp `.safetensors` đang được quy tắc `/models/**/*.safetensors` trong [.gitignore](../../../.gitignore) giữ ngoại tuyến để giữ repo nhẹ; bản đầy đủ được lưu trữ trên Hugging Face Hub.)*

---

## 7. Kiểm định Chéo 4-Fold Speaker-Grouped CV (18 Người Nói Lạ)

Cell 8 trong [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb) đã hoàn tất chạy `GroupKFold(n_splits=4)` trên toàn bộ `18` người nói không thuộc tập Test (`1,201` mẫu gộp từ `946 Train + 255 Val`) với cấu hình siêu tham số Trial 0 (`r=32`, `alpha=64`, `lr=5.13e-4`), bảo đảm **0 rò rỉ người nói giữa Train/Val của từng fold và tuyệt đối không chạm tập Test (`265` mẫu)**. Dữ liệu chi tiết đã được xuất tại [phoasr_lora_cv_4fold_summary.json](../../../data/audio/artifacts/evaluation/phoasr_lora_cv_4fold_summary.json):

| Fold | Train (`clips / spk`) | Val (`clips / spk`) | Danh sách Người nói Held-Out | CV WER | CV CER | Exact Match (%) |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Fold 1** | `901 / 12` | `300 / 6` | `Khac_Nam_30_M30`, `Le_Ha_Nam_20_A4`, `Le_Ha_Nam_50_M50`, `Le_Ha_Nu_20_B8`, `Phuong_Uyen_Nam_10`, `Phuong_Uyen_Nu_20` | `4.60%` | `3.10%` | `76.0%` |
| **Fold 2** | `900 / 14` | `301 / 4` | `Khac_Nu_30_F30`, `Le_Ha_Nam_30_M30`, `Le_Ha_Nu_19_B3`, `Le_Ha_Nu_20_B1` | `4.40%` | `2.48%` | `79.4%` |
| **Fold 3** | `901 / 14` | `300 / 4` | `Le_Ha_Nam_18_A2`, `Le_Ha_Nu_20_B2`, `Le_Ha_Nu_30_F30_01`, `Le_Ha_Nu_30_F30_03` | **`0.90%`** | **`0.51%`** | **`94.3%`** |
| **Fold 4** | `901 / 14` | `300 / 4` | `Hoang_Tuan_Nam_20`, `Le_Ha_Nam_20_A3`, `Le_Ha_Nu_20_B`, `Le_Ha_Nu_28_F30_02` | `7.60%` | `4.88%` | `71.3%` |
| **Trung bình (`Mean ± Std`)** | **~901 / 13.5** | **~300 / 4.5** | **Toàn bộ `18` người nói lạ** | **`4.38% ± 2.37%`** | **`2.74% ± 1.56%`** | **`80.3%`** *(±8.6%)* |

### Nhận xét Khoa học từ 4-Fold CV
- **Độ ổn định trên các nhóm người nói khác nhau:** Trung bình **WER `4.38% ± 2.37%`** (CER **`2.74% ± 1.56%`**, Exact Match **`80.3%`**) khớp rất sát với hiệu năng trên tập Validation chính (`4.93%` trên Colab / `5.23%` trên RTX 4060), khẳng định siêu tham số Trial 0 không bị overfit vào 5 người nói của tập Validation gốc.
- **Vượt trội Baseline ở 4/4 fold:** Ngay cả ở **Fold 4** (nhóm giọng khó nhất: `7.60%` WER) và **Fold 1** (có giọng trẻ em 10 tuổi `Phuong_Uyen_Nam_10`: `4.60%` WER), mô hình sau tinh chỉnh vẫn tốt hơn đáng kể so với `PhoASR-whisper-small` zero-shot trên Validation (`15.43%`) và Test (`8.22%`).
- **Ngưỡng kỳ vọng trên người trưởng thành:** Fold 3 đạt tới **`0.90%` WER / `94.3%` Exact Match**, tương đồng với kết quả Test cho nhóm người trưởng thành miền Nam (`0.80%`) và miền Trung (`0.93%`).
- **Kỳ vọng thực tế khi triển khai & Định hướng v2:** Thay vì chỉ nêu con số tốt nhất `1.96%` trên Test, 4-Fold CV cho phép báo cáo trung thực mức kỳ vọng thực tế **`~2%–5%` WER (`~80%–89%` Exact Match)** cho bệnh nhân/khách trưởng thành lạ mặt, và **`~7%–12%` WER** ở nhóm giọng khó/mic xa/trẻ em — làm cơ sở trực tiếp để tập trung v2 vào tăng cường giọng trẻ em & giọng vùng miền khó (qua `synthetic_voice/`) thay vì thu thêm giọng trưởng thành phổ thông.
- **Khẳng định độ đủ của tập dữ liệu (`Dataset Sufficiency`):** Mỗi fold chỉ huấn luyện trên `~900` mẫu (`12–14` người nói) mà vẫn hội tụ ổn định không overfit, chứng minh bộ `1,466` mẫu sạch tầng Silver/Gold là đủ cho thích nghi miền bằng LoRA (`r=32, alpha=64`) trên `PhoASR-whisper-small`.

![Kết quả Kiểm định Chéo 4-Fold Speaker-Grouped CV trên 18 người nói lạ](figures/07_lora_training_results/04_4fold_speaker_grouped_cv.png)