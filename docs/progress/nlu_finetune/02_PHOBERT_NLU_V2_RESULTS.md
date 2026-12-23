# 02_PHOBERT_NLU_V2_RESULTS.md — Kết quả Fine-Tune PhoBERT NLU v2 (`99.25%` Clean / `98.87%` v2 ASR)

- **Motivation/Background**: Sau khi lập kế hoạch và đo 3 đường cơ sở trên ASR LoRA v2 ([01_NLU_PLAN_AND_BASELINES.md](01_NLU_PLAN_AND_BASELINES.md)) — nơi `Rule-Based G14` đạt `93.58%` / `85.66%` (`gt_clean` / `babble_10dB_2m`), `G19 PhoBERT` đạt `94.34%` / `89.06%`, và `TF-IDF + LogReg` đạt `96.98%` / `92.83%` — nhóm đã huấn luyện **PhoBERT-base-v2 (`vinai/phobert-base-v2`)** trên **Google Colab Tesla T4** với dữ liệu Hybrid (`1,504` mẫu, `20` lớp, tách từ chuẩn `underthesea`, `0` rò rỉ người nói).
- **Purpose**: Ghi nhận toàn bộ quá trình tối ưu Optuna (`10/10` trials hoàn tất), hiệu chỉnh ngưỡng tin cậy `unknown` (`0.35`), kết quả đối chiếu 4 mô hình trên **Held-Out Gold Test (`N=265`)**, **Kiểm định Chéo 5-Fold Speaker-Grouped CV (`18` người nói, `1,201` mẫu)**, cùng tệp mô hình đã nhập về [models/PhoBERT-base-v2-hospital-nlu/](../../../models/PhoBERT-base-v2-hospital-nlu/README.md).
- **Overview Pipeline**: `nlu_colab_bundle.zip` (`63.6 KB`) -> Colab T4 ([06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb)) -> `underthesea` tách từ + `1,504` mẫu Hybrid (`20` lớp, class weights `0.22–3.27`) -> `Optuna 10 trials` (Trial #9 thắng **`95.62%`** Composite Macro-F1) -> Calibrate `conf_threshold=0.35` (`95.22%` Macro-F1 có OOD) -> Nhập về `models/PhoBERT-base-v2-hospital-nlu/` -> Test **`99.25%` GT / `98.87%` ASR Clean / `98.49%` 20dB / `93.21%` 10dB** & 5-Fold CV **`99.33% ± 0.51%` Clean / `94.03% ± 2.57%` 10dB**.
- **Detailed Plan**: §1 Thiết lập Dữ liệu Thực tế & Quyết định Chuyển sang `underthesea`; §2 Tối ưu Siêu tham số Optuna (10 Trials) & Hiệu chỉnh Ngưỡng `unknown`; §3 So sánh 4 Mô hình trên Held-Out Gold Test (`265` Mẫu); §4 Kiểm định Chéo 5-Fold Speaker-Grouped CV (`18` Người Nói Lạ); §5 Lưu trữ Mô hình & Tích hợp Robot.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [01_NLU_PLAN_AND_BASELINES.md](01_NLU_PLAN_AND_BASELINES.md), [06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb), [generate_nlu_v2_results_viz.py](../../../src/data/nlu/generate_nlu_v2_results_viz.py), [nlu_baselines_gold_v2_asr.json](../../../data/audio/artifacts/evaluation/nlu_baselines_gold_v2_asr.json), [phobert_nlu_v2_optuna_trials.json](../../../data/audio/artifacts/evaluation/phobert_nlu_v2_optuna_trials.json), [phobert_nlu_v2_results_and_cv.json](../../../data/audio/artifacts/evaluation/phobert_nlu_v2_results_and_cv.json).
- **Created**: 2026-12-04T07:02:00+07:00
- **Last Updated**: 2026-12-04T07:02:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Thiết lập Dữ liệu Thực tế & Tách từ Pure-Python `underthesea`](#1-thiết-lập-dữ-liệu-thực-tế--tách-từ-pure-python-underthesea)
- [2. Tối ưu Siêu tham số Optuna (10 Trials) & Hiệu chỉnh Ngưỡng](#2-tối-ưu-siêu-tham-số-optuna-10-trials--hiệu-chỉnh-ngưỡng)
- [3. So sánh 4 Mô hình trên Held-Out Gold Test (265 Mẫu, 5 Tầng ASR)](#3-so-sánh-4-mô-hình-trên-held-out-gold-test-265-mẫu-5-tầng-asr)
- [4. Kiểm định Chéo 5-Fold Speaker-Grouped CV (18 Người Nói Lạ)](#4-kiểm-định-chéo-5-fold-speaker-grouped-cv-18-người-nói-lạ)
- [5. Lưu trữ Mô hình Cục bộ & Hướng dẫn Tích hợp](#5-lưu-trữ-mô-hình-cục-bộ--hướng-dẫn-tích-hợp)

---

## 1. Thiết lập Dữ liệu Thực tế & Tách từ Pure-Python `underthesea`

- **Bộ dữ liệu Hybrid (`1,504` mẫu huấn luyện, đủ `20/20` lớp):** Sau khi lọc `1` mẫu template có Levenshtein $\ge 0.90$ với `Val/Test`, tập Train gồm đầy đủ `hoi_phong` (`339`), `dan_duong` (`255`), `hoi_khoa` (`223`), `unknown` OOD (`125`) cho tới các lớp hiếm (`ho_tro_di_chuyen` `23`, `nhac_lai` `23`, `dieu_chinh_am_luong` `23`, `tiep_tuc` `23`). `WeightedNluTrainer` áp dụng trọng số cân bằng lớp trong dải **`[0.22, 3.27]`**.
- **Tách từ đồng nhất bằng `underthesea` (không phụ thuộc Java):** Trong Cell 3 trên Colab, lời gọi subprocess `VnCoreNLP-1.2.jar` trả mã lỗi `1` và hệ thống tự động chuyển sang **`underthesea` (`word_tokenize(..., format="text")`)**. Đây là lợi thế lớn khi triển khai trên robot Windows/Linux vì `underthesea` là thư viện thuần Python, loại bỏ hoàn toàn rủi ro lệch tokenization giữa train và phục vụ (train/serve skew) cũng như phụ thuộc `OpenJDK/pyjnius`.

---

## 2. Tối ưu Siêu tham số Optuna (`10` Trials) & Hiệu chỉnh Ngưỡng

Optuna tìm kiếm chỉ trên **Composite Validation Macro-F1 (`0.5 * Val Clean + 0.5 * Val Babble-10dB-2m`, `N=510`)** ([phobert_nlu_v2_optuna_trials.json](../../../data/audio/artifacts/evaluation/phobert_nlu_v2_optuna_trials.json)):

| Trial | Composite Val F1 | `learning_rate` | `batch_size` | `weight_decay` | `warmup_ratio` | `label_smoothing` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#9 (Chọn)** | **`95.62%`** | **`5.18e-5`** | **`16`** | `0.00012` | `0.0827` | `0.0569` |
| #1 | `95.56%` | `4.43e-5` | `16` | `0.03568` | `0.0718` | `0.0962` |
| #6 | `95.32%` | `3.90e-5` | `16` | `0.00103` | `0.0695` | `0.0302` |
| #8 | `95.13%` | `2.68e-5` | `16` | `0.00847` | `0.0959` | `0.0203` |
| #0 | `93.42%` | `3.57e-5` | `32` | `0.00895` | `0.1200` | `0.0553` |
| #2 | `93.33%` | `3.00e-5` | `32` | `0.04195` | `0.1461` | `0.0009` |
| #5..#3 *(4 trials còn lại)* | `84.32%–91.35%` | `1.15e-5–2.04e-5` | `32` | `0.0159–0.0474` | `0.080–0.143` | `0.016–0.094` |

- **Quy luật rõ rệt:** Toàn bộ **Top 4 trials (`95.13%–95.62%`) đều dùng `batch_size=16` và `lr >= 2.68e-5`** — cập nhật gradient dày hơn trên `1,504` mẫu Hybrid giúp Transformer thích nghi nhiễu ASR tốt hơn hẳn `batch_size=32` (`84%–93%`).
- **Hiệu chỉnh ngưỡng tin cậy (`unknown` threshold):** Khi quét ngưỡng `[0.30..0.90]` trên `510` mẫu `Val` + `21` mẫu `Val OOD`, **`conf_threshold = 0.35`** cho Macro-F1 cao nhất (**`95.22%`**) thay cho `0.60` mặc định, nhờ vậy tránh bỏ sót các câu nhiễu đúng nghĩa nhưng có entropy softmax cao hơn nhẹ.

![Optuna 10 trials và ảnh hưởng của Learning Rate / Batch Size](figures/02_v2_results/01_optuna_10trials_and_batch_effect.png)

---

## 3. So sánh 4 Mô hình trên Held-Out Gold Test (`265` Mẫu, 5 Tầng ASR)

Kết quả từ [phobert_nlu_v2_results_and_cv.json](../../../data/audio/artifacts/evaluation/phobert_nlu_v2_results_and_cv.json) đối chiếu trực tiếp với [nlu_baselines_gold_v2_asr.json](../../../data/audio/artifacts/evaluation/nlu_baselines_gold_v2_asr.json):

| Tầng Đầu vào (LoRA v2 ASR) | Rule (G14) Acc / F1 | G19 PhoBERT *(Unseg.)* Acc / F1 | TF-IDF + LogReg Acc / F1 | **PhoBERT NLU v2 Acc / F1** | Unknown Rate (v2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (`WER 0%`) | `93.58% / 96.48%` | `94.34% / 95.82%` | `96.98% / 98.93%` | **`99.25% / 99.35%`** | `0.00%` |
| **`asr_clean_1m`** (`WER 1.87%`) | `93.21% / 96.45%` | `94.72% / 95.61%` | `96.60% / 98.34%` | **`98.87% / 98.91%`** | `0.00%` |
| **`asr_babble_20dB_1m`** (`WER 2.28%`) | `92.83% / 95.89%` | `93.96% / 95.81%` | `96.23% / 97.46%` | **`98.49% / 98.42%`** | `0.00%` |
| **`asr_babble_10dB_2m`** (`WER 11.05%`) | `85.66% / 90.47%` | `89.06% / 89.85%` | `92.83% / 95.19%` | **`93.21% / 93.24%`** | `1.13%` |
| **`asr_babble_5dB_3m`** (`WER 86.85%`) | `34.34% / 32.79%` | `34.34% / 32.67%` | `35.47% / 37.91%` | **`36.23% / 35.53%`** | `5.66%` |

- **Vượt mọi đối thủ trên 5/5 tầng Accuracy:** Trên câu chuẩn và ASR `1 m`, **PhoBERT NLU v2** chỉ sai **`2–4 / 265` câu** (`99.25%` GT, **`98.87%` ASR Clean**, **`98.49%` Babble 20dB** — cao hơn `Rule-Based G14` tới **`+5.66 pp`**). Ngay cả ở sảnh ồn nặng `babble_10dB_2m`, mô hình vẫn giữ **`93.21%`** Accuracy (**`+7.55 pp`** vs Rule, **`+4.15 pp`** vs G19 PhoBERT).

![So sánh Accuracy và Macro-F1 giữa 4 mô hình trên 5 tầng Held-Out Gold Test](figures/02_v2_results/02_all_models_test_5tiers.png)

---

## 4. Kiểm định Chéo 5-Fold Speaker-Grouped CV (`18` Người Nói Lạ)

Thực hiện `GroupKFold(n_splits=5)` trên toàn bộ `1,201` câu nói thật từ `18` người nói không thuộc tập Test (giữ nguyên bộ template lọc trùng + OOD trong phần Train mỗi fold):

| Fold | Val Clips (`Speakers`) | Clean v2 ASR Acc / F1 | Babble 10 dB / 2 m ASR Acc / F1 |
| :---: | :---: | :---: | :---: |
| **Fold 1** | `240` (`3 spk`: `Le_Ha_Nam_50_M50`, `Le_Ha_Nu_28_F30_02`, `Phuong_Uyen_Nu_20`) | **`100.00% / 100.00%`** | `90.00% / 89.71%` |
| **Fold 2** | `231` (`4 spk`: `Le_Ha_Nam_20_A3`, `Le_Ha_Nam_20_A4`, `Le_Ha_Nam_30_M30`, `Le_Ha_Nu_20_B2`) | `98.70% / 99.08%` | `93.51% / 91.48%` |
| **Fold 3** | `230` (`3 spk`: `Hoang_Tuan_Nam_20`, `Le_Ha_Nam_18_A2`, `Le_Ha_Nu_20_B1`) | `99.57% / 99.70%` | `93.91% / 95.36%` |
| **Fold 4** | `254` (`4 spk`: `Khac_Nam_30_M30`, `Le_Ha_Nu_20_B`, `Le_Ha_Nu_20_B8`, `Le_Ha_Nu_30_F30_01`) | `99.61% / 99.86%` | **`98.03% / 98.50%`** |
| **Fold 5** | `246` (`4 spk`: `Khac_Nu_30_F30`, `Le_Ha_Nu_19_B3`, `Le_Ha_Nu_30_F30_03`, `Phuong_Uyen_Nam_10`) | `98.78% / 98.26%` | `94.72% / 93.99%` |
| **Trung bình (`Mean ± Std`)** | **`1,201` (`18` người nói lạ)** | **`99.33% ± 0.51%` Acc** (`99.38%` F1) | **`94.03% ± 2.57%` Acc** (`93.81%` F1) |

- **Ý nghĩa khoa học:** Độ lệch chuẩn trên tập sạch chỉ **`± 0.51%`** (dao động `98.70%–100.00%`), chứng minh PhoBERT NLU v2 hiểu ngữ nghĩa ổn định bất kể giọng/từ vựng của từng người nói lạ; ngay cả dưới nhiễu `babble_10dB_2m`, trung bình 5 fold đạt tới **`94.03% ± 2.57%`** (Fold 5 chứa giọng trẻ em 10 tuổi `Phuong_Uyen_Nam_10` vẫn đạt `94.72%` khi ồn).

![Kết quả 5-Fold Speaker-Grouped NLU Cross-Validation trên 18 người nói lạ](figures/02_v2_results/03_5fold_speaker_grouped_nlu_cv.png)

---

## 5. Lưu trữ Mô hình Cục bộ & Hướng dẫn Tích hợp

- Toàn bộ `10` tệp mô hình đã được nhập về [models/PhoBERT-base-v2-hospital-nlu/](../../../models/PhoBERT-base-v2-hospital-nlu/README.md) (`model.safetensors`: `540,078,752` bytes, gitignored theo quy tắc `D-003`; kèm `label_map.json`, `threshold.json` = `0.35`, `bpe.codes`, `vocab.txt`, `README.md`).
- **Bước triển khai tiếp theo trên nhánh tích hợp:** Cài `underthesea` vào môi trường Python của robot, cập nhật `sim_vision/python/nlu/segment.py` hỗ trợ `underthesea` không cần Java, trỏ `PHOBERT_FT_DIR` sang `models/PhoBERT-base-v2-hospital-nlu/` (và/hoặc phát hành lên Hugging Face Hub), rồi chạy lại benchmark E2E `--nlu phobert` kết hợp **LoRA v2 ASR**.
