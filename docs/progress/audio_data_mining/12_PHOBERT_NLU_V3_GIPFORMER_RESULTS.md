# 12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md — Kết quả Fine-Tune PhoBERT-base-v2 NLU (v3.1) cho Đầu vào `Gipformer-1.5-Hospital v2`

- **Motivation/Background**: Sau khi [`Gipformer-1.5-Hospital v2 INT8`](https://huggingface.co/TDV/gipformer1.5-hospital-vi) vượt trội `PhoASR LoRA v2` trong [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), bản **PhoBERT NLU v2** cũ ([02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md)) vẫn chịu lệch phân bố lỗi Whisper vs. Zipformer RNN-T và khả năng từ chối OOD thấp (`52.38%`). Nhóm triển khai kế hoạch [11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md](11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md) qua Google Colab GPU để tinh chỉnh thế hệ **PhoBERT NLU v3** (v3.0 và bản cải tiến **v3.1**) khớp đúng phân bố lỗi thực tế của `Gipformer-1.5-Hospital v2`.
- **Purpose**: Ghi nhận đầy đủ quy trình dữ liệu 3 tầng chống rò rỉ, kết quả tối ưu Optuna (`12` trials), hiệu chỉnh Temperature Scaling + ngưỡng `threshold.json`, đối chiếu 4 chiều (**`PhoASR LoRA v2 + v2`** vs **`Gipformer INT8 + v2 / v3 / v3.1`**) trên Held-Out Gold Test (`N=265 x 5` tầng) và 5-Fold Speaker-Grouped CV (`18` người nói, `1,201` mẫu), phân tích lỗi còn lại, xuất bản ONNX INT8 CPU và phát hành công khai lên Hugging Face ([`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3)).
- **Overview Pipeline**: `notworLe/robo-helper-hospital-vi-asr` (`946 Train / 255 Val / 265 Test`, 0 trùng người nói) -> Giải mã thực tế bằng `Gipformer-v2 INT8` & `Base` dưới `audio_sim` (`15/10/7 dB + Child`, chỉ trên `Train`) -> Hợp nhất **3-Tier Dataset + `946` câu `train_real_clean`** (`underthesea`) -> Colab GPU Optuna `12` trials (`Weighted CE + Clean-Gipformer R-Drop KL`, cổng cứng `7/7 cap_cuu`) -> Temperature `T=0.7415` & `conf_threshold=0.50` -> 5-Fold Speaker CV + Held-Out Gold Test 5 tầng -> Xuất ONNX INT8 (`129.56 MiB`) & phát hành HF.
- **Detailed Plan**: §1 Tóm tắt Điều hành; §2 Dữ liệu 3 Tầng & Chốt Chống Rò rỉ (v3 -> v3.1); §3 Optuna 12 Trials & Hiệu chỉnh Ngưỡng OOD; §4 Đối chiếu 4 Chiều trên Gold Test (`N=265 x 5`); §5 Kiểm định Chéo 5-Fold Speaker CV (`18` Người Nói); §6 Phân tích Lỗi Còn lại & Triển khai Cạnh (`0 MB` VRAM).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), [11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md](11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md), [02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md), [08_phobert_nlu_v3_gipformer_colab.ipynb](../../../notebooks/08_phobert_nlu_v3_gipformer_colab.ipynb), [plot_phobert_v3_comparison.py](../../../scripts/asr/plot_phobert_v3_comparison.py), [test_eval_v2_vs_v3.json](../../../experiments/results/phobert_v3_1/test_eval_v2_vs_v3.json), [cv_5fold_results.json](../../../experiments/results/phobert_v3_1/cv_5fold_results.json), [optuna_trials.json](../../../experiments/results/phobert_v3_1/optuna_trials.json), [threshold.json](../../../experiments/results/phobert_v3_1/threshold.json), [test_predictions_v3.csv](../../../experiments/results/phobert_v3_1/test_predictions_v3.csv), [`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3).
- **Created**: 2026-12-22T11:25:00+07:00
- **Last Updated**: 2026-12-22T11:25:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tóm tắt Điều hành](#1-tóm-tắt-điều-hành)
- [2. Thiết kế Dữ liệu 3 Tầng, Cải tiến v3.1 & Chốt Chống Rò rỉ](#2-thiết-kế-dữ-liệu-3-tầng-cải-tiến-v31--chốt-chống-rò-rỉ)
- [3. Tối ưu Siêu tham số Optuna (12 Trials) & Hiệu chỉnh Ngưỡng OOD](#3-tối-ưu-siêu-tham-số-optuna-12-trials--hiệu-chỉnh-ngưỡng-ood)
- [4. Đối chiếu 4 Chiều trên Held-Out Gold Test (`N=265 x 5` Tầng)](#4-đối-chiếu-4-chiều-trên-held-out-gold-test-n265-x-5-tầng)
- [5. Kiểm định Chéo 5-Fold Speaker-Grouped CV (`18` Người Nói Ngoài Test)](#5-kiểm-định-chéo-5-fold-speaker-grouped-cv-18-người-nói-ngoài-test)
- [6. Phân tích Lỗi Còn lại & Hồ sơ Triển khai Cạnh (`0 MB` VRAM)](#6-phân-tích-lỗi-còn-lại--hồ-sơ-triển-khai-cạnh-0-mb-vram)

---

## 1. Tóm tắt Điều hành

> [!IMPORTANT]
> **Kết luận sau v3.1:** Bộ đôi **`Gipformer-1.5-Hospital v2 INT8` + `PhoBERT NLU v3.1 (ONNX INT8)`** vượt trội hoàn toàn **`PhoASR LoRA v2 + PhoBERT v2`** về độ bền nhiễu, khả năng tổng quát hóa người nói lạ, an toàn từ chối OOD và tài nguyên triển khai:
> - **5-Fold Speaker CV (`18` người nói, `1,201` mẫu):** **`99.58% ± 0.45%`** trên Clean `1 m` và **`99.18% ± 1.23%`** trên `babble_10dB_2m` (**`+5.15 pp`**, độ lệch chuẩn giảm `2.1×` so với `PhoASR + v2` `94.03% ± 2.57%`).
> - **Held-Out Gold Test (`N=265`, 5 người nói lạ):** Đạt **`240/240 (100.0%)` trên toàn bộ 4 người lớn** ở cả `gt_clean`, `clean_1m` lẫn `babble_10dB_2m`; vượt `PhoASR + v2` **`+4.53 pp` Acc / `+4.62 pp` F1** tại `babble_10dB_2m` (`97.74%` / `97.86%`, **`100.0%` `cap_cuu`**) và **`+9.81 pp`** tại `babble_5dB_3m` (`46.04%` vs `36.23%`).
> - **Từ chối OOD (`unknown`):** Tăng **`+19.05 pp`** (`52.38% -> 71.43%`) trên tập OOD độc lập và tăng từ chối an toàn các mảnh nát ở `5dB_3m` (`0.38% -> 10.19%`).
> - **Tài nguyên triển khai:** Toàn chuỗi **`STT + NLU` chỉ `~201.3 MiB` (`71.8 MiB` Gipformer + `129.56 MiB` PhoBERT `model.int8.onnx`), chạy `0 MB` VRAM** (`5×` nhẹ hơn `~1.02 GB` / `~1.6 GB` VRAM của stack `PhoASR + v2`).
> - **Phát hành Hugging Face:** [`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3) (public: PyTorch `model.safetensors`, `model.int8.onnx`, `threshold.json`, `label_map.json` và 7 biểu đồ).

---

## 2. Thiết kế Dữ liệu 3 Tầng, Cải tiến v3.1 & Chốt Chống Rò rỉ

Toàn bộ pipeline chạy trong [08_phobert_nlu_v3_gipformer_colab.ipynb](../../../notebooks/08_phobert_nlu_v3_gipformer_colab.ipynb) trên Google Colab GPU, với **100% đầu vào tải từ Hugging Face Hub** ([`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr), [`TDV/gipformer1.5-hospital-vi`](https://huggingface.co/TDV/gipformer1.5-hospital-vi), [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2)) và Google Drive chỉ lưu đầu ra:

- **3 chốt chống rò rỉ (`Gate #1–#3`):**
  1. **Gate #1 (Speaker & ID isolation):** `0` giao nhau người nói hay `sample_id` giữa `Train (13 spk / 946)`, `Val (5 spk / 255)`, và `Test (5 spk / 265)`. Pool babble của split nào chỉ trộn từ người nói *trong chính split đó*.
  2. **Gate #2 (Template similarity filter):** Mọi mẫu Tier-1 tổng hợp được lọc `Levenshtein.normalized_similarity < 0.90` trước **cả `Val` và `Test` GT**; tập `OOD unknown` tách riêng biệt cho `Train / Val / Test`.
  3. **Gate #3 (No clean Train decoding):** Tier-2 chỉ giải mã `Train` dưới nhiễu `audio_sim` mạnh hơn (`15/10/7 dB + Child Pitch-Shift`) bằng cả `Gipformer-v2 INT8` lẫn `Gipformer-1.5 Base`, trích có kiểm soát `<= 60` mảnh nát `5 dB` không chứa từ khóa về `unknown`.
- **Nâng cấp từ v3.0 sang v3.1:**
  1. Bổ sung đầy đủ **`946` câu thoại sạch thực tế (`train_real_clean`)** của `Train` (+ biến thể Tier-3 rớt tiền tố `p=0.15`) vào `df_t1` và từng fold của 5-Fold Speaker CV (`0` rò rỉ người nói).
  2. Khóa trần quét ngưỡng tin cậy ở `[0.30..0.65]` kèm ràng buộc sụt giảm độ chính xác `Val Clean <= 0.4%` để tránh ngưỡng quá gắt `0.85` của v3.0 làm rơi các câu hợp lệ (như `K09_r`).
  3. Đồng bộ tách từ bằng `underthesea` (`word_tokenize(..., format="text")`) đúng hệt runtime [segment.py](../../../sim_vision/python/nlu/segment.py).

![Phân phối dữ liệu 3 tầng theo 20 intent và histogram WER Tier-2 của Gipformer](figures/12_phobert_nlu_v3_gipformer/01_dataset_3tier_eda.png)

---

## 3. Tối ưu Siêu tham số Optuna (`12` Trials) & Hiệu chỉnh Ngưỡng OOD

Từ [optuna_trials.json](../../../experiments/results/phobert_v3_1/optuna_trials.json) (mỗi trial tối ưu **Weighted CE + Clean-Gipformer R-Drop KL Consistency** với hàm mục tiêu `0.45*F1(Val Gip-Clean) + 0.45*F1(Val Gip-10dB) + 0.10*F1(Val OOD)` và **cổng an toàn cứng `7/7 cap_cuu` trên `Val Clean`**):

| Trial | Composite Val F1 | `cleanF1` | `10dBF1` | `oodF1` | `lr` | `rdrop_alpha` | `t2_ratio` | `label_smoothing` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#0 *(Chọn)*** | **`0.9263`** | `0.9834` | `0.9603` | **`0.5161`** | `3.47e-05` | `0.16` | `0.40` | `0.068` |
| #4 | `0.9202` | `0.9924` | `0.9702` | `0.3704` | `3.73e-05` | `0.34` | `0.36` | `0.061` |
| #9 | `0.9163` | `0.9866` | `0.9702` | `0.3571` | `4.22e-05` | `0.12` | `0.45` | `0.036` |
| #1 | `0.9095` | `0.9937` | `0.9740` | `0.2400` | `2.63e-05` | `0.11` | `0.64` | `0.077` |
| #6 | `0.9092` | `0.9937` | `0.9735` | `0.2400` | `3.26e-05` | `0.15` | `0.50` | `0.055` |

- **Hiệu chỉnh xác suất ([threshold.json](../../../experiments/results/phobert_v3_1/threshold.json)):** Temperature Scaling đạt **`T = 0.7415`**; ngưỡng tin cậy được chọn là **`conf_threshold = 0.50`** (giảm từ `0.85` ở v3.0), giúp **`val_macro_f1_with_threshold = 0.9460`** (tăng so với `0.9389` không ngưỡng và `0.9394` ở v3.0) đồng thời giữ **`100% cap_cuu` (`7/7`)**.

![Quỹ đạo tối ưu 12 trials Optuna và bề mặt siêu tham số alpha vs t2_ratio](figures/12_phobert_nlu_v3_gipformer/02_optuna_12trials.png)

![Đường cong hiệu chỉnh Temperature Scaling và quét ngưỡng OOD threshold](figures/12_phobert_nlu_v3_gipformer/03_threshold_calibration.png)

---

## 4. Đối chiếu 4 Chiều trên Held-Out Gold Test (`N=265 x 5` Tầng)

Số liệu trích trực tiếp từ [test_eval_v2_vs_v3.json](../../../experiments/results/phobert_v3_1/test_eval_v2_vs_v3.json), kết quả v3.0 và [02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md):

| Tầng Đầu vào (`Gold Test N=265`) | `PhoASR v2` + **PhoBERT v2** *(GPU)* | `Gip-INT8` + **PhoBERT v2** | `Gip-INT8` + **PhoBERT v3** *(thr `0.85`)* | **`Gip-INT8` + PhoBERT v3.1** *(thr `0.50`)* | Delta (`v3.1` vs `PhoASR+v2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (`WER 0%`) | **`99.25%`** / **`99.35%`** | **`99.25%`** / **`99.35%`** | `98.11%` / `99.07%` | `98.87%` / **`99.33%`** | `-0.38 pp` Acc / `-0.02 pp` F1 |
| **`clean_1m`** | **`98.87%`** / **`98.91%`** | `97.36%` / `97.11%` | `97.36%` / `97.82%` | `97.36%` / `97.43%` | `-1.51 pp` *(7/7 lỗi ở trẻ em)* |
| **`babble_20dB_1m`** | **`98.49%`** / **`98.42%`** | `97.36%` / `97.29%` | `97.36%` / `97.57%` | **`97.74%`** / **`97.59%`** | `-0.75 pp` |
| **`babble_10dB_2m`** *(Sảnh ồn)* | `93.21%` / `93.24%` *(`88.9%` cap_cuu)* | **`98.11%`** / `97.72%` | `96.98%` / `97.51%` | `97.74%` / **`97.86%`** *(**`100%`** cap_cuu)* | **`+4.53 pp` Acc / `+4.62 pp` F1** |
| **`babble_5dB_3m`** *(Cực nhiễu)* | `36.23%` / `35.53%` *(`5.66%` unk)* | `44.53%` / `42.92%` *(`0.38%` unk)* | `45.66%` / `44.12%` *(`11.70%` unk)* | **`46.04%`** / **`45.49%`** *(`10.19%` unk)* | **`+9.81 pp` Acc / `+9.96 pp` F1** |
| **Held-Out OOD `unknown` Recall** | `52.38%` | `52.38%` | **`71.43%`** | **`71.43%`** | **`+19.05 pp`** |

![So sánh 5 tầng giữa Rule G14, PhoBERT v2 và PhoBERT v3.1 cùng ma trận nhầm lẫn tại babble_10dB_2m](figures/12_phobert_nlu_v3_gipformer/05_test_v2_vs_v3_and_cm.png)

![So sánh 4 chiều STT+NLU trên Held-Out Gold Test (N=265)](figures/12_phobert_nlu_v3_gipformer/06_four_way_gold_test_comparison.png)

---

## 5. Kiểm định Chéo 5-Fold Speaker-Grouped CV (`18` Người Nói Ngoài Test)

Kết quả từ [cv_5fold_results.json](../../../experiments/results/phobert_v3_1/cv_5fold_results.json) (mỗi fold lọc riêng Tier-1 và chỉ dùng Tier-2 từ `fold_train_spks`, tuyệt đối `0` rò rỉ người nói):

| Fold | Số mẫu (`Speakers`) | Clean `1 m` Acc / Macro-F1 | `babble_10dB_2m` Acc / Macro-F1 |
| :---: | :---: | :---: | :---: |
| **Fold 1** | `240` (`3 spk`: `M50`, `F30_03`, `PU_Nu_20`) | **`100.00% / 100.00%`** | **`100.00% / 100.00%`** |
| **Fold 2** | `231` (`4 spk`: `A4`, `B3`, `B2`, `F30_02`) | `99.57% / 99.21%` | `99.57% / 99.21%` |
| **Fold 3** | `230` (`3 spk`: `A2`, `A3`, `M30`) | `99.57% / 99.76%` | `99.57% / 99.76%` |
| **Fold 4** | `254` (`4 spk`: `HT_Nam_20`, `Khac_M30`, `B`, `B8`) | **`100.00% / 100.00%`** | **`100.00% / 100.00%`** |
| **Fold 5** | `246` (`4 spk`: `Khac_F30`, `B1`, `F30_01`, `PU_Nam_10`) | `98.78% / 98.94%` | `96.75% / 96.05%` |
| **Trung bình (`Mean ± Std`)** | **`1,201` (`18` người nói lạ)** | **`99.58% ± 0.45%`** | **`99.18% ± 1.23%`** |
| *Đối chứng `PhoASR + v2`* | *`1,201` (`18` người nói lạ)* | *`99.33% ± 0.51%`* | *`94.03% ± 2.57%`* |

![Biểu đồ 5-Fold Speaker-Grouped CV trên 18 người nói ngoài Test](figures/12_phobert_nlu_v3_gipformer/04_5fold_speaker_cv.png)

![Tổng hợp 5-Fold CV, OOD unknown rejection và footprint triển khai](figures/12_phobert_nlu_v3_gipformer/07_cv_ood_footprint.png)

---

## 6. Phân tích Lỗi Còn lại & Hồ sơ Triển khai Cạnh (`0 MB` VRAM)

- **Người lớn (`240 / 240` = `100.0%`):** **0 lỗi** trên toàn bộ 4 người lớn chưa thấy ở `gt_clean`, `clean_1m` lẫn `babble_10dB_2m`.
- **100% lỗi còn lại rơi vào giọng bé gái 10 tuổi `Phuong_Uyen_Nu_10` (`K01..K13`):**
  - `K09_r` (`"dẫn con ra quầy đăng ký được không"`) đã được sửa đúng ở v3.1 nhờ hạ ngưỡng về `0.50`.
  - Tại `babble_10dB_2m`, cả `6/6` lỗi còn lại (`C07_r`, `K01_r`, `K04_r`, `K05_r`, `K11_r`, `K13_r`) đều xuất phát từ lỗi giải mã âm học nặng của `Gipformer-v2` (ví dụ: `"chuyển tiền được không"`, `"bố tôi không đi làm được rồi"`, `"cho tôi hỏi lấy tổng không ạ"`). Điều này khẳng định **PhoBERT NLU v3.1 đã chạm trần âm học của `Gipformer-v2`**; mọi cải tiến tiếp theo cho giọng trẻ em cần đi từ huấn luyện lại `Gipformer v2.1` (giảm cường độ `pitch_shift` tổng hợp).
- **Hồ sơ triển khai cạnh & phát hành Hugging Face:**
  - **Repo công khai:** [`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3) (chứa trọng số PyTorch `model.safetensors`, tokenizer, `label_map.json`, `threshold.json`, bản **`onnx/model.int8.onnx` (`129.56 MiB`)** kèm `SHA256SUMS.txt` và 7 biểu đồ `figures/01..07.png`).
  - **Tổng dung lượng toàn stack `STT + NLU`:** **`~201.3 MiB`** (`71.8 MiB` Gipformer INT8 + `129.56 MiB` PhoBERT INT8), **`0 MB` VRAM**.
