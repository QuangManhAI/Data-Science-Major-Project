# 01_NLU_PLAN_AND_BASELINES.md — Kế hoạch Huấn luyện PhoBERT NLU v2 & Đánh giá 3 Baseline trên ASR LoRA v2

- **Motivation/Background**: Mô hình NLU `G19` hiện có tại [models_finetuned/phobert-intent/](../../../models_finetuned/phobert-intent/train_report.md) từng đạt `1.0000` Macro-F1 trên tập validation nhân tạo từ kịch bản mẫu, nhưng chưa bao giờ được huấn luyện hay kiểm chứng trên **lời nói tự nhiên của 23 người nói thật (`1,466` mẫu Gold)** và **lỗi nhận dạng thực tế từ ASR LoRA v2** (`1.87%` WER sạch $\rightarrow$ `11.05%` WER ở `babble 10 dB / 2 m`). Kiểm chứng ngay trên nhãn thật tiết lộ `Rule-Based G14` bỏ sót `6.4%–11.4%` câu tự nhiên ngay cả trên văn bản đúng 100%, còn `G19 PhoBERT` tụt xuống `85.49%–89.06%` dưới nhiễu `babble_10dB_2m`.
- **Purpose**: Xây dựng bộ dữ liệu **Hybrid NLU v2** (mẫu `seed.csv` lọc trùng Levenshtein + OOD `unknown` + dữ liệu thật `Gold Train` sạch & nhiễu LoRA v2, giữ tuyệt đối **0 rò rỉ người nói** sang `Gold Val 255` & `Gold Test 265`), đo đạc đầy đủ 3 đường cơ sở (`Rule-Based`, `TF-IDF + LogReg`, `G19 PhoBERT`) kèm trực quan hóa, và hoàn thiện notebook **Colab PhoBERT v2 + RDRSegmenter + Optuna HPO + Threshold Calibration + 5-Fold Speaker CV**.
- **Overview Pipeline**: `LoRA v2 ASR (clean + 10dB/20dB/5dB)` -> [benchmark_nlu_baselines.py](../../../src/data/nlu/benchmark_nlu_baselines.py) (xuất `gold_asr_v2_transcripts.csv` + `nlu_colab_bundle.zip` `63.6 KB`) -> Đo 3 Baseline (`Rule` / `TF-IDF` / `G19 PhoBERT`) -> [generate_nlu_baseline_viz.py](../../../src/data/nlu/generate_nlu_baseline_viz.py) -> Colab GPU T4 chạy [06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb) (`py_vncorenlp` + `Optuna 10 trials` + `Class-weighted CrossEntropy` + `Threshold Sweep` + `5-Fold CV`).
- **Detailed Plan**: §1 Kiến trúc & Lộ trình NLU v2; §2 Phân tích Dữ liệu Hybrid & Chống Rò rỉ; §3 Kết quả 3 Đường Cơ sở trên Gold Val & Test; §4 Thiết kế Fine-Tune PhoBERT v2 (RDRSegmenter, Optuna, Threshold, 5-Fold CV); §5 Hướng dẫn Chạy trên Google Colab.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [seed.csv](../../../data/nlu/seed.csv), [benchmark_nlu_baselines.py](../../../src/data/nlu/benchmark_nlu_baselines.py), [generate_nlu_baseline_viz.py](../../../src/data/nlu/generate_nlu_baseline_viz.py), [nlu_baselines_gold_v2_asr.json](../../../data/audio/artifacts/evaluation/nlu_baselines_gold_v2_asr.json), [06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb), [phobert_intent.py](../../../sim_vision/python/nlu/phobert_intent.py).
- **Created**: 2026-12-04T00:04:00+07:00
- **Last Updated**: 2026-12-04T07:02:00+07:00

---

[STATUS: COMPLETED] — Xem báo cáo kết quả huấn luyện chính thức tại [02_PHOBERT_NLU_V2_RESULTS.md](02_PHOBERT_NLU_V2_RESULTS.md).

## Mục lục

- [1. Kiến trúc & Lộ trình Huấn luyện NLU v2 (20 Intents)](#1-kiến-trúc--lộ-trình-huấn-luyện-nlu-v2-20-intents)
- [2. Thiết kế Dữ liệu Hybrid & Rào chắn Chống Rò rỉ](#2-thiết-kế-dữ-liệu-hybrid--rào-chắn-chống-rò-rỉ)
- [3. Kết quả Thực nghiệm 3 Baseline trên Gold Val & Gold Test](#3-kết-quả-thực-nghiệm-3-baseline-trên-gold-val--gold-test)
- [4. Thiết kế Fine-Tune PhoBERT v2 trên Google Colab](#4-thiết-kế-fine-tune-phobert-v2-trên-google-colab)
- [5. Hướng dẫn Chạy Notebook Colab NLU v2](#5-hướng-dẫn-chạy-notebook-colab-nlu-v2)

---

## 1. Kiến trúc & Lộ trình Huấn luyện NLU v2 (20 Intents)

```mermaid
flowchart TD
    S["seed.csv (100 mẫu, 20 lớp gồm unknown) + hospital_map.json + OOD unknown"] --> F["Lọc Levenshtein >= 0.90 khỏi Gold Val/Test (0 Rò rỉ Kịch bản)"]
    G["Gold Splits Tách Người nói (946 Train / 255 Val / 265 Test)"] -->|"ASR LoRA v2 CUDA FP16"| T["gold_asr_v2_transcripts.csv (3,462 dòng: clean & babble 5-20 dB)"]
    T -->|"Chỉ lấy Gold Train (946 GT + 946 clean ASR + 946 10dB ASR)"| H["Hybrid Train Pool (~20 lớp cân bằng bằng Class Weights)"]
    F --> H
    H --> RDR["py_vncorenlp (RDRSegmenter) -> VinAI PhoBERT-base-v2"]
    RDR --> OPT["Optuna HPO (10 Trials) Tối ưu 0.5*Clean + 0.5*Babble10dB Val Macro-F1"]
    OPT --> CAL["Huấn luyện Chính thức + Calibrate Ngưỡng unknown (0.30..0.90)"]
    CAL --> OUT["Xuất best_phobert_nlu_v2/ (tương thích 100% phobert_intent.py) + Test 5 Tầng + 5-Fold CV"]
```

---

## 2. Thiết kế Dữ liệu Hybrid & Rào chắn Chống Rò rỉ

- **Tại sao cần dữ liệu Hybrid?** Tập audio `Gold` gồm `1,466` câu trải trên **19 intent hành động** nhưng hoàn toàn không có nhãn **`unknown` (OOD)**, và phân bố lớp khá lệch (`hoi_phong`: `164` câu Train vs `ho_tro_di_chuyen`: `15`, `dieu_chinh_am_luong`: `17`, `nhac_lai`: `20`).
- **Kết hợp có kiểm soát:**
  1. **Nhánh mẫu & OOD:** Khai triển slot từ `seed.csv` (`100` câu cho đủ **20 lớp**) + câu hỏi ngoài miền (`thời tiết`, `giá vàng`...) & âm tiết vô nghĩa làm lớp **`unknown`**, sau đó dùng `rapidfuzz.distance.Levenshtein` loại bỏ mọi câu có độ tương đồng chuẩn hóa $\ge 0.90$ với `Gold Val` hoặc `Gold Test`.
  2. **Nhánh lời nói thật + lỗi ASR v2:** Gắn `Gold Train` (`946` mẫu từ `13` người nói) ở cả 3 dạng (`GT sạch`, `ASR LoRA v2 clean_1m`, `ASR LoRA v2 babble_10dB_2m`), giữ `Gold Val (255)` và `Gold Test (265)` hoàn toàn bất khả xâm phạm (`0` trùng lặp người nói).

![Phân bố 20 intent trên Gold Train/Val/Test và seed.csv](figures/01_baselines/01_intent_distribution_gold_and_seed.png)

---

## 3. Kết quả Thực nghiệm 3 Baseline trên Gold Val (`255`) & Gold Test (`265`)

Script [benchmark_nlu_baselines.py](../../../src/data/nlu/benchmark_nlu_baselines.py) đã suy luận toàn bộ `3,462` lượt bằng **LoRA v2 ASR** (`models/PhoASR-whisper-small-hospital-merged/`) và chấm cả 3 baseline ([nlu_baselines_gold_v2_asr.json](../../../data/audio/artifacts/evaluation/nlu_baselines_gold_v2_asr.json)):

| Tập & Tầng Đầu vào (LoRA v2 ASR) | Rule-Based (G14) Acc / F1 | **TF-IDF + LogReg (Train+Seed)** Acc / F1 | G19 PhoBERT *(Unseg. Win)* Acc / F1 |
| :--- | :---: | :---: | :---: |
| **Val — `gt_clean`** (`N=255`, WER 0%) | `88.63% / 91.36%` | **`97.25% / 99.04%`** | `94.51% / 95.79%` |
| **Val — `asr_clean_1m`** | `87.06% / 90.26%` | **`96.08% / 98.07%`** | `94.90% / 96.40%` |
| **Val — `asr_babble_10dB_2m`** | `77.65% / 81.05%` | **`89.41% / 92.47%`** | `85.49% / 86.49%` |
| **Test — `gt_clean`** (`N=265`, WER 0%) | `93.58% / 96.48%` | **`96.98% / 98.93%`** | `94.34% / 95.82%` |
| **Test — `asr_clean_1m`** (WER `1.87%`) | `93.21% / 96.45%` | **`96.60% / 98.34%`** | `94.72% / 95.61%` |
| **Test — `asr_babble_20dB_1m`** (WER `2.28%`) | `92.83% / 95.89%` | **`96.23% / 97.46%`** | `93.96% / 95.81%` |
| **Test — `asr_babble_10dB_2m`** (WER `11.05%`) | `85.66% / 90.47%` | **`92.83% / 95.19%`** | `89.06% / 89.85%` |
| **Test — `asr_babble_5dB_3m`** (WER `86.85%`) | `34.34% / 32.79%` | **`35.47% / 37.91%`** | `34.34% / 32.67%` |

![So sánh 3 baseline NLU trên 5 tầng dữ liệu Held-Out Test](figures/01_baselines/02_nlu_baselines_across_asr_conditions.png)

### Phát hiện Cốt lõi từ 3 Baseline
1. **Khoảng trống lớn của `Rule-Based G14` (`6.4%–11.4%` ngay cả trên GT sạch):** Khác với phép đo agreement trước đây (so sánh luật với chính luật), khi đối chiếu với **nhãn intent thực của 23 người nói**, nhiều cách hỏi tự nhiên (`tien_ich` F1 chỉ `~78%` khi ồn, `nhac_lai` `~75%`, `thoi_gian_cho`) trượt khỏi từ khóa cứng và bị gán `unknown`.
2. **Sức mạnh của thích nghi dữ liệu thật (`TF-IDF + LogReg` vượt cả `G19 PhoBERT`):** Việc cho mô hình học trực tiếp trên `Gold Train` + `v2 babble_10dB_2m ASR` giúp `TF-IDF + LogReg` đạt **`92.83%` Accuracy / `95.19%` Macro-F1** dưới nhiễu `10 dB / 2 m` (cao hơn `+7.17 pp` so với Rule và `+3.77 pp` so với `G19 PhoBERT`, vốn bị lệch miền văn nói tự nhiên và thiếu tách từ `RDRSegmenter` trên Windows).
3. **Mục tiêu cho `PhoBERT v2` trên Colab:** Với ngữ cảnh sâu hơn TF-IDF bag-of-words và tách từ chuẩn `py_vncorenlp`, `PhoBERT v2` cần vượt mốc **`96.60%` clean Test** và **`92.83%` (`95.19%` F1) ở `babble_10dB_2m`**, đặc biệt nâng F1 của các lớp yếu (`nhac_lai`, `gap_nhan_vien`, `tien_ich`, `khong_ho_tro`).

![F1 từng intent trên tập Test v2 ASR babble_10dB_2m giữa 3 baseline](figures/01_baselines/03_per_intent_f1_noisy_comparison.png)

---

## 4. Thiết kế Fine-Tune PhoBERT v2 trên Google Colab

Notebook [06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb) (`9` cells) cài đặt đầy đủ:
- **Tách từ chuẩn `VnCoreNLP RDRSegmenter`:** Cài đặt `openjdk-17-jre-headless` + `py_vncorenlp` ngay trong Cell 2–3 để đồng nhất 100% với `sim_vision/python/nlu/segment.py` khi chạy thực tế trên robot.
- **Cân bằng 20 lớp + Regularization:** Dùng `WeightedNluTrainer` (`CrossEntropyLoss` với `class_weight` kẹp tối đa `6×` + `label_smoothing`) để bảo vệ các lớp ít mẫu (`ho_tro_di_chuyen`, `nhac_lai`, `dieu_chinh_am_luong`).
- **Optuna HPO (`10` trials) tối ưu Composite Val Macro-F1 (`0.5 * Val Clean + 0.5 * Val Babble-10dB-2m`):** Tự động dò `learning_rate (1e-5..6e-5)`, `weight_decay`, `warmup_ratio`, `label_smoothing` và `batch_size (16/32)`, lưu SQLite trên Drive.
- **Threshold Calibration (`0.30..0.90`):** Quét ngưỡng tin cậy trên cả `Val Clean/Noisy` lẫn `Val OOD unknown`, xuất bộ tệp chuẩn (`model.safetensors`, `label_map.json`, `threshold.json`) thả trực tiếp vào `models_finetuned/phobert-intent/`.
- **Kiểm định Chéo `5-Fold Speaker-Grouped CV` (`Cell 8`):** Chạy `GroupKFold(n_splits=5)` trên toàn bộ `18` người nói không thuộc Test (`1,201` mẫu) để chứng minh tính ổn định.

---

## 5. Hướng dẫn Chạy Notebook Colab NLU v2

1. Tải tệp `data/nlu/nlu_colab_bundle.zip` (`63.6 KB`, vừa được tạo bởi `benchmark_nlu_baselines.py`) lên Google Drive tại đường dẫn **`MyDrive/robo_hospital_nlu/nlu_colab_bundle.zip`**.
2. Mở [06_phobert_nlu_hospital_colab_optuna.ipynb](../../../notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb) trên Google Colab (chọn **Runtime GPU T4**).
3. Chạy tuần tự **Cell 1 $\rightarrow$ Cell 8**. Toàn bộ mô hình tốt nhất (`best_phobert_nlu_v2/`), kết quả Test 5 tầng (`phobert_nlu_v2_test_results.json`) và 5-Fold CV (`nlu_cv_5fold_summary.json`) sẽ tự động lưu vào `MyDrive/robo_hospital_nlu/outputs/`.
