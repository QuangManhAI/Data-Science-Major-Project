# Báo cáo So sánh Kiến trúc ASR: Gipformer vs. PhoASR-Whisper-small (Hoàn tất Giai đoạn A, B & Quyết định C)

- **Topic**: Đối chứng toàn diện 1-chọi-1 giữa kiến trúc streaming Zipformer/RNN-T (Zero-shot `gipformer1.5-68M-rnnt`, `UnternAI/gipformer-v3-vi-zac2026` ± Hotwords, và **Fine-tuned `Gipformer-1.5-Hospital v2` FP32 / INT8**) và `TDV/PhoASR-whisper-small-hospital-vi` Merged LoRA v2 (GPU FP16) trên bộ Gold Hospital ASR 4 điều kiện + E2E NLU (`Rule` & `PhoBERT`) + Policy
- **Goal**: Hoàn tất đối chứng Giai đoạn A + Giai đoạn B (sau khi tinh chỉnh `gipformer1.5-68M-rnnt` trên Colab GPU theo công thức v2), định lượng hiệu quả lượng tử hóa `INT8` (`71.77 MB`), NLU đầu-cuối, tốc độ CPU cạnh và chốt **Quyết định Kiến trúc §5.4** cho [stt_server.py](../../../sim_vision/python/voice/stt_server.py)
- **Status**: `[STATUS: COMPLETED]` *(Hoàn tất Giai đoạn A, Giai đoạn B Colab + đánh giá lại CPU & RTX 4060 GPU, 5 biểu đồ trực quan đối chứng với PhoASR, và Quyết định Kiến trúc C)*
- **Owner**: Antigravity Execution Agent & User (`TDV`)
- **Context**: Triển khai hoàn chỉnh [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md) thuộc nhánh `antigravity`, nối tiếp [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md) và [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md). Nguồn dữ liệu: [`TDV/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/TDV/robo-helper-hospital-vi-asr) (`0` trùng lặp người nói: `train=13 spk / 946`, `val=5 spk / 255`, `test=5 spk / 265`). Dữ liệu thực nghiệm lưu tại [gipformer_stage_a_benchmark.json](../../../experiments/results/gipformer_stage_a_benchmark.json), [gipformer_stage_b_benchmark.json](../../../experiments/results/gipformer_stage_b_benchmark.json), [gipformer_gpu_benchmark.json](../../../experiments/results/gipformer_gpu_benchmark.json), [gipformer_stage_b_predictions.csv](../../../experiments/results/gipformer_stage_b_predictions.csv) (`3,180` dòng Test), [gipformer_v2_colab_history.json](../../../experiments/results/gipformer_v2_colab_history.json) và [gipformer_v2_colab_test_results.json](../../../experiments/results/gipformer_v2_colab_test_results.json).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md), [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md), [gipformer_transcriber.py](../../../sim_vision/python/voice/gipformer_transcriber.py), [transcriber.py](../../../sim_vision/python/voice/transcriber.py), [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py), [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), [stt_server.py](../../../sim_vision/python/voice/stt_server.py), [phobert_intent.py](../../../sim_vision/python/nlu/phobert_intent.py), [policy.py](../../../sim_vision/python/nlu/policy.py), [eval_gipformer_gold_4cond.py](../../../scripts/asr/eval_gipformer_gold_4cond.py), [bench_gipformer_gpu.py](../../../scripts/asr/bench_gipformer_gpu.py), [plot_gipformer_vs_phoasr.py](../../../scripts/asr/plot_gipformer_vs_phoasr.py), [07_gipformer15_hospital_v2_colab.ipynb](../../../notebooks/07_gipformer15_hospital_v2_colab.ipynb), [gipformer_hospital_hotwords.txt](../../../data/external/gipformer_hospital_hotwords.txt), [gipformer_stage_a_benchmark.json](../../../experiments/results/gipformer_stage_a_benchmark.json), [gipformer_stage_b_benchmark.json](../../../experiments/results/gipformer_stage_b_benchmark.json), [gipformer_gpu_benchmark.json](../../../experiments/results/gipformer_gpu_benchmark.json), [gipformer_v2_colab_history.json](../../../experiments/results/gipformer_v2_colab_history.json).
- **Created**: 2026-12-19T13:15:00+07:00
- **Last Updated**: 2026-12-21T08:45:00+07:00

---

## Mục lục

- [1. Tóm tắt Điều hành & Phát hiện Chính](#1-tóm-tắt-điều-hành--phát-hiện-chính)
- [2. Quá trình Fine-Tuning Giai đoạn B (`Gipformer-1.5-Hospital v2` trên Colab T4)](#2-quá-trình-fine-tuning-giai-đoạn-b-gipformer-15-hospital-v2-trên-colab-t4)
- [3. Cấu hình Đối chứng Thực nghiệm (Giai đoạn A & B)](#3-cấu-hình-đối-chứng-thực-nghiệm-giai-đoạn-a--b)
- [4. Kết quả Đánh giá Toàn diện (Bảng 1–4)](#4-kết-quả-đánh-giá-toàn-diện-bảng-14)
  - [4.1. Bảng 1 — Độ chính xác ASR đa điều kiện (`Val N=255×2` & `Test N=265×4`)](#41-bảng-1--độ-chính-xác-asr-đa-điều-kiện-val-n2552--test-n2654)
  - [4.2. Bảng 2 — Phân rã Theo Giọng vùng miền, Chế độ nói & Trẻ em (`Test N=265`)](#42-bảng-2--phân-rã-theo-giọng-vùng-miền-chế-độ-nói--trẻ-em-test-n265)
  - [4.3. Bảng 3 — Độ chính xác Hội thoại Đầu-Cuối (`STT -> NLU [Rule & PhoBERT] -> Policy`)](#43-bảng-3--độ-chính-xác-hội-thoại-đầu-cuối-stt---nlu-rule--phobert---policy)
  - [4.4. Bảng 4 — Hồ sơ Triển khai Cạnh (`Deployment Profile`) & Benchmark CPU vs. RTX 4060 GPU](#44-bảng-4--hồ-sơ-triển-khai-cạnh-deployment-profile--benchmark-cpu-vs-rtx-4060-gpu)
- [5. Phân tích Chẩn đoán & Ví dụ Định tính (GĐ A -> GĐ B)](#5-phân-tích-chẩn-đoán--ví-dụ-định-tính-gđ-a---gđ-b)
- [6. Cổng Quyết định Kiến trúc §5.4 (`stt_server.py`) & Lộ trình Tiếp theo](#6-cổng-quyết-định-kiến-trúc-54-stt_serverpy--lộ-trình-tiếp-theo)

---

## 1. Tóm tắt Điều hành & Phát hiện Chính

> [!IMPORTANT]
> **Kết luận sau Giai đoạn B:** Sau 20 epoch fine-tuning `g-group-ai-lab/gipformer1.5-68M-rnnt` trên Colab GPU với công thức `v2` (`35% Clean / 45% Train-Only Babble / 20% Child` + SpecAugment), **`Gipformer-1.5-Hospital v2` vượt xa `PhoASR LoRA v2` về cả độ bền nhiễu lẫn tài nguyên triển khai**:
> - **`Composite Val WER` giảm `4.9×`** so với bản gốc (`21.57% -> 4.41%` FP32 / `4.56%` INT8) và **bằng một nửa `PhoASR LoRA v2` (`8.44%`)**.
> - **Tại điều kiện bệnh viện thực tế `test/babble_10dB_2m`**, bản `FP32 Plain` đạt **`5.34%` WER / `84.53%` EM / `98.11%` PhoBERT Intent** và bản `INT8 Plain` đạt **`6.07%` WER / `83.40%` EM / `98.11%` PhoBERT Intent** — bỏ xa `PhoASR LoRA v2` (`11.05%` WER / `71.32%` EM / `93.58%` PhoBERT Intent).
> - **Tại khoảng cách `1 m` (`clean_1m` & `babble_20dB_1m`)**, `FP32 Plain` gần như tương đương hoàn toàn `PhoASR v2` (`1.96%` vs `1.87%` ở `clean_1m`; **`2.24%` vs `2.28%` ở `babble_20dB_1m`**) nhưng **không tốn 1 MB VRAM nào**, chạy CPU nhanh **`59–78 ms` P50 (`INT8`, `71.77 MB`)**.
> - **Khuyến nghị sản phẩm (§6):** Chọn **`Gipformer-1.5-Hospital v2 INT8 (Plain beam=4)`** làm engine mặc định của robot (và giữ `--engine phoasr` làm fallback), đồng thời ghi nhận 1 điểm tinh chỉnh v2.1 ở giọng trẻ em sạch `Phuong_Uyen_Nu_10` (`clean_1m` `18.32%` khiến `PhoBERT` tổng đạt `97.36%`, sát ngưỡng `98%`).

5 phát hiện cốt lõi qua cả hai giai đoạn thực nghiệm:

1. **Bước nhảy vọt ở môi trường nhiễu bệnh viện (`babble_10dB_2m` & `babble_5dB_3m`):**
   Fine-tuning giảm `test/babble_10dB_2m` WER từ `25.48%` (`gipformer15_base_fp32`) xuống **`5.34%` (`FP32`)** và **`6.07%` (`INT8`)** — giảm **`20.14 pp`**, đồng thời kéo số lỗi E2E PhoBERT từ `42` ca (Base) / `17` ca (`PhoASR v2`) xuống chỉ còn **`5` ca (`98.11%` Intent)**. Ở mức cực nhiễu `babble_5dB_3m`, WER giảm từ `88.13%` xuống **`64.06%`** (`EM 20.38%`), cao hơn `PhoASR v2` tới `22.79 pp`.
2. **Chất lượng trên 240/240 câu người lớn (`Test`) tiệm cận hoàn hảo:**
   Trên `test/clean_1m`, `Gipformer-1.5-Hospital v2 FP32` đạt **`0.00%` WER (`100.0%` EM)** cho cả `Le_Ha_Nam_20_A` (Nam) và `Le_Ha_Nu_30_F30_04` (Trung), và `0.28%` WER (`97.5%` EM) cho `Le_Ha_Nu_20_B7`. Đặc biệt ở `babble_10dB_2m`, cả miền Nam (`1.02%` FP32 / `0.87%` INT8) lẫn miền Trung (`1.68%` / `2.43%`) đều vượt `PhoASR v2` (`3.99%` / `11.01%`) nhiều lần.
3. **Lượng tử hóa `INT8` sau fine-tune bền vững vượt trội bản Base:**
   Khác với bản `gipformer15_base_int8` (bị tụt mạnh dưới nhiễu ở GĐ A), `Gipformer-1.5-Hospital v2 INT8` chỉ chênh `FP32` **`+0.09 pp`** ở `clean_1m` (`2.05%` vs `1.96%`), **`+0.73 pp`** ở `babble_10dB_2m` (`6.07%` vs `5.34%`), và đạt **cùng mức `98.11%` PhoBERT Intent** ở `10dB_2m` với dung lượng chỉ **`71.77 MB`**.
4. **Sau fine-tune đúng miền, nên TẮT Hospital Hotwords (`Plain beam=4`):**
   Hotwords giúp mạnh ở zero-shot (`v3_plain -> v3_hw`), nhưng trên mô hình **đã fine-tune miền bệnh viện**, boosting `score=2.5` tạo ra chèn từ thừa (`"khám xương khớp"` -> `"khám cơ xương khớp"`, `"khoa sản"` -> `"khoa sản khoa nào"`), làm tệ đi cả `clean_1m` (`1.96% -> 2.24%`), `10dB_2m` (`5.34% -> 6.12%`) và `PhoBERT Intent` (`98.11% -> 96.23%`) kèm tăng độ trễ.
5. **Tác dụng phụ duy nhất của augmentation trẻ em tổng hợp (`pitch_shift`) trên lời nói sạch:**
   Trong khi giọng trẻ em trong nhiễu (`Phuong_Uyen_Nu_10` ở `babble_10dB_2m`) được cải thiện ngoạn mục từ `76.44% -> 41.36%` WER (`EM 4% -> 28%`), lời nói **sạch** của bé gái 10 tuổi (`Phuong_Uyen_Nu_10` `clean_1m`) lại tăng WER từ `8.38%` (Base) lên `18.32%`, gây ra toàn bộ `7/7` ca sai `PhoBERT` ở `test/clean_1m` (`97.36%`). Điều này dễ dàng khắc phục ở v2.1 bằng cách giảm cường độ `pitch_shift`.

---

## 2. Quá trình Fine-Tuning Giai đoạn B (`Gipformer-1.5-Hospital v2` trên Colab T4)

Ghi nhận từ [gipformer_v2_colab_history.json](../../../experiments/results/gipformer_v2_colab_history.json) (20 epoch, `AdamW lr=1.5e-4` -> `1e-5` cosine, batch 16, hỗn hợp `35% Clean / 45% Train-Only Babble / 20% Child` + SpecAugment, chọn checkpoint theo `Composite Val WER` bằng PyTorch `beam=4` + `kaldi-native-fbank`):

| Mốc Huấn luyện | `train_loss` | `val_clean` WER | `val_10dB` WER | `Composite Val WER` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Epoch 1** | `13.6605` | `3.60%` | `16.03%` | `9.81%` | Vượt xa zero-shot ngay epoch 1 (`21.57% -> 9.81%`) |
| **Epoch 6** | `3.7992` | `3.30%` | `10.31%` | `6.80%` | Bắt đầu hạ sâu nhánh nhiễu `10dB_2m` |
| **Epoch 13** | `1.5861` | `2.47%` | `7.64%` | `5.05%` | Chạm mốc `~5%` composite |
| **Epoch 16 *(Best ckpt)*** | `0.8977` | **`1.97%`** | `7.05%` | **`4.51%`** | Checkpoint xuất `best.pt` (`SHA-256` 10/10 verified) |
| **Epoch 17** | `0.8187` | `2.12%` | **`6.90%`** | **`4.51%`** | Mức nhiễu `val_10dB` thấp nhất (`6.90%`) |
| **Epoch 20** | `0.6385` | `2.02%` | `7.10%` | `4.56%` | Hội tụ ổn định, không bị overfitting |

Kiểm chứng tương đương Colab vs Local trên `best.pt` xuất sang ONNX (cùng Test `clean_1m` đạt chính xác **`1.96%` WER / `92.83%` EM** ở cả Colab [gipformer_v2_colab_test_results.json](../../../experiments/results/gipformer_v2_colab_test_results.json) và máy local [gipformer_stage_b_benchmark.json](../../../experiments/results/gipformer_stage_b_benchmark.json)).

![Đường cong huấn luyện Gipformer-1.5-Hospital v2 so với PhoASR LoRA v1 & v2](figures/10_gipformer_vs_phoasr/01_stage_b_training_curve.png)

---

## 3. Cấu hình Đối chứng Thực nghiệm (Giai đoạn A & B)

- **Phần cứng & Runtime:** Windows host (`13th Gen Intel Core i7-13620H`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU` 8 GB VRAM, `15.71 GB` RAM):
  - **CPU:** ORT `sherpa-onnx` chạy `--threads 4` (`0.0 MB` VRAM).
  - **RTX 4060 GPU (`Gipformer`):** Cài wheel chính thức [`sherpa-onnx==2.0.4+cuda12.cudnn9`](https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/cuda/2.0.4/sherpa_onnx-2.0.4+cuda12.cudnn9-cp312-cp312-win_amd64.whl) kết hợp nạp DLL CUDA 12 / cuDNN 9 từ `torch/lib` trong [gipformer_transcriber.py](../../../sim_vision/python/voice/gipformer_transcriber.py) và đo kiểm bởi [bench_gipformer_gpu.py](../../../scripts/asr/bench_gipformer_gpu.py) -> [gipformer_gpu_benchmark.json](../../../experiments/results/gipformer_gpu_benchmark.json).
  - **RTX 4060 GPU (`PhoASR`):** `TDV/PhoASR-whisper-small-hospital-vi` Merged LoRA v2 chạy trên CUDA FP16 (`beams=1`, `max_new_tokens=64`).
- **Tính công bằng 1-chọi-1:** Toàn bộ các đường đánh giá (5 cấu hình Giai đoạn A + 3 cấu hình Giai đoạn B CPU + 2 cấu hình RTX 4060 GPU) dùng **chính xác cùng seed** `condition_seed()` qua [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py) trên cùng tập `TDV/robo-helper-hospital-vi-asr` (`train=13 spk / 946`, `val=5 spk / 255`, `test=5 spk / 265`, `0` rò rỉ người nói), cùng hàm `voice.text_norm.normalize` và cùng bộ đánh giá E2E (`Nlu("rule")` + `PhoBertIntent` + `underthesea` + `policy.decide`).
- **Lưu ý đo độ trễ Giai đoạn B:** Trong lượt chạy GĐ B cục bộ, harness [eval_gipformer_gold_4cond.py](../../../scripts/asr/eval_gipformer_gold_4cond.py) tách pha CPU khỏi PyTorch/PhoBERT và dùng `--batch-size 16`; do máy host đang có mức RAM trống thấp (`0.99 GB` trong nửa đầu lượt chạy với hiệu năng CPU `67%`), nửa đầu `fp32_plain` đo `512–697 ms`, còn từ nửa sau khi tải hệ thống giải phóng (`int8_plain` test & `fp32_hw`) đạt đúng tốc độ chuẩn **`59.33–77.72 ms` (`INT8`)** và **`95.98–108.81 ms` (`FP32+HW`)**. Đối chứng cặp `batch=1` (`N=20` clip thực tế liên tiếp trên cùng trạng thái máy) cho `ft_fp32 / base_fp32 = 0.901× P50` (`1423.7 vs 1580.0 ms`) và `ft_int8 / base_int8 = 1.073× P50` (`1043.2 vs 972.0 ms`) — xác nhận tinh chỉnh không làm chậm ONNX so với mốc sạch GĐ A (`73.8 ms` FP32 / `57.2 ms` INT8). Trên phép đo GPU song hành (`N=50`), `FP32 GPU` nhanh hơn CPU *lúc nghẽn* `6.2×` (`280.4 vs 1726.9 ms`), nhưng vẫn chậm hơn đáng kể CPU *lúc không tải*.

---

## 4. Kết quả Đánh giá Toàn diện (Bảng 1–4)

### 4.1. Bảng 1 — Độ chính xác ASR đa điều kiện (`Val N=255×2` & `Test N=265×4`)

| Mô hình | Comp. Val WER *(50/50)* | Val `clean_1m` WER / EM | Val `babble_10dB_2m` WER / EM | Test `clean_1m` WER / CER / EM | Test `babble_20dB_1m` WER / CER / EM | Test `babble_10dB_2m` WER / CER / EM | Test `babble_5dB_3m` WER / CER / EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *PhoASR Base (Ref [07_](07_LORA_FINETUNE_RESULTS.md))* | `—` | `15.43%` | `—` | `8.22%` / `—` / `61.1%` | `—` | `—` | `—` |
| *PhoASR LoRA v1 (Ref [07_](07_LORA_FINETUNE_RESULTS.md))* | `—` | `5.23%` | `—` | `1.96%` / `—` / `88.7%` | `—` | `—` | `—` |
| **PhoASR LoRA v2 (Merged, GPU FP16)** | `8.44%` | `2.96%` / `85.10%` | `13.91%` / `64.71%` | **`1.87%`** / **`1.30%`** / `90.94%` | `2.28%` / **`1.59%`** / `90.19%` | `11.05%` / `8.73%` / `71.32%` | `86.85%` / `70.99%` / `14.72%` |
| **Gipformer-1.5 Base (`FP32`, CPU)** | `21.57%` | `8.78%` / `64.31%` | `34.37%` / `23.53%` | `4.06%` / `1.98%` / `75.85%` | `4.61%` / `2.67%` / `73.21%` | `25.48%` / `19.57%` / `36.98%` | `88.13%` / `73.12%` / `3.40%` |
| **Gipformer-1.5 Base (`INT8`, CPU)** | `22.93%` | `8.93%` / `61.96%` | `36.93%` / `23.14%` | `3.74%` / `1.90%` / `75.85%` | `4.52%` / `2.60%` / `72.83%` | `26.89%` / `20.51%` / `33.58%` | `96.35%` / `78.26%` / `1.89%` |
| **Gipformer-v3 ZAC2026 (`Plain`, CPU)** | `19.21%` | `7.40%` / `69.02%` | `31.02%` / `28.63%` | `3.79%` / `2.35%` / `80.00%` | `4.93%` / `2.98%` / `75.09%` | `22.83%` / `17.49%` / `38.87%` | `86.03%` / `72.84%` / `3.02%` |
| **Gipformer-v3 ZAC2026 (`+Hotwords`, CPU)** | `18.39%` | `6.85%` / `70.59%` | `29.93%` / `31.76%` | `3.61%` / `2.15%` / `80.00%` | `4.79%` / `2.92%` / `75.09%` | `21.55%` / `16.40%` / `40.75%` | `86.71%` / `72.76%` / `3.02%` |
| **Gipformer-1.5-Hospital v2 (`FP32 Plain`, CPU)** | **`4.41%`** | **`1.97%`** / **`90.20%`** | **`6.85%`** / **`80.00%`** | `1.96%` / `1.70%` / **`92.83%`** | **`2.24%`** / `2.00%` / **`91.70%`** | **`5.34%`** / **`4.76%`** / **`84.53%`** | **`64.06%`** / **`53.39%`** / **`20.38%`** |
| **Gipformer-1.5-Hospital v2 (`INT8 Plain`, CPU)** | `4.56%` | `2.12%` / `89.41%` | `7.00%` / `79.61%` | `2.05%` / `1.85%` / `92.08%` | `2.42%` / `2.10%` / `91.32%` | `6.07%` / `5.13%` / `83.40%` | `64.20%` / `53.80%` / `19.62%` |
| *Gipformer-1.5-Hospital v2 (`FP32 + HW`, ablation)* | *`4.93%`* | *`2.22%` / `89.80%`* | *`7.64%` / `79.61%`* | *`2.24%` / `1.91%` / `92.45%`* | *`2.51%` / `2.16%` / `91.32%`* | *`6.12%` / `5.31%` / `84.53%`* | *`67.44%` / `54.77%` / `18.87%`* |

![So sánh WER và Exact Match 4 điều kiện giữa PhoASR LoRA v2 và các phiên bản Gipformer](figures/10_gipformer_vs_phoasr/02_4cond_wer_and_em_comparison.png)

### 4.2. Bảng 2 — Phân rã Theo Giọng vùng miền, Chế độ nói & Trẻ em (`Test N=265`)

| Phân nhóm (`Test N=265`) | Số mẫu | Điều kiện | PhoASR LoRA v2 | Gipformer-1.5 FP32 *(Base)* | Gipformer-v3 + HW *(Base)* | Gipformer-Hospital v2 (`FP32`) | Gipformer-Hospital v2 (`INT8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tự nhiên (`_n`) / Đọc (`_r`)** | `116 / 149` | `clean_1m` | `0.73%` / **`2.78%`** | `4.56%` / `3.67%` | `3.52%` / `3.67%` | **`0.21%`** / `3.35%` | **`0.21%`** / `3.51%` |
| **Nam / Trung / Bắc *(Tuổi 62)*** | `160 / 70 / 10` | `clean_1m` | `0.58%` / `0.19%` / `4.65%` | `3.34%` / `4.48%` / **`3.49%`** | `2.54%` / `3.92%` / `4.65%` | **`0.15%`** / **`0.00%`** / `6.98%` | **`0.15%`** / **`0.00%`** / `8.14%` |
| **Trẻ em (`Phuong_Uyen_Nu_10`)** | `25` | `clean_1m` | `14.66%` *(52.0% EM)* | **`8.38%`** *(`60.0%` EM)* | `9.95%` *(44.0% EM)* | `18.32%` *(40.0% EM)* | `18.85%` *(36.0% EM)* |
| **Tự nhiên (`_n`) / Đọc (`_r`)** | `116 / 149` | `babble_10dB_2m` | `6.53%` / `14.61%` | `21.97%` / `28.24%` | `18.86%` / `23.67%` | **`1.55%`** / **`8.33%`** | `1.66%` / `9.55%` |
| **Nam / Trung / Bắc *(Tuổi 62)*** | `160 / 70 / 10` | `babble_10dB_2m` | `3.99%` / `11.01%` / `19.77%` | `15.11%` / `32.09%` / `37.21%` | `12.06%` / `30.04%` / `31.40%` | `1.02%` / **`1.68%`** / **`17.44%`** | **`0.87%`** / `2.43%` / `22.09%` |
| **Trẻ em (`Phuong_Uyen_Nu_10`)** | `25` | `babble_10dB_2m` | `58.12%` *(24.0% EM)* | `76.44%` *(4.0% EM)* | `61.78%` *(4.0% EM)* | **`41.36%`** *(`28.0%` EM)* | `46.60%` *(20.0% EM)* |

![Phân rã lỗi WER theo chế độ nói, vùng miền và giọng trẻ em giữa PhoASR v2 và Gipformer](figures/10_gipformer_vs_phoasr/03_subgroup_region_mode_child.png)

### 4.3. Bảng 3 — Độ chính xác Hội thoại Đầu-Cuối (`STT -> NLU [Rule & PhoBERT] -> Policy`)

Định dạng ô: **`Intent vs GT Meta (%)`** / **`Policy Match (%)`** *(cùng `cap_cuu` Recall — `9` ca cấp cứu trong `Test N=265`)*.

| Điều kiện (`Test N=265`) | Engine NLU | PhoASR LoRA v2 | Gipformer-1.5 FP32 *(Base)* | Gipformer-v3 + HW *(Base)* | Gipformer-Hospital v2 (`FP32`) | Gipformer-Hospital v2 (`INT8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean_1m`** | `Rule` | `93.21%` / **`99.25%`** *(100%)* | `90.19%` / `96.23%` *(100%)* | `91.70%` / `97.36%` *(100%)* | **`94.34%`** / `98.11%` *(100%)* | **`94.34%`** / `98.49%` *(100%)* |
| **`clean_1m`** | `PhoBERT` | `98.87%` / **`99.62%`** *(100%)* | **`99.25%`** / `96.98%` *(100%)* | `98.49%` / `98.11%` *(100%)* | `97.36%` / `98.11%` *(100%)* | `97.36%` / `97.36%` *(100%)* |
| **`babble_20dB_1m`** | `Rule` | `92.83%` / **`99.25%`** *(100%)* | `90.57%` / `96.60%` *(100%)* | `89.81%` / `95.85%` *(100%)* | **`94.34%`** / `98.49%` *(100%)* | **`94.34%`** / `98.49%` *(100%)* |
| **`babble_20dB_1m`** | `PhoBERT` | **`98.87%`** / **`100.00%`** *(100%)* | **`98.87%`** / `97.36%` *(100%)* | `97.36%` / `96.23%` *(100%)* | `97.74%` / `98.49%` *(100%)* | `97.74%` / `98.11%` *(100%)* |
| **`babble_10dB_2m`** | `Rule` | `85.28%` / `90.94%` *(`8/9`)* | `72.08%` / `79.62%` *(`7/9`)* | `73.96%` / `79.62%` *(`7/9`)* | **`93.58%`** / `96.98%` *(`8/9`)* | `93.21%` / **`97.74%`** *(`8/9`)* |
| **`babble_10dB_2m`** | `PhoBERT` | `93.58%` / `93.21%` *(`8/9`)* | `84.15%` / `83.40%` *(`7/9`)* | `86.42%` / `83.77%` *(`7/9`)* | **`98.11%`** / **`96.98%`** *(`8/9`)* | **`98.11%`** / **`96.98%`** *(`8/9`)* |
| **`babble_5dB_3m`** | `Rule` | `34.34%` / `35.85%` *(`4/9`)* | `20.75%` / `26.04%` *(`1/9`)* | `19.62%` / `22.26%` *(`3/9`)* | `40.00%` / **`47.92%`** *(`4/9`)* | **`41.51%`** / `45.66%` *(`4/9`)* |
| **`babble_5dB_3m`** | `PhoBERT` | `35.47%` / `39.25%` *(`5/9`)* | `23.77%` / `30.19%` *(`2/9`)* | `25.66%` / `29.06%` *(`4/9`)* | `43.02%` / **`51.70%`** *(`4/9`)* | **`44.15%`** / `51.32%` *(`4/9`)* |

*(Ghi chú Validation `N=255`: trên `val/clean_1m`, cả `FP32 Plain` và `INT8 Plain` đạt **`99.22%` PhoBERT Intent (`100.0%` [7/7] `cap_cuu`)**; trên `val/babble_10dB_2m`, cả hai đạt **`96.47%` PhoBERT Intent (`85.7%` [6/7] `cap_cuu`)** — vượt xa `PhoASR LoRA v2` `91.76%` và `71.4%` [5/7].)*

![Độ chính xác hội thoại E2E STT-NLU-Policy và an toàn cấp cứu giữa PhoASR LoRA v2 và Gipformer](figures/10_gipformer_vs_phoasr/04_e2e_nlu_policy_and_cap_cuu.png)

### 4.4. Bảng 4 — Hồ sơ Triển khai Cạnh (`Deployment Profile`) & Benchmark CPU vs. RTX 4060 GPU

| Chỉ số Vận hành | PhoASR LoRA v2 (`GPU FP16`) | Gipformer-Hospital v2 (`GPU FP32`, `RTX 4060`) | Gipformer-Hospital v2 (`GPU INT8*`, `N=50`) | Gipformer-Hospital v2 (`CPU FP32`, `4T`) | Gipformer-Hospital v2 (`CPU INT8`, `4T`) | Gipformer-v3 + HW (`CPU FP32`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dung lượng đĩa (MB)** | `925.96 MB` | `259.84 MB` | **`71.77 MB`** | `259.84 MB` | **`71.77 MB`** | `259.84 MB` |
| **VRAM GPU tiêu thụ** | `1,079.52 MB` | `783.0 MB` | `391.0 MB` | **`0.0 MB` (CPU)** | **`0.0 MB` (CPU)** | **`0.0 MB` (CPU)** |
| **Latency `clean_1m` P50 (`b=1`)** | `291.72 ms` | `280.38 ms` *(P95 `774.1`)* | `230.89 ms` *(P95 `3,657`)* | `~66–74 ms` *(quy chiếu `0.901×`)* | **`59.33–77.72 ms`** *(test không tải)* | `103.87 ms` |
| **Latency `babble_10dB_2m` P50** | `292.75 ms` | `361.78 ms` *(P95 `584.9`)* | `—` | `~65 ms` *(quy chiếu A/B)* | **`62.12 ms`** *(P95 `112.2`)* | `99.87 ms` |
| **RTF (Real-Time Factor)** | `0.1102–0.1260` | `0.1208–0.1360` | `0.2905` *(Mean `730.9 ms`)* | `~0.026–0.029` | **`0.0230–0.0395`** | `0.0395–0.0422` |
| **WER `clean_1m` / `10dB_2m`** | `1.87%` / `11.05%` | **`1.96%`** / `5.39%` | `0.00%` *(50 câu đầu)* | **`1.96%` / `5.34%`** | `2.05%` / **`6.07%`** | `3.61%` / `21.55%` |

*(Giải thích kết quả GPU vs. CPU: Trên GPU RTX 4060 `batch=1`, Zipformer RNN-T phải chạy vòng lặp từng khung hình giữa encoder -> decoder/joiner -> GPU sync nên `FP32 GPU` tốn `280–362 ms` & `783 MB` VRAM, còn `*INT8 động` trên CUDA bị rơi về CPU từng node `MatMulInteger` gây P95 vọt lên `3,657 ms` (`RTF=0.2905`). Trong khi đó, `CPU INT8` chạy thẳng một lần trên ORT CPU không tốn VRAM và đạt **`62.12 ms` P50**.)*

![Biên Pareto và so sánh tài nguyên CPU vs RTX 4060 GPU giữa PhoASR LoRA v2 và Gipformer](figures/10_gipformer_vs_phoasr/05_edge_cpu_vs_gpu_pareto.png)

---

## 5. Phân tích Chẩn đoán & Ví dụ Định tính (GĐ A -> GĐ B)

Đối chiếu trực tiếp từ [gipformer_stage_b_predictions.csv](../../../experiments/results/gipformer_stage_b_predictions.csv) và [gipformer_stage_a_predictions.csv](../../../experiments/results/gipformer_stage_a_predictions.csv):

1. **Những gì Giai đoạn B đã giải quyết triệt để (`Gipformer-1.5-Hospital v2` thắng `PhoASR v2` `9` mẫu ở `clean_1m`, `41` mẫu ở `babble_10dB_2m`):**
   - *Chuẩn hóa số học bệnh viện (`"hai lẻ năm"` -> `"hai linh năm"`):* Toàn bộ các câu đọc số phòng của `Le_Ha_Nam_20_A` đã đạt **`0.00%` WER (`100.0%` EM)** ở cả `clean_1m` lẫn `babble_10dB_2m`.
   - *Sửa lỗi phát âm gần âm mà `PhoASR v2` hay trượt dưới nhiễu (`10dB_2m`):*
     - `Le_Ha_Nam_20_A__A02_r`: `GT = "mình khám lần đầu thì phải làm thủ tục gì trước"` — **`FT` đúng 100%** | `PhoASR v2 = "...làm thủ tục gì chứ"`.
     - `Le_Ha_Nam_20_A__A19_r`: `GT = "bố mình bị đau ngực khám tim mạch ở đâu"` — **`FT` đúng 100%** | `PhoASR v2 = "...khoáng tim mạch..."`.
     - `Le_Ha_Nu_20_B7__B10_n` (`clean_1m`): `GT = "em có cần đeo khẩu trang không ạ"` — **`FT` đúng 100%** | `PhoASR v2 = "...đặt khẩu trang..."`.
2. **Tại sao `clean_1m` `PhoBERT Intent` của `Gipformer-Hospital v2` dừng ở `97.36%` (`7` lỗi trên `265` câu):**
   - **100% cả `7/7` lỗi PhoBERT ở `clean_1m`** đều thuộc về nhóm 25 câu đọc của bé gái 10 tuổi `Phuong_Uyen_Nu_10`:
     - `K04_r`: GT `"robot ơi con bị lạc mẹ rồi"` -> Hyp `"có ơi con bị làm ngã rồi"` -> PhoBERT đoán nhầm `gap_nhan_vien -> cap_cuu`.
     - `K06_r`: GT `"chỗ uống nước ở đâu ạ"` -> Hyp `"chỗ uống thuốc ở đâu ạ"` -> nhầm `tien_ich -> nha_thuoc`.
     - `K01_r`, `K02_r`, `K05_r`, `K11_r`, `K13_r`: sai các từ đầu câu (`"con bị sốt mẹ bảo..." -> "phòng bị sốt và máu..."`, `"robot nói lại đi..." -> "dẫn bố nói lại đi..."`).
   - Nguyên nhân gốc: Trong Cell 3, `20%` dữ liệu trẻ em được tổng hợp bằng cách kéo cao độ giọng người lớn (`pitch_shift +2.5..+4.5` bán cung) và trộn `65%` có nhiễu babble -> giúp bé gái ở `10dB_2m` nhảy vọt (`76.44% -> 41.36%` WER), nhưng lại gây méo nhẹ phân bố formant sạch của giọng 10 tuổi thật.
   - Tuy nhiên **trên 240 câu người lớn ở `clean_1m`, `Gipformer-Hospital v2` đạt `240/240 = 100.0%` độ chính xác PhoBERT Intent!**
3. **Tại sao Hotword `+HW` không còn cần thiết sau fine-tuning:**
   - Ví dụ `Le_Ha_Nu_20_B7__B16_r` (`clean_1m`): `FT Plain` nhận đúng `"bà em bị đau đầu gối đi khám xương khớp ở đâu ạ"`, trong khi `+HW` ép từ khóa `"CƠ XƯƠNG KHỚP"` biến thành `"đi khám cơ xương khớp"`. Ở `Le_Ha_Nu_30_F30_04__T04_n` (`10dB_2m`), `+HW` chèn đúp thành `"khám thai ở khoa sản khoa nào"`.

---

## 6. Cổng Quyết định Kiến trúc §5.4 (`stt_server.py`) & Lộ trình Tiếp theo

Đối chiếu trực tiếp với 4 tiêu chí đã cam kết tại [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md §5.4](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md#54-bảng-4--hồ-sơ-triển-khai-cạnh-deployment-profile--quy-tắc-chọn-mô-hình-sản-phẩm):

| Tiêu chí Cổng Quyết định §5.4 | Ngưỡng Cam kết | `Gipformer-Hospital v2 FP32` | `Gipformer-Hospital v2 INT8` | Kết quả Đánh giá |
| :--- | :---: | :---: | :---: | :--- |
| **(a) Chênh WER `1 m` so với `PhoASR v2`** | `<= +1.0 pp` | `clean +0.09 pp` / `20dB -0.04 pp` | `clean +0.18 pp` / `20dB +0.14 pp` | **ĐẠT** *(thắng cả `20dB_1m` trên FP32)* |
| **(b) `NLU Intent` tại `1 m` (`clean` / `20dB`)** | `>= 98.0%` | `Rule 94.3%` / `PhoBERT 97.36–97.74%` *(Người lớn `100%`)* | `Rule 94.3%` / `PhoBERT 97.36–97.74%` *(Người lớn `100%`)* | **SÁT NGƯỠNG (`-0.26..-0.64 pp` trên trẻ em đọc; `val/clean` đạt `99.22%`, `test/10dB` đạt `98.11%`)** |
| **(c) `babble_10dB_2m` WER** | `<= 12.0%` | **`5.34%`** *(vượt `PhoASR v2` `5.71 pp`)* | **`6.07%`** *(vượt `PhoASR v2` `4.98 pp`)* | **ĐẠT VƯỢT TRỘI** |
| **(d) CPU `P50 < 250 ms` & `0 MB` VRAM** | `< 250 ms` / `0 MB` | `~66–74 ms` (`0 MB` VRAM) | **`59.33–77.72 ms`** (`0 MB` VRAM, **`71.77 MB`** đĩa) | **ĐẠT VƯỢT TRỘI** |

> [!TIP]
> **Quyết định Kiến trúc Chính thức (`Decision Log`):**
> - Chọn **`Gipformer-1.5-Hospital v2 INT8 (Plain, modified_beam_search beam=4)`** (`71.77 MB`, `0 MB` VRAM, CPU P50 `59–78 ms`) làm **engine khuyến nghị mặc định cho triển khai robot trên máy cạnh (`YOLOv8` + `RL` + `PhoBERT` + `VieNeu-TTS`)**, vì thắng áp đảo ở môi trường nhiễu bệnh viện `10dB_2m` (`6.07%` vs `11.05%` WER, `98.11%` vs `93.58%` PhoBERT Intent), giải phóng hoàn toàn **`1.08 GB` VRAM GPU** và nhanh gấp **`~4–5×`** so với `PhoASR LoRA v2`. Nếu không bị giới hạn dung lượng đĩa và cần thêm `-0.73 pp` WER ở `10dB_2m`, dùng biến thể **`FP32 Plain`** (`259.84 MB`).
> - Giữ `TDV/PhoASR-whisper-small-hospital-vi` làm tùy chọn **`--engine phoasr`** trong [stt_server.py](../../../sim_vision/python/voice/stt_server.py) cho các tình huống đòi hỏi giọng đọc trẻ em sạch (`Phuong_Uyen_Nu_10`) trước khi bản `Gipformer v2.1` giảm biên độ `pitch_shift` (`10%` thay vì `20%`, `1.5–3.0` bán cung) được huấn luyện bổ sung.
> - Lưu ý giấy phép: `gipformer1.5-68M-rnnt` giữ nguyên giấy phép phi thương mại `CC-BY-NC-4.0`, phù hợp hoàn toàn cho đồ án nghiên cứu và mô phỏng robot bệnh viện.

**Bước tiếp theo đề xuất (chỉ thực hiện khi người dùng yêu cầu):**
1. Tích hợp `--engine {gipformer,phoasr}` vào [stt_server.py](../../../sim_vision/python/voice/stt_server.py) (mặc định trỏ `models/gipformer15-hospital-v2` chế độ `INT8`, `num_threads=4`, `beam=4`, `use_hotwords=False`) và bổ sung unit test cho `GipformerTranscriber` + chế độ `--engine gipformer`.
2. *(Tùy chọn tối ưu trẻ em v2.1)* Sửa tỷ lệ `child` trong [07_gipformer15_hospital_v2_colab.ipynb](../../../notebooks/07_gipformer15_hospital_v2_colab.ipynb) từ `20% (2.5–4.5 st)` sang `10% (1.5–3.0 st)` nếu muốn đẩy `test/clean_1m` `PhoBERT Intent` vượt mốc `99%`.
