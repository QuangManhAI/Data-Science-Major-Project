# 08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md — Tích hợp Live Pipeline v1, Kiểm thử Nhiễu E2E & Thiết kế Huấn luyện v2

- **Motivation/Background**: Sau khi mô hình v1 (`TDV/PhoASR-whisper-small-hospital-vi`) đạt `1.96%` Test WER (tách người nói) và vượt qua kiểm định chéo 4-Fold CV (`4.38% ± 2.37%` WER, [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md)), nhóm tích hợp mô hình vào hệ thống robot thực tế (trên nhánh `feat/asr-v1-integration`, tách từ `origin/main` đã gộp RL V3 Engagement) và chạy kiểm thử đầu-cuối (**STT + NLU Rule + Dialogue Policy**) dưới mô phỏng ồn đám đông bệnh viện (`babble`) và khoảng cách micro (`1–3 m`).
- **Purpose**: Ghi nhận đầy đủ kết quả tích hợp v1 (`clean_1m`: `1.96%` WER / **`98.49%` Intent**; `babble_20dB_1m`: `3.47%` WER / **`99.25%` Intent**), phân tích điểm nghẽn khi nhiễu vượt ngưỡng SNR âm (`babble_5dB_3m` -> `125.25%` WER) và giọng trẻ em (`Phuong_Uyen_Nu_10`), thiết kế & vận hành notebook **Colab LoRA v2** ([05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb](../../../notebooks/05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb)), cùng **kết quả chính thức v2 (Stage-1 + Stage-2)** giảm mạnh WER nhiễu `babble_10dB_2m` từ **`33.70% -> 10.68%` (`-23.02 pp`)** và giữ vững **`1.92%` Clean WER (`90.57%` EM)**.
- **Overview Pipeline**: `Merge v1 FP32 -> HF TDV/PhoASR-whisper-small-hospital-vi` -> Tích hợp `feat/asr-v1-integration` (`config.py`, `transcriber.py` CUDA FP16 + KV-cache, `download_phoasr_hospital.py`) -> Benchmark 4 điều kiện âm học E2E trên RTX 4060 (`265` mẫu Test $\times$ `4` điều kiện) -> Huấn luyện **v2 Stage-1 + Stage-2 (`babble + distance 5–20 dB` + `child pitch-shift`, Composite Best Epoch 7 `8.19%`)** -> Xuất [phoasr_lora_v2_4cond_test_results.json](../../../data/audio/artifacts/evaluation/phoasr_lora_v2_4cond_test_results.json) & biểu đồ 4 điều kiện **Base vs v1 vs v2**.
- **Detailed Plan**: §1 Tích hợp v1 vào Robot Pipeline; §2 Kết quả Benchmark Đầu-Cuối STT + NLU (4 Điều kiện Âm học); §3 Chẩn đoán Giới hạn v1 (SNR âm & Trẻ em); §4 Thiết kế Huấn luyện v2 (`babble + distance + child augmentation`); §5 Hướng dẫn Chạy Notebook Colab v2; §6 Kết quả Huấn luyện v2 (Stage-1 + Stage-2) & So sánh Base vs v1 vs v2.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md), [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), [04_phoasr_whisper_lora_colab_optuna.ipynb](../../../notebooks/04_phoasr_whisper_lora_colab_optuna.ipynb), [05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb](../../../notebooks/05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb), [generate_lora_v2_viz.py](../../../src/data/stt/generate_lora_v2_viz.py), [phoasr_lora_gold_val_test.json](../../../data/audio/artifacts/evaluation/phoasr_lora_gold_val_test.json), [phoasr_lora_v2_4cond_test_results.json](../../../data/audio/artifacts/evaluation/phoasr_lora_v2_4cond_test_results.json).
- **Created**: 2026-12-03T09:42:00+07:00
- **Last Updated**: 2026-12-03T16:56:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Tích hợp v1 vào Robot Live Pipeline (`feat/asr-v1-integration`)](#1-tích-hợp-v1-vào-robot-live-pipeline-featasr-v1-integration)
- [2. Kết quả Benchmark Đầu-Cuối STT + NLU (265 Mẫu Test × 4 Điều kiện)](#2-kết-quả-benchmark-đầu-cuối-stt--nlu-265-mẫu-test--4-điều-kiện)
- [3. Chẩn đoán Giới hạn của v1 (Nhiễu SNR Âm & Giọng Trẻ em)](#3-chẩn-đoán-giới-hạn-của-v1-nhiễu-snr-âm--giọng-trẻ-em)
- [4. Thiết kế Huấn luyện LoRA v2 (Noise + Distance + Child Augmentation)](#4-thiết-kế-huấn-luyện-lora-v2-noise--distance--child-augmentation)
- [5. Hướng dẫn Chạy Notebook Colab v2](#5-hướng-dẫn-chạy-notebook-colab-v2)
- [6. Kết quả Huấn luyện LoRA v2 (Stage-1 + Stage-2) & So sánh Base vs v1 vs v2](#6-kết-quả-huấn-luyện-lora-v2-stage-1--stage-2--so-sánh-base-vs-v1-vs-v2)

---

## 1. Tích hợp v1 vào Robot Live Pipeline (`feat/asr-v1-integration`)

Trên nhánh tích hợp `feat/asr-v1-integration` (tách từ `origin/main` `3ec56de` đã có sẵn RL Engagement V3, cam kết cục bộ tại `f08c44c`), nhóm đã cập nhật đường ống giọng nói trực tiếp:

- **`sim_vision/python/voice/config.py`:** Thêm `resolve_stt_model_id()` tự động ưu tiên biến môi trường `STT_MODEL_ID` $\rightarrow$ `models/PhoASR-whisper-small-hospital-merged` $\rightarrow$ `models_finetuned/phoasr_small_hospital_best` $\rightarrow$ `models/PhoASR-whisper-small`.
- **`sim_vision/python/voice/transcriber.py`:** Chuyển `PhoWhisperTranscriber` sang `AutoProcessor` / `AutoModelForSpeechSeq2Seq`, bật **`torch.float16` trên CUDA** (`float32` trên CPU/MPS), `max_new_tokens=64` và **`use_cache=True`** giúp tăng tốc suy luận trực tiếp và giảm VRAM khi chạy chung với YOLO/RL.
- **`scripts/setup/download_phoasr_hospital.py`:** Bổ sung trình tải 1 lệnh cho phép mọi thành viên kéo trực tiếp bản đã merge [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi) về cục bộ mà không tạo HF cache trùng lặp.
- **`sim_vision/python/tests/voice/test_stt_server.py`:** Thêm unit test kiểm tra thứ tự ưu tiên `resolve_stt_model_id()`. Toàn bộ `pytest tests/voice/ tests/nlu/ -q` vượt qua với `0` lỗi (`1` skipped có sẵn).

---

## 2. Kết quả Benchmark Đầu-Cuối STT + NLU (`265` Mẫu Test × `4` Điều kiện)

Sử dụng script đánh giá `scripts/eval_e2e_stt_nlu_hospital.py` trên nhánh `feat/asr-v1-integration` (lưu kết quả tại `sim_vision/reports/e2e_stt_nlu_hospital_v1.json`) gọi trực tiếp các lớp thực tế (`PhoWhisperTranscriber`, `voice.audio_sim.render`, `Nlu("rule")`, `policy.decide`) trên **RTX 4060 Laptop GPU (FP16, `batch_size=1`)**:

| Điều kiện Âm học (`SNR thực tế`) | Mô hình | WER $\downarrow$ | CER $\downarrow$ | Exact Match $\uparrow$ | NLU Intent $\uparrow$ | Policy Action+Target $\uparrow$ | Latency TB (`batch=1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean_1m`** (`none`, `1.0 m`, `∞`) | Base PhoASR | `8.81%` | `4.74%` | `60.38%` | `89.06%` | `87.92%` | `657.1 ms` |
| **`clean_1m`** | **Merged LoRA v1** | **`1.96%`** | **`1.22%`** | **`88.30%`** | **`98.49%`** | **`97.74%`** | **`622.5 ms`** |
| **`babble_20dB_1m`** (`babble`, `1.0 m`, `20.0 dB`) | Base PhoASR | `11.05%` | `6.22%` | `53.96%` | `84.91%` | `86.79%` | `581.1 ms` |
| **`babble_20dB_1m`** | **Merged LoRA v1** | **`3.47%`** | **`2.34%`** | **`84.91%`** | **`99.25%`** | **`98.87%`** | `1,172.4 ms` |
| **`babble_10dB_2m`** (`babble`, `2.0 m`, `+3.98 dB`) | Base PhoASR | `40.78%` | `29.79%` | `22.64%` | `58.49%` | `61.13%` | `357.5 ms` |
| **`babble_10dB_2m`** | **Merged LoRA v1** | **`33.70%`** | **`27.54%`** | **`41.51%`** | **`78.11%`** | **`77.74%`** | `1,185.2 ms` |
| **`babble_5dB_3m`** (`babble`, `3.0 m`, `-4.54 dB`) | Base PhoASR | **`98.58%`** | **`80.76%`** | `1.13%` | `14.72%` | `17.36%` | `440.8 ms` |
| **`babble_5dB_3m`** | Merged LoRA v1 | `125.25%` | `104.57%` | **`2.64%`** | **`23.40%`** | **`22.64%`** | `1,450.6 ms` |

---

## 3. Chẩn đoán Giới hạn của v1 (Nhiễu SNR Âm & Giọng Trẻ em)

1. **Vùng vận hành thực tế (`1 m`, `clean -> babble 20 dB`) đã đạt ngưỡng xuất sắc:** Khi người bệnh đứng giao tiếp trong bán kính kích hoạt robot (`TALK_TRIGGER_DIST = 2.0 m`, `DEFAULT_SNR_DB = 20 dB`), **NLU Intent Accuracy đạt `98.49%–99.25%`** và **Policy Action+Target đúng `97.74%–98.87%`** (chỉ trượt `3–6 / 265` lượt hội thoại). Ở khoảng cách `2 m / 10 dB` (`+3.98 dB` effective SNR), LoRA v1 cũng kéo Intent tăng **`+19.62 pp`** (`58.49% -> 78.11%`).
2. **Hiện tượng ảo giác khi tiếng ồn nền lớn hơn giọng chính (`babble_5dB_3m`, `-4.54 dB` effective SNR):** Do v1 chỉ học trên `946` câu thu sạch gần micro, khi hỗn hợp `babble` từ sảnh bệnh viện át tiếng người nói, adapter v1 sinh chuỗi câu bệnh viện dài tới kịch khung `max_new_tokens=64` (đẩy WER lên `125.25%` vì lỗi chèn `insertion` và tăng độ trễ lên `1,450.6 ms`).
3. **Điểm nghẽn giọng trẻ em & giọng khó:** Như đã chỉ ra ở [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), bé 10 tuổi `Phuong_Uyen_Nu_10` trên Test sạch vẫn ở mức `12.57%` WER (trong khi miền Nam/Trung người lớn chỉ `0.80%–0.93%`).

---

## 4. Thiết kế Huấn luyện LoRA v2 (`babble + distance + child augmentation`)

Notebook mới [05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb](../../../notebooks/05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb) triển khai quy trình **v2** với các nguyên tắc chống rò rỉ tuyệt đối:

```mermaid
flowchart TD
    G["Gold Bundle (946 Train / 255 Val / 265 Test) + Optional extra_v2_voices -> Train ONLY"] --> SPLIT["Khẳng định 0 Speaker Overlap"]
    SPLIT --> AUG["Dataset Động On-the-Fly Mỗi Epoch (Chỉ trên 13+ Người Train)"]
    AUG -->|"35%"| C["Clean 1.0 m (Giữ neo 1.96% WER)"]
    AUG -->|"45%"| B["Babble (4-6 người Train khác) 5-20 dB SNR + Distance 0.8-2.5 m"]
    AUG -->|"20%"| K["Child/Accent Shift (+2.5..+4.5 semitones, speed 0.94-1.06x ± Babble 10-20 dB)"]
    C & B & K --> TR["Seq2SeqTrainer FP16 (LoRA r=32, a=64, lr=3.5e-4, max 18 epochs)"]
    SPLIT --> VAL["Val Kết Hợp: 255 Clean + 255 Babble-10dB-2m (0.5 Clean + 0.5 Noisy)"]
    TR -->|"Chọn Best Checkpoint theo Composite WER"| M2["Merge FP32 -> outputs_v2/merged_phoasr_whisper_small_v2"]
    M2 --> TEST["Kiểm định Cuối: Test 265 × 4 Điều kiện + Breakdown Phuong_Uyen_Nu_10"]
```

- **Tách tuyệt đối nguồn `babble` giữa các tập:** Khi trộn `4–6` giọng nói nền (`BABBLE_ATTEN_DB = 20 dB`, đúng vật lý của `voice/audio_sim.py`), mẫu `Train` chỉ bốc giọng từ **các người nói khác trong `Train`**, `Validation Noisy` chỉ bốc từ `Validation`, tuyệt đối không chạm tới `Test`.
- **Hàm chọn mô hình kép (`Composite Validation WER`):** Đánh giá đồng thời cả `255` câu `Val Clean` và `255` câu `Val Babble 10dB / 2m` với `val_composite_wer = 0.5 * clean_wer + 0.5 * noisy_wer`, giúp v2 học chống nhiễu `babble_10dB` và `babble_5dB` mà không làm tụt độ chính xác ở điều kiện yên tĩnh `clean_1m`.
- **Hỗ trợ thêm dữ liệu thật nếu có (`extra_v2_voices/`):** Nếu thu thêm giọng trẻ em hoặc vùng miền khó, chỉ cần đặt vào `MyDrive/robo_hospital_asr/extra_v2_voices/` (`metadata.csv` + `wav/`), Cell 3 sẽ tự động kiểm tra chống rò rỉ với `Val/Test` rồi nạp vào `Train`.

---

## 5. Hướng dẫn Chạy Notebook Colab v2

1. **Không cần upload lại bundle chính:** Notebook dùng lại trực tiếp `MyDrive/robo_hospital_asr/gold_asr_colab_bundle.zip` sẵn có trên Drive (nếu có dữ liệu trẻ em thu thêm, đặt vào `MyDrive/robo_hospital_asr/extra_v2_voices/`).
2. Mở [05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb](../../../notebooks/05_phoasr_whisper_lora_v2_noise_and_child_aug.ipynb) trên Google Colab (Runtime **GPU T4/L4/A100**) và chạy tuần tự từ **Cell 1 $\rightarrow$ Cell 7**.
3. Toàn bộ checkpoint `best + last` (`final_run_checkpoints/`, `best_lora_adapter_v2/`, `merged_phoasr_whisper_small_v2/`) được tách riêng sang `MyDrive/robo_hospital_asr/outputs_v2/` nên **không ghi đè lên v1 (`outputs/`)**.
4. Sau khi Cell 7 hoàn tất, tải `v2_4cond_test_results.json` và `best_lora_adapter_v2/` về để đối chiếu **Base vs v1 vs v2** và chạy lại `eval_e2e_stt_nlu_hospital.py` trên `feat/asr-v1-integration`.

---

## 6. Kết quả Huấn luyện LoRA v2 (Stage-1 + Stage-2) & So sánh Base vs v1 vs v2

Quá trình huấn luyện trên Colab Tesla T4 đã hoàn tất cả hai giai đoạn với tổng cộng `~30` epochs và được lưu đầy đủ tại [phoasr_lora_v2_4cond_test_results.json](../../../data/audio/artifacts/evaluation/phoasr_lora_v2_4cond_test_results.json):

### Diễn biến Stage-1 (`lr=3.5e-4`) và Stage-2 Cosine Extension (`lr=1.5e-4`)

- **Stage-1 (Epoch 1 $\rightarrow$ 17.71, bước 1062):** Giảm dần Composite Validation WER xuống **`9.05%`** (`Clean 3.11%` / `Babble-10dB-2m 14.99%`).
- **Stage-2 Extension từ `best_lora_adapter_v2` (Cosine `1.5e-4`, EarlyStopping patience=5):**

| Stage-2 Epoch | Step | Clean Val WER (`N=255`) | Babble 10dB/2m Val WER (`N=255`) | Composite WER (`0.5*C + 0.5*N`) | Ghi chú Drive |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1.0` | `60` | `3.16%` | `15.24%` | `9.20%` | — |
| `2.0` | `120` | `3.06%` | `14.40%` | `8.73%` | `[NEW BEST]` |
| **`7.0`** | **`420`** | **`2.96%`** | **`13.41%`** | **`8.19%`** | **`[NEW BEST]` — Checkpoint Tốt Nhất (`best_lora_adapter_v2`)** |
| `11.0` | `660` | `2.91%` | `13.95%` | `8.43%` | — |
| `12.0` | `720` | `2.76%` | `13.66%` | `8.21%` | **Dừng sớm (`EarlyStopping`, patience=5 sau Ep 7)** |

![Biểu đồ Stage-2 LoRA v2 Clean vs Noisy vs Composite Validation WER](figures/08_lora_v2_noise_results/01_v2_stage2_training_curve.png)

### So sánh Trên Tập Test Độc Lập (`N=265`, 5 Người Nói Lạ) — Base vs v1 vs v2 Final

| Điều kiện Âm học | Base PhoASR WER | LoRA v1 WER | LoRA v2 Stage-1 WER | **LoRA v2 Final WER** | **$\Delta$ v2 vs v1** | Base $\rightarrow$ v1 $\rightarrow$ **v2 Final EM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean_1m`** (`∞`) | `8.81%` | `1.96%` | `1.92%` (`91.70%` EM) | **`1.92%`** (`CER 1.32%`) | **`-0.04 pp`** | `60.4%` $\rightarrow$ `88.3%` $\rightarrow$ **`90.57%`** |
| **`babble_20dB_1m`** (`+20 dB`) | `11.05%` | `3.47%` | `2.56%` (`90.19%` EM) | **`2.37%`** (`CER 1.68%`) | **`-1.10 pp`** | `54.0%` $\rightarrow$ `84.9%` $\rightarrow$ **`90.19%`** |
| **`babble_10dB_2m`** (`+3.98 dB`) | `40.78%` | `33.70%` | `12.42%` (`71.32%` EM) | **`10.68%`** (`CER 8.65%`) | **`-23.02 pp`** | `22.6%` $\rightarrow$ `41.5%` $\rightarrow$ **`72.08%`** |
| **`babble_5dB_3m`** (`-4.54 dB`) | `98.58%` | `125.25%` | `97.44%` (`14.34%` EM) | **`87.76%`** (`CER 71.79%`) | **`-37.49 pp`** | `1.1%` $\rightarrow$ `2.6%` $\rightarrow$ **`15.47%`** |

![So sánh WER và Exact Match giữa Base PhoASR, LoRA v1 và LoRA v2 trên 4 điều kiện âm học](figures/08_lora_v2_noise_results/02_base_vs_v1_vs_v2_4conditions.png)

### Phân tích Kết quả v2 & Điểm nghẽn Giọng Trẻ em Thực tế
1. **Nhảy vọt chống nhiễu bệnh viện (`babble`) mà không mất độ sạch:** So với v1, **LoRA v2** cắt giảm hơn **2/3 số lỗi** ở sảnh ồn vừa `babble_10dB_2m` (**`33.70% -> 10.68%` WER**, Exact Match nhảy từ `41.51% -> 72.08%`), đồng thời vượt qua luôn cả Baseline lẫn v1 ở điều kiện khắc nghiệt SNR âm `-4.54 dB` (`125.25% -> 87.76%`, hết ảo giác hoàn toàn và khớp đúng `15.47%` câu trọn vẹn thay vì `2.64%`), trong khi **`clean_1m` còn giảm nhẹ xuống `1.92%` (`90.57%` EM)**.
2. **Bài học thực nghiệm về tăng cường giọng trẻ em (`Phuong_Uyen_Nu_10`, `N=25`):** Mặc dù v2 Stage-1 giữ nguyên `12.57%` WER và nâng Exact Match từ `48.0% -> 56.0%`, tới Stage-2 Final lại hơi tăng từ `12.57% -> 14.66%` WER (`52.0%` EM). Điều này chứng minh **`librosa.pitch_shift` nhân tạo từ giọng người lớn chưa thể thay thế hoàn toàn đặc trưng phát âm/ngữ điệu của trẻ em thật** — để giải quyết dứt điểm nhóm này ở v3 cần thu thêm giọng trẻ em thật (`extra_v2_voices/`) hoặc dùng tổng hợp đa giọng trẻ em chất lượng cao hơn.
