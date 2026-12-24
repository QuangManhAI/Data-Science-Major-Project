# ASR_NLU_V2_E2E_REPORT.md — Báo cáo Hệ thống Voice AI End-to-End (PhoASR LoRA v2 + PhoBERT NLU v2)

- **Motivation/Background**: Robot dẫn đường bệnh viện (*Robo-helper-in-Hospital*) cần nghe hiểu chính xác câu hỏi tiếng Việt của bệnh nhân trong môi trường sảnh bệnh viện có nhiều tiếng ồn nền (babble noise), suy hao theo khoảng cách (`1–3 m`), đa dạng giọng vùng miền và trẻ em, đồng thời phản hồi gần thời gian thực (real-time CUDA FP16) để điều khiển hành vi dẫn đường trong mô phỏng Godot. Báo cáo này tổng hợp kiến trúc tích hợp và kết quả kiểm thử toàn trình của hai mô hình nâng cấp **PhoASR LoRA v2** (STT) và **PhoBERT NLU v2** (Intent Classification) trên nhánh `feat/asr-v1-integration`.
- **Purpose**: Tài liệu chuẩn hóa sơ đồ luồng xử lý End-to-End, bảng đối chiếu định lượng **ASR vs Baselines**, **NLU vs Baselines**, **End-to-End Robot Policy Action+Target Accuracy**, **độ trễ thực thi (RTX 4060 CUDA FP16)**, trace suy luận trực tiếp từ file WAV thật và hướng dẫn chạy nhanh (Quickstart).
- **Overview Pipeline**: `Microphone / Godot NPC WAV` -> [audio_sim.py](../python/voice/audio_sim.py) -> **PhoASR LoRA v2** ([transcriber.py](../python/voice/transcriber.py), CUDA FP16 + KV-cache) -> `text_norm` + `underthesea` ([segment.py](../python/nlu/segment.py)) -> **Emergency Rule + PhoBERT NLU v2 + Slot Extractor** ([nlu.py](../python/nlu/nlu.py), [phobert_intent.py](../python/nlu/phobert_intent.py), [slots.py](../python/nlu/slots.py)) -> **Dialogue Policy** ([policy.py](../python/nlu/policy.py)) -> Godot Navigation / RL Engagement & **VieNeu-TTS v3 Turbo** ([tts_engine.py](../python/tts/tts_engine.py)).
- **Detailed Plan**: §1 Kiến trúc tổng thể & Sơ đồ luồng mô hình; §2 Kết quả ASR (Speech-to-Text) vs Baselines; §3 Kết quả NLU (Intent Classification) vs Baselines; §4 Đánh giá End-to-End Robot Policy, Độ trễ (Latency) & Live WAV Trace; §5 Hướng dẫn chạy nhanh (Quickstart).
- **References**: [e2e_stt_nlu_hospital_v1.json](e2e_stt_nlu_hospital_v1.json), [e2e_stt_nlu_hospital_v2.json](e2e_stt_nlu_hospital_v2.json), [e2e_asr_v2_phobert_v2_nlu.json](e2e_asr_v2_phobert_v2_nlu.json), [generate_e2e_voice_report_viz.py](../../scripts/generate_e2e_voice_report_viz.py), [eval_e2e_stt_nlu_hospital.py](../../scripts/eval_e2e_stt_nlu_hospital.py), [eval_e2e_phobert_v2_nlu.py](../../scripts/eval_e2e_phobert_v2_nlu.py), [download_phoasr_hospital.py](../../scripts/setup/download_phoasr_hospital.py), [download_phobert_nlu.py](../../scripts/download_phobert_nlu.py).
- **Created**: 2026-12-04T07:22:00+07:00
- **Last Updated**: 2026-12-04T07:22:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Kiến trúc tổng thể & Sơ đồ luồng mô hình (System & Model Flow Diagram)](#1-kiến-trúc-tổng-thể--sơ-đồ-luồng-mô-hình-system--model-flow-diagram)
- [2. Kết quả ASR (Speech-to-Text) vs Baselines](#2-kết-quả-asr-speech-to-text-vs-baselines)
- [3. Kết quả NLU (Intent Classification) vs Baselines](#3-kết-quả-nlu-intent-classification-vs-baselines)
- [4. Đánh giá End-to-End Robot Policy, Độ trễ (Latency) & Live WAV Trace](#4-đánh-giá-end-to-end-robot-policy-độ-trễ-latency--live-wav-trace)
- [5. Hướng dẫn chạy nhanh (Quickstart)](#5-hướng-dẫn-chạy-nhanh-quickstart)

---

## 1. Kiến trúc tổng thể & Sơ đồ luồng mô hình (System & Model Flow Diagram)

Hệ thống giao tiếp giọng nói bệnh viện vận hành qua WebSocket Server ([stt_server.py](../python/voice/stt_server.py), cổng `8766`) kết nối trực tiếp với mô phỏng Godot, kết hợp mô-đun thị giác/RL ([yolo_server.py](../python/yolo_server.py), [rl_policy_server.py](../python/rl_policy_server.py)) và tổng hợp tiếng nói ([tts_server.py](../python/tts/tts_server.py)):

```mermaid
flowchart TD
    A["Microphone / Godot NPC WAV (16 kHz Mono)"] --> B["audio_sim.py: Suy hao khoảng cách (1-3m) + Hospital Babble Noise"]
    B --> C["STT: PhoASR LoRA v2 Merged (CUDA FP16, use_cache=True, max_new_tokens=64) - voice/transcriber.py"]
    C --> D["Chuẩn hóa & Tách từ: voice/text_norm.py + nlu/segment.py (underthesea, 0 Java)"]
    D --> E1["Luật khẩn cấp G14: nlu/nlu.py::emergency_rule (ưu tiên 100% cap_cuu)"]
    D --> E2["Slot Extractor: nlu/slots.py (room, department, floor từ hospital_map.json)"]
    E1 -->|"Khớp từ khóa khẩn cấp"| F["Dialogue Policy: nlu/policy.py::decide (thresh=0.35)"]
    E1 -->|"Không khớp khẩn cấp"| G["NLU Classifier: PhoBERT NLU v2 (20 intents, CUDA) - nlu/phobert_intent.py"]
    G --> F
    E2 --> F
    F -->|"action: emergency / guide / answer / clarify / call_staff / refuse / repeat / adjust"| H["Godot Navigation & RL Engagement (rl_policy_server.py) + TTS: VieNeu-TTS v3 Turbo (tts/tts_engine.py)"]
```

### Danh mục Mô hình & Thành phần Chính

| Thành phần | Mô hình / Phiên bản | Định danh Hugging Face / Đường dẫn cục bộ | Module / Entrypoint trong Repo | Cấu hình Suy luận Chính |
| :--- | :--- | :--- | :--- | :--- |
| **STT (ASR)** | **PhoASR-whisper-small-hospital-vi** (LoRA v2 Merged) | [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi) -> `models/PhoASR-whisper-small-hospital-merged/` | [voice/config.py](../python/voice/config.py), [voice/transcriber.py](../python/voice/transcriber.py) | CUDA `FP16`, `use_cache=True`, `max_new_tokens=64`, `beams=1` |
| **Word Segmenter** | **underthesea** (Pure-Python `word_tokenize`) | Cài trong `.venv` (override `NLU_SEGMENTER=vncorenlp` nếu cần) | [nlu/segment.py](../python/nlu/segment.py) | `0` phụ thuộc Java/JVM, khớp `100%` với lúc train |
| **NLU (Intent)** | **PhoBERT-base-v2-hospital-nlu-vi** (v2) | [`TDV/PhoBERT-base-v2-hospital-nlu-vi`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-vi) -> `models/PhoBERT-base-v2-hospital-nlu/` | [nlu/config.py](../python/nlu/config.py), [nlu/phobert_intent.py](../python/nlu/phobert_intent.py) | CUDA auto-select, `20` intents, `conf_threshold=0.35`, `MAX_SEQ_LEN=64` |
| **Emergency & Policy** | Hybrid Rule Override + Slot Map + State Policy | Quy tắc `cap_cuu` + `hospital_map.json` + [policy.py](../python/nlu/policy.py) | [nlu/nlu.py](../python/nlu/nlu.py), [nlu/dialogue.py](../python/nlu/dialogue.py), [nlu/slots.py](../python/nlu/slots.py) | `MAX_CLARIFY=2` trước khi `call_staff` |
| **TTS Output** | **VieNeu-TTS v3 Turbo** (ONNX/CPU + SHA-1 Cache) | `models/VieNeu-TTS` (local ONNX) | [tts/tts_engine.py](../python/tts/tts_engine.py), [tts/tts_server.py](../python/tts/tts_server.py) | PCM 16-bit `24 kHz`, cache theo văn bản + giọng |

---

## 2. Kết quả ASR (Speech-to-Text) vs Baselines

Đánh giá thực tế (`batch=1`, trên **NVIDIA GeForce RTX 4060 Laptop GPU**, CUDA FP16) với **`N = 265`** audio clip thuộc tập **Held-Out Gold Test** (người nói tách biệt hoàn toàn với Train/Val) qua 4 mức mô phỏng âm học bệnh viện từ [e2e_stt_nlu_hospital_v1.json](e2e_stt_nlu_hospital_v1.json) và [e2e_stt_nlu_hospital_v2.json](e2e_stt_nlu_hospital_v2.json):

| Điều kiện âm học (`N=265`) | Mô hình | WER (%) ↓ | CER (%) ↓ | Exact Match (%) ↑ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | Avg RTF ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean_1m`** (`1.0 m`, sạch) | Base (`PhoASR-whisper-small`) | `8.81%` | `4.74%` | `60.38%` | `497.16` | `1,043.14` | `0.1855` |
| **`clean_1m`** (`1.0 m`, sạch) | LoRA v1 Merged | `1.96%` | `1.22%` | `88.30%` | `622.49` | `1,407.97` | `0.2323` |
| **`clean_1m`** (`1.0 m`, sạch) | **LoRA v2 Merged** | **`1.87%`** | `1.30%` | **`90.94%`** | `531.55` | `1,241.70` | `0.1984` |
| **`babble_20dB_1m`** (`1.0 m`, `20 dB`) | Base (`PhoASR-whisper-small`) | `11.05%` | `6.22%` | `53.96%` | `873.63` | `1,319.16` | `0.3260` |
| **`babble_20dB_1m`** (`1.0 m`, `20 dB`) | LoRA v1 Merged | `3.47%` | `2.34%` | `84.91%` | `1,172.39` | `1,817.83` | `0.4375` |
| **`babble_20dB_1m`** (`1.0 m`, `20 dB`) | **LoRA v2 Merged** | **`2.28%`** | **`1.59%`** | **`90.19%`** | **`433.32`** | **`1,159.26`** | **`0.1617`** |
| **`babble_10dB_2m`** (`2.0 m`, `10 dB`) | Base (`PhoASR-whisper-small`) | `40.78%` | `29.79%` | `22.64%` | `510.11` | `1,118.98` | `0.1904` |
| **`babble_10dB_2m`** (`2.0 m`, `10 dB`) | LoRA v1 Merged | `33.70%` | `27.54%` | `41.51%` | `1,185.22` | `1,917.88` | `0.4423` |
| **`babble_10dB_2m`** (`2.0 m`, `10 dB`) | **LoRA v2 Merged** | **`11.05%`** | **`8.73%`** | **`71.32%`** | `663.07` | `1,263.06` | `0.2475` |
| **`babble_5dB_3m`** (`3.0 m`, `5 dB`) | Base (`PhoASR-whisper-small`) | `98.58%` | `80.76%` | `1.13%` | `253.67` | `523.32` | `0.0947` |
| **`babble_5dB_3m`** (`3.0 m`, `5 dB`) | LoRA v1 Merged | `125.25%` | `104.57%` | `2.64%` | `1,450.56` | `2,741.29` | `0.5413` |
| **`babble_5dB_3m`** (`3.0 m`, `5 dB`) | **LoRA v2 Merged** | **`86.85%`** | **`70.99%`** | **`14.72%`** | `948.86` | `1,577.16` | `0.3541` |

*Ghi chú: Giá trị `Base` trong bảng trích từ lần đo chuẩn hóa đồng thời với `LoRA v2` trong [e2e_stt_nlu_hospital_v2.json](e2e_stt_nlu_hospital_v2.json) (độ chính xác `WER/CER/EM` của `Base` giống hệt 100% giữa hai lần đo `v1` và `v2`).*

### Điểm nổi bật của PhoASR LoRA v2 & Kiểm định chéo 4-Fold Speaker-Grouped CV

- **Đột phá ở sảnh ồn thực tế (`babble_10dB_2m`):** Nhờ bổ sung huấn luyện tăng cường nhiễu babble + suy hao khoảng cách (`5–20 dB`) và dịch cao độ giọng trẻ em (pitch-shift) trong lịch trình 2 giai đoạn Cosine, **LoRA v2** giảm WER xuống **`11.05%`** (giảm **`-22.65 pp`** so với LoRA v1 `33.70%` và **`-29.73 pp`** so với Base `40.78%`), đồng thời tăng **Exact Match từ `41.51%` lên `71.32%`** và nhanh hơn LoRA v1 **`1.79×`** (`663.1 ms` vs `1,185.2 ms`).
- **Triệt tiêu ảo giác lặp từ ở điều kiện khắc nghiệt (`babble_5dB_3m`) & tăng tốc `2.7×` ở `20 dB`:** LoRA v1 bị lặp ký tự/ảo giác khiến WER vọt lên `125.25%` (`1,450.6 ms`), trong khi LoRA v2 khống chế xuống `86.85%` (`14.72%` Exact Match, `948.9 ms`); ở `babble_20dB_1m`, độ trễ giảm từ `1,172.4 ms` (v1) xuống chỉ còn **`433.3 ms`** (**nhanh hơn `2.70×`**).
- **4-Fold Speaker-Grouped ASR CV (`18` người nói lạ, `1,201` clips — LoRA v1 tiền đề trên `feat/data`):** Trung bình **`4.38% ± 2.37%` WER**, **`2.74% ± 1.56%` CER**, **`80.3%` Exact Match** (dao động `0.9%` WER ở Fold 3 đến `7.6%` ở Fold 4), xác nhận khả năng tổng quát hóa tốt sang người nói chưa từng gặp.

![So sánh Base vs LoRA v1 vs LoRA v2 trên 4 điều kiện ASR](figures/asr_nlu_v2_e2e/01_asr_base_vs_v1_vs_v2_4conditions.png)

---

## 3. Kết quả NLU (Intent Classification) vs Baselines

**PhoBERT NLU v2** (`vinai/phobert-base-v2`, `20` lớp, tách từ thuần Python `underthesea`) được huấn luyện trên tập **Hybrid `1,504` mẫu** (gồm dữ liệu bệnh viện thật + template lọc rò rỉ Levenshtein + lớp `unknown` OOD, trọng số cân bằng `[0.22, 3.27]`) và tối ưu qua **Optuna 10 trials**:

- **Best Optuna Trial (#9):** `Composite Val Macro-F1 = 95.62%` (`0.5 × Val Clean + 0.5 × Val Babble-10dB-2m`, `N=510`) với `lr = 5.1802e-5`, `batch_size = 16`, `label_smoothing = 0.0569`, `weight_decay = 1.23e-4`, `warmup_ratio = 0.0827`.
- **Hiệu chỉnh ngưỡng tin cậy (`unknown` calibration):** Quét `[0.30..0.90]` trên `Val + 21 OOD` chọn **`conf_threshold = 0.35`** (đạt **`95.22%`** Val Macro-F1 có OOD).

### Đối chiếu 4 Mô hình NLU trên Held-Out Gold Test (`N = 265`, 5 Tầng Đầu vào từ LoRA v2 ASR)

Bảng dưới đây đối chiếu trực tiếp kết quả offline của 3 baseline (`Rule G14`, `G19 PhoBERT`, `TF-IDF + LogReg`) và `PhoBERT NLU v2` trên cùng tập `N = 265` mẫu Test (`gt_clean` + 4 tầng transcript từ LoRA v2 ASR):

| Tầng Đầu vào (LoRA v2 ASR) | Rule (G14) Acc / F1 | G19 PhoBERT *(Unseg.)* Acc / F1 | TF-IDF + LogReg Acc / F1 | **PhoBERT NLU v2 Acc / F1** | Unknown Rate (v2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (`WER 0.00%`) | `93.58% / 96.48%` | `94.34% / 95.82%` | `96.98% / 98.93%` | **`99.25% / 99.35%`** | `0.00%` |
| **`asr_clean_1m`** (`WER 1.87%`) | `93.21% / 96.45%` | `94.72% / 95.61%` | `96.60% / 98.34%` | **`98.87% / 98.91%`** | `0.00%` |
| **`asr_babble_20dB_1m`** (`WER 2.28%`) | `92.83% / 95.89%` | `93.96% / 95.81%` | `96.23% / 97.46%` | **`98.49% / 98.42%`** | `0.00%` |
| **`asr_babble_10dB_2m`** (`WER 11.05%`) | `85.66% / 90.47%` | `89.06% / 89.85%` | `92.83% / 95.19%` | **`93.21% / 93.24%`** | `1.13%` |
| **`asr_babble_5dB_3m`** (`WER 86.85%`) | `34.34% / 32.79%` | `34.34% / 32.67%` | `35.47% / 37.91%` | **`36.23% / 35.53%`** | `5.66%` |

*(Ghi chú tích hợp thực tế trên nhánh hiện tại: khi chạy [eval_e2e_phobert_v2_nlu.py](../../scripts/eval_e2e_phobert_v2_nlu.py) qua đầy đủ pipeline `Nlu("phobert")` có thêm `emergency_rule` + `policy.decide` trên RTX 4060 CUDA trong [e2e_asr_v2_phobert_v2_nlu.json](e2e_asr_v2_phobert_v2_nlu.json), tầng `asr_babble_10dB_2m` tăng từ `93.21%` lên **`93.58%`** Intent Accuracy và tầng `asr_babble_5dB_3m` đạt `35.85%` Intent Accuracy / `43.77%` Policy vs Gold.)*

![So sánh 4 mô hình NLU trên 5 tầng ASR Held-Out Gold Test](figures/asr_nlu_v2_e2e/02_nlu_all_models_test_5tiers.png)

### Kiểm định Chéo 5-Fold Speaker-Grouped NLU CV (`18` Người Nói Lạ, `1,201` Mẫu)

Thực hiện `GroupKFold(n_splits=5)` theo đúng speaker ID trên toàn bộ `1,201` câu nói thật từ `18` người nói ngoài tập Test:

| Fold | Val Clips (`Speakers`) | Clean v2 ASR Acc / F1 | Babble 10 dB / 2 m ASR Acc / F1 |
| :---: | :--- | :---: | :---: |
| **Fold 1** | `240` (`Le_Ha_Nam_50_M50`, `Le_Ha_Nu_28_F30_02`, `Phuong_Uyen_Nu_20`) | **`100.00% / 100.00%`** | `90.00% / 89.71%` |
| **Fold 2** | `231` (`Le_Ha_Nam_20_A3`, `Le_Ha_Nam_20_A4`, `Le_Ha_Nam_30_M30`, `Le_Ha_Nu_20_B2`) | `98.70% / 99.08%` | `93.51% / 91.48%` |
| **Fold 3** | `230` (`Hoang_Tuan_Nam_20`, `Le_Ha_Nam_18_A2`, `Le_Ha_Nu_20_B1`) | `99.57% / 99.70%` | `93.91% / 95.36%` |
| **Fold 4** | `254` (`Khac_Nam_30_M30`, `Le_Ha_Nu_20_B`, `Le_Ha_Nu_20_B8`, `Le_Ha_Nu_30_F30_01`) | `99.61% / 99.86%` | **`98.03% / 98.50%`** |
| **Fold 5** | `246` (`Khac_Nu_30_F30`, `Le_Ha_Nu_19_B3`, `Le_Ha_Nu_30_F30_03`, `Phuong_Uyen_Nam_10`) | `98.78% / 98.26%` | `94.72% / 93.99%` |
| **Trung bình (`Mean ± Std`)** | **`1,201` (`18` người nói lạ)** | **`99.33% ± 0.51%` Acc** (`99.38%` F1) | **`94.03% ± 2.57%` Acc** (`93.81%` F1) |

![Kết quả 5-Fold Speaker-Grouped NLU Cross-Validation](figures/asr_nlu_v2_e2e/03_nlu_5fold_speaker_grouped_cv.png)

---

## 4. Đánh giá End-to-End Robot Policy, Độ trễ (Latency) & Live WAV Trace

> **Phân biệt hai chỉ số Policy trong các báo cáo JSON:**
> - Trong [e2e_stt_nlu_hospital_v1.json](e2e_stt_nlu_hospital_v1.json) và [e2e_stt_nlu_hospital_v2.json](e2e_stt_nlu_hospital_v2.json), `policy_agreement_pct` đo độ *bảo toàn quyết định của ASR* so với việc chạy chính bộ **Rule NLU** trên văn bản GT sạch (`99.25%` ở `clean_1m` và `babble_20dB_1m`, `90.94%` ở `babble_10dB_2m` với LoRA v2).
> - Trong [e2e_asr_v2_phobert_v2_nlu.json](e2e_asr_v2_phobert_v2_nlu.json), `policy_vs_gt_pct` là **chỉ số End-to-End chuẩn vàng (Apples-to-Apples)** vì nó so sánh trực tiếp cặp `(action, target)` đầu ra của `policy.decide(...)` với **nhãn intent vàng gốc (`true_intent`)** kết hợp slot từ GT.

### Kết quả E2E Policy Action+Target Accuracy & Độ trễ (RTX 4060 CUDA, `N = 265`)

| Tầng Đầu vào | LoRA v2 + Rule Policy vs Gold (%) | **LoRA v2 + PhoBERT v2 Policy vs Gold (%)** | Chênh lệch Policy (pp) | PhoBERT NLU Mean (ms) | LoRA v2 ASR Mean (ms) | **Tổng E2E (v2 ASR + v2 NLU, ms)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (Text) | `94.34%` | **`100.00%`** | **`+5.66 pp`** | `30.49` | `—` | `30.49` *(chỉ NLU)* |
| **`asr_clean_1m`** | `93.96%` | **`99.62%`** | **`+5.66 pp`** | `31.25` | `531.55` | **`562.80`** *(so với LoRA v1 ASR: `622.49`)* |
| **`asr_babble_20dB_1m`** | `93.96%` | **`99.62%`** | **`+5.66 pp`** | `21.23` | `433.32` | **`454.55`** *(so với LoRA v1 ASR: `1,172.39`)* |
| **`asr_babble_10dB_2m`** | `86.04%` | **`93.21%`** | **`+7.17 pp`** | `9.10` | `663.07` | **`672.17`** *(so với LoRA v1 ASR: `1,185.22`)* |
| **`asr_babble_5dB_3m`** | `35.47%` | **`43.77%`** | **`+8.30 pp`** | `30.11` | `948.86` | **`978.97`** *(so với LoRA v1 ASR: `1,450.56`)* |

- **Độ chính xác hành động robot gần tuyệt đối (`99.62%–100.00%`):** Khi nối **PhoASR LoRA v2 + PhoBERT NLU v2 + Dialogue Policy**, robot đạt **`100.00%`** cặp `(action, target)` trên text chuẩn và **`99.62%`** ở cả điều kiện sạch (`1 m`) lẫn sảnh ồn vừa (`20 dB, 1 m`), vượt `Rule NLU` từ **`+5.66` đến `+8.30 điểm phần trăm`**.
- **Chi phí độ trễ NLU cực nhỏ (`9–31 ms`, `< 6%` thời gian ASR):** Nhờ CUDA inference + `underthesea`, bước PhoBERT NLU v2 chỉ tốn **`9.10–31.25 ms`**. Tổng thời gian **trọn gói ASR v2 + NLU v2** ở `babble_20dB_1m` (`454.55 ms`) và `babble_10dB_2m` (`672.17 ms`) vẫn **nhanh hơn riêng bước ASR của LoRA v1 (`1,172.4` / `1,185.2 ms`) tới gần `2×`**.

![Biểu đồ E2E Robot Policy Accuracy và Độ trễ RTX 4060 CUDA](figures/asr_nlu_v2_e2e/04_e2e_robot_policy_and_latency.png)

### Live 5-Clip WAV Trace (`WAV -> LoRA v2 ASR -> PhoBERT NLU v2 -> Policy`)

Dữ liệu chạy thực tế từ 5 file `.wav` chưa qua xử lý (trích nguyên văn từ `live_audio_smoke_test` trong [e2e_asr_v2_phobert_v2_nlu.json](e2e_asr_v2_phobert_v2_nlu.json), đạt **`5/5` chính xác hoàn toàn**):

| `sample_id` | Transcript nhận dạng (`LoRA v2 ASR`) | ASR (ms) | Intent dự đoán (`Conf`) | Policy `(action, target)` | Phản hồi thực tế của Robot |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `Le_Ha_Nam_20_A__A01_n` | `"Chào bạn, cho mình hỏi chỗ đăng ký khám ở đâu vậy?"` | `588.5` | `dang_ky_kham` (`0.9395`) | `answer` (`None`) | *"Dạ, quầy tiếp đón ở ngay sảnh chính, tầng 1 ạ."* |
| `Le_Ha_Nam_20_A__A03_n` | `"Mình có thẻ bảo hiểm y tế, đưa thẻ ở quầy nào?"` | `402.4` | `bao_hiem` (`0.9510`) | `answer` (`None`) | *"Dạ, quầy bảo hiểm y tế ở cạnh quầy tiếp đón, tầng 1 ạ."* |
| `Le_Ha_Nam_20_A__A05_n` | `"Mình bị đau bụng mấy hôm nay thì nên khám khoa nào?"` | `1,055.1` | `hoi_khoa` (`0.7727`) | `clarify` (`None`) | *"Dạ, anh chị muốn đến khoa nào ạ?"* |
| `Le_Ha_Nam_20_A__A07_n` | `"Phòng khám số hai linh năm đi đường nào?"` | `1,097.5` | `hoi_phong` (`0.7090`) | `guide` (`room_205`) | *"Dạ, phòng 205 ở tầng 2. Mời anh chị đi theo tôi."* |
| `Le_Ha_Nam_20_A__A10_n` | `"Mình phải nhịn ăn trước khi xét nghiệm không?"` | `1,417.9` | `khong_ho_tro` (`0.9604`) | `refuse` (`None`) | *"Dạ, câu hỏi về chuyên môn y khoa tôi không trả lời được. Anh chị vui lòng hỏi bác sĩ hoặc điều dưỡng nhé."* |

---

## 5. Hướng dẫn chạy nhanh (Quickstart)

Các lệnh PowerShell chuẩn trên Windows (tại thư mục gốc repo `Robo-helper-in-Hospital`):

```powershell
# 1. Tải trọng số đã public trên Hugging Face về thư mục models/ cục bộ (0 cache dư thừa)
.\.venv\Scripts\python.exe scripts\setup\download_phoasr_hospital.py
.\.venv\Scripts\python.exe scripts\download_phobert_nlu.py

# 2. Chạy toàn bộ unit test cho pipeline Voice (STT) và NLU + Policy
.\.venv\Scripts\python.exe -m pytest sim_vision\python\tests\voice\ sim_vision\python\tests\nlu\ -q

# 3. Khởi chạy STT + PhoBERT NLU v2 WebSocket Server (cổng 8766, tự nhận GPU CUDA nếu có)
Push-Location sim_vision\python
..\..\.venv\Scripts\python.exe -m voice.stt_server --nlu phobert --device auto --port 8766
Pop-Location
```

*(Tùy chọn chạy lại đầy đủ benchmark E2E trên máy có dữ liệu test `data/audio/`: `.\.venv\Scripts\python.exe scripts\eval_e2e_phobert_v2_nlu.py`; để ghép với mô phỏng 3D Godot, chạy thêm `yolo_server.py`, `rl_policy_server.py`, `python -m tts.tts_server` và `cd sim_vision/godot && godot --path .` theo hướng dẫn tại [sim_vision/README.md](../README.md).)*
