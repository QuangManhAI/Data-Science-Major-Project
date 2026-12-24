# 09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md — Kế hoạch Benchmark, Fine-Tune & So sánh Đối chứng `UnternAI/gipformer-v3-vi-zac2026` vs. `PhoASR-whisper-small`

- **Motivation/Background**: Sau khi tinh chỉnh thành công `Qualcomm-AI-Research/PhoASR-whisper-small` (`244M` tham số) qua hai thế hệ LoRA v1 ([07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md): `1.96%` Clean Test WER) và v2 ([08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md): `1.92%` Clean / `10.68%` `babble_10dB_2m`), nhóm phát hiện mô hình mới [**`UnternAI/gipformer-v3-vi-zac2026`**](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026) (`68.6M` tham số kiến trúc Zipformer RNN-T, vô địch Zalo AI Challenge 2026 LifeMate, chạy CPU ONNX `0 MB` VRAM). Nhóm cần đánh giá bài bản xem kiến trúc nhẹ `68.6M` này khi giữ nguyên và khi tinh chỉnh công bằng trên cùng bộ dữ liệu bệnh viện có vượt hoặc bổ trợ được cho `PhoASR-whisper-small` về độ chính xác lẫn hiệu năng triển khai cạnh (`YOLOv8` + `RL` + `PhoBERT` + `VieNeu-TTS`) hay không.
- **Purpose**: Đặc tả lộ trình chuẩn xác và công bằng 1-1 để benchmark zero-shot `gipformer-v3-vi-zac2026` (thường và có hotword y tế), fine-tune từ checkpoint PyTorch gốc [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) trên Google Colab theo đúng công thức **v2 (`babble + distance + child`)**, và đối chiếu toàn diện với **PhoASR (`Base`, `v1`, `v2`)** trên cả ASR 4 điều kiện, luồng E2E NLU/Policy và hồ sơ triển khai thực tế.
- **Overview Pipeline**: `Kiểm toán repo & hợp đồng 1-1 (946/255/265)` -> **Giai đoạn A** Benchmark Zero-Shot & Hotwords (`Gipformer-1.5 Base`, `Gipformer-v3-ZAC2026 Plain & Hotwords` qua `sherpa-onnx`) -> **Giai đoạn B** Fine-Tuning PyTorch `gipformer1.5-68M-rnnt` trên Colab Linux GPU (`35% Clean / 45% Babble / 20% Child`, chọn bằng `Composite Val WER`) + xuất FP32/INT8 ONNX -> **Giai đoạn C** Đối chứng Toàn diện ASR × E2E NLU/Policy × CPU/GPU Deployment & Quyết định kiến trúc cho [stt_server.py](../../../sim_vision/python/voice/stt_server.py).
- **Detailed Plan**: §1 Phân tích Kiến trúc & Kho Checkpoint Gipformer; §2 Thiết kế Công bằng 1-1 & Chống Rò rỉ với PhoASR; §3 Giai đoạn A — Benchmark Zero-Shot & Hospital Hotword Biasing (`sherpa-onnx`); §4 Giai đoạn B — Fine-Tuning `gipformer1.5-68M-rnnt` trên Google Colab (v2 Parity); §5 Giai đoạn C — Ma trận So sánh Toàn diện (`Gipformer` vs. `PhoASR`); §6 Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md), [07_HF_DATASET_EXPORT.md](07_HF_DATASET_EXPORT.md), [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md), [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py), [transcriber.py](../../../sim_vision/python/voice/transcriber.py), [stt_server.py](../../../sim_vision/python/voice/stt_server.py), [vi_numbers.py](../../../sim_vision/python/nlu/vi_numbers.py), [`UnternAI/gipformer-v3-vi-zac2026`](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026), [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), [`ggroup-ai-lab/gipformer`](https://github.com/ggroup-ai-lab/gipformer).
- **Created**: 2026-12-19T12:40:00+07:00
- **Last Updated**: 2026-12-21T08:45:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Phân tích Kiến trúc & Hiện trạng Checkpoint Gipformer](#1-phân-tích-kiến-trúc--hiện-trạng-checkpoint-gipformer)
- [2. Thiết kế Công bằng 1-1 & Chống Rò rỉ với PhoASR](#2-thiết-kế-công-bằng-1-1--chống-rò-rỉ-với-phoasr)
- [3. Giai đoạn A — Benchmark Zero-Shot & Hospital Hotword Biasing (`sherpa-onnx`)](#3-giai-đoạn-a--benchmark-zero-shot--hospital-hotword-biasing-sherpa-onnx)
- [4. Giai đoạn B — Fine-Tuning `gipformer1.5-68M-rnnt` trên Google Colab (Parity với PhoASR v2)](#4-giai-đoạn-b--fine-tuning-gipformer15-68m-rnnt-trên-google-colab-parity-với-phoasr-v2)
- [5. Giai đoạn C — Ma trận So sánh Toàn diện (`Gipformer` vs. `PhoASR`)](#5-giai-đoạn-c--ma-trận-so-sánh-toàn-diện-gipformer-vs-phoasr)
- [6. Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro](#6-lộ-trình-thực-thi-sản-phẩm-bàn-giao--quản-trị-rủi-ro)

---

## 1. Phân tích Kiến trúc & Hiện trạng Checkpoint Gipformer

Kiểm tra trực tiếp kho Hugging Face [**`UnternAI/gipformer-v3-vi-zac2026`**](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026) và kho nền [**`g-group-ai-lab/gipformer1.5-68M-rnnt`**](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) xác nhận một ràng buộc kỹ thuật then chốt trước khi lập trình:

1. **`UnternAI/gipformer-v3-vi-zac2026` chỉ phát hành tệp ONNX FP32 (KHÔNG có `.pt` PyTorch):** Trong repo gồm `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt`, `bpe.model`, `bpe.vocab`, `runtime_config.json`, `SHA256SUMS.txt`. Vì ONNX không dùng trực tiếp để tiếp tục huấn luyện gradient ổn định trong PyTorch/k2, **`gipformer-v3` chỉ phục vụ bước Benchmark Zero-Shot (và Hotword Biasing)**.
2. **Fine-tuning xuất phát từ checkpoint PyTorch gốc `g-group-ai-lab/gipformer1.5-68M-rnnt`:** Repo gốc cung cấp đầy đủ **`model.pt`**, `config.json`, `bpe.model`, `tokens.txt`, bản ONNX FP32 & **INT8** cùng mã nguồn Icefall/k2 tại [`github.com/ggroup-ai-lab/gipformer`](https://github.com/ggroup-ai-lab/gipformer).

| Thuộc tính Kỹ thuật | `UnternAI/gipformer-v3-vi-zac2026` | `g-group-ai-lab/gipformer1.5-68M-rnnt` | `PhoASR-whisper-small` *(v1 / v2 hiện hành)* |
| :--- | :--- | :--- | :--- |
| **Kiến trúc** | Zipformer RNN-Transducer | Zipformer RNN-Transducer | Whisper Encoder–Decoder Seq2Seq |
| **Số tham số** | **`68.6M`** | **`68.6M`** | `244M` *(~3.56× lớn hơn)* |
| **Tệp phát hành** | ONNX FP32 (`encoder/decoder/joiner`) | **PyTorch `model.pt`** + ONNX FP32 & INT8 | Safetensors PyTorch (`~967 MB` merged FP32) |
| **Tiền xử lý âm thanh** | Mono `16 kHz`, 80-bin Fbank (`sherpa-onnx`, khuyến nghị tắt VAD/denoise) | Mono `16 kHz`, 80-bin Fbank | Mono `16 kHz`, 80-ch Log-Mel (`30 s` pad) |
| **Cơ chế ngữ cảnh** | `modified_beam_search` + **Contextual Hotwords** (`beam=12, score=2.5, max_hotwords=20`) | Greedy / `modified_beam_search` + Hotwords | Fine-tune LoRA (`r=32, a=64`) + SpecAugment |
| **Phần cứng mục tiêu** | **CPU ONNX (`0 MB` VRAM)** | **CPU ONNX** (inference) / **Linux CUDA + `k2`** (train) | **GPU CUDA FP16** (hoặc CPU chậm) |
| **Giấy phép gốc** | `MIT` *(tầng fine-tune ZAC2026)* / gốc `CC-BY-NC-4.0` | **`CC-BY-NC-4.0`** *(chỉ phi thương mại — phù hợp đồ án nghiên cứu)* | Open weights (`Qualcomm PhoASR`) |

> **Ghi chú môi trường hiện tại (Windows `.venv`):** Kiểm tra thư viện cục bộ cho thấy đã có `onnxruntime==1.31.0`, `torchaudio==2.6.0+cu124`, `transformers==5.20.2`, `peft==0.21.3`, nhưng **chưa cài `sherpa-onnx`** và không có `k2`/`lhotse`/`icefall` (vốn tối ưu cho Linux). Vì vậy: **Giai đoạn A** cài thêm `sherpa-onnx` trên Windows (hoặc Colab) để benchmark; **Giai đoạn B** chạy hoàn toàn trên **Google Colab Linux GPU**.

```mermaid
flowchart TD
    D["Gold Splits Chuẩn Hóa (946 Train / 255 Val / 265 Test)<br/>0 Speaker Overlap — notworLe/robo-helper-hospital-vi-asr"] --> PA["Giai đoạn A: Zero-Shot & Hotword Benchmark (sherpa-onnx)"]
    D --> PB["Giai đoạn B: Fine-Tune PyTorch gipformer1.5-68M-rnnt (Colab Linux + k2)"]

    PA --> A1["1. Gipformer-1.5 Base (FP32 & INT8)"]
    PA --> A2["2. Gipformer-v3-ZAC2026 Plain (beam=4)"]
    PA --> A3["3. Gipformer-v3-ZAC2026 + Hospital Hotwords<br/>(beam=12, score=2.5, từ hospital_map.json)"]

    PB --> B1["Augment v2 Parity: 35% Clean / 45% Train-Only Babble (5-20dB)<br/>/ 20% Child Pitch-Speed + SpecAugment"]
    B1 --> B2["Chọn Best Checkpoint theo Composite Val WER<br/>0.5 × Clean Val + 0.5 × Babble-10dB-2m Val (Patience EarlyStop)"]
    B2 --> B3["Xuất ONNX FP32 + INT8 + SHA256 (sherpa-onnx)"]
    B1 -.->|"Optional Ablation"| B4["Gipformer-v1 Clean-Only (đối chứng PhoASR v1 1.96%)"]

    A1 & A2 & A3 & B3 --> PC["Giai đoạn C: Đối chứng 1-1 với PhoASR (Base / v1 / v2 Final)"]
    PC --> C1["Test 4 Điều kiện (265 × 4) + Chế độ/Vùng/Trẻ em"]
    PC --> C2["E2E Cascade (STT -> NLU Rule & PhoBERT -> Policy)"]
    PC --> C3["Hồ sơ Edge (CPU FP32/INT8 vs RTX 4060 FP16, Latency/RTF/VRAM)"]
    C1 & C2 & C3 --> DEC["Chốt Engine cho stt_server.py (Port 8766)"]
```

---

## 2. Thiết kế Công bằng 1-1 & Chống Rò rỉ với PhoASR

Để phép so sánh giữa hai họ kiến trúc (Zipformer RNN-T vs. Whisper Seq2Seq) có giá trị khoa học tuyệt đối, **mọi thí nghiệm Gipformer bắt buộc khóa cứng 5 điều kiện tương đương với PhoASR**:

1. **Dùng chính xác cùng bộ chia Gold tách người nói (`0` speaker overlap):**
   - `Train`: **`946` mẫu** (`13` người nói), `Validation`: **`255` mẫu** (`5` người nói), `Test`: **`265` mẫu** (`5` người nói lạ gồm `Le_Ha_Nam_20_A`, `Le_Ha_Nu_20_B7`, `Le_Ha_Nu_30_F30_04`, `Phuong_Uyen_Nu_10`, `Le_Ha_Nu_62_F50`).
   - Tập nguồn lấy từ bundle `gold_asr_colab_bundle.zip` hoặc repo HF [`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr) *(đồng nhất với cấu trúc mô tả ở [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md) & [07_HF_DATASET_EXPORT.md](07_HF_DATASET_EXPORT.md))*.
2. **Cách ly nguồn nhiễu `babble` tuyệt đối giữa `Train / Val / Test`:**
   - Giữ nguyên quy tắc từ [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md): khi tạo nền `babble` (`4–6` giọng nói nền, suy hao `BABBLE_ATTEN_DB = 20 dB`), mẫu `Train` chỉ ghép từ **các người nói khác thuộc `Train`**, mẫu `Val Noisy` chỉ ghép từ `Val`, và bộ `Test` sử dụng đúng hàm [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py) với **4 điều kiện cố định**:
     - `clean_1m` (`none`, `1.0 m`, $\infty$ SNR)
     - `babble_20dB_1m` (`babble`, `1.0 m`, `+20.0 dB`)
     - `babble_10dB_2m` (`babble`, `2.0 m`, `+3.98 dB` effective SNR)
     - `babble_5dB_3m` (`babble`, `3.0 m`, `-4.54 dB` effective SNR)
3. **Chuẩn hóa văn bản chấm điểm (`Text Normalization Parity`):**
   - Áp dụng **cùng một hàm chuẩn hóa chữ thường, bỏ dấu câu, xử lý số đọc/ký tự số** (tham chiếu [vi_numbers.py](../../../sim_vision/python/nlu/vi_numbers.py) và hàm eval trong `eval_e2e_stt_nlu_hospital.py` trên nhánh `feat/asr-v1-integration`) trước khi tính `WER`, `CER`, `Exact Match` để không thiên vị Whisper hay Zipformer về cách viết hoa/dấu câu.
4. **Cấm chạm tập `Test` trong quá trình chọn mô hình:**
   - Mọi siêu tham số, tỷ lệ specaugment/noise, lựa chọn checkpoint tốt nhất và tinh chỉnh hotword score chỉ chấm trên **`Validation (255 Clean + 255 Babble-10dB-2m)`**. Tập `Test (265 × 4)` chỉ chấm **1 lần duy nhất** cho từng phiên bản chốt.
5. **Tôn trọng tiền xử lý gốc của Gipformer:**
   - `runtime_config.json` của `gipformer-v3` ghi chú rõ: *"Chỉ đưa về mono và 16 kHz. VAD và DeepFilterNet3 đã thử trên dev, không tốt hơn audio gốc, nên không bật."* — vì vậy đưa thẳng tệp WAV Silver `16 kHz mono` vào bộ giải mã `sherpa-onnx` không bật thêm VAD/DeepFilterNet ngoài.

---

## 3. Giai đoạn A — Benchmark Zero-Shot & Hospital Hotword Biasing (`sherpa-onnx`)

### 3.1. Cài đặt suy luận & tải checkpoint
- Cài `sherpa-onnx` trong `.venv` (khi bước sang giai đoạn thực thi) và tải nguyên vẹn các tệp từ 2 repo Hugging Face về cục bộ (bị `.gitignore` bỏ qua phần nhị phân):
  - `models/gipformer-v3-vi-zac2026/` (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt`, `bpe.model`, `runtime_config.json`, kiểm tra `SHA256SUMS.txt`).
  - `models/gipformer1.5-68M-rnnt/` (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`, cả bản `.int8.onnx`, `tokens.txt`, `bpe.model`, `config.json`).

### 3.2. Ba cấu hình Zero-Shot cần đo kiểm
1. **`Gipformer-1.5 Base (Plain)`:** Đo ở cả **FP32** và **INT8** (`modified_beam_search`, `max_active_paths=4`) để thiết lập mốc gốc trước ZAC2026 và trước fine-tuning bệnh viện.
2. **`Gipformer-v3-ZAC2026 (Plain)`:** `decoding_method="modified_beam_search"`, `max_active_paths=4`, không hotwords — đo năng lực thuần của mô hình vô địch ZAC2026 trên miền bệnh viện.
3. **`Gipformer-v3-ZAC2026 + Hospital Hotwords`:** Tái lập đúng tham số LifeMate trong `runtime_config.json` (`decoding_method="modified_beam_search"`, `max_active_paths=12`, `hotwords_score=2.5`, `max_hotwords=20`):
   - **Nguồn hotwords tĩnh hợp lệ (không rò rỉ dữ liệu test):** Trích xuất tự động danh sách tối đa `20` cụm từ chuyên biệt (`>= 2` âm tiết theo `min_syllables=2`) từ [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json) & tập từ vựng hành chính bệnh viện (ví dụ: tên khoa *tim mạch, tai mũi họng, da liễu, nhi, sản, cấp cứu*, dịch vụ *bảo hiểm y tế, mã QR, thang máy, nhà thuốc, quầy thu ngân, chụp cộng hưởng từ, robot*).
   - So sánh trực tiếp **Plain vs. +Hospital Hotwords** để tách riêng phần đóng góp của cơ chế bias từ vựng mà chưa cần huấn luyện lại.

---

## 4. Giai đoạn B — Fine-Tuning `gipformer1.5-68M-rnnt` trên Google Colab (Parity với PhoASR v2)

### 4.1. Tại sao chạy trên Google Colab Linux GPU
- Kiến trúc `gipformer1.5-68M-rnnt` huấn luyện theo stack **Icefall / `k2` / `lhotse`** (tính RNN-T Pruned Loss bằng CUDA kernels của `k2`). Hệ sinh thái `k2` hỗ trợ mượt trên **Linux x86_64 Colab (T4 / L4 / A100)** trong khi cài đặt trên Windows rất dễ xung đột ABI.

### 4.2. Công thức Huấn luyện Tương đương PhoASR v2 (`Gipformer-Hospital v2`)
Tái sử dụng mã nguồn huấn luyện từ [`github.com/ggroup-ai-lab/gipformer`](https://github.com/ggroup-ai-lab/gipformer) kết hợp bộ sinh dữ liệu động trên `946 Train` của PhoASR v2 ([08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md)):

1. **Pha trộn tăng cường dữ liệu động (`On-the-Fly Augmentation` mỗi epoch, chỉ trên `13` người `Train`):**
   - **`35%` Clean `1.0 m`:** Giữ neo độ chính xác ở phòng yên tĩnh.
   - **`45%` Hospital Babble + Distance (`5–20 dB SNR`, `0.8–2.5 m`):** Trộn `4–6` giọng nền từ các người nói khác trong `Train` mô phỏng sảnh bệnh viện đông người.
   - **`20%` Child / Accent Perturbation:** Pitch-shift `+2.5..+4.5` semitones + speed perturbation `0.90–1.10×` (± `babble 10–20 dB`) cộng thêm **SpecAugment** tiêu chuẩn của Icefall.
   - *(Tuỳ chọn bảo vệ tổng quát: Nếu ghi nhận hiện tượng quên từ ngoài kịch bản khi eval, bổ sung replay `10–20%` dữ liệu tiếng Việt phổ thông công khai như VIVOS / CommonVoice-vi vào `Train`.)*
2. **Tiêu chuẩn Chọn Mô hình & Lưu trữ Drive:**
   - Đánh giá mỗi epoch trên cả `Val Clean (255)` và `Val Babble-10dB-2m (255)`.
   - Tiêu chí chọn checkpoint duy nhất:
     $$\text{Val Composite WER} = 0.5 \times \text{WER}_{\text{Val Clean}} + 0.5 \times \text{WER}_{\text{Val Babble-10dB-2m}}$$
   - Dùng `patience` early stopping (`5` epochs không cải thiện) và tự động sao lưu `best.pt` + `last.pt` lên Google Drive tránh mất tiến trình khi Colab ngắt kết nối.
3. **Thí nghiệm đối chứng phụ (`Gipformer-Hospital v1 Clean-Only` — tuỳ chọn):**
   - Huấn luyện nhanh `1` nhánh chỉ trên `946` mẫu sạch (+ SpecAugment/speed perturb nhẹ) để có điểm đối chứng sòng phẳng 1-1 với mức `1.96%` Clean Test WER của **PhoASR LoRA v1**.
4. **Xuất mô hình triển khai (`Export & Verify`):**
   - Averaging các checkpoint tốt nhất cuối hội tụ (theo kinh nghiệm Team TrustedAI ở ZAC2026) hoặc chọn `best-valid-loss`/`best-composite-wer`.
   - Export sang **ONNX FP32** (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`) và **ONNX INT8 Dynamic Quantization** (`.int8.onnx`), ghi `SHA256SUMS` và kiểm tra chéo đầu ra PyTorch vs. ONNX (`diff` WER trên `Val` $< 0.2\text{ pp}$).

---

## 5. Giai đoạn C — Ma trận So sánh Toàn diện (`Gipformer` vs. `PhoASR`)

Toàn bộ kết quả sau thực thi sẽ được tổng hợp vào báo cáo đối chứng theo đúng 4 bảng dưới đây (các ô số liệu của `PhoASR` đã khóa từ [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md) và [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md)):

### 5.1. Bảng 1 — Kết quả ASR trên Tập Test Độc lập (`N = 265` × `4` Điều kiện Âm học)

| Mô hình / Phiên bản | Runtime | `clean_1m` (WER / EM) | `babble_20dB_1m` (WER / EM) | `babble_10dB_2m` (WER / EM) | `babble_5dB_3m` (WER / EM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PhoASR Base** *(Zero-Shot)* | RTX 4060 FP16 | `8.81% / 60.38%` | `11.05% / 53.96%` | `40.78% / 22.64%` | `98.58% / 1.13%` |
| **PhoASR LoRA v1** *(Clean FT)* | RTX 4060 FP16 | `1.96% / 88.30%` | `3.47% / 84.91%` | `33.70% / 41.51%` | `125.25% / 2.64%` |
| **PhoASR LoRA v2 Final** *(Noise+Child FT)* | RTX 4060 FP16 | **`1.92% / 90.57%`** | **`2.37% / 90.19%`** | **`10.68% / 72.08%`** | **`87.76% / 15.47%`** |
| **Gipformer-1.5 Base** *(Plain)* | CPU ONNX FP32 | `TBD` | `TBD` | `TBD` | `TBD` |
| **Gipformer-v3-ZAC2026** *(Plain, beam=4)* | CPU ONNX FP32 | `TBD` | `TBD` | `TBD` | `TBD` |
| **Gipformer-v3-ZAC2026 + Hotwords** *(beam=12)* | CPU ONNX FP32 | `TBD` | `TBD` | `TBD` | `TBD` |
| **Gipformer-1.5-Hospital v2** *(Plain & +Hotwords)* | CPU ONNX FP32/INT8 | `TBD` | `TBD` | `TBD` | `TBD` |

### 5.2. Bảng 2 — Phân rã Theo Người nói, Chế độ & Vùng miền trên `Test` (`clean_1m` + `babble_10dB_2m`)

| Phân nhóm (`Test N=265`) | Số mẫu | PhoASR Base | PhoASR v1 | PhoASR v2 | Gipformer-v3 (+HW) | Gipformer-Hospital v2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chế độ đọc (`_r`) / Tự nhiên (`_n`) | `149 / 116` | `7.67% / 8.91%` | `2.53% / 1.24%` | `TBD` | `TBD` | `TBD` |
| Miền Nam / Trung / Bắc *(Tuổi 62)* | `160 / 70 / 10` | `6.75% / 8.58% / 6.98%` | `0.80% / 0.93% / 3.49%` | `TBD` | `TBD` | `TBD` |
| **Trẻ em (`Phuong_Uyen_Nu_10`)** | `25` | `18.32%` | `12.57%` *(48% EM)* | `14.66%` *(52% EM)* | `TBD` | `TBD` |

### 5.3. Bảng 3 — Độ chính xác Hội thoại Đầu-Cuối (`STT -> NLU [Rule & PhoBERT] -> Policy`)

Đo bằng harness đánh giá đầu-cuối (`audio_sim.py` + `Nlu("rule")` + `PhoBERT-base-v2-hospital-nlu-vi` + `policy.decide`) trên cùng `265 × 4` mẫu:
- Chỉ số bắt buộc: **`NLU Intent Accuracy (%)`**, **`Policy Action+Target Accuracy (%)`**, và **`cap_cuu` Recall (%)** (mốc tham chiếu `PhoASR v1`: `clean_1m` đạt `98.49% Intent / 97.74% Policy`; `babble_20dB_1m` đạt `99.25% Intent / 98.87% Policy`; `babble_10dB_2m` đạt `78.11% Intent`).

### 5.4. Bảng 4 — Hồ sơ Triển khai Cạnh (`Deployment Profile`) & Quy tắc Chọn Mô hình Sản phẩm

| Chỉ số Vận hành | PhoASR LoRA v2 (`GPU FP16`) | Gipformer-v3 / FT (`CPU FP32`) | Gipformer-v3 / FT (`CPU INT8`) |
| :--- | :---: | :---: | :---: |
| **Dung lượng đĩa (MB)** | `~967 MB` *(merged)* | `~270 MB` | **`~70–90 MB`** *(dự kiến)* |
| **VRAM GPU tiêu thụ** | `~1.0–1.5 GB` *(cạnh tranh YOLO + RL)* | **`0 MB` (chạy hoàn toàn CPU)** | **`0 MB` (chạy hoàn toàn CPU)** |
| **Latency `batch=1` P50 / P95 (ms)** | `622.5 ms` *(v1 clean baseline)* | `TBD` *(đo 4 & 8 luồng)* | `TBD` *(đo 4 & 8 luồng)* |
| **RTF (Real-Time Factor)** | `0.0176` *(GPU batched)* / `~0.15` *(batch=1)* | `TBD` | `TBD` |
| **Ảnh hưởng Hotword (`±`)** | Không hỗ trợ native | Đo $\Delta$ WER & $\Delta$ Latency | Đo $\Delta$ WER & $\Delta$ Latency |

**Tiêu chí Quyết định Engine cho [stt_server.py](../../../sim_vision/python/voice/stt_server.py) (Port `8766`):**
- Chọn **Gipformer-Hospital v2 (CPU ONNX)** làm mặc định nếu đồng thời đạt: (a) chênh lệch WER trên `clean_1m` và `babble_20dB_1m` **$\le +1.0\text{ pp}$** so với `PhoASR v2` (hoặc tốt hơn), (b) `NLU Intent >= 98%` ở `1 m`, (c) `babble_10dB_2m` WER **$\le 12\%$**, và (d) `Latency P50 < 250 ms` với **`0 MB` VRAM**.
- Nếu `PhoASR v2` vẫn vượt trội rõ rệt về độ chính xác ở `babble_10dB_2m` hoặc giọng trẻ em/miền Trung (`> 2.5 pp` Intent/WER) trong phạm vi VRAM RTX 4060 cho phép, giữ `PhoASR v2` làm engine mặc định và cung cấp **cờ chọn `--engine gipformer`** như backend siêu nhẹ / dự phòng không cần GPU.

---

## 6. Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro

### 6.1. Danh sách Sản phẩm Bàn giao Khi Triển khai Kế hoạch
*(Các tệp mới dưới đây đã được khởi tạo theo Giai đoạn A và chuẩn bị Colab Giai đoạn B trên nhánh `antigravity`):*
1. **Harness Benchmark Gipformer trên Windows/Colab ([eval_gipformer_gold_4cond.py](../../../scripts/asr/eval_gipformer_gold_4cond.py)):** Chạy `sherpa-onnx` với 4 điều kiện [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py), hỗ trợ bật/tắt hotwords từ [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), đo `WER/CER/EM`, latency P50/P95, RTF, RAM/VRAM và xuất JSON/CSV cùng schema với PhoASR.
2. **Notebook Fine-Tuning trên Colab ([07_gipformer15_hospital_v2_colab.ipynb](../../../notebooks/07_gipformer15_hospital_v2_colab.ipynb)):** Cài `k2` + `lhotse` + `icefall` + repo `ggroup-ai-lab/gipformer`, thực hiện `v2` data mixing (`35/45/20`), Optuna/Grid nhanh trên `Val Composite WER`, lưu Drive `best+last`, export FP32 & INT8 ONNX.
3. **Adapter Runtime Tùy chọn ([gipformer_transcriber.py](../../../sim_vision/python/voice/gipformer_transcriber.py)):** Wrapper tương thích giao diện `PhoWhisperTranscriber` trong [transcriber.py](../../../sim_vision/python/voice/transcriber.py) để chạy thẳng qua `eval_e2e_stt_nlu_hospital.py` (tính cả Rule NLU và PhoBERT NLU) và [stt_server.py](../../../sim_vision/python/voice/stt_server.py).
4. **Báo cáo Tổng kết So sánh & Trực quan hóa ([10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md)):** Đã điền đầy đủ Bảng 1–4 cho Giai đoạn A (`base` / `v3`), Giai đoạn B (`Gipformer-1.5-Hospital v2` CPU FP32/INT8) và benchmark RTX 4060 GPU ([bench_gipformer_gpu.py](../../../scripts/asr/bench_gipformer_gpu.py)), kèm 5 biểu đồ trực quan đối chứng với PhoASR tại [figures/10_gipformer_vs_phoasr/](figures/10_gipformer_vs_phoasr/) và Decision Log §5.4 chốt khuyến nghị kiến trúc (`CPU INT8`).

### 6.2. Rủi ro Kỹ thuật & Phương án Phòng ngừa
1. **Không khớp phiên bản `k2` với PyTorch/CUDA trên Google Colab:** Đọc chính xác `torch.__version__` và `torch.version.cuda` ở Cell 1 trước khi cài wheel `k2` chính thức từ index `k2-fsa.org`; cố định seed & test forward/backward 1 batch trước khi chạy toàn bộ epochs.
2. **Khác biệt nhánh Git (hiện đang ở nhánh `antigravity`):** Kiểm tra trực tiếp trước khi viết kế hoạch cho thấy `src/data/stt/` và `data/audio/artifacts/evaluation/` của bộ Gold hiện nằm bên nhánh `feat/data` / Google Drive bundle (`gold_asr_colab_bundle.zip`) hoặc HF [`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr), còn `eval_e2e_stt_nlu_hospital.py` nằm ở `feat/asr-v1-integration`. Bước thực thi đầu tiên cần đồng bộ hoặc nạp đúng dataset từ HF/Drive bundle mà không phá cấu trúc nhánh hiện tại.
3. **OOV & Khác biệt Tokenizer BPE khi Hotword Biasing (`sherpa-onnx`):** Mọi cụm hotword sinh từ [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json) phải được mã hóa kiểm chứng trước qua `bpe.model` / `tokens.txt` để loại bỏ ký tự lạ hoặc mã số nguyên thô (`"304"` vs `"ba lẻ bốn"`), bảo đảm khớp chuẩn `vi_numbers.py`.
4. **Ràng buộc Giấy phép (`CC-BY-NC-4.0`):** `gipformer1.5-68M-rnnt` mang giấy phép phi thương mại `CC-BY-NC-4.0` — hoàn toàn hợp lệ cho đồ án nghiên cứu và mô phỏng, cần ghi chú rõ trong báo cáo tốt nghiệp & model card nếu đóng gói sản phẩm cuối.
