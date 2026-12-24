# 11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md — Kế hoạch Fine-Tune PhoBERT-base-v2 NLU (v3) Chuyên biệt cho Đầu vào Gipformer-1.5-Hospital v2

- **Motivation/Background**: Sau khi `Gipformer-1.5-Hospital v2 INT8` chứng minh ưu thế vượt trội so với `PhoASR LoRA v2` trong [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md) (`6.07%` vs `11.05%` WER tại `babble_10dB_2m`; `98.11%` vs `93.58%` PhoBERT Intent; `62 ms` CPU P50 và **`0 MB` VRAM**), phân tích định tính đầu-cuối cho thấy bộ trọng số **PhoBERT NLU v2** hiện tại ([02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md)) vốn được tinh chỉnh với hỗn hợp lỗi giải mã kiểu Whisper lại gặp phân bố lỗi khác biệt khi chuyển sang Zipformer RNN-T (`97.36%` `clean_1m`, `97.74%` `babble_20dB_1m`, `44.15%` `babble_5dB_3m`). Đặc biệt, toàn bộ `7/7` lỗi PhoBERT của `Gipformer` trên `clean_1m` rơi vào cụm biến âm/rớt đầu câu của giọng trẻ em (`Phuong_Uyen_Nu_10`), kích hoạt nhầm cảnh báo khẩn cấp `cap_cuu` hoặc lệch ngữ nghĩa nhẹ. Nhóm cần tinh chỉnh thế hệ **PhoBERT NLU v3** khớp đúng phân bố lỗi Zipformer/Gipformer để đóng hoàn toàn khoảng cách cuối cùng trên chuỗi `STT (CPU) -> NLU -> Policy`.
- **Purpose**: Đặc tả lộ trình khoa học và chống rò rỉ tuyệt đối để sinh dữ liệu ASR thực tế từ chính `Gipformer-1.5-Hospital v2` trên tập `Train` (`13` người nói), thiết kế hàm mất mát đồng bộ sạch–nhiễu (**Clean-to-Gipformer R-Drop / KL Consistency**), tối ưu Optuna trên Google Colab GPU + hiệu chỉnh ngưỡng OOD (`threshold.json`), nhằm đạt `Intent >= 98.5%` ở cả `1 m` lẫn `10dB_2m` mà không làm rơi `gt_clean >= 99.0%` hay `cap_cuu Recall`.
- **Overview Pipeline**: `Gold Train (946 clip, 13 spk)` + `audio_sim (15/10/7 dB + Child)` -> Giải mã qua `Gipformer-1.5-Hospital v2 INT8` & `Base` (lọc `WER <= 65%`, gán mảnh hỏng nặng `5 dB` sang `unknown` OOD) -> Hợp nhất `3-Tier Gipformer-Matched Dataset` (`~1,504` Clean/Hybrid + ASR Noisy + Zipformer Perturbations, `underthesea`) -> Colab GPU Optuna `12 trials` (`Weighted CE + Clean-Gipformer KL R-Drop`, tối ưu Composite `Gip-Clean / Gip-10dB / OOD` + cổng cứng `7/7 cap_cuu`) -> Hiệu chỉnh `Temperature + threshold.json` -> Kiểm định Held-Out Gold Test (`N=265`, 5 tầng) & 5-Fold Speaker CV (`18 spk`) -> Triển khai `PHOBERT_FT_DIR` (+ tùy chọn ONNX INT8 CPU `0 MB` VRAM toàn stack).
- **Detailed Plan**: §1 Phân tích Khoảng trống NLU khi chuyển PhoASR -> Gipformer; §2 Thiết kế Dữ liệu 3 Tầng Khớp Lỗi Zipformer (Chống Rò rỉ); §3 Kiến trúc Huấn luyện, Clean-Gipformer R-Drop & Tối ưu Optuna; §4 Ma trận Đánh giá, 5-Fold CV & KPIs Nghiệm thu; §5 Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro.
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md), [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), [01_NLU_PLAN_AND_BASELINES.md](../nlu_finetune/01_NLU_PLAN_AND_BASELINES.md), [02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md), [config.py](../../../sim_vision/python/nlu/config.py), [nlu.py](../../../sim_vision/python/nlu/nlu.py), [phobert_intent.py](../../../sim_vision/python/nlu/phobert_intent.py), [train_phobert.py](../../../sim_vision/python/nlu/train_phobert.py), [policy.py](../../../sim_vision/python/nlu/policy.py), [text_norm.py](../../../sim_vision/python/voice/text_norm.py), [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py), [gipformer_transcriber.py](../../../sim_vision/python/voice/gipformer_transcriber.py), [gipformer_stage_b_benchmark.json](../../../experiments/results/gipformer_stage_b_benchmark.json).
- **Created**: 2026-12-21T09:20:00+07:00
- **Last Updated**: 2026-12-22T11:25:00+07:00

---

[STATUS: COMPLETED] *(Đã hoàn tất thực thi qua v3.0 & v3.1; xem kết quả tại [12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md](12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md) và model HF [`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3))*

## Mục lục

- [1. Phân tích Khoảng trống NLU khi chuyển PhoASR sang Gipformer](#1-phân-tích-khoảng-trống-nlu-khi-chuyển-phoasr-sang-gipformer)
- [2. Thiết kế Dữ liệu 3 Tầng Khớp Lỗi Zipformer (Chống Rò rỉ)](#2-thiết-kế-dữ-liệu-3-tầng-khớp-lỗi-zipformer-chống-rò-rỉ)
- [3. Kiến trúc Huấn luyện, Clean-Gipformer R-Drop & Tối ưu Optuna](#3-kiến-trúc-huấn-luyện-clean-gipformer-r-drop--tối-ưu-optuna)
- [4. Ma trận Đánh giá, 5-Fold Speaker CV & Tiêu chí Nghiệm thu (KPIs)](#4-ma-trận-đánh-giá-5-fold-speaker-cv--tiêu-chí-nghiệm-thu-kpis)
- [5. Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro](#5-lộ-trình-thực-thi-sản-phẩm-bàn-giao--quản-trị-rủi-ro)

---

## 1. Phân tích Khoảng trống NLU khi chuyển PhoASR sang Gipformer

Số liệu đo 1-chọi-1 từ [gipformer_stage_b_benchmark.json](../../../experiments/results/gipformer_stage_b_benchmark.json) và [02_PHOBERT_NLU_V2_RESULTS.md](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md) cho thấy mô hình **PhoBERT NLU v2** hiện tại (huấn luyện theo phân bố lỗi PhoASR) phản ứng khác rõ rệt khi nhận chuỗi từ **Gipformer-1.5-Hospital v2**:

| Tầng Đầu vào (`Gold Test N=265`) | PhoASR LoRA v2 + **PhoBERT v2** | Gipformer-v2 FP32 + **PhoBERT v2** | Gipformer-v2 INT8 + **PhoBERT v2** | Chẩn đoán Chênh lệch |
| :--- | :---: | :---: | :---: | :--- |
| **`clean_1m`** | **`98.87%`** *(3 lỗi)* | `97.36%` *(7 lỗi)* | `97.36%` *(7 lỗi)* | Người lớn đúng **240/240 (100%)**; **7/7 lỗi** đều ở giọng trẻ em `Phuong_Uyen_Nu_10` (`K01..K13`) |
| **`babble_20dB_1m`** | **`98.87%`** | `97.74%` | `97.74%` | Đạt 100% `cap_cuu` (`9/9`), còn hụt `1.13 pp` ở các câu đọc trẻ em |
| **`babble_10dB_2m`** | `93.58%` *(17 lỗi)* | **`98.11%`** *(5 lỗi)* | **`98.11%`** *(5 lỗi)* | Gipformer giữ ngữ nghĩa vượt trội (**`-12` lỗi** so với PhoASR v2) |
| **`babble_5dB_3m`** | `35.47%` | `43.02%` | **`44.15%`** | Gipformer sinh cụm ngắn cụt thay vì bịa câu dài như Whisper |

### Bốn dạng lỗi đặc trưng của Zipformer/RNN-T cần PhoBERT NLU v3 thích nghi

1. **Rớt từ khóa đầu câu & tiền tố kích hoạt (`onset/wake-word deletion`):**
   Khác với mô hình encoder-decoder Whisper thường cố hoàn chỉnh ngữ pháp cả câu, RNN-T ở SNR vừa đôi khi nuốt cụm mở đầu không mang trọng âm như `"robot ơi"`, `"cho tôi hỏi"`, `"khoa"`, `"em"` (ví dụ: `"robot ơi chỗ khám cho trẻ con ở đâu"` $\rightarrow$ `"ơi chỗ khám cho trẻ con ở đâu"`, `"khoa nhi ở tầng mấy"` $\rightarrow$ `"nhi ở tầng mấy"`). PhoBERT v2 chưa học chú trọng các mảnh vị ngữ/đối tượng còn lại (`"nhi ở tầng mấy"` $\rightarrow$ `hoi_khoa`).
2. **Đổi âm ngắn giọng trẻ em dẫn tới nhầm lớp hoặc kích hoạt nhầm `cap_cuu`:**
   - Lỗi đổi danh từ cùng âm tiết: `"chỗ uống nước ở đâu ạ"` $\rightarrow$ `"chỗ uống thuốc ở đâu ạ"` khiến PhoBERT v2 kéo nhầm sang `nha_thuoc` thay vì `tien_ich` (`K06_r`).
   - Lỗi biến âm nhạy cảm: `"robot ơi con bị lạc mẹ rồi"` (`gap_nhan_vien`) $\rightarrow$ `"có ơi con bị làm ngã rồi"` (`K04_r`), hay `"con không tìm thấy bố robot giúp con với"` $\rightarrow$ `"con không kịp thấy bố rồi giúp con với"` (`K05_r`), làm mô hình hoặc [nlu.py](../../../sim_vision/python/nlu/nlu.py) gán nhầm `cap_cuu`. Cần bổ sung cặp tương phản (*hard-negative contrast*) phân biệt *"lạc bố/mẹ, gọi nhân viên"* vs. *"chảy máu, ngất xỉu, đau ngực cấp cứu"* cũng như lưu ý vai trò luật `emergency_rule` tiền xử lý.
3. **Văn bản thuần chữ thường không dấu câu & lệch phân đoạn `underthesea`:**
   [gipformer_transcriber.py](../../../sim_vision/python/voice/gipformer_transcriber.py) trả chữ HOA (chuẩn hóa qua [text_norm.py](../../../sim_vision/python/voice/text_norm.py) về chữ thường sạch, **0 dấu chấm phẩy**). Khi câu mất chủ ngữ hoặc nối liền mệnh đề (*"con bị sốt mẹ bảo đi khám nhi ở đâu ạ"* $\rightarrow$ *"phòng bị sốt và máu đi khám nhi ở đâu ạ"*), `underthesea` ghép cụm khác bản câu đầy đủ dấu câu, làm trôi vector phân loại nếu NLU chỉ quen văn bản sạch hoặc lỗi dấu kiểu Whisper.
4. **Mảnh vỡ cực ngắn ở `babble_5dB_3m` & hiệu chỉnh từ chối OOD (`unknown`):**
   Ở `-4.5 dB` SNR hiệu dụng, Gipformer xuất cụm cụt 2–4 âm tiết (*"đi tiếp nha"*, *"em xong thì gửi xe máy..."*), đòi hỏi PhoBERT v3 kết hợp **ngưỡng tin cậy `threshold.json`** đẩy các mảnh vô nghĩa về `unknown` thay vì ép đoán sai intent hành động sai hướng robot.

---

## 2. Thiết kế Dữ liệu 3 Tầng Khớp Lỗi Zipformer (Chống Rò rỉ)

Toàn bộ dữ liệu sinh ASR chỉ phép trích từ **tập `Train` (`946` mẫu, `13` người nói)** của `TDV/robo-helper-hospital-vi-asr` — tuyệt đối không chạm tới `5` người nói `Val` (`255`) và `5` người nói `Test` (`265`).

```mermaid
flowchart TD
    T1["Tầng 1: ~1,504 Mẫu Clean + Hybrid + OOD (Đã lọc trùng Val/Test < 0.90)"]
    TR["Gold Train Audio (946 clip, 13 người nói)"] --> SIM["audio_sim.py (On-the-fly Train-Only Babble 15 / 10 / 7 dB + Child Pitch-Shift)"]
    SIM --> ASR["Giải mã Thực tế qua Gipformer-1.5-Hospital v2 INT8 & Gipformer-1.5 Base"]
    ASR -->|"0% < WER <= 65% (Giữ nhãn gốc)"| T2["Tầng 2: ~1,800 Câu Nhiễu Gipformer Thật (Đặc thù RNN-T)"]
    ASR -->|"5 dB Mảnh Hỏng Nặng (WER >= 75%, ít từ khóa)"| OOD["Bổ sung OOD unknown An toàn"]
    T1 --> PERT["Tầng 3: Rớt tiền tố 'robot ơi/khoa' (p=0.15) + Cặp Tương phản Trẻ em"]
    T1 & T2 & OOD & PERT --> SEG["Tách từ đồng nhất underthesea (MAX_SEQ_LEN=64)"]
    SEG --> FT["Colab GPU Optuna: Weighted CE + Clean-Gipformer R-Drop KL"]
    FT --> CAL["Hiệu chỉnh Temperature + threshold.json (Gip-Val Composite + 7/7 cap_cuu)"]
    CAL --> EVAL["Đánh giá 1-1 trên PhoASR v2 vs. Gipformer-v2 FP32/INT8 + 5-Fold CV"]
```

### Quy tắc Cấu thành 3 Tầng Dữ liệu (`script` đề xuất: `scripts/build_gipformer_nlu_dataset.py`)

- **Tầng 1 — Gốc Clean + Hybrid Templates (`~1,504` mẫu, kế thừa từ NLU v2):**
  Giữ nguyên bộ Clean Train + Template mở rộng đủ `20/20` lớp trong [config.py](../../../sim_vision/python/nlu/config.py) (`INTENTS`) và bộ `unknown` OOD, đã kiểm lọc độ tương đồng Levenshtein `< 0.90` với `Val/Test`.
- **Tầng 2 — Giải mã ASR Thật Từ `Gipformer-1.5-Hospital v2 INT8` (`100%` chống tự kỷ lục sạch):**
  - **Không giải mã trên audio `clean_1m` của `Train`** (vì mô hình vừa học trên `Train` đạt gần `0%` WER, không sinh lỗi thực tế). Thay vào đó, phối trộn mỗi clip `Train` qua [audio_sim.py](../../../sim_vision/python/voice/audio_sim.py) tại các mức **nhiễu `Train-Only` mạnh hơn (`15 dB / 1.5 m`, `10 dB / 2 m`, `7 dB / 2.5 m`)** và **biến điệu giọng trẻ em (`+2.5..+4.0` bán cung + tốc độ `0.92–1.08×`)**, đồng thời chạy song song qua **cả `Gipformer-1.5 Base` (nhiều lỗi chưa học)** lẫn **`Gipformer-1.5-Hospital v2 INT8`**.
  - Lọc lấy các giả thuyết có **`0% < WER <= 65%`** giữ nguyên nhãn intent gốc (`~1,800` câu đa dạng ngữ cảnh phát âm); các mảnh vỡ cực nhiễu (`WER >= 75%` và mất hoàn toàn danh/động từ khóa y khoa) được trích mẫu kiểm soát đưa vào lớp `unknown` để dạy NLU biết *từ chối trả lời* thay vì đoán mò ở `babble_5dB_3m`.
- **Tầng 3 — Nhiễu Cấu trúc Zipformer (`Deterministic Text Perturbations`):**
  - *Drop tiền tố (`p = 0.15`):* Loại ngẫu nhiên cụm gọi đầu (`"robot ơi"`, `"cho tôi hỏi"`, `"cho em hỏi"`, `"làm ơn chỉ giúp"`) hoặc từ `"khoa"` đứng đầu (`"khoa nhi..."` $\rightarrow$ `"nhi..."`).
  - *Đưa toàn bộ về chuẩn [text_norm.py](../../../sim_vision/python/voice/text_norm.py):* Chữ thường, không dấu câu, tách từ qua `underthesea` đúng hệt runtime [phobert_intent.py](../../../sim_vision/python/nlu/phobert_intent.py).
  - *Cân bằng cặp trẻ em `gap_nhan_vien` vs. `cap_cuu`:* Bổ sung biến thể các câu trẻ em thất lạc người thân (*"lạc mẹ", "lạc bố", "không thấy mẹ", "bị làm ngã" vs "té chảy máu", "cứu với"*) kèm `WeightedNluTrainer` trọng số lớp `[0.25, 3.0]`.

---

## 3. Kiến trúc Huấn luyện, Clean-Gipformer R-Drop & Tối ưu Optuna

Kế thừa nền tảng [train_phobert.py](../../../sim_vision/python/nlu/train_phobert.py) (và notebook NLU Colab `06_phobert_nlu_hospital_colab_optuna.ipynb`), bổ sung 3 nâng cấp kỹ thuật cho **v3**:

1. **Hàm Mất mát Tổng hợp `Weighted CE + Clean-Gipformer Consistency (R-Drop KL)`:**
   Với mỗi mẫu Tầng 2 $(x_{\text{gip}}, y)$ ghép cặp với câu gốc sạch $(x_{\text{gt}}, y)$, bên cạnh Cross-Entropy có trọng số lớp + label smoothing:
   $$\mathcal{L} = \mathcal{L}_{\text{CE}}\big(P(y \mid x_{\text{gip}})\big) + \alpha \cdot D_{\text{KL}}\Big(P_{\text{sg}}(y \mid x_{\text{gt}}) \,\Big\|\, P(y \mid x_{\text{gip}})\Big)$$
   trong đó $P_{\text{sg}}(\cdot \mid x_{\text{gt}})$ ngừng lan truyền gradient (*stop-gradient*) hoặc đồng huấn luyện hai chiều nhẹ ($\alpha \in [0.1, 0.5]$), ép biểu diễn của chuỗi lỗi Gipformer căn chỉnh sát với phân phối lớp của câu sạch chuẩn.
2. **Tìm kiếm Siêu tham số Optuna (`12` Trials trên Colab T4):**
   Thu hẹp vùng tìm kiếm xung quanh cấu hình thắng cuộc của v2 (`batch_size = 16`, `lr ∈ [2.5e-5, 6.0e-5]`, `weight_decay ∈ [1e-4, 2e-2]`, `label_smoothing ∈ [0.02, 0.10]`, `rdrop_alpha ∈ [0.1, 0.5]`, `t2_ratio ∈ [0.35, 0.65]`):
   - **Hàm mục tiêu (`Gipformer-Native Composite Val Macro-F1`):**
     $$\text{Score} = 0.45 \cdot F_1(\text{Val Gipformer Clean 1m}) + 0.45 \cdot F_1(\text{Val Gipformer 10dB 2m}) + 0.10 \cdot F_1(\text{Val OOD})$$
   - **Cổng an toàn cứng:** Bất kỳ trial nào có `cap_cuu Recall < 100% (7/7)` trên `Val Clean` sẽ bị gắn cờ loại khi chọn checkpoint tốt nhất.
3. **Hiệu chỉnh Nhiệt độ & Ngưỡng Tin cậy (`conf_threshold` -> `threshold.json`):**
   Quét ngưỡng `[0.30..0.85]` trên tập `Val Gipformer (Clean + 10dB + OOD)` để cập nhật `threshold.json` (so với mốc `0.35` của v2) sao cho tối đa hóa Macro-F1 trong vùng `1 m / 2 m` đồng thời chặn tối đa lỗi dự đoán tự tin sai tại `babble_5dB_3m`.

---

## 4. Ma trận Đánh giá, 5-Fold Speaker CV & Tiêu chí Nghiệm thu (KPIs)

Mọi đánh giá dùng [eval_gipformer_gold_4cond.py](../../../scripts/asr/eval_gipformer_gold_4cond.py) (cùng seed âm học `condition_seed()`) để lập bảng đối chứng trực tiếp **PhoBERT NLU v2** vs. **PhoBERT NLU v3 (Gipformer-Tuned)** trên cùng luồng **Gipformer-1.5-Hospital v2 INT8 & FP32**:

| Tầng Đầu vào (`Gold Test N=265`) | Rule G14 *(Ref)* | PhoBERT NLU v2 *(Gip-INT8)* | PhoBERT NLU v3 *(Mục tiêu KPI)* | Điều kiện An toàn & Policy |
| :--- | :---: | :---: | :---: | :--- |
| **`gt_clean`** (`WER 0%`) | `93.58%` | `99.25%` *(trên PhoASR ref)* | **`>= 99.00%`** | Không hồi quy trên câu chuẩn |
| **`Gip-INT8 clean_1m`** (`WER 2.05%`) | `94.34%` | `97.36%` | **`>= 98.50%`** *(vượt cổng 98%)* | `cap_cuu = 100% (9/9)`, giảm lỗi trẻ em `K01..K13` |
| **`Gip-INT8 babble_20dB_1m`** (`WER 2.42%`) | `94.34%` | `97.74%` | **`>= 98.50%`** | `cap_cuu = 100% (9/9)` |
| **`Gip-INT8 babble_10dB_2m`** (`WER 6.07%`) | `93.21%` | `98.11%` | **`>= 98.50%`** | `cap_cuu >= 88.9% (8/9)`, Policy `>= 97.5%` |
| **`Gip-INT8 babble_5dB_3m`** (`WER 64.20%`) | `41.51%` | `44.15%` | **Giữ `>= 44%` / Tăng OOD an toàn** | Tăng tỷ lệ từ chối `unknown` ở câu nát |
| **5-Fold Speaker CV (`18 spk`)** | `—` | `99.33% / 94.03%` *(trên PhoASR)* | **`>= 99.0% Clean / >= 96.5% 10dB`** | Ổn định trên người nói lạ |

- **Kiểm tra phụ bổ trợ (vận hành thuần CPU `0 MB` VRAM toàn hệ thống):** Sau khi hội tụ PyTorch trên Colab, thử nghiệm lượng tử hóa `PhoBERT NLU v3` sang **ONNX INT8 CPU** (`onnxruntime`, ~`135 MB` đĩa) đo độ trễ `P50` so với tổng thời gian `Gipformer INT8 (62 ms)` để tiến tới mục tiêu toàn chuỗi `STT + NLU` chạy `0 MB` VRAM dưới `100 ms`.
- **Phối hợp kiểm tra `emergency_rule`:** Kiểm chứng riêng trường hợp `"làm ngã"` (`K04_r`) trong `Rule`/`PhoBERT` ([nlu.py](../../../sim_vision/python/nlu/nlu.py)) để xem phần nào thuộc về `emergency_rule` và phần nào thuộc về PhoBERT, bảo đảm không can thiệp thô gây hụt ca cấp cứu thật (`"bị ngã chảy máu"`).

---

## 5. Lộ trình Thực thi, Sản phẩm Bàn giao & Quản trị Rủi ro

### 5.1. Danh sách Sản phẩm Bàn giao Dự kiến (Sau khi người dùng phê duyệt thực thi)
1. **`scripts/build_gipformer_nlu_dataset.py`:** Script sinh bộ dữ liệu 3 tầng chống rò rỉ (`946 Train` qua `Gipformer-1.5-Hospital v2 INT8` + `Base` dưới `audio_sim`, tách từ `underthesea`, lọc Levenshtein `< 0.90`) và xuất gói `nlu_gipformer_colab_bundle.zip`.
2. **`notebooks/08_phobert_nlu_v3_gipformer_colab.ipynb`:** Notebook Colab GPU chạy Optuna `12 trials` (`Weighted CE + Clean-Gipformer R-Drop KL`), hiệu chỉnh `threshold.json`, xuất mô hình + 5-Fold Speaker CV.
3. **`models/PhoBERT-base-v2-hospital-nlu-v3/`** *(cùng cập nhật [config.py](../../../sim_vision/python/nlu/config.py) & [phobert_intent.py](../../../sim_vision/python/nlu/phobert_intent.py))*: Bộ trọng số chính thức + hỗ trợ tự động chọn qua `resolve_phobert_ft_dir()`.
4. **`docs/progress/audio_data_mining/12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md` + biểu đồ:** Báo cáo kết quả đối chiếu **PhoBERT v2 vs. v3** trên chuỗi **Gipformer INT8/FP32**, xác nhận đóng hoàn toàn cổng §5.4 (`>= 98.5%` ở `1 m`).

### 5.2. Rủi ro Kỹ thuật & Biện pháp Phòng ngừa
1. **Rủi ro Quá khớp vào nhiễu `Train` (không có lỗi thật nếu chạy sạch trên `Train`):** Bắt buộc giải mã Tầng 2 trên audio đã qua `audio_sim` (`15 / 10 / 7 dB + Child`), đồng thời dùng **tổ hợp cả `Gipformer-1.5 Base` lẫn `Gipformer-1.5-Hospital v2 INT8`** để có phân bố lỗi phong phú mà không lộ speaker `Val/Test`.
2. **Rủi ro Mất chính xác trên `gt_clean` khi quá nặng dữ liệu nhiễu:** Duy trì tỷ lệ Tầng 1 Clean+Hybrid tối thiểu `>= 35–40%` trong từng epoch + hàm R-Drop KL neo theo $P_{\text{sg}}(y \mid x_{\text{gt}})$, và kiểm tra bắt buộc mốc `gt_clean >= 99.0%`.
3. **Rủi ro Lệch Tokenizer `underthesea` vs `VnCoreNLP`:** Khóa cứng sử dụng cùng hàm `segment()` của `sim_vision/python/nlu/segment.py` (`underthesea`) từ khâu tạo bundle Colab đến lúc suy luận thực tế trên robot (giống bài học thành công ở [02_PHOBERT_NLU_V2_RESULTS.md §1](../nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md#1-thiết-lập-dữ-liệu-thực-tế--tách-từ-pure-python-underthesea)).
4. **Rủi ro Sụt `cap_cuu` Recall khi nâng ngưỡng `unknown`:** Cổng chọn Optuna áp đặt điều kiện cứng `7/7 cap_cuu` trên `Val Clean`, và khi suy luận trực tuyến vẫn giữ nguyên tầng bảo vệ `emergency_rule` trong [nlu.py](../../../sim_vision/python/nlu/nlu.py) kết hợp với kiểm tra `Policy` trong [policy.py](../../../sim_vision/python/nlu/policy.py).
