# 00_CRISP_DM_PLAN_AND_FALLBACK.md — Kế hoạch Tổng thể CRISP-DM & Bộ nhớ Dự phòng cho Khai phá Dữ liệu Âm thanh

- **Motivation/Background**: Quy trình khai phá và tiền xử lý dữ liệu âm thanh cho module Nhận dạng Giọng nói Tiếng Việt (STT) của Robot trợ lý dẫn đường bệnh viện kéo dài qua nhiều giai đoạn phân tích tín hiệu, kiểm định nhãn và trực quan hóa phân phối. Tài liệu này đóng vai trò "bộ nhớ dài hạn" bất biến giữa các phiên làm việc (context fallback), giúp bất kỳ agent hay kỹ sư nào có thể tiếp nối công việc chính xác dù ngữ cảnh hội thoại bị rút gọn hoặc khởi tạo mới.
- **Purpose**: Thiết lập kiến trúc chuẩn 6 giai đoạn CRISP-DM cho dữ liệu giọng nói nhánh `feat/data`, khóa cứng các sự thật hạ tầng/dữ liệu đã kiểm chứng, đặc tả chi tiết Giai đoạn III (`Data Preparation`) cho phiên kế tiếp, và theo dõi tiến độ thực thi theo thời gian thực.
- **Overview Pipeline**: Tổng hợp toàn bộ phát hiện từ [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md), ánh xạ yêu cầu nghiệp vụ từ đề cương dự án sang bài toán khai phá dữ liệu âm thanh, và tổ chức thành không gian làm việc khép kín tại [docs/progress/audio_data_mining/](.).
- **Detailed Plan**: §1 Cơ chế Phục hồi Tri thức (Knowledge Fallback); §2 Sự thật Hạ tầng & Bẫy Kỹ thuật Bắt buộc Nhớ; §3 Kiến trúc 6 Giai đoạn CRISP-DM cho Module Âm thanh; §4 Bảng Theo dõi Tiến độ Thực thi (Live Checklist).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [NOTEBOOK_HEADER_CONVENTION.md](../../../agents/rules/NOTEBOOK_HEADER_CONVENTION.md), [AUDIO_DATA_STATE_SUMMARY.md](../../../docs/AUDIO_DATA_STATE_SUMMARY.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [Đề cương đồ án](../../../docs/%C4%90%E1%BB%81%20c%C6%B0%C6%A1ng%20%C4%91%E1%BB%93%20%C3%A1n%20Robot%20tr%E1%BB%A3%20l%C3%BD%20d%E1%BA%ABn%20%C4%91%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20vi%E1%BB%87n.md), [hospital_map.json](../../../sim_vision/python/voice/hospital_map.json), `validate_dataset.py` (`feat/data`), `build_silver_dataset.py` (`feat/data`), [convert_audio.py](../../../scripts/asr/convert_audio.py), [data/audio/README.md](../../../data/audio/README.md), [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md), [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md), [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md), [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), [11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md](11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md), [voice_scripts.json](../../../configs/voice_scripts.json).
- **Created**: 2026-12-01T07:45:00+07:00
- **Last Updated**: 2026-12-22T11:25:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Cơ chế Phục hồi Tri thức (Knowledge Fallback)](#1-cơ-chế-phục-hồi-tri-thức-knowledge-fallback)
- [2. Sự thật Hạ tầng & Bẫy Kỹ thuật Bắt buộc Nhớ](#2-sự-thật-hạ-tầng--bẫy-kỹ-thuật-bắt-buộc-nhớ)
- [3. Kiến trúc 6 Giai đoạn CRISP-DM cho Module Âm thanh](#3-kiến-trúc-6-giai-đoạn-crisp-dm-cho-module-âm-thanh)
- [4. Bảng Theo dõi Tiến độ Thực thi (Live Checklist)](#4-bảng-theo-dõi-tiến-độ-thực-thi-live-checklist)

---

## 1. Cơ chế Phục hồi Tri thức (Knowledge Fallback)

Khi một phiên làm việc mới được mở hoặc ngữ cảnh hội thoại bị nén (`/compact`), agent tiếp quản phải thực hiện đúng 3 bước sau trước khi viết code hoặc chạy pipeline:

1. **Đọc tài liệu này** ([00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md)) và bảng trạng thái tại [§4](#4-bảng-theo-dõi-tiến-độ-thực-thi-live-checklist) để biết chính xác giai đoạn nào đã `[x]` hoàn tất và giai đoạn nào đang mở.
2. **Kiểm tra cache kiểm toán đã tính sẵn** (khi có): đọc `cache/collection_phase_audit_1553.csv` và `cache/voice_scripts_ref.json` thay vì giải mã lại toàn bộ 1.553 file từ đầu nếu dữ liệu thô chưa đổi.
3. **Tuân thủ nguyên tắc bất biến trên nhánh `feat/data`:** Sau tái cấu trúc Medallion (`D-080`), tầng thô bất biến nằm ở [data/audio/bronze/](../../../data/audio/bronze/README.md) và công cụ kiểm định nằm ở [src/data/stt/](../../../src/data/stt/README.md); mọi phân tích trung gian, hình vẽ và notebook đều phải đặt gọn trong thư mục `docs/progress/audio_data_mining/`.

---

## 2. Sự thật Hạ tầng & Bẫy Kỹ thuật Bắt buộc Nhớ

Các điểm cốt lõi dưới đây đã được kiểm chứng trực tiếp trên máy chủ Windows + Git `feat/data`:

1. **Môi trường Python & GPU bắt buộc:**
   - Phải luôn chạy bằng `.\.venv\Scripts\python.exe` (có `torch 2.6.0+cu124` trên GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, `av 19.0.2`, `soundfile`, `librosa`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `jiwer`, `jupyter`, `nbclient`).
   - Python hệ thống toàn cục là bản CPU-only — không dùng để chạy `models/PhoASR-whisper-small/`.
2. **Giải mã âm thanh trên Windows (CẤM gọi CLI `ffmpeg`):**
   - `ffmpeg` và `ffprobe` **không có trong PATH** của Windows hiện tại.
   - ~790+ file `.wav` trong `data/raw/real_voice/Lê Hà/` thực chất là stream **WebM/Opus 48 kHz** hoặc **AAC/M4A** gắn đuôi `.wav` giả; `soundfile` và `librosa.load()` sẽ lỗi ngay.
   - Các file `.aac` trong `Hoàng Tuấn/Nam 20 tuổi/` có gói tin cuối bị cắt cụt gây lỗi `av.error.InvalidDataError` nếu đọc toàn luồng một lần.
   - **Giải pháp chuẩn duy nhất:** Giải mã qua **PyAV (`import av`)** ở mức gói tin (`for packet in container.demux(stream): try ... except Exception: corrupted_packets += 1`) giống cơ chế đã dùng trong [convert_audio.py](../../../scripts/asr/convert_audio.py), đồng thời đếm `corrupted_packets` như một chỉ số chất lượng thu âm.
3. **Hiện trạng Dữ liệu Thu thập (Collection Phase) trên `feat/data` (`ebb8e1c`):**
   - **1.553 file âm thanh thô** + 18 `metadata.json` ban đầu đã được quy hoạch theo `D-080` vào [data/audio/bronze/real_voice/](../../../data/audio/bronze/real_voice/) (`1.466` âm thanh + `17` `metadata.json`), [bronze/synthetic_voice/giong_clone/](../../../data/audio/bronze/synthetic_voice/giong_clone/) (`7`), [quarantine/withdrawn/F30_05/](../../../data/audio/quarantine/withdrawn/F30_05/) (`70` âm thanh + `metadata.json`) và [quarantine/duplicates/](../../../data/audio/quarantine/duplicates/raw/Ho%C3%A0ng%20Tu%E1%BA%A5n/N%E1%BB%AF%2020%20tu%E1%BB%95i/) (`10` `Nu_C`). 100% file Git LFS đã tải nhị phân đầy đủ.
   - **1.466 file WAV giọng thật + 7 file tổng hợp đã chuẩn hóa tín hiệu ở tầng Silver (`D-081`):** Toàn bộ được tái tạo từ Bronze qua pipeline 5 bước (`PyAV -> Collar VAD 0,22 s -> Room-tone Pad 0,20 s -> Gain-capped -23 dBFS -> Thermal Dither -65 dBFS`), đặt tên ASCII không dấu (`Collector_Gender_TrueAge[_Batch]__<PromptCode>_<r|n>.wav`) và hợp nhất tại [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv) (`0` lỗi khi chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py)).
   - **Đã vá 100% nhãn kịch bản tham chiếu & hoàn thiện `configs/voice_scripts.json`:** Phủ đủ `179` tệp `B7/B8/M50/F50`, sửa `30` nhãn `KID` (`A -> K`), `301` nhãn `T*`, `25` `Mơ Nướng`, `20` `B3 C*`, `LH_B8__B_09_r -> B08_r_take2`, `F30_T08_n_wrong-order -> T08_n_take2`. Còn `484 needs_relabel + 2 suspect_corrupt` chờ bước đối chiếu Gemini (trên bộ 20 mẫu [gemini_relabel_benchmark_20.csv](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)) hoặc duyệt thủ công để điền `transcript_final` và nâng cấp sang Gold.
4. **Thành phần chỉ nằm trên nhánh `origin/feat/fine-tuning` (`c438c82`):**
   - `configs/voice_scripts.json` (110 câu kịch bản thuộc 7 bộ `COMMON/K/A/B/T/N/G`, 19 intent) đã được trích xuất read-only vào `cache/voice_scripts_ref.json`.
   - `7` người nói web app (`APP_*` trong `data/raw/minio_app_voice/`) và các script huấn luyện vẫn nằm trên `origin/feat/fine-tuning`.

---

## 3. Kiến trúc 6 Giai đoạn CRISP-DM cho Module Âm thanh

```mermaid
flowchart LR
    P1["I. Business Understanding<br/>01_BUSINESS_UNDERSTANDING.md"] --> P2["II. Data Understanding<br/>02_DATA_UNDERSTANDING.md<br/>02_data_understanding_eda.ipynb"]
    P2 --> P3["III. Data Preparation (Phiên kế tiếp)<br/>03_DATA_PREPARATION.md<br/>03_data_preparation_pipeline.ipynb"]
    P3 --> P4["IV. Modeling<br/>PhoASR-whisper-small Fine-tuning"]
    P4 --> P5["V. Evaluation<br/>WER_r / Verbatim WER_n / Lexicon / Noise"]
    P5 --> P6["VI. Deployment<br/>WebSocket Port 8766 (STT + PhoBERT NLU)"]
```

### Giai đoạn I — Thấu hiểu Nghiệp vụ (`01_BUSINESS_UNDERSTANDING.md`)
- Định nghĩa bài toán nghiệp vụ robot dẫn đường bệnh viện, phân tích chi phí sai số bất đối xứng (nhầm phòng/số, từ khóa cấp cứu, thuật ngữ y khoa) và chuyển hóa thành các chỉ số kỹ thuật đo lường được (`WER`, `CER`, `Lexicon Recall`, `RTF`, độ bền với nhiễu `< 30 dB`).

### Giai đoạn II — Thấu hiểu Dữ liệu (`02_DATA_UNDERSTANDING.md` + `02_data_understanding_eda.ipynb`)
- Kiểm toán 100% **1.553 file thô** bằng PyAV + GPU `PhoASR-whisper-small`, tính thống kê mô tả, độ lệch phân phối (**Skewness $\gamma_1$, Kurtosis**), ngoại lai và xuất **9 bộ biểu đồ** trong `figures/02_data_understanding/`:
  - Toàn cảnh container/codec giả danh, gói tin lỗi và trùng lặp nội dung MD5.
  - Mất cân bằng nhân khẩu học (giới, tuổi, vùng miền) và bất bình đẳng thời lượng giữa người nói (hệ số Gini).
  - Phân phối & skewness của thời lượng, tốc độ nói, âm lượng (chênh lệch ~35 dB), khoảng lặng/cắt cụt đầu-cuối (~18%), SNR, băng thông, cao độ F0, độ phủ intent và độ lệch audio–nhãn giữa chế độ đọc (`_r`) và tự nhiên (`_n`).

### Giai đoạn III — Chuẩn bị Dữ liệu (Kế hoạch Chi tiết cho Phiên kế tiếp)
Khi thực hiện Phase III, tạo `03_DATA_PREPARATION.md`, `03_data_preparation_pipeline.ipynb` và thư mục `figures/03_data_preparation/` theo đúng 6 bước:
1. **Chuẩn hóa định dạng & Tần số lấy mẫu:** Dùng PyAV chuyển `B7, B8, M50, F50` (`179` file) và minh họa chuyển đổi đồng nhất toàn tập về **WAV RIFF, PCM 16-bit, 16 kHz, Mono** (kèm biểu đồ phổ trước/sau chuẩn hóa).
2. **Chuẩn hóa âm lượng & Kiểm soát cắt cụt (VAD):** Cân bằng RMS phần có tiếng về **−23 dBFS** với giới hạn đỉnh **−1 dBFS**; vẽ biểu đồ so sánh **trước vs. sau chuẩn hóa** (chứng minh phương sai và skewness giảm mạnh); gắn cờ hoặc cắt gọn khoảng lặng thừa đầu/cuối (>0,3 s) đồng thời cô lập nhóm `< 0,1 s` bị cụt âm tiết.
3. **Trích xuất đặc trưng đầu vào mô hình & Tăng cường nhiễu bệnh viện:** Minh họa **Log-Mel Spectrogram 80 kênh** của Whisper trên các ca sạch vs. nhiễu hành lang vs. băng thông hẹp, cùng pipeline pha tạp âm bệnh viện (`SNR 0–20 dB`) và mô phỏng codec.
4. **Sửa lỗi nhãn xác định (Deterministic Repair) & Chuẩn hóa Unicode/Số:** Chuẩn hóa đường dẫn sang **NFC** (`Male 30`), sửa 30 nhãn trẻ em `KID` (`A -> K`), điền `301` nhãn `T01..T25`, ánh xạ `25` file `Mơ Nướng -> T01..T25`, điền `20` nhãn `B3`, sửa `LH_B8__B_09_r -> B_08`, chuyển chữ số sang dạng đọc tiếng Việt (`304 -> ba lẻ bốn`) cho tập nhãn huấn luyện.
5. **Rà soát sai lệch có sự tham gia của con người (Human-in-the-Loop Review):** Sinh công cụ HTML độc lập theo [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md) cho các mẫu có độ giống từ `< 85%` (toàn bộ `_n`, mẫu ồn `LH_A3`, mẫu cắt cụt) với 3 quyết định `keep / edit / drop`.
6. **Chia tập chống rò rỉ dữ liệu (Leakage-Free Split):** Cách ly tuyệt đối `quarantine/` (`F30_05`, `Nu_C`), giữ `Giọng clone` tách riêng ở `synthetic_voice/` (nếu dùng chỉ augment `Train`); chia tập **tách biệt đồng thời cả người nói (speaker-disjoint) lẫn câu kịch bản (prompt-disjoint `test_newtext`)** và kiểm định bằng [validate_dataset.py](../../../src/data/stt/validate_dataset.py).

### Giai đoạn IV–VI — Huấn luyện, Đánh giá & Triển khai (Định hướng sau Phase III)
- **Modeling:** Fine-tune `models/PhoASR-whisper-small/` (LoRA hoặc full decoder + giữ ổn định kiến thức tiếng Việt tổng quát).
- **Evaluation:** Đánh giá phân tầng theo `_r`, `_n` (đã có nhãn verbatim), SNR `< 30 dB`, `test_newtext`, và từ vựng chuyên ngành y tế.
- **Deployment:** Tích hợp checkpoint tối ưu vào [stt_server.py](../../../sim_vision/python/voice/stt_server.py) (WebSocket Port `8766`).

---

## 4. Bảng Theo dõi Tiến độ Thực thi (Live Checklist)

| Giai đoạn CRISP-DM | Trạng thái | Sản phẩm Chính (Deliverables) | Ghi chú / Chỉ số Xác thực |
| :--- | :---: | :--- | :--- |
| **0. Khởi tạo & Bộ nhớ Dự phòng** | `[x]` | [00_CRISP_DM_PLAN_AND_FALLBACK.md](00_CRISP_DM_PLAN_AND_FALLBACK.md), `cache/voice_scripts_ref.json` | Đã khóa môi trường RTX 4060 + PyAV và tách bạch tài liệu. |
| **I. Thấu hiểu Nghiệp vụ (Business Understanding)** | `[x]` | [01_BUSINESS_UNDERSTANDING.md](01_BUSINESS_UNDERSTANDING.md) | Hoàn tất: 19 intents, ma trận rủi ro & 6 KPIs nghiệm thu STT. |
| **II. Thấu hiểu Dữ liệu (Data Understanding)** | `[x]` | [02_DATA_UNDERSTANDING.md](02_DATA_UNDERSTANDING.md), [02_data_understanding_eda.ipynb](02_data_understanding_eda.ipynb), [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv), [figures/02_data_understanding/](figures/02_data_understanding/) | Hoàn tất 1.553 file (0 lỗi decode, `1.466` hợp lệ, 9 hình EDA + Skewness/WER GPU). |
| **III. Chuẩn bị & Làm sạch Dữ liệu (Data Preparation)** | `[~]` *(DSP & Bộ test Gemini sẵn sàng)* | [03_DATA_CLEANING_PLAN.md](03_DATA_CLEANING_PLAN.md), [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md), [03_data_preparation_pipeline.ipynb](03_data_preparation_pipeline.ipynb), [04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md](04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md), [gemini_relabel_20/README.md](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/README.md) | Đã hoàn tất 5 bước DSP (`1.466` WAV ASCII + `7` tổng hợp), `0` lỗi validate, bộ 20 mẫu tách riêng (`label_20.html` + `subagent_input_20.csv` mù) & prompt subagent; chờ người dùng nghe 20 mẫu để benchmark Hydrogen/Neon/Carbon trước khi chốt `C6.3`–`C7`. |
| **IV–VI. Modeling, Evaluation, Deployment (PhoASR v1 & v2)** | `[x]` | [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md), [07_LORA_FINETUNE_RESULTS.md](07_LORA_FINETUNE_RESULTS.md), [08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md](08_E2E_INTEGRATION_AND_V2_NOISE_PLAN.md) | LoRA v1 (`1.96%` Clean WER) + LoRA v2 (`1.92%` Clean / `10.68%` `babble_10dB_2m`), đã phát hành `TDV/PhoASR-whisper-small-hospital-vi`. |
| **IV–V. Đối chứng Kiến trúc Mới: Gipformer-v3 vs. PhoASR** | `[x]` | [09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md](09_GIPFORMER_BENCHMARK_FINETUNE_AND_COMPARE_PLAN.md), [10_GIPFORMER_VS_PHOASR_RESULTS.md](10_GIPFORMER_VS_PHOASR_RESULTS.md), [figures/10_gipformer_vs_phoasr/](figures/10_gipformer_vs_phoasr/) | Hoàn tất A+B+C + GPU benchmark + 5 biểu đồ đối chứng PhoASR: `Gipformer-1.5-Hospital v2` đạt **`4.41%` Comp. Val WER** (`1.96%` Clean / **`5.34%` `babble_10dB_2m`**, `INT8` `71.77 MB` đạt `6.07%` & `98.11%` PhoBERT @ `59–78 ms` CPU / `0 MB` VRAM, vượt trội cả chạy RTX 4060 GPU `280–362 ms` / `783 MB`); khuyến nghị mặc định `CPU INT8` + `--engine phoasr` fallback. |
| **VI. Fine-Tune PhoBERT NLU v3 cho Đầu vào Gipformer** | `[x]` | [11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md](11_PHOBERT_NLU_FINETUNE_FOR_GIPFORMER_PLAN.md), [12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md](12_PHOBERT_NLU_V3_GIPFORMER_RESULTS.md), [figures/12_phobert_nlu_v3_gipformer/](figures/12_phobert_nlu_v3_gipformer/) | Hoàn tất v3.1 (`conf_threshold=0.50`, `T=0.7415`): 5-Fold CV **`99.58%` Clean / `99.18%` `10dB_2m`**, Gold Test **`240/240` người lớn**, **`100% cap_cuu`**, OOD **`71.43%`** (`+19.05 pp` vs v2), ONNX INT8 `129.56 MiB` (`0 MB` VRAM); đã phát hành [`TDV/PhoBERT-base-v2-hospital-nlu-v3`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-v3). |
