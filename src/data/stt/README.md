# Mã nguồn Công cụ Dữ liệu STT (`src/data/stt/`)

- **Motivation/Background**: Trước đây thư mục `src/data/stt/` vừa chứa mã nguồn Python, vừa chứa hơn `1,300` tệp WAV, `28` bản CSV sao lưu dự phòng và `28` báo cáo Markdown lịch sử, vi phạm nguyên tắc tách biệt mã nguồn (`src/`) và dữ liệu (`data/`) trong [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md).
- **Purpose**: Giữ `src/data/stt/` thuần túy là package mã nguồn Python phục vụ kiểm định tính toàn vẹn manifest và hỗ trợ con người nghe duyệt nhãn STT.
- **Overview Pipeline**: Đọc manifest từ [../../../data/audio/README.md](../../../data/audio/README.md) -> kiểm tra hoặc rà soát bằng [validate_dataset.py](validate_dataset.py) và [review_tool.py](review_tool.py) -> ghi cập nhật nhãn vào manifest tầng Silver.
- **Detailed Plan**: §1 Thành phần mã nguồn; §2 Hướng dẫn chạy nhanh.
- **References**: [build_silver_dataset.py](build_silver_dataset.py), [export_hf_dataset.py](export_hf_dataset.py), [prepare_gemini_benchmark_20.py](prepare_gemini_benchmark_20.py), [score_gemini_benchmark.py](score_gemini_benchmark.py), [validate_dataset.py](validate_dataset.py), [review_tool.py](review_tool.py), [../../../data/audio/README.md](../../../data/audio/README.md), [04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md](../../../docs/progress/audio_data_mining/04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md), [03_DATA_PREPARATION.md](../../../docs/progress/audio_data_mining/03_DATA_PREPARATION.md), [07_HF_DATASET_EXPORT.md](../../../docs/progress/audio_data_mining/07_HF_DATASET_EXPORT.md), [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-02T01:00:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần mã nguồn](#1-thành-phần-mã-nguồn)
- [2. Hướng dẫn chạy nhanh](#2-hướng-dẫn-chạy-nhanh)

---

## 1. Thành phần mã nguồn

- [__init__.py](__init__.py): Đánh dấu package Python `src.data.stt`.
- [build_silver_dataset.py](build_silver_dataset.py): Tái tạo tầng Silver từ Bronze bằng pipeline DSP 5 bước (`PyAV 16 kHz mono -> Collar VAD 0,22 s -> Room-tone Pad 0,20 s -> Gain-capped -23 dBFS -> Thermal Dither -65 dBFS`), chuẩn hóa tên ASCII không dấu, vá `376 + 179` nhãn kịch bản, suy luận GPU `PhoASR-whisper-small` và xuất [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv).
- [export_hf_dataset.py](export_hf_dataset.py): Xuất tệp chỉ mục hợp nhất [data/audio/gold/metadata.json](../../../data/audio/gold/metadata.json) (`1,466` bản ghi) và đóng gói thư mục staging sạch (`wav/<id>.wav` + `metadata.json` + `README.md`) để tải lên Hugging Face.
- [prepare_gemini_benchmark_20.py](prepare_gemini_benchmark_20.py): Tạo bộ kiểm thử [gemini_relabel_20](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/README.md) gồm `20` WAV ẩn danh (`bench_01..20.wav`), bảng mù `subagent_input_20.csv` và giao diện web [label_20.html](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/label_20.html).
- [score_gemini_benchmark.py](score_gemini_benchmark.py): Chấm điểm `Verbatim WER`, `CER`, `Exact Match %`, `Mismatch F1` và `Unusable Audio` giữa nhãn chuẩn con người và dự đoán từ subagent Gemini (`Hydrogen`/`Neon`/`Carbon`) + `PhoASR`.
- [validate_dataset.py](validate_dataset.py): Kiểm tra `6` manifest (`gold/splits/{train,validation,test}`, `silver/manifests/silver_master_manifest.csv`, `silver/manifests/silver_synthetic_manifest.csv`, `quarantine/excluded/metadata.csv`), xác minh tệp tồn tại, tên ASCII trên Silver/Gold, `16 kHz mono WAV`, `100% script_reference` và độ duy nhất MD5 liên tập.
- [review_tool.py](review_tool.py): Tương tác dòng lệnh đa nền tảng (`winsound` / `afplay` / `aplay`) hỗ trợ rà soát thủ công trực tiếp trên `silver_master_manifest.csv` (`--set s`).

---

## 2. Hướng dẫn chạy nhanh

```powershell
# Tạo bộ kiểm thử 20 mẫu & label_20.html cho con người + subagent Gemini
.\.venv\Scripts\python.exe src/data/stt/prepare_gemini_benchmark_20.py

# Chấm điểm kết quả sau khi có human_gold_20.json và *_predictions_20.json
.\.venv\Scripts\python.exe src/data/stt/score_gemini_benchmark.py

# Kiểm định toàn vẹn toàn bộ dataset STT
.\.venv\Scripts\python.exe src/data/stt/validate_dataset.py
```
