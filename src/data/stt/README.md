# Mã nguồn Công cụ Dữ liệu STT (`src/data/stt/`)

- **Motivation/Background**: Trước đây thư mục `src/data/stt/` vừa chứa mã nguồn Python, vừa chứa hơn `1,300` tệp WAV, `28` bản CSV sao lưu dự phòng và `28` báo cáo Markdown lịch sử, vi phạm nguyên tắc tách biệt mã nguồn (`src/`) và dữ liệu (`data/`) trong [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md).
- **Purpose**: Giữ `src/data/stt/` thuần túy là package mã nguồn Python phục vụ kiểm định tính toàn vẹn manifest và hỗ trợ con người nghe duyệt nhãn STT.
- **Overview Pipeline**: Đọc manifest từ [../../../data/audio/README.md](../../../data/audio/README.md) -> kiểm tra hoặc rà soát bằng [validate_dataset.py](validate_dataset.py) và [review_tool.py](review_tool.py) -> ghi cập nhật nhãn vào manifest tầng Silver.
- **Detailed Plan**: §1 Thành phần mã nguồn; §2 Hướng dẫn chạy nhanh.
- **References**: [build_silver_dataset.py](build_silver_dataset.py), [validate_dataset.py](validate_dataset.py), [review_tool.py](review_tool.py), [../../../data/audio/README.md](../../../data/audio/README.md), [../../../docs/data_reports/audio_history/README.md](../../../docs/data_reports/audio_history/README.md), [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [03_DATA_PREPARATION.md](../../../docs/progress/audio_data_mining/03_DATA_PREPARATION.md), [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T09:35:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần mã nguồn](#1-thành-phần-mã-nguồn)
- [2. Hướng dẫn chạy nhanh](#2-hướng-dẫn-chạy-nhanh)

---

## 1. Thành phần mã nguồn

- [__init__.py](__init__.py): Đánh dấu package Python `src.data.stt`.
- [build_silver_dataset.py](build_silver_dataset.py): Tái tạo tầng Silver từ Bronze bằng pipeline DSP 5 bước (`PyAV 16 kHz mono -> Collar VAD 0,22 s -> Room-tone Pad 0,20 s -> Gain-capped -23 dBFS -> Thermal Dither -65 dBFS`), chuẩn hóa tên ASCII không dấu, vá `376 + 179` nhãn kịch bản, suy luận GPU `PhoASR-whisper-small` và xuất [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv).
- [validate_dataset.py](validate_dataset.py): Kiểm tra `6` manifest (`gold/splits/{train,validation,test}`, `silver/manifests/silver_master_manifest.csv`, `silver/manifests/silver_synthetic_manifest.csv`, `quarantine/excluded/metadata.csv`), xác minh tệp tồn tại, tên ASCII trên Silver/Gold, `16 kHz mono WAV`, `100% script_reference` và độ duy nhất MD5 liên tập.
- [review_tool.py](review_tool.py): Tương tác dòng lệnh đa nền tảng (`winsound` / `afplay` / `aplay`) hỗ trợ rà soát thủ công trực tiếp trên `silver_master_manifest.csv` (`--set s`).

---

## 2. Hướng dẫn chạy nhanh

```powershell
# Tái tạo & làm sạch toàn bộ tầng Silver từ Bronze + chạy suy luận PhoASR hậu DSP
.\.venv\Scripts\python.exe src/data/stt/build_silver_dataset.py

# Kiểm định toàn vẹn toàn bộ dataset STT
.\.venv\Scripts\python.exe src/data/stt/validate_dataset.py

# Mở giao diện CLI rà soát nhãn trên manifest hợp nhất Silver
.\.venv\Scripts\python.exe src/data/stt/review_tool.py --set s --no-audio --dry-run
```
