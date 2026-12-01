# Mã nguồn Công cụ Dữ liệu STT (`src/data/stt/`)

- **Motivation/Background**: Trước đây thư mục `src/data/stt/` vừa chứa mã nguồn Python, vừa chứa hơn `1,300` tệp WAV, `28` bản CSV sao lưu dự phòng và `28` báo cáo Markdown lịch sử, vi phạm nguyên tắc tách biệt mã nguồn (`src/`) và dữ liệu (`data/`) trong [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md).
- **Purpose**: Giữ `src/data/stt/` thuần túy là package mã nguồn Python phục vụ kiểm định tính toàn vẹn manifest và hỗ trợ con người nghe duyệt nhãn STT.
- **Overview Pipeline**: Đọc manifest từ [../../../data/audio/README.md](../../../data/audio/README.md) -> kiểm tra hoặc rà soát bằng [validate_dataset.py](validate_dataset.py) và [review_tool.py](review_tool.py) -> ghi cập nhật nhãn vào manifest tầng Silver.
- **Detailed Plan**: §1 Thành phần mã nguồn; §2 Hướng dẫn chạy nhanh.
- **References**: [validate_dataset.py](validate_dataset.py), [review_tool.py](review_tool.py), [../../../data/audio/README.md](../../../data/audio/README.md), [../../../docs/data_reports/audio_history/README.md](../../../docs/data_reports/audio_history/README.md), [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [FOLDER_STRUCTURE.md](../../../agents/rules/FOLDER_STRUCTURE.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần mã nguồn](#1-thành-phần-mã-nguồn)
- [2. Hướng dẫn chạy nhanh](#2-hướng-dẫn-chạy-nhanh)

---

## 1. Thành phần mã nguồn

- [__init__.py](__init__.py): Đánh dấu package Python `src.data.stt`.
- [validate_dataset.py](validate_dataset.py): Kiểm tra `7` manifest (`gold/splits/{train,validation,test}`, `silver/manifests/{pending_review,pending_transcripts,unannotated}`, `quarantine/excluded`), xác minh tệp tồn tại, thông số `16 kHz mono WAV`, độ duy nhất MD5 liên tập và điều kiện `human_verified=1`.
- [review_tool.py](review_tool.py): Tương tác dòng lệnh hỗ trợ rà soát các nhóm `--set r` (`pending_review`), `--set n` (`pending_transcripts`), `--set u` (`unannotated`).

---

## 2. Hướng dẫn chạy nhanh

```powershell
# Kiểm định toàn vẹn toàn bộ dataset STT
.\.venv\Scripts\python.exe src/data/stt/validate_dataset.py

# Mở giao diện CLI rà soát nhãn nhóm đọc kịch bản (không phát âm thanh)
.\.venv\Scripts\python.exe src/data/stt/review_tool.py --set r --no-audio --dry-run
```
