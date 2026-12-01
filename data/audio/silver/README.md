# Tầng Silver (`data/audio/silver/`) — WAV Chuẩn hóa & Manifest Rà soát

- **Motivation/Background**: Dữ liệu thô ở tầng Bronze có đa dạng tần số lấy mẫu, container sai đuôi (`.wav` chứa `webm/opus`), mã hóa ký tự Unicode không đồng nhất (NFD vs NFC trên Windows) và nhãn chưa được con người xác nhận toàn bộ.
- **Purpose**: Lưu trữ toàn bộ tệp âm thanh đã giải mã chuẩn **16 kHz mono PCM WAV** cùng các manifest đang chờ duyệt nhãn (`pending_review`, `pending_transcripts`, `unannotated`) và bảng kiểm kê trích xuất.
- **Overview Pipeline**: Giải mã từ [../bronze/README.md](../bronze/README.md) -> lưu `wav/` + cập nhật `manifests/` -> con người nghe và xác nhận bằng [review_tool.py](../../../src/data/stt/review_tool.py) -> kiểm định qua [validate_dataset.py](../../../src/data/stt/validate_dataset.py) -> nâng cấp bản sạch vào [../gold/README.md](../gold/README.md).
- **Detailed Plan**: §1 Cấu trúc dữ liệu Silver; §2 Danh mục Manifest kiểm kê và rà soát; §3 Lưu ý chuẩn hóa Unicode NFC.
- **References**: [../bronze/README.md](../bronze/README.md), [../gold/README.md](../gold/README.md), [../../../src/data/stt/README.md](../../../src/data/stt/README.md), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [review_tool.py](../../../src/data/stt/review_tool.py), [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Cấu trúc dữ liệu Silver](#1-cấu-trúc-dữ-liệu-silver)
- [2. Danh mục Manifest kiểm kê và rà soát](#2-danh-mục-manifest-kiểm-kê-và-rà-soát)
- [3. Lưu ý chuẩn hóa Unicode NFC](#3-lưu-ý-chuẩn-hóa-unicode-nfc)

---

## 1. Cấu trúc dữ liệu Silver

- [wav/real_voice/](wav/real_voice/): `1,287` tệp WAV chuẩn `16 kHz mono` từ giọng người thật (đã tách `10` tệp trùng `Nu_C01..10` sang [../quarantine/README.md](../quarantine/README.md) và `7` tệp `Giọng clone` sang [wav/synthetic_voice/giong_clone/](wav/synthetic_voice/giong_clone/)).
- [wav/synthetic_voice/giong_clone/](wav/synthetic_voice/giong_clone/): `7` tệp WAV giọng tổng hợp (chỉ cho phép mở rộng tập `Train`).
- [manifests/](manifests/): Chứa các bảng điều phối đang chờ con người xác minh và danh mục lịch sử chuyển đổi.

---

## 2. Danh mục Manifest kiểm kê và rà soát

| Tệp Manifest | Số dòng | Trạng thái / Mục đích |
| :--- | :--- | :--- |
| [manifests/pending_review/metadata.csv](manifests/pending_review/metadata.csv) | `90` | Các lượt đọc theo kịch bản (`_r`) chờ đối chiếu nguyên văn |
| [manifests/pending_transcripts/metadata.csv](manifests/pending_transcripts/metadata.csv) | `80` | Các lượt nói tự nhiên (`_n`, `C01..10`) chờ chép lời nguyên văn |
| [manifests/unannotated/metadata.csv](manifests/unannotated/metadata.csv) | `1,117` | Nhóm mở rộng (`Female 30`, `Male 30`, `Lê Hà`, `Phương Uyên`, take `(1)`) chờ gán nhãn |
| [manifests/download_manifest.csv](manifests/download_manifest.csv) | `1,867` | Lịch sử đối chiếu tải từ Google Drive và nhập cục bộ |
| [manifests/stt_dataset_manifest.csv](manifests/stt_dataset_manifest.csv) | `1,304` | Danh mục WAV thời điểm trích xuất hợp nhất ban đầu |
| [manifests/proposed_finetune_splits.csv](manifests/proposed_finetune_splits.csv) | `180` | Đề xuất chia tập thử nghiệm ban đầu (chưa xác nhận con người) |
| [manifests/audio_inventory.csv](manifests/audio_inventory.csv) | `4,469` | Bảng kiểm kê tổng hợp toàn repo trước đợt làm sạch |
| [manifests/legacy_processed_manifest.csv](manifests/legacy_processed_manifest.csv) | `0` (chỉ header) | Manifest trống di sản (trước đây ở `data/processed/manifest.csv`) |

---

## 3. Lưu ý chuẩn hóa Unicode NFC

Toàn bộ đường dẫn trong các tệp CSV tầng Silver đã được chuẩn hóa về dạng **UTF-8 NFC** (khắc phục dứt điểm `25` lỗi `Male 30/Mơ Nướng*.wav` bị chuỗi NFD gây lệch tìm kiếm trên NTFS Windows khi chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py)).
