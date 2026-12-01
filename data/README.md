# Thư mục Dữ liệu (`data/`) — Kiến trúc Medallion theo Lĩnh vực

- **Motivation/Background**: Trước tái cấu trúc (`D-080`), dữ liệu ghi âm thô, tệp WAV chuẩn hóa, manifest fine-tuning và báo cáo đánh giá bị phân tán giữa các thư mục cũ (`raw`, `processed`, `src/data/stt`, `tts_cache` và thư mục gốc của repo), gây khó khăn cho truy xuất nguồn gốc, dễ nhầm lẫn tệp trùng lặp/rút lui vào tập huấn luyện và làm phình mã nguồn `src/`.
- **Purpose**: Định nghĩa cổng vào thống nhất cho toàn bộ dữ liệu dự án theo mô hình **Domain-First Medallion Architecture**, tách biệt rõ dữ liệu âm thanh (`audio/`), dữ liệu hiểu ngôn ngữ tự nhiên (`nlu/`) và dữ liệu lưu trữ cục bộ ngoài Git (`external/`).
- **Overview Pipeline**: `external/` (sao lưu cục bộ ngoài Git) -> `audio/bronze/` (dữ liệu thô bất biến) -> `audio/silver/` (WAV 16 kHz mono + manifest) -> `audio/gold/` (split đã duyệt), đồng thời tách riêng `audio/quarantine/` (cách ly) và `audio/artifacts/` (đánh giá/triage/cache).
- **Detailed Plan**: §1 Sơ đồ tổ chức thư mục; §2 Quy tắc phân tầng và quản lý Git; §3 Liên kết nhanh theo vai trò.
- **References**: [audio/README.md](audio/README.md), [nlu/README.md](nlu/README.md), [external/README.md](external/README.md), [src/data/stt/README.md](../src/data/stt/README.md), [03_DATA_CLEANING_PLAN.md](../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [AUDIO_DATA_STATE_SUMMARY.md](../docs/AUDIO_DATA_STATE_SUMMARY.md), [Vuong.md](../docs/AI-Human-logs/Vuong.md#d-080--tái-cấu-trúc-thư-mục-data-và-srcdatastt-theo-kiến-trúc-domain-first-medallion)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Sơ đồ tổ chức thư mục](#1-sơ-đồ-tổ-chức-thư-mục)
- [2. Quy tắc phân tầng và quản lý Git](#2-quy-tắc-phân-tầng-và-quản-lý-git)
- [3. Liên kết nhanh theo vai trò](#3-liên-kết-nhanh-theo-vai-trò)

---

## 1. Sơ đồ tổ chức thư mục

```text
data/
├── README.md
├── audio/            # Dữ liệu giọng nói bệnh viện theo chuẩn Medallion (Bronze/Silver/Gold/Quarantine/Artifacts)
├── nlu/              # Hạt giống NLU viết tay (seed.csv, stats.md)
└── external/         # Kho lưu trữ cục bộ (legacy archive .zip), bị Git bỏ qua trừ .gitkeep & README.md
```

---

## 2. Quy tắc phân tầng và quản lý Git

| Thư mục | Vai trò | Trạng thái Git trên `feat/data` | Ghi chú |
| :--- | :--- | :--- | :--- |
| [audio/](audio/README.md) | Kho dữ liệu giọng nói STT/ASR | Theo dõi toàn bộ trừ `artifacts/tts_cache/` | Áp dụng ranh giới cách ly [quarantine/](audio/quarantine/README.md) |
| [nlu/](nlu/README.md) | Hạt giống NLU & thống kê | Chỉ theo dõi [seed.csv](nlu/seed.csv), [stats.md](nlu/stats.md), [README.md](nlu/README.md) | Dữ liệu sinh tự động bị [.gitignore](../.gitignore) loại trừ |
| [external/](external/README.md) | Bản sao lưu cục bộ, bộ ngoài | Bỏ qua toàn bộ trừ `.gitkeep` và [README.md](external/README.md) | Giữ gói lưu trữ `legacy_local_backup_20261130/` cục bộ |

---

## 3. Liên kết nhanh theo vai trò

- **Kỹ sư dữ liệu / Tiền xử lý:** Bắt đầu từ [audio/README.md](audio/README.md), chạy [validate_dataset.py](../src/data/stt/validate_dataset.py) và theo dõi [03_DATA_CLEANING_PLAN.md](../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md).
- **Người gán nhãn / Rà soát âm thanh:** Làm việc với manifest tại [audio/silver/README.md](audio/silver/README.md) thông qua [review_tool.py](../src/data/stt/review_tool.py).
- **Huấn luyện / Đánh giá mô hình:** Chỉ đọc tập chia từ [audio/gold/README.md](audio/gold/README.md); tuyệt đối không lấy tệp từ [audio/quarantine/README.md](audio/quarantine/README.md).
