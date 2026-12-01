# Kho Lưu trữ Báo cáo Lịch sử Âm thanh (`docs/data_reports/audio_history/`)

- **Motivation/Background**: Trong quá trình thu thập, nhập kho và sàng lọc ban đầu dữ liệu giọng nói Ariadne STT trên nhánh `feat/data`, nhiều báo cáo kiểm tra cục bộ đã được tạo rải rác ở thư mục gốc của repo, `data/raw/archives/` và bên trong `src/data/stt/`.
- **Purpose**: Lưu giữ nguyên vẹn `37` báo cáo lịch sử phục vụ tra cứu dấu vết quyết định, lịch sử nhập lô (batches) và các lần dọn dẹp cũ mà không làm rối thư mục gốc hoặc mã nguồn.
- **Overview Pipeline**: Di chuyển tập trung từ thư mục gốc (`8`), kho nén cũ (`1`), và `src/data/stt/` cũ (`4` + `1` workspace README + `23` report) -> đóng băng lịch sử dưới thẻ `[STATUS: ARCHIVED]`.
- **Detailed Plan**: §1 Tổng hợp 37 báo cáo đã lưu trữ; §2 Lưu ý về đường dẫn cũ trong tài liệu lưu trữ.
- **References**: [../../AUDIO_DATA_STATE_SUMMARY.md](../../AUDIO_DATA_STATE_SUMMARY.md), [00_CRISP_DM_PLAN_AND_FALLBACK.md](../../progress/audio_data_mining/00_CRISP_DM_PLAN_AND_FALLBACK.md), [../../../data/audio/README.md](../../../data/audio/README.md), [Vuong.md](../../AI-Human-logs/Vuong.md#d-080--tái-cấu-trúc-thư-mục-data-và-srcdatastt-theo-kiến-trúc-domain-first-medallion)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ARCHIVED]

## Mục lục

- [1. Tổng hợp 37 báo cáo đã lưu trữ](#1-tổng-hợp-37-báo-cáo-đã-lưu-trữ)
- [2. Lưu ý về đường dẫn cũ trong tài liệu lưu trữ](#2-lưu-ý-về-đường-dẫn-cũ-trong-tài-liệu-lưu-trữ)

---

## 1. Tổng hợp 37 báo cáo đã lưu trữ

### 1.1 Báo cáo cấp dự án và hướng dẫn tải (từ thư mục gốc & kho nén)
- [ARIADNE_INTEGRATION_TEST_REPORT.md](ARIADNE_INTEGRATION_TEST_REPORT.md)
- [DATASET_DOWNLOAD_GUIDE.md](DATASET_DOWNLOAD_GUIDE.md)
- [GITHUB_DATA_BRANCH_REPORT.md](GITHUB_DATA_BRANCH_REPORT.md)
- [REPORT_DATA_20261101.md](REPORT_DATA_20261101.md) *(trước đây là `REPORT DATA.md`)*
- [STT_DATA_DOWNLOAD_REPORT.md](STT_DATA_DOWNLOAD_REPORT.md)
- [STT_DATA_REORGANIZATION_REPORT.md](STT_DATA_REORGANIZATION_REPORT.md)
- [STT_GOOGLE_DRIVE_ACCESS_REPORT.md](STT_GOOGLE_DRIVE_ACCESS_REPORT.md)
- [STT_NAM_U20_IMPORT_REPORT.md](STT_NAM_U20_IMPORT_REPORT.md)
- [LE_HA_U50_IMPORT_REPORT.md](LE_HA_U50_IMPORT_REPORT.md)

### 1.2 Báo cáo kiểm kê, đánh giá chất lượng và chuẩn bị fine-tune (từ `src/data/stt/`)
- [DATASET_INVENTORY.md](DATASET_INVENTORY.md)
- [NATURAL_SPEECH_GT_REPORT.md](NATURAL_SPEECH_GT_REPORT.md)
- [STT_FINETUNING_READINESS_REPORT.md](STT_FINETUNING_READINESS_REPORT.md)
- [STT_QUALITY_AUDIT_REPORT.md](STT_QUALITY_AUDIT_REPORT.md)
- [LEGACY_FINETUNING_WORKSPACE_README.md](LEGACY_FINETUNING_WORKSPACE_README.md) *(trước đây là `src/data/stt/finetuning/README.md`)*

### 1.3 Báo cáo nhập lô và rà soát chi tiết (`23` tệp từ `finetuning/reports/`)
- [ARIADNE_BATCH_LOCAL_IMPORT_REPORT.md](ARIADNE_BATCH_LOCAL_IMPORT_REPORT.md)
- [AUTO_REVIEW_IMPLEMENTATION_REPORT.md](AUTO_REVIEW_IMPLEMENTATION_REPORT.md)
- [F30_B1_B4_LOCAL_IMPORT_REPORT.md](F30_B1_B4_LOCAL_IMPORT_REPORT.md)
- [F30_BATCH_RENAMING_AND_EXTRACTION_AUDIT.md](F30_BATCH_RENAMING_AND_EXTRACTION_AUDIT.md)
- [GROUND_TRUTH_VERIFICATION_REPORT.md](GROUND_TRUTH_VERIFICATION_REPORT.md)
- [HA_LE_DATA_IMPORT_REPORT.md](HA_LE_DATA_IMPORT_REPORT.md)
- [LE_HA_F30_03_LOCAL_IMPORT_REPORT.md](LE_HA_F30_03_LOCAL_IMPORT_REPORT.md)
- [LE_HA_F30_04_REIMPORT_REPORT.md](LE_HA_F30_04_REIMPORT_REPORT.md)
- [LE_HA_FEMALE_20_ARCHIVE_EXTRACTION_REPORT.md](LE_HA_FEMALE_20_ARCHIVE_EXTRACTION_REPORT.md)
- [LE_HA_FEMALE_20_CLEANUP_RENAME_REPORT.md](LE_HA_FEMALE_20_CLEANUP_RENAME_REPORT.md)
- [LE_HA_FEMALE_20_NEW_ARCHIVES_IMPORT_REPORT.md](LE_HA_FEMALE_20_NEW_ARCHIVES_IMPORT_REPORT.md)
- [LE_HA_FEMALE_20_REMOVE_B6_REPORT.md](LE_HA_FEMALE_20_REMOVE_B6_REPORT.md)
- [LE_HA_FEMALE_30_ARCHIVE_EXTRACTION_REPORT.md](LE_HA_FEMALE_30_ARCHIVE_EXTRACTION_REPORT.md)
- [LE_HA_FEMALE_30_CLEANUP_RENAME_REPORT.md](LE_HA_FEMALE_30_CLEANUP_RENAME_REPORT.md)
- [LE_HA_FEMALE_30_F30_05_REIMPORT_REPORT.md](LE_HA_FEMALE_30_F30_05_REIMPORT_REPORT.md)
- [LE_HA_FEMALE_F30_REIMPORT_REPORT.md](LE_HA_FEMALE_F30_REIMPORT_REPORT.md)
- [REVIEW_TOOL_SMOKE_TEST.md](REVIEW_TOOL_SMOKE_TEST.md)
- [SCRIPT_MAPPING_AUDIT.md](SCRIPT_MAPPING_AUDIT.md)
- [STT_DATASET_TRIAGE_REPORT.md](STT_DATASET_TRIAGE_REPORT.md)
- [STT_HUMAN_ANNOTATION_PILOT_SETUP.md](STT_HUMAN_ANNOTATION_PILOT_SETUP.md)
- [STT_HUMAN_REVIEW_QUEUE_REPORT.md](STT_HUMAN_REVIEW_QUEUE_REPORT.md)
- [VOICE_GROUP_COVERAGE_AUDIT.md](VOICE_GROUP_COVERAGE_AUDIT.md)
- [WORKSPACE_SETUP_REPORT.md](WORKSPACE_SETUP_REPORT.md)

---

## 2. Lưu ý về đường dẫn cũ trong tài liệu lưu trữ

Nội dung bên trong `37` báo cáo này được giữ nguyên nguyên bản lịch sử và có thể còn nhắc đến các đường dẫn cũ (`data/raw/`, `src/data/stt/processed/`, `src/data/stt/finetuning/`). Khi thao tác với dữ liệu hiện hành, hãy luôn đối chiếu theo [../../../data/audio/README.md](../../../data/audio/README.md) và [../../AUDIO_DATA_STATE_SUMMARY.md](../../AUDIO_DATA_STATE_SUMMARY.md).
