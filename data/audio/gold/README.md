# Tầng Gold (`data/audio/gold/`) — Kịch bản Chuẩn & Tập Split Đã Duyệt

- **Motivation/Background**: Việc trộn dữ liệu chưa được con người nghe xác nhận trực tiếp vào quá trình fine-tuning ASR gây suy giảm mô hình nghiêm trọng do sai lệch giữa âm thanh thực tế và câu kịch bản kỳ vọng.
- **Purpose**: Là nguồn dữ liệu tin cậy duy nhất dùng cho huấn luyện, kiểm định (`validation`) và kiểm thử (`test`), cùng bộ kịch bản tham chiếu gốc (`annotations.json`, `annotations.csv`).
- **Overview Pipeline**: Chỉ nhận bản ghi từ [../silver/README.md](../silver/README.md) khi thỏa mãn đồng thời `human_verified=1`, trạng thái `verified_*` và không rò rỉ `prompt_group` / mã băm MD5 giữa các tập chia.
- **Detailed Plan**: §1 Thành phần tầng Gold; §2 Cổng kiểm soát chất lượng.
- **References**: [../silver/README.md](../silver/README.md), [../quarantine/README.md](../quarantine/README.md), [parse_annotations.py](../../../scripts/parse_annotations.py), [export_hf_dataset.py](../../../src/data/stt/export_hf_dataset.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [kich_ban_thu_am.md](../../../docs/kich_ban_thu_am.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-02T01:00:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần tầng Gold](#1-thành-phần-tầng-gold)
- [2. Cổng kiểm soát chất lượng](#2-cổng-kiểm-soát-chất-lượng)

---

## 1. Thành phần tầng Gold

| Thành phần | Hiện trạng hiện tại | Mô tả |
| :--- | :--- | :--- |
| [annotations.json](annotations.json) | `80` prompt / `180` bản ghi kỳ vọng | Kịch bản chuẩn JSON trích từ [kich_ban_thu_am.md](../../../docs/kich_ban_thu_am.md) bằng [parse_annotations.py](../../../scripts/parse_annotations.py) |
| [annotations.csv](annotations.csv) | `180` dòng | Bảng CSV ánh xạ `file_id`, `intent`, `text`, đường dẫn mẫu dự kiến |
| [metadata.json](metadata.json) | `1,466` bản ghi | Chỉ mục JSON thống nhất ánh xạ `id`, đường dẫn `wav/<id>.wav`, `split`, `transcript` và nhãn speaker |
| [splits/train/metadata.csv](splits/train/metadata.csv) | `0` dòng (chỉ header) | Tập huấn luyện đã xác nhận |
| [splits/validation/metadata.csv](splits/validation/metadata.csv) | `0` dòng (chỉ header) | Tập kiểm định đã xác nhận |
| [splits/test/metadata.csv](splits/test/metadata.csv) | `0` dòng (chỉ header) | Tập kiểm thử cuối cùng (tuyệt đối không dùng dữ liệu tổng hợp) |

---

## 2. Cổng kiểm soát chất lượng

Trình kiểm định [validate_dataset.py](../../../src/data/stt/validate_dataset.py) bắt buộc 100% dòng trong `splits/{train,validation,test}/metadata.csv` phải:
1. Có `human_verified=1`, trạng thái thuộc nhóm `verified_*` và transcript không rỗng.
2. Không chia sẻ `md5` âm thanh hay `prompt_group` giữa các tập `train` / `validation` / `test`.
3. Không chứa bất kỳ mẫu nào từ [../quarantine/README.md](../quarantine/README.md).
