# Tầng Quarantine (`data/audio/quarantine/`) — Dữ liệu Cách ly & Loại bỏ

- **Motivation/Background**: Trong tập dữ liệu lịch sử tồn tại các tệp bị trùng nội dung (`Nu_C01..10`), lô ghi âm đã rút lui/thay thế (`F30_05`) và danh sách loại trừ rõ ràng (`excluded/metadata.csv`). Nếu để chung trong cây `bronze/` hoặc `silver/`, các script quét thư mục tự động rất dễ nạp nhầm vào huấn luyện hoặc gây rò rỉ dữ liệu (`data leakage`).
- **Purpose**: Cách ly hoàn toàn các tệp không hợp lệ ra khỏi luồng dữ liệu chính nhưng vẫn giữ nguyên dấu vết phục vụ kiểm toán và truy vết lý do loại.
- **Overview Pipeline**: Phát hiện trùng lặp / rút lui / hỏng không thể phục hồi -> di chuyển vào `quarantine/` và ghi lý do `excluded_reason` -> kiểm định chéo MD5 bởi [validate_dataset.py](../../../src/data/stt/validate_dataset.py).
- **Detailed Plan**: §1 Phân vùng cách ly; §2 Chính sách nghiêm ngặt.
- **References**: [../README.md](../README.md), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [audio_history/README.md](../../../docs/data_reports/audio_history/README.md), [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T08:40:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Phân vùng cách ly](#1-phân-vùng-cách-ly)
- [2. Chính sách nghiêm ngặt](#2-chính-sách-nghiêm-ngặt)

---

## 1. Phân vùng cách ly

| Phân vùng | Số lượng | Lý do cách ly |
| :--- | :--- | :--- |
| [withdrawn/F30_05/](withdrawn/F30_05/) & [withdrawn/F30_05.zip](withdrawn/F30_05.zip) | `70` tệp âm thanh + `metadata.json` + `1` `.zip` (`72` tệp) | Lô `F30_05` đã bị rút khỏi tập hoạt động (`withdrawn_subject`) |
| [duplicates/raw/Hoàng Tuấn/Nữ 20 tuổi/](duplicates/raw/Ho%C3%A0ng%20Tu%E1%BA%A5n/N%E1%BB%AF%2020%20tu%E1%BB%95i/) | `10` tệp `.m4a` (`Nu_C01`..`Nu_C10`) | Trùng nội dung (`duplicate_audio`) với `Phương Uyên/Nữ 20 tuổi/B_C01..10_r` |
| [duplicates/wav/Hoàng Tuấn/Nữ 20 tuổi/](duplicates/wav/Ho%C3%A0ng%20Tu%E1%BA%A5n/N%E1%BB%AF%2020%20tu%E1%BB%95i/) | `10` tệp `.wav` (`Nu_C01`..`Nu_C10`) | Bản WAV tương ứng của nhóm trùng `Nu_C01`..`Nu_C10` |
| [excluded/metadata.csv](excluded/metadata.csv) | `10` dòng | Manifest lưu chính thức các mẫu bị loại cùng cột `excluded_reason` |

---

## 2. Chính sách nghiêm ngặt

- **Nghiêm cấm sử dụng:** Không bất kỳ pipeline huấn luyện, đánh giá hay tạo tập validation/test nào được phép đọc âm thanh từ `quarantine/`.
- **Mọi dòng trong [excluded/metadata.csv](excluded/metadata.csv) phải giải trình:** Bắt buộc có giá trị ở cột `excluded_reason` (do [validate_dataset.py](../../../src/data/stt/validate_dataset.py) cưỡng chế).
