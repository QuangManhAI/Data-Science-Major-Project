# Tầng Bronze (`data/audio/bronze/`) — Dữ liệu Âm thanh Thô Bất biến

- **Motivation/Background**: Giữ lại nguyên trạng bản ghi âm gốc từ các đợt thu âm thực tế và kho lưu trữ `.zip` ban đầu giúp bảo đảm khả năng tái lập quá trình giải mã (PyAV) và đối chiếu siêu dữ liệu gốc khi phát hiện sai lệch.
- **Purpose**: Lưu trữ bất biến toàn bộ tệp âm thanh thô (`.m4a`, `.wav` container WebM/AAC, v.v.), `metadata.json` đi kèm của từng lô thu và các tệp nén `.zip` gốc.
- **Overview Pipeline**: Tiếp nhận tệp thu thô tại `bronze/` -> giải mã bằng [convert_audio.py](../../../scripts/convert_audio.py) sang `16 kHz mono WAV` tại [../silver/README.md](../silver/README.md); cô lập mẫu rút lui/trùng lặp sang [../quarantine/README.md](../quarantine/README.md).
- **Detailed Plan**: §1 Thành phần thư mục; §2 Nguyên tắc bất biến.
- **References**: [../README.md](../README.md), [../silver/README.md](../silver/README.md), [../quarantine/README.md](../quarantine/README.md), [convert_audio.py](../../../scripts/convert_audio.py), [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T18:55:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Thành phần thư mục](#1-thành-phần-thư-mục)
- [2. Nguyên tắc bất biến](#2-nguyên-tắc-bất-biến)

---

## 1. Thành phần thư mục

| Thư mục con | Số lượng tệp | Mô tả |
| :--- | :--- | :--- |
| [real_voice/](real_voice/) | `1,466` tệp âm thanh + `17` `metadata.json` (`1,483` tệp) | Ghi âm giọng thật từ 5 nhóm thu (`Female 30`, `Male 30`, `Hoàng Tuấn`, `Lê Hà`, `Phương Uyên`) sau khi tách `F30_05`, `Nu_C01..10` và `Giọng clone` |
| [synthetic_voice/giong_clone/](synthetic_voice/giong_clone/) | `7` tệp (`TG - Train 1.wav`, `TG -Train 2.wav`, `TT.wav`, `Trường Giang.*`, `Trần Thành.*`) | Mẫu giọng nhân bản đợt đầu; chỉ phục vụ tăng cường tập `Train`, cấm dùng cho `Val`/`Test` |
| [synthetic_voice/voice_cloning_pikachu/](synthetic_voice/voice_cloning_pikachu/) | `344` tệp (WAV clone, reference, metadata, manifests, profiles, eval JSON) | Kho giọng nhân bản bổ sung từ nhánh `pikachu` (`7339c70`, quy hoạch từ `data/processed/voice_cloning/`); **chỉ dùng tăng cường `Train`, cấm `Val`/`Test`** |
| [archives/](archives/) | `17` tệp `.zip` theo cây `Lê Hà/<nhóm tuổi>/` | Các gói nén gốc (`F30_05.zip` đã được chuyển sang [withdrawn/](../quarantine/withdrawn/)) |

---

## 2. Nguyên tắc bất biến

1. **Không chỉnh sửa tại chỗ:** Không cắt ghép, khử nhiễu hay ghi đè tệp trong `bronze/`. Mọi biến đổi âm thanh phải ghi kết quả sang [../silver/README.md](../silver/README.md).
2. **Bảo toàn container gốc:** Nhiều tệp `.wav` trong [real_voice/](real_voice/) thực chất mang codec `webm/opus` hoặc `aac` (xử lý ở tầng `C2` trong [03_DATA_CLEANING_PLAN.md](../../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md)); công cụ đọc phải đi qua `PyAV` thay vì `soundfile` trực tiếp.
3. **Không đổi tên thư mục tiếng Việt ở Bronze trong bước tổ chức lại:** Tên thư mục người thu gốc được giữ nguyên để bảo toàn truy xuất; việc chuẩn hóa định danh (nếu thực hiện) nằm ở Phase III.
4. **Không trộn mẫu cách ly:** Các mẫu `F30_05` và `Nu_C01..10` đã được tách hẳn sang [../quarantine/README.md](../quarantine/README.md).
