# Bộ Kiểm thử 20 Mẫu Gán nhãn Âm thanh Gemini (`data/audio/artifacts/benchmarks/gemini_relabel_20/`)

- **Motivation/Background**: Nhóm cần kiểm chứng độ chính xác thực tế của các mô hình Gemini (`Hydrogen`, `Neon`, `Carbon`) trong việc nghe audio tiếng Việt bệnh viện và phát hiện/sửa sai nhãn so với nhãn chuẩn của con người trước khi quyết định mở rộng lên toàn bộ `484` ca nghi vấn tầng Silver.
- **Purpose**: Đóng gói riêng `20` tệp âm thanh đại diện từ tầng Silver cùng công cụ nghe gán nhãn trực tiếp trên trình duyệt cho con người ([label_20.html](label_20.html)) và đầu vào mù hoàn toàn cho subagent AI ([subagent_input_20.csv](subagent_input_20.csv)).
- **Overview Pipeline**: Sao chép từ `silver/wav/real_voice/` qua [prepare_gemini_benchmark_20.py](../../../../../src/data/stt/prepare_gemini_benchmark_20.py) -> Con người tạo `human_gold_20.json` qua [label_20.html](label_20.html) -> Subagent đọc mù [subagent_input_20.csv](subagent_input_20.csv) + [wav/](wav/) ghi kết quả vào [predictions/](predictions/) -> Chấm điểm bằng [score_gemini_benchmark.py](../../../../../src/data/stt/score_gemini_benchmark.py).
- **Detailed Plan**: §1 Cấu trúc Thư mục Kiểm thử; §2 Chống Rò rỉ (Anti-Cheating) cho Subagent; §3 Hướng dẫn Chạy Nhanh.
- **References**: [04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md](../../../../../docs/progress/audio_data_mining/04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md), [prepare_gemini_benchmark_20.py](../../../../../src/data/stt/prepare_gemini_benchmark_20.py), [score_gemini_benchmark.py](../../../../../src/data/stt/score_gemini_benchmark.py), [../README.md](../../README.md)
- **Created**: 2026-12-01T18:35:00+07:00
- **Last Updated**: 2026-12-01T18:35:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Cấu trúc Thư mục Kiểm thử](#1-cấu-trúc-thư-mục-kiểm-thử)
- [2. Chống Rò rỉ (Anti-Cheating) cho Subagent](#2-chống-rò-rỉ-anti-cheating-cho-subagent)
- [3. Hướng dẫn Chạy Nhanh](#3-hướng-dẫn-chạy-nhanh)

---

## 1. Cấu trúc Thư mục Kiểm thử

| Tệp / Thư mục | Vai trò | Đối tượng sử dụng |
| :--- | :--- | :--- |
| [wav/](wav/) | `20` tệp `.wav` ẩn danh (`bench_01.wav` .. `bench_20.wav`, `16 kHz mono`) sao chép từ Silver sạch | Con người (`label_20.html`) & Subagent (`read_file`) |
| [label_20.html](label_20.html) | Giao diện web tự chứa Base64 (điền sẵn nhãn hiện tại, cho phép Sửa / Verified / Drop, xuất JSON & CSV) | Con người (tạo `human_gold_20.json`) |
| [subagent_input_20.csv](subagent_input_20.csv) | Bảng mù đúng `3` cột (`bench_id`, `wav_path`, `original_label`) | Subagent AI (Hydrogen / Neon / Carbon) |
| [master_benchmark_20.csv](master_benchmark_20.csv) | Bảng tổng hợp đầy đủ metadata, nhãn sửa từ kịch bản, dự đoán `PhoASR`, cờ `qa_flags` | Nhà nghiên cứu & Script chấm điểm |
| [predictions/](predictions/) | Lưu `human_gold_20.json` và `<model>_predictions_20.json` | Script [score_gemini_benchmark.py](../../../../../src/data/stt/score_gemini_benchmark.py) |

---

## 2. Chống Rò rỉ (Anti-Cheating) cho Subagent

- Các tệp WAV được đổi tên ẩn danh thành `bench_01.wav`..`bench_20.wav` để tên tệp không tiết lộ mã câu (`K05`, `B08`, `C04`).
- Riêng `bench_01` giữ `original_label` gốc trước khi sửa (`Chỗ ngồi chờ khám ở đâu ạ?` của `B09`) thay vì nhãn `B08` thực tế nói trong âm thanh, nhằm kiểm tra khả năng mô hình phát hiện nhãn lệch hoàn toàn.
- [subagent_input_20.csv](subagent_input_20.csv) chỉ chứa đúng 3 cột và prompt chuẩn trong [04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md](../../../../../docs/progress/audio_data_mining/04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md) cấm subagent đọc bất kỳ CSV/JSON/HTML nào khác.

---

## 3. Hướng dẫn Chạy Nhanh

```powershell
# Tạo lại bộ kiểm thử nếu cần
.\.venv\Scripts\python.exe src/data/stt/prepare_gemini_benchmark_20.py

# Chấm điểm sau khi đã có human_gold_20.json và *_predictions_20.json
.\.venv\Scripts\python.exe src/data/stt/score_gemini_benchmark.py
```
