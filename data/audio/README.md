# Kho Dữ liệu Âm thanh Medallion (`data/audio/`)

- **Motivation/Background**: Bộ dữ liệu giọng nói tiếng Việt phục vụ robot lễ tân bệnh viện gồm nhiều đợt thu âm từ cộng tác viên (`Hoàng Tuấn`, `Lê Hà`, `Phương Uyên`, `Female 30`, `Male 30`), có lẫn tệp rút lui (`F30_05`), tệp trùng lặp (`Nu_C01..10`) và mẫu giọng tổng hợp (`Giọng clone`). Cấu trúc cũ trộn lẫn bản thô, WAV trung gian và lịch sử kiểm định.
- **Purpose**: Áp dụng kiến trúc **Medallion 5 vùng** (`bronze/`, `silver/`, `gold/`, `quarantine/`, `artifacts/`) để bảo toàn dữ liệu gốc bất biến, kiểm soát chất lượng từng tầng và ngăn chặn rò rỉ dữ liệu bẩn vào `train`/`validation`/`test`.
- **Overview Pipeline**: [bronze/](bronze/README.md) (thu thập thô + zip) -> [silver/](silver/README.md) (chuẩn hóa WAV 16 kHz mono + manifest hợp nhất) -> [gold/](gold/README.md) (split đã hậu kiểm), tách riêng [quarantine/](quarantine/README.md) (cấm huấn luyện) và [artifacts/](artifacts/README.md) (đánh giá, triage, cache).
- **Detailed Plan**: §1 Tổng quan 5 tầng Medallion; §2 Quy tắc nguồn tổng hợp và cách ly; §3 Kiểm định tự động.
- **References**: [bronze/README.md](bronze/README.md), [silver/README.md](silver/README.md), [gold/README.md](gold/README.md), [quarantine/README.md](quarantine/README.md), [artifacts/README.md](artifacts/README.md), [audio_history/README.md](../../docs/data_reports/audio_history/README.md), [03_DATA_CLEANING_PLAN.md](../../docs/progress/audio_data_mining/03_DATA_CLEANING_PLAN.md), [validate_dataset.py](../../src/data/stt/validate_dataset.py)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T19:16:55+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Tổng quan 5 tầng Medallion](#1-tổng-quan-5-tầng-medallion)
- [2. Quy tắc nguồn tổng hợp và cách ly](#2-quy-tắc-nguồn-tổng-hợp-và-cách-ly)
- [3. Kiểm định tự động](#3-kiểm-định-tự-động)

---

## 1. Tổng quan 5 tầng Medallion

| Tầng | Đường dẫn | Nội dung chính | Chính sách sử dụng |
| :--- | :--- | :--- | :--- |
| **Bronze** | [bronze/](bronze/README.md) | `1,466` tệp âm thanh thô + `17` `metadata.json` (`real_voice/`), `351` tệp hợp nhất (`344` tệp pipeline nhân bản giọng + `7` tệp `giong_clone/` trong `synthetic_voice/`), `17` `.zip` (`archives/`) | Chỉ đọc, bất biến, giữ nguyên nguồn gốc (`synthetic_voice/` cấm vào `Val`/`Test`) |
| **Silver** | [silver/](silver/README.md) | `1,466` WAV thật + `7` WAV tổng hợp (`16 kHz mono`, tên ASCII sau DSP 5 bước) và `2` manifest hợp nhất ([silver_master_manifest.csv](silver/manifests/silver_master_manifest.csv), [silver_synthetic_manifest.csv](silver/manifests/silver_synthetic_manifest.csv)) | Dữ liệu sạch tín hiệu, sẵn sàng cho bước gán/duyệt nhãn |
| **Gold** | [gold/](gold/README.md) | Kịch bản chuẩn ([annotations.json](gold/annotations.json), [annotations.csv](gold/annotations.csv)) và `splits/{train,validation,test}/metadata.csv` | Nguồn duy nhất cho fine-tune và benchmark |
| **Quarantine** | [quarantine/](quarantine/README.md) | `F30_05` rút lui (`72` tệp), `Nu_C01..10` trùng lặp (`20` tệp), [excluded/metadata.csv](quarantine/excluded/metadata.csv) (`10` dòng) | Tuyệt đối không đưa vào train/val/test |
| **Artifacts** | [artifacts/](artifacts/README.md) | Benchmark ASR (`evaluation/`), hàng đợi triage (`triage/`), bộ đệm TTS (`tts_cache/`, bị gitignore) | Kết quả phân tích phụ trợ, không dùng làm dữ liệu gốc |

---

## 2. Quy tắc nguồn tổng hợp và cách ly

- **Dữ liệu tổng hợp (`synthetic_voice/`):** Toàn bộ kho giọng nhân bản từ nhánh `pikachu` đã được hợp nhất trực tiếp dưới `bronze/synthetic_voice/` (`351` tệp tổng cộng, gồm `344` tệp pipeline nhân bản giọng + `7` mẫu thử trong [bronze/synthetic_voice/giong_clone/](bronze/synthetic_voice/giong_clone/), kèm `7` WAV đã qua DSP ở [silver/wav/synthetic_voice/giong_clone/](silver/wav/synthetic_voice/giong_clone/)). Chỉ được phép sử dụng để tăng cường tập `Train` nếu cần (bước DSP Silver cho các WAV nhân bản sẽ thực hiện ở Phase IV), **nghiêm cấm** đưa vào `Validation` hoặc `Test`.
- **Dữ liệu cách ly (`quarantine/`):** Toàn bộ `F30_05` (`70` tệp thu + `metadata.json` + `F30_05.zip`) và `Nu_C01..10` (`10` bản thô + `10` WAV trùng nội dung) đã được tách hẳn khỏi `bronze/` và `silver/` vào [quarantine/](quarantine/README.md).

---

## 3. Kiểm định tự động

Chạy trình kiểm định chỉ đọc [validate_dataset.py](../../src/data/stt/validate_dataset.py) bất cứ khi nào sửa manifest hoặc đường dẫn:

```powershell
.\.venv\Scripts\python.exe src/data/stt/validate_dataset.py
```
