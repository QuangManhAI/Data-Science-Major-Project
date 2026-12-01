# Tầng Silver (`data/audio/silver/`) — WAV Đã Xử lý Tín hiệu & Manifest Hợp nhất

- **Motivation/Background**: Dữ liệu thô ở tầng Bronze có đa dạng tần số lấy mẫu, container sai đuôi (`.wav` chứa `webm/opus`), `39,5%` khoảng lặng chết, `~18%` cắt sát biên, chênh âm lượng `42,8 dB`, nền `-120 dBFS` do AGC, tên tệp tiếng Việt có dấu và `376 + 179` dòng thiếu/sai nhãn kịch bản.
- **Purpose**: Lưu trữ toàn bộ **`1.466` WAV giọng thật + `7` WAV tổng hợp** đã qua quy trình xử lý tín hiệu 5 bước (DSP) với đường dẫn **ASCII tiếng Việt không dấu**, cùng một bảng điều phối hợp nhất duy nhất ([silver_master_manifest.csv](manifests/silver_master_manifest.csv)).
- **Overview Pipeline**: Giải mã từ [../bronze/README.md](../bronze/README.md) bằng [build_silver_dataset.py](../../../src/data/stt/build_silver_dataset.py) -> thực thi 5 bước DSP vào `wav/` + sinh `manifests/` -> kiểm định bằng [validate_dataset.py](../../../src/data/stt/validate_dataset.py) -> thẩm định nhãn (thử nghiệm Gemini / [review_tool.py](../../../src/data/stt/review_tool.py)) -> nâng cấp lên [../gold/README.md](../gold/README.md).
- **Detailed Plan**: §1 Cấu trúc Tầng Silver Sau Làm sạch; §2 Quy trình Xử lý Tín hiệu 5 Bước (`C2`–`C4`); §3 Danh mục Manifest Hợp nhất.
- **References**: [../bronze/README.md](../bronze/README.md), [../gold/README.md](../gold/README.md), [../../../src/data/stt/README.md](../../../src/data/stt/README.md), [build_silver_dataset.py](../../../src/data/stt/build_silver_dataset.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [03_DATA_PREPARATION.md](../../../docs/progress/audio_data_mining/03_DATA_PREPARATION.md), [03_data_preparation_pipeline.ipynb](../../../docs/progress/audio_data_mining/03_data_preparation_pipeline.ipynb)
- **Created**: 2026-12-01T08:35:00+07:00
- **Last Updated**: 2026-12-01T09:35:00+07:00

---

[STATUS: ACTIVE]

## Mục lục

- [1. Cấu trúc Tầng Silver Sau Làm sạch](#1-cấu-trúc-tầng-silver-sau-làm-sạch)
- [2. Quy trình Xử lý Tín hiệu 5 Bước (`C2`–`C4`)](#2-quy-trình-xử-lý-tín-hiệu-5-bước-c2c4)
- [3. Danh mục Manifest Hợp nhất](#3-danh-mục-manifest-hợp-nhất)

---

## 1. Cấu trúc Tầng Silver Sau Làm sạch

- [wav/real_voice/](wav/real_voice/): **`1.466` tệp WAV chuẩn `16 kHz / Mono / PCM-16`** chia trong **`24` thư mục ASCII không dấu** (`Collector_Gender_TrueAge[_Batch]__<PromptCode>_<r|n>[_take2].wav`), đại diện **`23` người nói vật lý** (`Phuong_Uyen_Nu_20_LoA` và `LoB` dùng chung `physical_speaker_id = Phuong_Uyen_Nu_20`). Bao gồm đủ `179` tệp mới (`B7, B8, M50, F50`).
- [wav/synthetic_voice/giong_clone/](wav/synthetic_voice/giong_clone/): **`7` tệp WAV giọng tổng hợp** (`Giong_Clone__*.wav`) đã qua cùng pipeline DSP (chỉ cho phép tăng cường tập `Train`, cấm vào `Val`/`Test`).
- [manifests/](manifests/): Chỉ giữ 2 manifest chuẩn hợp nhất (các manifest lịch sử cũ đã được chuyển sang [../artifacts/legacy_manifests/](../artifacts/legacy_manifests/)).

---

## 2. Quy trình Xử lý Tín hiệu 5 Bước (`C2`–`C4`)

Mọi tệp trong `wav/` đều được tái tạo bất biến từ Bronze theo 5 bước sau (chi tiết công thức & biểu đồ xem [03_DATA_PREPARATION.md](../../../docs/progress/audio_data_mining/03_DATA_PREPARATION.md)):

1. **PyAV Packet-Tolerant Decode (`16 kHz / Mono / PCM-16`):** Giải mã từng gói tin từ mọi container WebM/Opus/AAC, cứu nguyên vẹn `70/70` tệp `.aac` lỗi gói cuối ở `Hoang_Tuan_Nam_20`.
2. **Collar VAD Silence Trimming (`0,22 s`):** Cắt khoảng lặng đầu/cuối vượt `0,40 s` nhưng giữ đệm bảo vệ `0,22 s` + fade `10 ms` (thực hiện trên `1.002` đầu / `1.011` cuối, giảm `silence_ratio` trung bình từ `39,5%` xuống `19,2%`).
3. **Ambient Room-Tone Edge Padding (`0,20 s`):** Nếu đầu hoặc cuối trước khi xử lý cắt sát `< 0,10 s`, chèn `0,20 s` nhiễu phòng tự nhiên (trích `p05–p20` overlap-add của chính clip + crossfade `10 ms`) cho `210` mép đầu và `182` mép cuối.
4. **Gain-Capped `-23,0 dBFS` Speech RMS + `-1,0 dBFS` Peak Ceiling:** Đưa âm lượng giọng nói về `-23,0 dBFS` với trần đỉnh `-1,0 dBFS` (`0` mẫu clipping) và khóa trần khuếch đại `+20 dB` cho `19` ca ồn `SNR < 35 dB`; độ lệch chuẩn âm lượng giảm `10×` từ `8,07 dB` còn `0,81 dB`.
5. **Thermal Dither `-65,0 dBFS` cho Đáy AGC:** Bơm nền nhiệt `-65 dBFS` cho `102` bản ghi bị noise-gate kéo đáy về `< -85 dBFS` (chủ yếu ở `Le_Ha_Nam_18_A2`) để chặn Whisper ảo giác trên khoảng `0.0` tuyệt đối.

---

## 3. Danh mục Manifest Hợp nhất

| Tệp Manifest | Số dòng | Nội dung & Trạng thái |
| :--- | :--- | :--- |
| [manifests/silver_master_manifest.csv](manifests/silver_master_manifest.csv) | `1,466` | Toàn bộ giọng người thật đã vá 100% `script_reference`, kèm chỉ số DSP trước/sau, `transcript_spoken_draft`, `phoasr_prediction`, `qa_flags`, `auto_triage` (`980 likely_clean`, `484 needs_relabel`, `2 suspect_corrupt`) và `human_verified=0` |
| [manifests/silver_synthetic_manifest.csv](manifests/silver_synthetic_manifest.csv) | `7` | Danh mục `7` tệp giọng nhân bản `Giong_Clone__*` (chính sách `train_augment_only_never_val_test`) |
