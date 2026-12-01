# 07_HF_DATASET_EXPORT.md — Xuất `metadata.json` & Phát hành Dataset Lên Hugging Face

- **Motivation/Background**: Toàn bộ `1,466` tệp WAV sạch `16 kHz / Mono / PCM-16` ở tầng Silver và nhãn chuẩn phân tách người nói ở tầng Gold trước đó chỉ có chỉ mục dạng bảng `metadata.csv`, chưa có một tệp `metadata.json` thống nhất và chưa được đóng gói gọn để đăng tải trực tiếp lên Hugging Face Hub.
- **Purpose**: Ghi nhận quá trình tạo tệp chỉ mục hợp nhất `metadata.json` (`1,466` mẫu), đóng gói cấu trúc phẳng (`wav/<sample_id>.wav` + `metadata.json` + `README.md`) và phát hành lên kho dataset Hugging Face [`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr).
- **Overview Pipeline**: [export_hf_dataset.py](../../../src/data/stt/export_hf_dataset.py) đọc `train`/`validation`/`test` ở [data/audio/gold/splits/](../../../data/audio/gold/README.md) kết hợp thời lượng từ [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv), xuất [data/audio/gold/metadata.json](../../../data/audio/gold/metadata.json) và dựng thư mục staging (đã `.gitignore`) để đẩy lên Hugging Face bằng `hf upload`.
- **Detailed Plan**: §1 Cấu trúc `metadata.json`; §2 Thư mục staging & quy tắc `.gitignore`; §3 Kiểm định & phát hành Hugging Face.
- **References**: [COMMIT_CONVENTION.md](../../../agents/rules/COMMIT_CONVENTION.md), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [export_hf_dataset.py](../../../src/data/stt/export_hf_dataset.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [06_MODELING_AND_FINETUNE_PLAN.md](06_MODELING_AND_FINETUNE_PLAN.md)
- **Created**: 2026-12-02T01:00:00+07:00
- **Last Updated**: 2026-12-02T01:00:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Cấu trúc `metadata.json`](#1-cấu-trúc-metadatajson)
- [2. Thư mục staging & quy tắc `.gitignore`](#2-thư-mục-staging--quy-tắc-gitignore)
- [3. Kiểm định & phát hành Hugging Face](#3-kiểm-định--phát-hành-hugging-face)

---

## 1. Cấu trúc `metadata.json`

Tệp [data/audio/gold/metadata.json](../../../data/audio/gold/metadata.json) chứa mảng JSON gồm **1.466 bản ghi** (sắp xếp theo `id`), mỗi bản ghi ánh xạ `id` tới đúng tên tệp `<id>.wav` và đầy đủ thông tin nhãn:

- `id`: Mã mẫu duy nhất (`sample_id`, trùng khớp phần tên gốc của tệp `.wav`).
- `file_name` / `audio_path`: Đường dẫn tương đối `wav/<id>.wav` dùng trực tiếp trong kho Hugging Face.
- `split`: Nhãn phân tách người nói (`train`: `946`, `validation`: `255`, `test`: `265`).
- `transcript` & `script_reference`: Văn bản chuẩn hóa (`transcript_final`) và câu kịch bản gốc.
- Thông tin phụ trợ: `intent`, `speaker_id`, `gender`, `true_age`, `region`, `recording_mode`, `prompt_code`, `prompt_group`, `duration_s`, `sample_rate` (`16000`), `channels` (`1`), `verification_status`, `human_verified`.

---

## 2. Thư mục staging & quy tắc `.gitignore`

- Toàn bộ `1.466` tệp `.wav` gốc đã được giữ nguyên tại [data/audio/silver/wav/real_voice/](../../../data/audio/silver/README.md) để tránh nhân bản ~180 MB tệp Git LFS trong nhánh `feat/data`.
- Thư mục staging `data/audio/artifacts/hf_dataset/` (chứa bản sao `wav/<id>.wav`, `metadata.json` và thẻ dữ liệu `README.md`) được loại trừ trong [.gitignore](../../../.gitignore) và tái tạo bất cứ lúc nào bằng:

```powershell
python src/data/stt/export_hf_dataset.py
```

---

## 3. Kiểm định & phát hành Hugging Face

- Chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py) xác nhận toàn bộ tầng Gold/Silver đạt `RESULT: PASS`.
- Tải toàn bộ thư mục sạch `data/audio/artifacts/hf_dataset/` lên [`notworLe/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/notworLe/robo-helper-hospital-vi-asr) (`--repo-type=dataset`).
