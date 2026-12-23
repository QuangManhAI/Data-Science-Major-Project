# 04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md — Hướng dẫn Vận hành & Prompt Chuẩn cho Subagent Kiểm định Âm thanh Gemini (20 Mẫu)

- **Motivation/Background**: Sau khi tầng Silver hoàn tất xử lý tín hiệu 5 bước (`D-081`), vẫn còn `484 needs_relabel + 2 suspect_corrupt` bản ghi có độ lệch giữa âm thanh nói thật (đặc biệt chế độ tự nhiên `_n`, ồn hành lang `LH_A3`, cắt sát biên) và nhãn tham chiếu. Trước khi quyết định dùng mô hình đa phương thức Gemini (`Hydrogen` / `Neon` / `Carbon`) tự động hỗ trợ gán nhãn hoặc phải nghe tay 100%, nhóm cần đánh giá định lượng trên đúng **20 mẫu lỗi/khó đại diện** đối chiếu với nhãn chuẩn con người (`human_gold_20.json`).
- **Purpose**: Cung cấp bộ quy trình 3 bước cho con người + **Handoff Prompt chuẩn hóa** dành cho Antigravity Subagent (`Hydrogen`, `Neon`, `Carbon`) nghe trực tiếp `20` tệp WAV mù (`subagent_input_20.csv`) mà không gian lận đọc đáp án khác trong repo.
- **Overview Pipeline**: Người dùng nghe & gán nhãn chuẩn tại [label_20.html](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/label_20.html) -> xuất `human_gold_20.json` -> chạy lần lượt 3 subagent (`Hydrogen` baseline -> `Neon` -> `Carbon`) theo Prompt chuẩn bên dưới ghi ra `predictions/<model>_predictions_20.json` -> chấm bảng xếp hạng bằng [score_gemini_benchmark.py](../../../src/data/stt/score_gemini_benchmark.py).
- **Detailed Plan**: §1 Quy trình Thực thi Benchmark 3 Bước; §2 Quy chuẩn Ghi lời Nguyên văn Tiếng Việt (Đồng bộ Con người & AI); §3 Handoff Prompt Chuẩn Dán Thẳng cho Antigravity Subagent; §4 Lệnh Chấm điểm & So sánh Mô hình; §5 Kết quả Benchmark 20 Mẫu & Phát hiện Lỗi Cắt Đuôi EOF (+1.0s Pad).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md), [gemini_relabel_20/README.md](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/README.md), [subagent_input_20.csv](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/subagent_input_20.csv), [label_20.html](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/label_20.html), [prepare_gemini_benchmark_20.py](../../../src/data/stt/prepare_gemini_benchmark_20.py), [score_gemini_benchmark.py](../../../src/data/stt/score_gemini_benchmark.py).
- **Created**: 2026-12-01T18:35:00+07:00
- **Last Updated**: 2026-12-21T09:30:00+07:00

---

[STATUS: ARCHIVED]

## Mục lục

- [1. Quy trình Thực thi Benchmark 3 Bước](#1-quy-trình-thực-thi-benchmark-3-bước)
- [2. Quy chuẩn Ghi lời Nguyên văn Tiếng Việt (Đồng bộ Con người & AI)](#2-quy-chuẩn-ghi-lời-nguyên-văn-tiếng-việt-đồng-bộ-con-người--ai)
- [3. Handoff Prompt Chuẩn Dán Thẳng cho Antigravity Subagent](#3-handoff-prompt-chuẩn-dán-thẳng-cho-antigravity-subagent)
- [4. Lệnh Chấm điểm & So sánh Mô hình](#4-lệnh-chấm-điểm--so-sánh-mô-hình)
- [5. Kết quả Benchmark 20 Mẫu & Phát hiện Lỗi Cắt Đuôi EOF (+1.0s Pad)](#5-kết-quả-benchmark-20-mẫu--phát-hiện-lỗi-cắt-đuôi-eof-10s-pad)

---

## 1. Quy trình Thực thi Benchmark 3 Bước

1. **Bước 1 — Con người gán nhãn chuẩn 20 mẫu (Ground Truth):**
   - Mở trực tiếp tệp [label_20.html](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/label_20.html) bằng trình duyệt web (`file://`, đã nhúng sẵn âm thanh Base64 và mặc định điền sẵn nhãn Silver hiện tại).
   - Nghe kỹ từng câu (`Replay 1.0x` / `Slow 0.8x`), chỉnh sửa nguyên văn đúng quy chuẩn tại §2 (hoặc bấm `✕ Drop / Unusable` nếu hỏng/không nghe ra chữ).
   - Bấm **`Export human_gold_20.json`** và lưu tệp vào `data/audio/artifacts/benchmarks/gemini_relabel_20/predictions/human_gold_20.json`.
2. **Bước 2 — Chạy lần lượt 3 Subagent (Hydrogen -> Neon -> Carbon):**
   - Khởi tạo subagent riêng biệt cho từng model (không cho dùng chung hội thoại để tránh ghi nhớ lẫn kết quả), dán nguyên văn Prompt ở §3 và chỉ định `<MODEL_TAG>` tương ứng (`hydrogen`, `neon`, `carbon`).
3. **Bước 3 — Chấm điểm & Quyết định Kiến trúc (`score_gemini_benchmark.py`):**
   - Chạy [score_gemini_benchmark.py](../../../src/data/stt/score_gemini_benchmark.py) để so sánh `Verbatim WER`, `CER`, `Exact Match %`, `Mismatch F1` và tỷ lệ phát hiện `UNUSABLE_AUDIO` giữa `Hydrogen`, `Neon`, `Carbon` và baseline `PhoASR-whisper-small`.

---

## 2. Quy chuẩn Ghi lời Nguyên văn Tiếng Việt (Đồng bộ Con người & AI)

Cả nhãn con người trong `label_20.html` lẫn kết quả từ subagent Gemini bắt buộc tuân thủ cùng **4 quy tắc** sau để điểm WER/Exact Match công bằng tuyệt đối:

1. **Chữ số & từ mượn viết nguyên âm tiếng Việt theo đúng lời đọc (`Verbatim Acoustic`):**
   - Viết thành chữ cách người nói thực sự phát âm: *"ba lẻ tư"*, *"ba không bốn"*, *"bốn một không"*, *"một một hai"*, *"hai trăm linh năm"* — **KHÔNG** tự ý nén thành chữ số Ả Rập (`304`, `410`, `112`). Từ *"robot"* giữ nguyên `"robot"` (hoặc `"rô bốt"` nếu người nói phát âm tách rõ, ưu tiên chính tả phổ thông `"robot"` khi nghe tự nhiên).
2. **Giữ nguyên từ đệm & tiểu từ tình thái thực tế:**
   - Bảo toàn nguyên vẹn mọi lời nói thật như *"dạ"*, *"ờ"*, *"bạn ơi"*, *"cho mình hỏi"*, *"nhé"*, *"ạ"*, hoặc các câu nói đùa/lệch kịch bản.
3. **Câu bị cắt sát đầu/cuối:**
   - Chỉ chép lại **đúng phần âm tiết nghe thấy trong file âm thanh**. Tuyệt đối không tự điền bù chữ bị mất dựa theo suy đoán ngữ cảnh hoặc `original_label`.
4. **Âm thanh hỏng / không thể nghe hiểu (`UNUSABLE_AUDIO`):**
   - Nếu tiếng bị nhiễu át hoàn toàn, cắt nát giữa từ không đoán được hoặc nói hoàn toàn không rõ lời, gán `status = "UNUSABLE_AUDIO"` (`corrected_label = ""`).

---

## 3. Handoff Prompt Chuẩn Dán Thẳng cho Antigravity Subagent

Sao chép toàn bộ khối bên dưới khi gọi subagent, chỉ thay `<MODEL_TAG>` bằng `hydrogen`, `neon`, hoặc `carbon`:

````text
You are a Vietnamese audio transcription quality-control specialist.

Your task is to blindly audit 20 Vietnamese speech recordings (`bench_01` to `bench_20`) from a hospital navigation assistant dataset and compare each audio recording against its existing `original_label`.

=== STRICT SANDBOX & ANTI-CHEATING RULES ===
1. You may ONLY read:
   - `data/audio/artifacts/benchmarks/gemini_relabel_20/subagent_input_20.csv`
   - The 20 WAV files listed inside it (`data/audio/artifacts/benchmarks/gemini_relabel_20/wav/bench_01.wav` through `bench_20.wav`) using your native multimodal `read_file` tool.
2. FORBIDDEN:
   - Do NOT read `master_benchmark_20.csv`, `label_20.html`, `silver_master_manifest.csv`, `configs/voice_scripts.json`, `docs/`, or any other prediction/CSV/JSON files in the repository.
   - Do NOT run Python/shell ASR scripts (no Whisper/PhoASR/transformers inference or metadata inspection). Listen strictly with your own multimodal audio perception via `read_file`.

=== HOW TO PROCESS THE AUDIO FILES IN ANTIGRAVITY ===
1. First call `read_file` on `data/audio/artifacts/benchmarks/gemini_relabel_20/subagent_input_20.csv` to get the 20 `(bench_id, wav_path, original_label)` items.
2. Process the 20 WAV files sequentially in batches of **4 to 5 files per turn** (calling `read_file` with the exact absolute/repo path to each `.wav` file, e.g., `bench_01..05`, then `bench_06..10`, `bench_11..15`, `bench_16..20`). Keeping batches small prevents cross-clip audio confusion.
3. **CRITICAL TWO-PASS BLIND-FIRST PROTOCOL for each clip:**
   - Pass A (Listen Blind): Listen carefully to what the speaker ACTUALLY utters word-for-word, syllable-by-syllable. Form `detected_transcription` purely from the audio BEFORE trusting `original_label`.
   - Pass B (Diff vs. Original Label): Compare your `detected_transcription` against `original_label`. Never assume `original_label` is right — some clips were recorded from a different prompt, reordered, paraphrased, paraphrased with extra fillers, truncated at the boundary, or severely noisy.

=== VERBATIM ACOUSTIC VIETNAMESE TRANSCRIPTION RULES ===
1. Preserve spoken Vietnamese verbatim (never translate to English, never "clean up" grammar or spoken fillers like "dạ", "ờ", "bạn ơi", "cho mình hỏi", "ạ", "nhé").
2. Write numbers in spoken Vietnamese words exactly as pronounced (e.g., "ba lẻ tư", "ba không bốn", "bốn một không", "một một hai") — do NOT convert spoken numbers into Arabic digits (`304`, `410`, `112`). Write "robot" as "robot".
3. Boundary-truncated clips: transcribe ONLY the syllables actually audible in the `.wav`. Do NOT hallucinate or complete cut-off starting/ending words from `original_label`.
4. Regional accents (Northern / Central / Southern Vietnamese): use standard Vietnamese spelling for the intended Vietnamese word when clearly intelligible, while preserving true dialectal lexical words (e.g., "nha", "nghen", "mô", "hông").
5. Unclear/unintelligible speech: NEVER invent words. Put uncertain parts inside `uncertain_segments` (e.g., `["0.4s-1.1s: unclear syllable"]`). If the clip is severely corrupted or unintelligible overall, set `status: "UNUSABLE_AUDIO"` and `corrected_label: ""`.
6. Pay special attention to Vietnamese tones/diacritics (e.g., hỏi/ngã, sắc/nặng) and similar-sounding medical/hospital terms (`điện tim` vs `điện tiên`, `tim mạch`, `tiêu hóa`, `siêu âm`, `chỉ định`, `bảo hiểm`).

=== REQUIRED OUTPUT FORMAT & SAVE TARGET ===
Save a valid UTF-8 JSON array of all 20 objects (ordered `bench_01`..`bench_20`) to:
`data/audio/artifacts/benchmarks/gemini_relabel_20/predictions/<MODEL_TAG>_predictions_20.json`

Each object MUST follow this exact schema:
{
  "bench_id": "bench_01",
  "original_label": "...",
  "detected_transcription": "...",
  "corrected_label": "...",
  "has_mismatch": true,
  "errors": [
    {
      "type": "WRONG_WORD | MISSING_WORD | EXTRA_WORD | TONE_DIACRITIC | NUMBER_FORMAT | CLAUSE_REORDER | TRUNCATED_EDGE | OFF_SCRIPT | UNINTELLIGIBLE_NOISE",
      "detail": "concise explanation of discrepancy"
    }
  ],
  "uncertain_segments": [],
  "confidence": 0.95,
  "status": "VERIFIED_MATCH | VERIFIED_CORRECTED | NEEDS_REVIEW | UNUSABLE_AUDIO"
}

Consistency rules:
- If `status == "VERIFIED_MATCH"`: `has_mismatch` must be `false`, `corrected_label` must equal `original_label` (modulo spoken number/punctuation formatting if minor, else flag), and `errors` must be `[]`.
- If `status == "VERIFIED_CORRECTED"`: `has_mismatch` must be `true`, `corrected_label` is your clean verbatim spoken Vietnamese text, and `errors` lists each discrepancy.
- If `status == "UNUSABLE_AUDIO"`: `has_mismatch` is `true`, `corrected_label` is `""`.

Finally, reply with a short completion summary confirming the saved JSON path and counts by `status`.
````

---

## 4. Lệnh Chấm điểm & So sánh Mô hình

Sau khi hoàn tất `human_gold_20.json` và chạy xong các subagent (`hydrogen_predictions_20.json`, `neon_predictions_20.json`, `carbon_predictions_20.json`), chạy lệnh đánh giá tự động:

```powershell
.\.venv\Scripts\python.exe src/data/stt/score_gemini_benchmark.py
```

Kết quả sẽ xuất bảng xếp hạng Markdown so sánh `PhoASR-whisper-small (baseline)` với từng model Gemini theo 5 thước đo: `Verbatim WER`, `Verbatim CER`, `Exact Match %`, `Mismatch Acc / F1`, và tỷ lệ nhận diện `Unusable Audio`.

---

## 5. Kết quả Benchmark 20 Mẫu & Phát hiện Lỗi Cắt Đuôi EOF (+1.0s Pad)

Thử nghiệm thực tế toàn bộ `20/20` mẫu đối chiếu với [human_gold_20.json](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/predictions/human_gold_20.json) (`18` mẫu dùng được + `2` mẫu `UNUSABLE_AUDIO`) cho kết quả như sau:

| Model | Covered | Usable N | Verbatim WER | Verbatim CER | Exact Match % | Mismatch Acc | Mismatch F1 | Unusable Audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PhoASR-whisper-small` (baseline) | 20/20 | 18 | 32.65% | 18.64% | 22.2% | 75.0% | 85.7% | 0/2 (FP=0) |
| `hydrogen` (`0.2s` pad gốc) | 20/20 | 18 | 9.52% | 9.32% | 66.7% | 95.0% | 96.6% | 0/2 (FP=0) |
| `neon` (`0.2s` pad gốc) | 20/20 | 18 | 14.97% | 12.20% | 38.9% | 95.0% | 96.8% | 0/2 (FP=0) |
| `neon_pad1s` (**`+1.0s` khoảng lặng đuôi**) | 20/20 | 18 | **7.48%** | **5.42%** | **61.1%** | **100.0%** | **100.0%** | 0/2 (FP=0) |
| `carbon` (`0.2s` pad gốc) | 20/20 | 18 | 12.24% | 10.51% | 44.4% | 90.0% | 93.8% | 1/2 (FP=0) |
| `carbon_pad1s` (**`+1.0s` khoảng lặng đuôi**) | 20/20 | 18 | **6.12%** | **3.73%** | **66.7%** | **95.0%** | **96.8%** | 0/2 (FP=0) |

- **Phát hiện nguyên nhân gốc (EOF Audio-Encoder Framing):** Trên các tệp Silver vốn chỉ chừa `0.20s` khoảng lặng đuôi, cả **Neon (`flash`)** và **Carbon (`pro`)** đều bỏ rơi `~0.3–0.5s` âm tiết cuối sát biên EOF (trên `bench_01`, `bench_04`, `bench_06`, `bench_07`, `bench_12`, `bench_14`, `bench_16`, `bench_18`, `bench_19`, `bench_20`). Kiểm tra trực tiếp năng lượng sóng xác nhận phần âm thanh Silver không hề bị VAD cắt hụt.
- **Xác nhận thực nghiệm `+1.0s` Trailing Silence:** Khi chèn thêm `1.0s` khoảng lặng đuôi vào bản sao tạm, WER của `Neon` giảm một nửa (`14.97%` -> `7.48%`, đạt **`100.0%` Mismatch F1**), và `Carbon` giảm xuống **`6.12%` WER / `3.73%` CER** (phục hồi trọn vẹn các đuôi câu và phát hiện cả `"Được chưa?"` ở `bench_12`). Trong khi đó, `Hydrogen` (`flash_lite`) không gặp lỗi cắt đuôi nhưng có xu hướng mượn chữ từ `original_label` khi gặp đoạn cắt đầu/nhiễu.
- **Quy tắc bắt buộc khi mở rộng ra `484 needs_relabel + 2 suspect_corrupt`:** Luôn đưa bản sao WAV có **đệm `+1.0s` khoảng lặng cuối tệp** vào subagent `Neon` (`flash`) hoặc `Carbon` (`pro`) để kiểm định, không đọc trực tiếp tệp `0.20s` pad ở tầng Silver.
