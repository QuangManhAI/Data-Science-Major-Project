# 05_GEMINI_SILVER_RELABELING.md — Gán nhãn Phân tầng Gemini (+1.0s Pad), Kiểm định Con người & Lộ trình Chuẩn hóa 100% Tầng Silver

- **Motivation/Background**: Sau xử lý tín hiệu 5 bước (`D-081`), trong `1,466` bản ghi giọng thật ở tầng Silver vẫn còn **`486` mẫu** thuộc nhóm nghi ngờ (`484 needs_relabel + 2 suspect_corrupt`) do đọc tự nhiên (`_n`), chèn từ đệm, đảo vế, đọc chữ số thành lời, hoặc sai khác với `script_reference`. Thử nghiệm benchmark trên 20 mẫu (`D-082`) chứng minh việc đệm **`+1.0s` khoảng lặng đuôi** khắc phục triệt để lỗi cắt âm tiết cuối của bộ mã hóa âm thanh Gemini `flash`/`pro`, đưa WER về mức `6.12%–7.48%`.
- **Purpose**: Ghi nhận toàn bộ quy trình tự động hóa làm sạch nhãn `486` mẫu bằng kiến trúc phân tầng **Neon (`flash`) $\rightarrow$ Carbon (`pro`)**, kết quả **kiểm định mù 50 mẫu phân tầng của con người (`100.0%` khớp)**, việc hợp nhất **`65` mẫu con người xác nhận + `421` mẫu AI xác nhận** vào [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv), và **sơ đồ luồng tổng thể (`1,553 -> 1,466`)** nhằm xác nhận độ khớp nhãn `>= 99%` cho toàn kho trước Phase IV (`Gold`).
- **Overview Pipeline**: `1,553` bản ghi thô -> cách ly `F30_05` (`70`), trùng lặp `Nu_C` (`10`) & tách `giong_clone` (`7`) còn **`1,466` Silver thật** -> tách `486` mẫu yếu qua Gemini `+1.0s` pad + kiểm định `50` mẫu (`100%` khớp) -> quét nốt `250` mẫu `wer_vs_script > 0` (`85/250` ca sửa thực) + kiểm định `30/730` mẫu `WER = 0` (`30/30` khớp) -> đồng thuận hóa `700` mẫu `WER = 0` -> **hoàn tất `1,466 / 1,466` Silver** (`95` `human_verified=1` + `671` `ai_verified_silver` + `700` `consensus_verified_silver`).
- **Detailed Plan**: §1 Bối cảnh & Đối chiếu Tổng số Lượng Mẫu (`1,553 -> 1,466`); §2 Benchmark 20 Mẫu & Phát hiện Lỗi Cắt Đuôi EOF (`+1.0s` Pad); §3 Quy trình Gán nhãn Phân tầng Neon -> Carbon (`486` Mẫu); §4 Kiểm định Mù 50 Mẫu Phân tầng & Cập nhật Silver Manifest; §5 Hoàn tất Quét `250` Mẫu `wer > 0`, Kiểm định `30` Mẫu `WER = 0` & Chốt `1,466/1,466` Silver; §6 Sơ đồ Luồng Làm sạch Hoàn chỉnh (`1,553 -> 1,466`, `100%` Đã Phủ Nhãn).
- **References**: [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md), [04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md](04_GEMINI_BENCHMARK_SUBAGENT_PROMPT.md), [finalize_gemini_relabel_486.py](../../../src/data/stt/finalize_gemini_relabel_486.py), [apply_human_qa_50.py](../../../src/data/stt/apply_human_qa_50.py), [finalize_gemini_relabel_280.py](../../../src/data/stt/finalize_gemini_relabel_280.py), [finalize_silver_consensus_1466.py](../../../src/data/stt/finalize_silver_consensus_1466.py), [validate_dataset.py](../../../src/data/stt/validate_dataset.py), [gemini_relabel_486.json](../../../data/audio/artifacts/triage/gemini_relabel_486.json), [gemini_relabel_280.json](../../../data/audio/artifacts/triage/gemini_relabel_280.json), [verify_relabel_50_manifest.csv](../../../data/audio/artifacts/triage/verify_relabel_50_manifest.csv), [human_qa_50.json](../../../data/audio/artifacts/triage/human_qa_50.json), [verify_relabel_50.html](../../../data/audio/artifacts/triage/verify_relabel_50.html), [spotcheck_zero_wer_30.html](../../../data/audio/artifacts/triage/spotcheck_zero_wer_30.html), [human_spotcheck_30.json](../../../data/audio/artifacts/triage/human_spotcheck_30.json), [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv).
- **Created**: 2026-12-01T21:46:00+07:00
- **Last Updated**: 2026-12-21T09:30:00+07:00

---

[STATUS: COMPLETED]

## Mục lục

- [1. Bối cảnh &amp; Đối chiếu Tổng số Lượng Mẫu (1,553 -&gt; 1,466)](#1-bối-cảnh--đối-chiếu-tổng-số-lượng-mẫu-1553---1466)
- [2. Benchmark 20 Mẫu &amp; Phát hiện Lỗi Cắt Đuôi EOF (+1.0s Pad)](#2-benchmark-20-mẫu--phát-hiện-lỗi-cắt-đuôi-eof-10s-pad)
- [3. Quy trình Gán nhãn Phân tầng Neon -&gt; Carbon (486 Mẫu)](#3-quy-trình-gán-nhãn-phân-tầng-neon---carbon-486-mẫu)
- [4. Kiểm định Mù 50 Mẫu Phân tầng &amp; Cập nhật Silver Manifest](#4-kiểm-định-mù-50-mẫu-phân-tầng--cập-nhật-silver-manifest)
- [5. Hoàn tất Quét 250 Mẫu wer &gt; 0, Kiểm định 30 Mẫu WER = 0 &amp; Chốt 1,466/1,466 Silver](#5-hoàn-tất-quét-250-mẫu-wer--0-kiểm-định-30-mẫu-wer--0--chốt-14661466-silver)
- [6. Sơ đồ Luồng Làm sạch Hoàn chỉnh (1,553 -&gt; 1,466, 100% Đã Phủ Nhãn)](#6-sơ-đồ-luồng-làm-sạch-hoàn-chỉnh-1553---1466-100-đã-phủ-nhãn)

---

## 1. Bối cảnh & Đối chiếu Tổng số Lượng Mẫu (1,553 -> 1,466)

Tổng cộng **`1,553`** tệp âm thanh thu ban đầu trong `collection_phase_audit_1553.csv` được phân tách qua tầng Medallion (`D-080` và `D-081`) như sau:

| Phân nhóm                                     |     Số lượng     | Trạng thái Medallion                                                                        | Chính sách sử dụng                                          |
| :---------------------------------------------- | :-----------------: | :-------------------------------------------------------------------------------------------- | :-------------------------------------------------------------- |
| Lô rút quyền tham gia (`F30_05`)           |       `70`       | [quarantine/withdrawn/](../../../data/audio/quarantine/withdrawn/F30_05/)                      | Cấm tuyệt đối                                               |
| Bản ghi trùng MD5 (`Nu_C01..10`)            |       `10`       | [quarantine/duplicates/](../../../data/audio/quarantine/duplicates/raw/)                       | Cấm tuyệt đối                                               |
| Giọng nhân bản đợt đầu (`giong_clone`) |        `7`        | [bronze/synthetic_voice/giong_clone/](../../../data/audio/bronze/synthetic_voice/giong_clone/) | Chỉ tăng cường `Train` (nếu cần), cấm `Val`/`Test` |
| **Kho giọng thật tầng Silver**         | **`1,466`** | [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv)  | **Nguồn chính làm sạch nhãn & chia Gold**            |

Sau bước chạy GPU `PhoASR-whisper-small` trên `1,466` tệp WAV Silver đã qua DSP (`0.20s` khoảng lặng đầu/cuối), hệ thống phân loại tự động (`auto_triage`) tách thành:

- **`980` mẫu `likely_clean`** (`730` mẫu `wer_vs_script == 0.00`, `199` mẫu `0 < wer <= 0.15`, `51` mẫu `wer > 0.15`).
- **`484` mẫu `needs_relabel`** (`271` tự nhiên `_n`, `213` đọc `_r`; `73` câu chứa chữ số; `198` mẫu tập trung ở 3 người nói `Phuong_Uyen_Nu_20`, `Le_Ha_Nam_20_A3`, `Le_Ha_Nu_20_B1`).
- **`2` mẫu `suspect_corrupt`** (`Le_Ha_Nam_20_A3__C01_r`, `Le_Ha_Nam_20_A3__C05_n`).

Nhóm **`486` mẫu** (`484 + 2`) là đối tượng ưu tiên hàng đầu của đợt sửa nhãn tự động có kiểm chứng lần này.

---

## 2. Benchmark 20 Mẫu & Phát hiện Lỗi Cắt Đuôi EOF (+1.0s Pad)

Trước khi chạy trên `486` mẫu, nhóm kiểm thử đối chứng 3 dòng mô hình Gemini (`Hydrogen`, `Neon`, `Carbon`) trên [gemini_relabel_20](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/README.md) đối chiếu với [human_gold_20.json](../../../data/audio/artifacts/benchmarks/gemini_relabel_20/predictions/human_gold_20.json) (`18` mẫu dùng được + `2` mẫu đánh dấu `UNUSABLE_AUDIO`).

| Mô hình                                         | Độ phủ | Usable N |  Verbatim WER  |  Verbatim CER  |  Exact Match %  |   Mismatch Acc   |   Mismatch F1   | Unusable Audio |
| :------------------------------------------------ | :-------: | :------: | :-------------: | :-------------: | :-------------: | :--------------: | :--------------: | :------------: |
| `PhoASR-whisper-small` (baseline)               |   20/20   |    18    |     32.65%     |     18.64%     |      22.2%      |      75.0%      |      85.7%      |   0/2 (FP=0)   |
| `hydrogen` (`0.2s` pad gốc)                  |   20/20   |    18    |      9.52%      |      9.32%      |      66.7%      |      95.0%      |      96.6%      |   0/2 (FP=0)   |
| `neon` (`0.2s` pad gốc)                      |   20/20   |    18    |     14.97%     |     12.20%     |      38.9%      |      95.0%      |      96.8%      |   0/2 (FP=0)   |
| **`neon_pad1s` (`+1.0s` pad đuôi)**   |   20/20   |    18    | **7.48%** | **5.42%** | **61.1%** | **100.0%** | **100.0%** |   0/2 (FP=0)   |
| `carbon` (`0.2s` pad gốc)                    |   20/20   |    18    |     12.24%     |     10.51%     |      44.4%      |      90.0%      |      93.8%      |   1/2 (FP=0)   |
| **`carbon_pad1s` (`+1.0s` pad đuôi)** |   20/20   |    18    | **6.12%** | **3.73%** | **66.7%** | **95.0%** | **96.8%** |   0/2 (FP=0)   |

- **Phát hiện kỹ thuật cốt lõi:** Trên bản WAV Silver gốc vốn chỉ có `0.20s` khoảng lặng đuôi, cả **Neon (`flash`)** và **Carbon (`pro`)** đều bị hiện tượng **cắt khung bộ mã hóa âm thanh ở cuối tệp (EOF framing drop)** làm mất `~0.3–0.5s` âm tiết cuối trên `bench_01`, `bench_04`, `bench_06`, `bench_07`, `bench_12`, `bench_14`, `bench_16`, `bench_18`, `bench_19`, `bench_20`.
- **Xác thực giả thuyết:** Đo năng lượng RMS `0.2s–0.5s` cuối chứng minh WAV Silver không bị VAD cắt hụt. Khi tạo bản sao tạm đệm thêm **`+1.0s` (`16,000` mẫu 0)** ở đuôi, WER của **Neon** giảm một nửa (`14.97%` $\rightarrow$ `7.48%`, đạt **`100.0%` Mismatch F1**) và **Carbon** giảm xuống **`6.12%` WER / `3.73%` CER**, đồng thời phục hồi đầy đủ câu cho cả `bench_19` và `bench_20`.

---

## 3. Quy trình Gán nhãn Phân tầng Neon -> Carbon (486 Mẫu)

Áp dụng trực tiếp quy chuẩn `+1.0s` pad qua **Antigravity `run_workflow`** với tác tử chỉ đọc `audio_qc_batch_auditor` (nghe trực tiếp từng batch `5` WAV qua `read_file`, cấm đọc đáp án khác và cấm chạy Whisper/Python):

1. **Vòng 1 — Neon (`flash`, `+1.0s` pad) trên toàn bộ `486` mẫu:**
   - Chia thành `25` shard (`24 × 20 + 1 × 6`), chạy song song theo làn `5` shard có cơ chế lưu checkpoint từng shard. Hoàn thành đủ **`486/486`** mẫu.
2. **Vòng 2 — Tự động leo thang sang Carbon (`pro`, `+1.0s` pad):**
   - Bất kỳ mẫu nào từ Vòng 1 chạm ít nhất một trong 4 điều kiện rủi ro đều được đưa vào hàng đợi kiểm tra lại bằng **Carbon**:
     - `status` là `NEEDS_REVIEW` hoặc `UNUSABLE_AUDIO`;
     - `confidence < 0.90`;
     - Có nhãn lỗi `TRUNCATED_EDGE`;
     - `word_sim(Neon, PhoASR) < 0.65`.
   - Tổng cộng **`126 / 486` mẫu (`25.9%`)** được Carbon kiểm định lại qua `9` shard (`8 × 15 + 1 × 6`).
3. **Kết quả hợp nhất (`gemini_relabel_486.{json,csv}`):**
   - **Nguồn nhãn cuối:** `360` mẫu dùng `neon_pad1s`, `126` mẫu dùng `carbon_pad1s`.
   - **Phân bố trạng thái:** `277` `VERIFIED_MATCH`, `204` `VERIFIED_CORRECTED`, `5` `NEEDS_REVIEW`, **`0` `UNUSABLE_AUDIO`** (kể cả 2 mẫu `suspect_corrupt` cũ đều phục hồi nghe được khi đệm `+1.0s` pad).
   - **Phân bố tương đồng `word_sim(Gemini, PhoASR)`:**
     - `< 0.65`: `119` mẫu
     - `0.65 – 0.75`: `88` mẫu
     - `0.75 – 0.85`: `157` mẫu
     - `>= 0.85`: `122` mẫu

---

## 4. Kiểm định Mù 50 Mẫu Phân tầng & Cập nhật Silver Manifest

Để xác nhận độc lập phương pháp sửa nhãn bằng Gemini thực sự tin cậy chứ không chỉ khớp ở các câu dễ:

1. **Thiết kế mẫu phân tầng (`seed=42`, [verify_relabel_50_manifest.csv](../../../data/audio/artifacts/triage/verify_relabel_50_manifest.csv)):**
   - **`25` mẫu nhóm đồng thuận thấp (`low_agreement`):** Rút ngẫu nhiên từ tập `213` mẫu khó (`word_sim(Gemini, PhoASR) < 0.75`, có cờ `NEEDS_REVIEW`/`UNUSABLE_AUDIO`, hoặc đã phải leo thang sang Carbon).
   - **`25` mẫu nhóm đồng thuận cao (`high_agreement`):** Rút ngẫu nhiên từ tập `117` mẫu không trùng nhóm trên có `word_sim >= 0.85`.
   - Toàn bộ `50` mẫu được tráo ngẫu nhiên (`qa_01`..`qa_50`) và **ẩn nhãn phân tầng** trong giao diện [verify_relabel_50.html](../../../data/audio/artifacts/triage/verify_relabel_50.html) để người nghe đánh giá khách quan.
2. **Kết quả kiểm định con người ([human_qa_50.json](../../../data/audio/artifacts/triage/human_qa_50.json)):**
   - Tổng số mẫu đã nghe & xác nhận: **`50 / 50`** (`25/25` `low_agreement` + `25/25` `high_agreement`).
   - Kết quả: **`50 / 50` `CONFIRMED_GEMINI` (`100.0%` Exact Match, `0.00%` WER, `0.00%` CER)**. Ngay cả 2 mẫu từng bị cắt cụt ở benchmark 20 trước khi đệm `+1.0s` (`Le_Ha_Nam_20_A3__C01_r`, `Le_Ha_Nam_20_A3__C04_n`) cũng được người dùng nghe lại trực tiếp và xác nhận nhãn Gemini chính xác 100%.
3. **Ghi nhận vào [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv) ([apply_human_qa_50.py](../../../src/data/stt/apply_human_qa_50.py)):**
   - Hợp nhất `50` mẫu từ `human_qa_50.json` với `20` mẫu từ `human_gold_20.json` (`5` mẫu trùng nhau, ưu tiên phán quyết mới nhất ở `human_qa_50.json`) $\rightarrow$ **`65` mẫu duy nhất đạt `human_verified = 1`** (`25` `verified_match`, `40` `verified_corrected`, có đầy đủ `verification_timestamp`).
   - Thăng hạng **`421` mẫu** còn lại trong nhóm `486` lên `transcript_final` với `verification_status = "ai_verified_silver"` (`human_verified = 0`, giữ ranh giới minh bạch giữa kiểm chứng con người và kiểm chứng AI).
   - Giữ nguyên **`980` mẫu** `likely_clean` ở trạng thái `pending_review` chờ bước kế tiếp.
   - Chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py): **`RESULT: PASS`** (`1,483/1,483` đường dẫn hợp lệ, `0` lỗi).

---

## 5. Hoàn tất Quét 250 Mẫu wer > 0, Kiểm định 30 Mẫu WER = 0 & Chốt 1,466/1,466 Silver

Thực hiện đồng thời cả hai khuyến nghị kiểm tra nốt toàn bộ **`980` mẫu `likely_clean`** trước khi chuyển sang tầng Gold:

1. **Quét `250` mẫu `likely_clean` có `PhoASR wer_vs_script > 0` (`14` shard Neon + `1` shard leo thang Carbon):**
   - **Phân bổ mô hình:** `245` `neon_pad1s`, **`5`** leo thang sang `carbon_pad1s` ([gemini_relabel_280.json](../../../data/audio/artifacts/triage/gemini_relabel_280.json), [finalize_gemini_relabel_280.py](../../../src/data/stt/finalize_gemini_relabel_280.py)).
   - **Kết quả:** `165` `VERIFIED_MATCH`, **`84` `VERIFIED_CORRECTED`**, `1` `NEEDS_REVIEW`, `0` `UNUSABLE_AUDIO`. Phát hiện **`85 / 250` (`34.0%`)** câu có khác biệt nguyên văn thực sự so với kịch bản (từ đệm đầu câu như *"Ừm chào bạn, ờm..."* ở `Hoang_Tuan_Nam_20__A01_n` hay đọc thiếu chữ như *"đi soi dạ dày"* ở `Hoang_Tuan_Nam_20__A08_r`) — chứng minh việc rà soát nhóm `wer > 0` là thiết yếu.
2. **Kiểm định xác suất `30` mẫu từ nhóm `730` câu `PhoASR wer_vs_script == 0.00`:**
   - Rút ngẫu nhiên **`30` mẫu** (`seed=42`) chạy qua `neon_pad1s` đạt **`30 / 30` (`100.0%`) `VERIFIED_MATCH`** (`0` mẫu cần leo thang Carbon).
   - Con người tự nghe kiểm chứng lại qua [spotcheck_zero_wer_30.html](../../../data/audio/artifacts/triage/spotcheck_zero_wer_30.html) ([human_spotcheck_30.json](../../../data/audio/artifacts/triage/human_spotcheck_30.json)) đạt **`30 / 30` `CONFIRMED` (`100.0%`, `0` câu phải sửa)**.
3. **Chốt phân tầng 3 lớp minh bạch trên toàn bộ `1,466 / 1,466` bản ghi Silver ([finalize_silver_consensus_1466.py](../../../src/data/stt/finalize_silver_consensus_1466.py)):**
   - **`95` mẫu `human_verified = 1`** (`55 verified_match` + `40 verified_corrected` từ `human_gold_20` + `human_qa_50` + `human_spotcheck_30`).
   - **`671` mẫu `ai_verified_silver`** (`human_verified = 0`; gồm `421` mẫu nhóm `486` + `250` mẫu `wer_vs_script > 0`).
   - **`700` mẫu `consensus_verified_silver`** (`human_verified = 0`; nhóm đồng thuận kép `script_reference == PhoASR WER 0.00` sau khi spot-check `30/30` đạt `100%`).
   - Tổng `transcript_final` khác rỗng: **`1,466 / 1,466` (`100.0%`)**, `pending_review = 0`; [validate_dataset.py](../../../src/data/stt/validate_dataset.py) đạt **`RESULT: PASS`** (`1,483/1,483` đường dẫn hợp lệ, `0` lỗi) và `pytest tests/test_smoke.py -q` đạt **`4 passed`**.

---

## 6. Sơ đồ Luồng Làm sạch Hoàn chỉnh (1,553 -> 1,466, 100% Đã Phủ Nhãn)

Sơ đồ dưới đây mô tả trạng thái **đã hoàn tất 100%** từ **`1,553`** bản ghi thô về **`1,466`** bản ghi giọng thật ở tầng Silver kèm lý do lựa chọn từng mốc mẫu:

```mermaid
flowchart TD
    A["1,553 Bản ghi Âm thanh Thô Ban đầu (collection_phase_audit_1553)"] --> B["Cách ly Rủi ro & Tách Nguồn"]
    B --> Q1["70 mẫu F30_05 rút quyền -> quarantine/withdrawn"]
    B --> Q2["10 mẫu Nu_C01..10 trùng MD5 -> quarantine/duplicates"]
    B --> S1["351 tệp synthetic_voice (7 giong_clone + 344 VC pikachu, Chỉ Train)"]
    B --> R1["1,466 mẫu Giọng thật Tầng Silver (5 bước DSP, 0.20s pad)"]

    R1 --> T1["Chạy PhoASR-whisper-small hậu DSP để Triage tự động"]
    T1 --> N486["486 mẫu Rủi ro cao (484 needs_relabel + 2 suspect_corrupt)"]
    T1 --> L980["980 mẫu likely_clean"]

    N486 --> B20["Benchmark 20 mẫu -> Phát hiện lỗi cắt đuôi EOF (-0.3~0.5s)"]
    B20 --> W1["Neon (+1.0s pad) 25 shard + Leo thang Carbon 126/486 mẫu (9 shard)"]
    W1 --> QA50["Kiểm định Mù 50 mẫu (25 low word_sim < 0.75 + 25 high >= 0.85) -> 50/50 (100%)"]
    QA50 --> P1["65 human_verified=1 (50 QA50 + 15 Gold20) + 421 ai_verified_silver"]

    L980 --> L250["250 mẫu PhoASR wer_vs_script > 0"]
    L980 --> L730["730 mẫu PhoASR wer_vs_script == 0.00 (Đồng thuận kép Kịch bản = PhoASR)"]

    L250 --> W250["Neon (+1.0s pad) 250/250 + Carbon 5 mẫu -> 85/250 ca sửa thực -> +250 ai_verified_silver"]
    L730 --> SP30["Rút ngẫu nhiên 30 mẫu: Neon 30/30 MATCH + Con người 30/30 CONFIRMED (100%)"]
    SP30 --> P30["+30 human_verified=1"]
    SP30 --> P700["700 mẫu còn lại -> consensus_verified_silver (wer=0.00)"]

    P1 --> DONE["Hoàn tất 1,466/1,466 Silver: 95 human_verified=1 + 671 ai_verified_silver + 700 consensus_verified_silver"]
    W250 --> DONE
    P30 --> DONE
    P700 --> DONE
    DONE --> GOLD["Bước tiếp theo: Phase IV Chia Gold Train / Val / Test (Tách physical_speaker_id)"]
```
