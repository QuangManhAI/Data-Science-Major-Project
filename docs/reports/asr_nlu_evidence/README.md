# Bộ tư liệu ASR (STT) + NLU để viết báo cáo

- **Mục đích:** Gom vào một chỗ toàn bộ kết quả STT/NLU của **Mạnh** (`QuangManhAI`) và **Vương** (`zombieTDV`, tài khoản HF `TDV`), ghi rõ ai làm phần nào, số liệu nằm ở file nào và chỗ nào không so sánh trực tiếp được.
- **Tổng hợp ngày:** 2026-12-13, trên nhánh `antigravity` (`58681db`).
- **Nguồn:**
  - `antigravity` (phần của Mạnh).
  - `origin/feat/data` từ `b783a2e` tới `ab64df9` (Vương: dữ liệu, LoRA v1/v2, NLU v2).
  - `origin/feat/asr-v1-integration` `7560577` (Vương: báo cáo E2E).
  - Bản clone cũ `~/Project/Data-Science-Major-Project` (các file CSV và log không có trong git).
- **Đã có sẵn bản tiếng Anh dạng "defense dossier":** [`../03_ASR_AND_NLU.md`](../03_ASR_AND_NLU.md) (Vương viết ngày 2026-12-10). README này là bản chỉ mục số liệu kèm đường dẫn file gốc, dùng để kiểm tra lại từng con số khi viết.

---

[STATUS: ACTIVE]

## 0. Artifact công khai (Hugging Face, của Vương)

| Loại | ID | Ghi chú |
| :-- | :-- | :-- |
| Dataset ASR | [`TDV/robo-helper-hospital-vi-asr`](https://huggingface.co/datasets/TDV/robo-helper-hospital-vi-asr) | Tập Gold, chia 946 / 255 / 265, 23 người nói, tách người nói giữa các tập |
| Model ASR | [`TDV/PhoASR-whisper-small-hospital-vi`](https://huggingface.co/TDV/PhoASR-whisper-small-hospital-vi) | PhoASR-whisper-small đã merge LoRA. Đã tải về `~/Project/Data-Science-Major-Project/models_finetuned/PhoASR-whisper-small-hospital-vi/` (967 MB, ngày 2026-12-04) |
| Model NLU | [`TDV/PhoBERT-base-v2-hospital-nlu-vi`](https://huggingface.co/TDV/PhoBERT-base-v2-hospital-nlu-vi) | PhoBERT NLU v2, 20 intent, `conf_threshold = 0.35` |

Trọng số của Mạnh (Full-FT ASR, PhoBERT v1) chỉ có ở máy local, không đẩy lên HF. Thư mục `models_finetuned/*` trong repo chỉ còn config và tokenizer, không có `.safetensors`.

---

## 1. Ai làm gì (theo thứ tự thời gian)

| # | Giai đoạn | Người | Thời gian / commit | Nội dung chính | Thư mục trong bộ này |
| :-: | :-- | :-- | :-- | :-- | :-- |
| 1 | **G11–G14**: STT pilot + NLU luật | Mạnh | 2026-10-21, `ca9cb39` | PhoASR-whisper-small zero-shot trên 70 clip (1 người nói A), lưới 36 điều kiện nhiễu/khoảng cách (`audio_sim.py`), NLU luật G14 | `manh/g11_g14_stt_pilot/` |
| 2 | **G17–G23**: PhoBERT v1 + E2E | Mạnh | 2026-10-22, `bf148b1` (train lại ngày 2026-11-14, `2b50a0e`) | Fine-tune PhoBERT-base-v2 trên 20 intent (câu sinh từ mẫu), so với luật (McNemar), chạy batch đầu cuối 40 episode STT, NLU, policy, TTS | `manh/g17_g23_phobert_v1/` |
| 3 | **Phase 2**: EDA + Full-FT ASR | Mạnh | 2026-11-10/11, `7468a27`, `3c2892c`, `4deac51` | EDA 29 người nói (1.726 clip dùng được), chia tập tách cả người nói lẫn câu, fine-tune toàn bộ trọng số có augment nhiễu bệnh viện | `manh/phase2_fullft_asr/` |
| 3b | (liên quan) Eval epoch 1 | Huy (`notworLe`) | 2026-11-12, `c438c82` (`feat/fine-tuning`) | Đánh giá trên **toàn bộ 1.726 câu, gồm cả train**, nên không dùng làm số test | chỉ tham chiếu, không copy |
| 4 | **Phase 3A**: dữ liệu Medallion + LoRA v1 | Vương | 2026-12-01/02, `de99d6c` → `db54e85` | Bronze 1.553 → Silver 1.466 (gán lại nhãn bằng Gemini và người) → Gold 946/255/265. LoRA `r=32, α=64`, Optuna 6 trial, CV 4-fold | `vuong/docs/progress/audio_data_mining/`, `vuong/data/audio/` |
| 5 | **Phase 3B**: LoRA v2 chống nhiễu | Vương | 2026-12-03, `95ba171`, `4dd8909` | Huấn luyện 2 stage: babble + khoảng cách + đổi cao độ giọng trẻ em, đánh giá 4 điều kiện âm học | `vuong/.../08_*`, `vuong/feat_asr-v1-integration/` |
| 6 | **Phase 3C**: PhoBERT NLU v2 | Vương | 2026-12-04, `ab64df9`, `d442e7f` | 1.504 mẫu Hybrid, tách từ bằng `underthesea`, Optuna 10 trial, CV 5-fold. **Dùng PhoBERT v1 (G19) của Mạnh làm baseline** | `vuong/docs/progress/nlu_finetune/` |
| 6b | **Đo lại STT mới của Vương trên lưới pilot** | Mạnh (chạy bằng Antigravity CLI) | 2026-12-04 00:27–00:54 | STT cũ (PhoASR gốc) và STT mới (`TDV/PhoASR-whisper-small-hospital-vi`), mỗi cái ghép với PhoBERT của Mạnh (bản 14/11) và với luật G14, trên 1.440 mẫu (40 clip × 36 điều kiện) | `manh/stt_vuong_rebench/` (script, CSV và report đầy đủ, xem §2.8) |
| 7 | Tích hợp vào `antigravity` | Vương | 2026-12-09/10, `d04e61f`, `025b523` | NLU v2 là mặc định khi chạy `--nlu phobert`. **`voice/config.py` trên `antigravity` vẫn trỏ tới Full-FT của Mạnh** (`models_finetuned/phoasr_small_hospital_best`). Bản LoRA v2 mới chỉ được nối vào code trên `feat/asr-v1-integration` | — |

---

## 2. Số liệu chính

### 2.1 Mạnh: STT pilot G11–G14 (70 clip, chỉ người nói A)

Nguồn: [`manh/g11_g14_stt_pilot/stt_summary.md`](manh/g11_g14_stt_pilot/stt_summary.md) và file CSV chi tiết `stt_eval_20261021_224132.csv` (2.520 dòng).

- **WER tổng: 16,3 %** (KTC 95 % bootstrap [13,1; 20,5]). Chỉ tính trên 40 clip đã xác minh transcript, 1.440 dòng. CER 12,0 %.
- **Theo loại ồn:** sạch 5,4 % · white 13,4 % · babble 21,8 %.
- **Theo SNR:** 30 dB 5,9 % · 20 dB 7,5 % · 10 dB 18,7 % · 5 dB 38,4 %.
- **Theo khoảng cách:** 0,5 m 6,8 % · 1 m 8,8 % · 2 m 18,7 % · 3 m 30,8 %.
- **Intent (luật G14) qua STT:** sạch 99,6 % · babble 80,1 % · ở 3 m 71,9 %.

### 2.2 Mạnh: PhoBERT v1 (G19) và so sánh với luật (G23)

Nguồn: [`train_report.md`](manh/g17_g23_phobert_v1/train_report.md), [`nlu_compare.md`](manh/g17_g23_phobert_v1/nlu_compare.md) và [`e2e_summary.md`](manh/g17_g23_phobert_v1/e2e_summary.md).

**Cấu hình huấn luyện:**

| Mục | Giá trị |
| :-- | :-- |
| Mô hình gốc | `PhoBert-base-v2` |
| Intent | 20 |
| Train / val | 2.642 / 360 câu, sinh từ mẫu |
| Siêu tham số | lr 2e-5, batch 16, 10 epoch, seq 64, seed 42 |
| Thiết bị | MPS |

Macro-F1 trên val đạt 1,000 từ epoch 2, nhưng đây là câu sinh từ mẫu nên con số này không nói lên khả năng tổng quát. Ngưỡng tin cậy chọn được là 0,6.

**So sánh với luật G14:**

| Tập | Luật G14 Acc / F1 | PhoBERT v1 Acc / F1 | Ghi chú |
| :-- | :-- | :-- | :-- |
| `test_ref` (40 câu kịch bản) | 100 % / 1,000 | 92,5 % / 0,964 | Luật được viết từ chính các câu này |
| `test_stt` (1.440 câu qua STT) | **86,3 %** / 0,917 | 83,8 % / 0,880 | McNemar b=78, c=42, **p = 0,0014**, luật tốt hơn |

- **Recall `cap_cuu` trên `test_stt`:** luật 76,4 %, PhoBERT 77,8 %. Hai lỗi chung: "khoa cấp cứu" bị nhận thành "khoa cấp cũ", và ASR sinh ra câu vô nghĩa ở 5 dB.
- **E2E 40 episode** (STT, PhoBERT, policy, TTS):
  - Hoàn thành 38/40 (95 %), intent đúng 92,1 %, recall `cap_cuu` 100 % (3/3).
  - Độ trễ từ lúc người nói xong tới lúc robot bắt đầu nói: trung bình **1.212 ms**, p95 1.476 ms. STT chiếm 1.122 ms.

### 2.3 Mạnh: Phase 2, fine-tune toàn bộ PhoASR-whisper-small (ASR)

Nguồn: [`VOICE_DATASET_EDA.md`](manh/phase2_fullft_asr/VOICE_DATASET_EDA.md) và `manh/phase2_fullft_asr/*/summary.json` (kèm `predictions.csv`).

**Chia tập:**

| Tập | Số file | Thời lượng | Người nói | Ghi chú |
| :-- | --: | --: | --: | :-- |
| train | 924 | 64,6 phút | 20 | |
| val | 230 | | 3 | |
| **test** | **405** | 26,2 phút | 6 | Người nói mới; 64 câu vừa người mới vừa câu mới |
| test_newtext | 167 | | | Người đã thấy, câu mới; dùng để đo học thuộc câu |

**Cấu hình** (theo [`notebooks/finetune_asr_colab.ipynb`](../../../notebooks/finetune_asr_colab.ipynb)):

| Mục | Giá trị |
| :-- | :-- |
| Kiểu fine-tune | Toàn bộ trọng số, 241,7 M tham số |
| Tối ưu | lr 1e-5, batch hiệu dụng 16, tối đa 10 epoch, patience 3 theo WER `_r` của val |
| Augment | Ồn bệnh viện p = 0,85, SNR 0–20 dB, tốc độ, gain, lowpass, SpecAugment 0,05 |
| Trọng số loss | `_n` × 0,5 |

**Kết quả** (greedy, MPS, chuẩn hóa số thành chữ):

| Tập | Chỉ số | Base (zero-shot) | **Full-FT (Mạnh)** |
| :-- | :-- | --: | --: |
| test (405) | WER | 19,05 % | **9,44 %** |
| | CER | 12,90 % | 7,39 % |
| | Câu đúng hoàn toàn | 41,2 % | 68,9 % |
| | WER `_r` (đọc) | 13,33 % | **5,56 %** |
| | WER `_n` (nói tự nhiên) | 25,46 % | 13,78 % |
| | WER trung bình theo người nói | 17,89 % | 8,57 % |
| | WER câu giữ riêng (64 câu) | 21,46 % | 15,11 % |
| test_newtext (167) | WER | 18,73 % | **11,68 %** |
| | Câu đúng hoàn toàn | 39,5 % | 63,5 % |
| — | RTF (MPS) | 0,054 | 0,054 |

### 2.4 Vương: dữ liệu (Phase 3A)

Nguồn: `vuong/docs/progress/audio_data_mining/02_*`, `03_*` và `05_*`.

- **Bronze (1.553 bản ghi):** bỏ `F30_05` (rút lui, 70), bỏ trùng `Nu_C` (10), tách `giong_clone` (7), còn **Silver 1.466**.
- **Gán lại nhãn:** 486 mẫu nghi ngờ được gán lại bằng Gemini (thêm 1 s khoảng lặng cuối; flash rồi pro). Kiểm định mù 50 mẫu: 100 % khớp.
- **Gold:** 946 / 255 / 265, 23 người nói, tách người nói giữa các tập.

### 2.5 Vương: LoRA v1 (ASR) trên Gold

Nguồn: [`07_LORA_FINETUNE_RESULTS.md`](vuong/docs/progress/audio_data_mining/07_LORA_FINETUNE_RESULTS.md), `phoasr_lora_gold_val_test.json` và `phoasr_lora_cv_4fold_summary.json`.

| Tập | WER base → LoRA v1 | Câu đúng hoàn toàn |
| :-- | :-- | :-- |
| Gold Test (265, 5 người lạ) | 8,22 % → **1,96 %** | 61,1 % → 88,7 % |
| Gold Val (255) | 15,43 % → 5,23 % (Colab 4,93 %) | |
| CV 4-fold theo người nói (18 người) | **4,38 % ± 2,37 %** | 80,3 % |

Trẻ em 10 tuổi (`Phuong_Uyen_Nu_10`): 18,32 % → 12,57 %. Đây là nhóm yếu nhất.

### 2.6 Vương: LoRA v2 (ASR), 4 điều kiện âm học

Nguồn: [`ASR_NLU_V2_E2E_REPORT.md`](vuong/feat_asr-v1-integration/sim_vision/reports/ASR_NLU_V2_E2E_REPORT.md) và `e2e_stt_nlu_hospital_v{1,2}.json`. Đo trên Gold Test 265 mẫu, RTX 4060, FP16.

| Điều kiện | Base | LoRA v1 | **LoRA v2** | Câu đúng hoàn toàn (v2) | Độ trễ (v2) |
| :-- | --: | --: | --: | --: | --: |
| `clean_1m` | 8,81 % | 1,96 % | **1,87 %** | 90,94 % | 532 ms |
| `babble_20dB_1m` | 11,05 % | 3,47 % | **2,28 %** | 90,19 % | 433 ms |
| `babble_10dB_2m` | 40,78 % | 33,70 % | **11,05 %** (Colab 10,68 %) | 71,32 % | 663 ms |
| `babble_5dB_3m` | 98,58 % | 125,25 % | **86,85 %** | 14,72 % | 949 ms |

### 2.7 Vương: PhoBERT NLU v2, so với baseline (trong đó có PhoBERT v1 của Mạnh)

Nguồn: [`02_PHOBERT_NLU_V2_RESULTS.md`](vuong/docs/progress/nlu_finetune/02_PHOBERT_NLU_V2_RESULTS.md), `nlu_baselines_gold_v2_asr.json` và `phobert_nlu_v2_results_and_cv.json`. Đo trên Gold Test 265 mẫu; đầu vào là transcript từ LoRA v2. Mỗi ô ghi Acc / F1.

| Đầu vào | Luật G14 (Mạnh) | **PhoBERT v1 G19 (Mạnh)** | TF-IDF + LogReg | **PhoBERT NLU v2 (Vương)** |
| :-- | :-- | :-- | :-- | :-- |
| `gt_clean` | 93,58 / 96,48 | 94,34 / 95,82 | 96,98 / 98,93 | **99,25 / 99,35** |
| ASR `clean_1m` | 93,21 / 96,45 | 94,72 / 95,61 | 96,60 / 98,34 | **98,87 / 98,91** |
| ASR `babble_20dB_1m` | 92,83 / 95,89 | 93,96 / 95,81 | 96,23 / 97,46 | **98,49 / 98,42** |
| ASR `babble_10dB_2m` | 85,66 / 90,47 | 89,06 / 89,85 | 92,83 / 95,19 | **93,21 / 93,24** |
| ASR `babble_5dB_3m` | 34,34 / 32,79 | 34,34 / 32,67 | 35,47 / 37,91 | 36,23 / 35,53 |

- **CV 5-fold theo người nói (18 người, 1.201 mẫu):** sạch 99,33 % ± 0,51 · babble 10 dB / 2 m 94,03 % ± 2,57.
- **Policy E2E** (LoRA v2, NLU v2, `policy.decide`), so cặp `(action, target)` với nhãn vàng:

  | Đầu vào | Đúng | Độ trễ |
  | :-- | --: | --: |
  | Text | 100 % | — |
  | `clean_1m` | 99,62 % | 563 ms |
  | `babble_20dB_1m` | 99,62 % | 455 ms |
  | `babble_10dB_2m` | 93,21 % | 672 ms |

  Độ trễ NLU chỉ 9–31 ms. Tổng E2E 455–672 ms, so với **1.212 ms** ở batch G23 của Mạnh. Lưu ý phần cứng và cách đo khác nhau (MPS so với RTX 4060), xem §3.

### 2.8 Mạnh: đo lại STT mới của Vương trên lưới pilot, ghép với NLU của Mạnh (chạy ngày 2026-12-04)

**Nguồn: đã tìm lại đủ.** Lần chạy này được thực hiện bằng **Antigravity CLI (Gemini)**, hội thoại `18b3ec73-…`. File gốc nằm ở `~/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/`, và đã được chép sang `manh/stt_vuong_rebench/`:

| File | Nội dung |
| :-- | :-- |
| [`report.md`](manh/stt_vuong_rebench/report.md) | Báo cáo đầy đủ do script sinh ra: tổng hợp, theo SNR, theo khoảng cách, theo loại ồn, F1 từng lớp, phân tích lỗi |
| [`compare_full.csv`](manh/stt_vuong_rebench/compare_full.csv) | 1.440 dòng: câu gốc, kết quả STT cũ và mới, WER/CER, dự đoán của PhoBERT và luật cho từng mẫu |
| [`new_stt_hyps.csv`](manh/stt_vuong_rebench/new_stt_hyps.csv) | Kết quả nhận dạng của STT mới |
| [`eval_stt_bert_compare.py`](manh/stt_vuong_rebench/eval_stt_bert_compare.py) | Script đã chạy, bằng `.venv` của clone cũ trên MPS |
| `rebench_screenshot.png` | Ảnh chụp terminal, khớp từng số với `report.md` |

Cùng hội thoại đó còn sinh ra báo cáo fine-tune PhoBERT kèm 4 biểu đồ (đường loss, thành phần dữ liệu, tiến hóa pipeline theo SNR, F1 từng lớp). Bản sao nằm ở [`manh/g17_g23_phobert_v1/antigravity_report_20261204/`](manh/g17_g23_phobert_v1/antigravity_report_20261204/phobert_finetune_report.md). Đây là bản do AI viết, nên đối chiếu số với `train_report.md` trước khi trích.

**Cách đo:**

| Mục | Giá trị |
| :-- | :-- |
| Dữ liệu | `data/nlu/test_stt.csv`: 40 clip `ref_verified` của người nói A × 36 điều kiện (khoảng cách 0,5/1/2/3 m × SNR sạch/30/20/10/5 dB × ồn none/white/babble) = 1.440 mẫu |
| STT cũ | Kết quả có sẵn từ lần chạy ngày 21/10 (`stt_eval_20261021_224132.csv`, PhoASR gốc) |
| STT mới | `TDV/PhoASR-whisper-small-hospital-vi` (LoRA v2 merged), chạy lại trên **đúng âm thanh đó**: `audio_sim.render` với cùng `condition_seed(0, clip, condition)`, greedy, MPS. Hai STT nghe cùng một tín hiệu, nên đây là phép so sánh cặp hợp lệ |
| NLU | PhoBERT `models_finetuned/phobert-intent` (bản 14/11, ngưỡng 0,6), chạy qua `Nlu("phobert", …, segment)`, tức có tách từ VnCoreNLP như lúc train; và luật G14 |
| Kiểm định | WER/CER tính bằng `voice.eval_stt.score`; F1 có KTC bootstrap; McNemar từ `nlu.eval_nlu` |

**Tổng hợp trên 1.440 mẫu:**

| Pipeline | STT WER | STT CER | NLU Acc | Macro-F1 [KTC 95 %] | Recall `cap_cuu` (n = 72) | Tỉ lệ clarify |
| :-- | --: | --: | --: | :-- | --: | --: |
| STT cũ + PhoBERT | 16,3 % | 12,0 % | 88,6 % | 0,906 [0,890; 0,921] | 79,2 % | 2,5 % |
| **STT mới + PhoBERT** | **7,1 %** | **6,0 %** | **97,4 %** | **0,977 [0,968; 0,985]** | **97,2 %** | 0,2 % |
| STT cũ + luật | 16,3 % | 12,0 % | 86,3 % | 0,917 [0,902; 0,929] | 76,4 % | 12,1 % |
| STT mới + luật | 7,1 % | 6,0 % | 96,8 % | 0,972 [0,962; 0,980] | 97,2 % | 0,8 % |

- **McNemar** (STT cũ + PhoBERT so với STT mới + PhoBERT): STT mới sửa đúng 135 câu, chỉ làm hỏng 8 câu, **p = 5,85e-26**.
- **PhoBERT bản 14/11 trên `test_ref.csv`** (95 câu sạch, không qua STT): 98,9 % Acc, 0,994 Macro-F1. Bản 22/10 trong `nlu_compare.md` đạt 92,5 %, nhưng bản đó chấm trên 40 câu nên không cùng tập.

**Theo điều kiện** (mũi tên: STT cũ → STT mới; Acc, F1 và recall đều đo với PhoBERT):

| Điều kiện | WER | Acc | F1 | Recall `cap_cuu` |
| :-- | :-- | :-- | :-- | :-- |
| Sạch | 5,4 → 3,4 % | 100 → 100 % | 1,000 → 1,000 | 100 → 100 % |
| 30 dB | 5,9 → 3,3 % | 98,4 → 100 % | 0,988 → 1,000 | 75,0 → 100 % |
| 20 dB | 7,5 → 3,4 % | 96,6 → 100 % | 0,975 → 1,000 | 81,2 → 100 % |
| 10 dB | 18,7 → 5,0 % | 84,4 → 98,1 % | 0,864 → 0,979 | 81,2 → 100 % |
| 5 dB | 38,4 → 18,7 % | 69,4 → 90,3 % | 0,741 → 0,917 | 68,8 → 87,5 % |
| 2 m | 18,7 → 6,8 % | 86,1 → 98,1 % | 0,887 → 0,981 | 66,7 → 94,4 % (gộp 2 m và 3 m) |
| 3 m | 30,8 → 15,0 % | 75,6 → 92,5 % | 0,781 → 0,934 | (như trên) |

**Theo loại ồn:**

| Loại ồn | n | WER cũ → mới | Acc PhoBERT cũ → mới |
| :-- | --: | :-- | :-- |
| none | 160 | 5,4 → 3,4 % | 100 → 100 % |
| white | 640 | 13,4 → 4,0 % | 89,4 → 99,1 % |
| babble | 640 | 21,8 → 11,2 % | 85,0 → 95,2 % |

- **McNemar theo SNR:** 20 dB 0/11 (p = 9,8e-4) · 10 dB 3/47 (p = 1,2e-9) · 5 dB 5/72 (p = 5,4e-14).
- **Lỗi còn lại khi dùng STT mới:** 29 câu sai ở cả hai STT. Câu sai nhiều nhất là `A_07_r` "phòng 205": STT ra "hai trăm linh năm đi đường **nặng**", PhoBERT đoán `hoi_khoa`, sai 4/36 điều kiện.
- **Lớp cải thiện nhiều nhất (F1):** `ho_tro_di_chuyen` +0,145, `thanh_toan` +0,139, `cap_cuu` +0,135 (0,844 → 0,979).

Kết luận của benchmark: điểm nghẽn nằm ở STT cũ, không nằm ở PhoBERT. Khi dùng STT mới, PhoBERT của Mạnh vượt luật về Acc (97,4 % so với 96,8 %), đảo ngược kết quả G23 trước đó (83,8 % so với 86,3 %).

**Mức độ sạch của phép đo này:**

- **Bản ghi khác với tập Gold.** Đã so 3 cặp clip (`A_01_r`, `A_05_r`, `A_12_r` của pilot với `LH_A__A_xx_r`): độ dài khác nhau (ví dụ 4,63 s so với 4,81 s) và độ tương quan đường bao âm lượng chỉ 0,48–0,67. Vậy clip pilot **không phải** cùng file với bản ghi `Le_Ha_Nam_20_A` (người này lại nằm trong tập **test** của Vương). Chưa xác định được người nói A có phải là một người đã đóng góp giọng cho tập train của Vương hay không. Cần hỏi nhóm.
- **Câu thì đã gặp khi train.** Mọi người nói đều đọc cùng một kịch bản, nên toàn bộ câu trong lưới pilot đều có trong train của Vương (`Le_Ha_Nam_18_A2`, `Le_Ha_Nam_20_A3`… đều đọc chúng). STT mới vì vậy được lợi thế "câu quen", giống vấn đề đã ghi ở `VOICE_DATASET_EDA.md` §9. Báo cáo nên gọi kết quả này là "người nói và bản ghi mới, câu đã gặp".
- **Chỉ có 1 người nói** (A, nam, 20 tuổi). Nhiễu được mô phỏng bằng `audio_sim.py`, không phải thu thật.
- **Trùng tên "v2":** "PhoBERT v2 (14/11)" trong ảnh là PhoBERT của Mạnh được train lại, **khác với "PhoBERT NLU v2" của Vương** (`TDV/PhoBERT-base-v2-hospital-nlu-vi`, train ngày 04/12). Trong báo cáo nên đặt tên rõ, ví dụ "PhoBERT-G19 (Mạnh, 14/11)" và "PhoBERT NLU v2 (Vương, 04/12)". Ở §2.2 và §2.7, "PhoBERT v1 / G19" chính là model này.

### 2.9 Đối chiếu §2.8 (Mạnh đo lại) với số của Vương (§2.6–2.7)

**Model được đo là cùng một model.** Bản Mạnh tải từ HF ngày 04/12 có README ghi rõ "Merged LoRA v2". Vậy §2.8 đo đúng LoRA v2 mà Vương báo cáo.

**ASR.** Mỗi ô ghi WER base → LoRA v2. Hai cột không cùng điều kiện, chỉ đặt cạnh nhau để so xu hướng.

| Mức | Mạnh, lưới pilot (giá trị gộp) | Vương, Gold Test (một điều kiện cụ thể) |
| :-- | :-- | :-- |
| Sạch | 5,4 → 3,4 % | `clean_1m` 8,81 → 1,87 % |
| Nhẹ | 20 dB: 7,5 → 3,4 % | `babble_20dB_1m` 11,05 → 2,28 % |
| Vừa | 10 dB: 18,7 → 5,0 %; 2 m: 18,7 → 6,8 % | `babble_10dB_2m` 40,78 → 11,05 % |
| Nặng | 5 dB: 38,4 → 18,7 %; 3 m: 30,8 → 15,0 % | `babble_5dB_3m` 98,58 → 86,85 % |

- **Hướng kết quả khớp nhau.** LoRA v2 giảm WER ở mọi mức. Trên tổng, WER giảm tương đối 56 % ở lưới của Mạnh (16,3 → 7,1 %) và 73–79 % ở các mức sạch và vừa của Vương.
- **Giá trị tuyệt đối thì khác.**
  - Mỗi dòng của Mạnh là trung bình gộp: dòng "5 dB" trải qua cả 4 khoảng cách 0,5–3 m và gồm cả white noise (dễ hơn babble).
  - Mỗi ô của Vương là một điều kiện cụ thể, ở góc khó nhất là babble + xa.
  - Vương ghi SNR hiệu dụng sau suy hao theo khoảng cách: +3,98 dB ở 10 dB / 2 m và −4,54 dB ở 5 dB / 3 m.
  - Vì vậy không được viết "Mạnh đo 5 dB còn 18,7 %, Vương đo 86,85 %, hai số mâu thuẫn".
- **Lưới của Mạnh dễ hơn ở mức nặng còn vì câu là câu kịch bản đọc rõ** (`_r`). Gold của Vương có cả câu nói tự nhiên (`_n`) và nhãn gán lại theo đúng lời nói.

**NLU (PhoBERT G19 của Mạnh với STT LoRA v2).** Mỗi ô ghi Acc của G19 / Acc của luật G14.

| Điều kiện | Mạnh đo (lưới pilot) | Vương đo (Gold Test) |
| :-- | :-- | :-- |
| Tổng / ASR sạch | 97,4 % / 96,8 % | `clean_1m` 94,72 % / 93,21 % |
| Ồn vừa | 10 dB: 98,1 % (không có số của luật) | `babble_10dB_2m` 89,06 % / 85,66 % |

- **Thứ hạng khớp:** ở cả hai phép đo, G19 đều hơn luật G14 khi dùng STT mới.
- **Số của Vương cho G19 thấp hơn, có hai lý do:**
  1. **Vương chạy G19 không tách từ.** File `nlu_baselines_gold_v2_asr.json` ghi rõ: *"G19 PhoBERT evaluated on normalized unsegmented text"*, vì máy Windows không có Java/VnCoreNLP. Nhưng G19 được train trên `text_seg`, tức câu đã tách từ bằng VnCoreNLP (`train_phobert.py:125`). Như vậy G19 bị chấm trong điều kiện **lệch so với lúc train**, và số 89,06 % / 94,72 % có thể thấp hơn năng lực thật. Khi viết báo cáo nên nêu rõ điểm này. Muốn công bằng thì chạy lại G19 với `segment.py` (`underthesea`, giống NLU v2).
  2. Gold có câu nói tự nhiên của 23 người. G19 chỉ học câu sinh từ mẫu của kịch bản.
- **NLU v2 của Vương vẫn là model tốt nhất trên Gold** (98,87 % ở `clean_1m`, 93,21 % ở 10 dB / 2 m). Tuy vậy, khoảng cách tới G19 (+4,15 pp ở 10 dB / 2 m) đã bao gồm cả thiệt thòi do không tách từ ở trên.

---

## 3. Cảnh báo khi viết báo cáo (đọc trước khi đặt hai bảng cạnh nhau)

1. **Hai bộ test khác nhau, không so trực tiếp con số.**
   - Phase 2 của Mạnh dùng test 405 clip, 6 người nói, nhãn là câu kịch bản (`_n` có nhãn gần đúng).
   - Gold của Vương dùng test 265 clip, 5 người nói, nhãn được gán lại theo đúng lời nói.
   - Cùng một mô hình gốc PhoASR-whisper-small mà cho **19,05 %** trên test của Mạnh và **8,22 %** trên Gold. Phần chênh này đến từ việc sửa nhãn và chọn người nói, không phải từ mô hình. Không được viết "LoRA 1,96 % tốt hơn Full-FT 9,44 %" như một phép so sánh cùng điều kiện.
2. **Người nói trùng chéo giữa hai cách chia tập.** Bảng dưới ánh xạ tên người nói giữa hai bộ dữ liệu (`LH_` ↔ `Le_Ha_…`, `PU_` ↔ `Phuong_Uyen_…`, `X_F30` ↔ `Khac_Nu_30_F30`, `HT_` ↔ `Hoang_Tuan_…`).

   | Người nói | Vai trò ở split Mạnh | Vai trò ở split Vương |
   | :-- | :-- | :-- |
   | LH_A3, LH_B2 | **test** | **train** |
   | LH_M30, LH_F30_01, PU_M10 | **test** | val (dùng để chọn checkpoint) |
   | APP_1603b1 | **test** | không có trong Gold |
   | LH_A, LH_B7 | val | **test** |
   | LH_F30_04, PU_F10 | **train** | **test** |
   | LH_F50 (62 tuổi) | không có (thu sau) | **test** |

   Hệ quả:
   - Đem model của Vương chấm trên test của Mạnh, hoặc ngược lại, đều có rò rỉ người nói.
   - So sánh công bằng chỉ được làm trên nhóm người nói **không nằm trong train của cả hai model**: APP_1603b1, LH_M30, LH_F30_01, PU_M10, LH_A, LH_B7, LH_F50. Phải tính riêng WER cho nhóm này.
3. **Phần cứng khác nhau:** Mạnh dùng MPS (Mac), Vương dùng RTX 4060 FP16. Chỉ so độ trễ khi đo trên cùng một máy.
4. **PhoBERT v1 đạt val F1 = 1,000 là trên câu sinh từ mẫu.** Bằng chứng về khả năng tổng quát của PhoBERT v1 là bảng `test_stt` của Mạnh (83,8 %) và kết quả Vương đo lại trên Gold (89,06 % ở 10 dB / 2 m).
5. **WER trên 100 %** (LoRA v1 ở `babble_5dB_3m`, 125 %) là do mô hình chèn thêm từ (ảo giác tới giới hạn `max_new_tokens = 64`). Cần giải thích điều này trong báo cáo.
6. **Colab và local lệch nhau một chút:** LoRA v2 `babble_10dB_2m` cho 10,68 % (Colab) và 11,05 % (RTX 4060). Chọn một số và ghi rõ nguồn.
7. **Model ASR mặc định trên `antigravity` vẫn là Full-FT của Mạnh.** LoRA v2 chỉ được nối vào code trên `feat/asr-v1-integration`. Báo cáo nên ghi đúng trạng thái tích hợp này.

---

## 4. Còn thiếu

- **Benchmark lại STT của Vương (§2.8) đã tìm lại đủ:** script, CSV từng mẫu và report trong log Antigravity ngày 2026-12-04.
- **Tùy chọn: đo model Vương trên test Phase 2** (`scripts/asr/eval_asr_testset.py`, 405 clip, 6 người nói), tách theo nhóm người nói ở §3.2.
  - Hiện `sim_vision/python/.venv` của clone cũ là symlink trỏ vòng.
  - Lần chạy ngày 4/12 dùng venv này. Có thể còn một venv tại `.claude/worktrees/antigravity/sim_vision/python/.venv`.
- Model card HF của Vương chưa được đối chiếu online. Số liệu ở đây lấy từ tài liệu trong repo.

---

## 5. Cấu trúc thư mục

```
asr_nlu_evidence/
├── README.md                          ← file này
├── manh/
│   ├── g11_g14_stt_pilot/             stt_summary.md, stt_eval CSV (2520 dòng), wer_vs_snr/distance.png, asr_summary.json
│   ├── g17_g23_phobert_v1/            train_report.md (+ bản 20261022), nlu_compare.md/.csv, e2e_summary.md,
│   │                                  dialogue_summary.md, robot_responses.md, train_phobert.log, label_map/threshold
│   └── phase2_fullft_asr/             VOICE_DATASET_EDA.md, voice_eda_figures/, {baseline,ft_best}_test{,_newtext}/
└── vuong/
    ├── docs/experiments/PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md
    ├── docs/progress/audio_data_mining/   00–08 *.md + figures/ (EDA, DSP, Gold split, LoRA v1, LoRA v2)
    ├── docs/progress/nlu_finetune/        01 baselines, 02 NLU v2 + figures/
    ├── data/audio/artifacts/evaluation/   JSON kết quả: baseline, LoRA v1, CV 4-fold, LoRA v2 4 điều kiện, NLU v2 + CV
    ├── data/audio/gold/splits/            metadata.csv train/val/test (để kiểm tra người nói)
    └── feat_asr-v1-integration/sim_vision/reports/   ASR_NLU_V2_E2E_REPORT.md + 3 JSON E2E + 4 hình
```

Các link tương đối bên trong tài liệu của Vương trỏ tới vị trí gốc trên nhánh `feat/data`. Trong bộ này, link tới hình vẫn đúng; link tới notebook và script thì không.
