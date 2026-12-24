# Domain Defense Report 03 — Vietnamese Speech Recognition (ASR) & Natural Language Understanding (NLU)

- **Motivation/Background**: In a noisy Vietnamese hospital lobby, patients interact with **Robo-helper-in-Hospital** via spontaneous speech across varying distances (`0.5–3.0 m`), crowd babble, accents, and pediatric voices, requiring acoustic-robust Automatic Speech Recognition (ASR) coupled with intent classification, slot grounding, and safety-first dialogue policy.
- **Purpose**: Provide a complete, supervisor-ready technical defense dossier covering the **Vietnamese ASR (`PhoASR-whisper-small` Full-FT & LoRA v1/v2)** and **Hospital NLU (`G14 Rule`, `G19 PhoBERT v1`, `PhoBERT NLU v2` + `emergency_rule` + `policy.py`)** subsystems from initial 70-clip piloting through Phase-3 Gold Medallion adaptation and unified end-to-end evaluation.
- **Overview Pipeline**: Synthesizes active runtime code on `antigravity` ([`stt_server.py`](../../../sim_vision/python/voice/stt_server.py), [`audio_sim.py`](../../../sim_vision/python/voice/audio_sim.py), [`transcriber.py`](../../../sim_vision/python/voice/transcriber.py), [`nlu.py`](../../../sim_vision/python/nlu/nlu.py), [`phobert_intent.py`](../../../sim_vision/python/nlu/phobert_intent.py), [`segment.py`](../../../sim_vision/python/nlu/segment.py), [`slots.py`](../../../sim_vision/python/nlu/slots.py), [`policy.py`](../../../sim_vision/python/nlu/policy.py)), EDA & training pipelines ([`VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md), [`train_asr_finetune.py`](../../../scripts/asr/train_asr_finetune.py), [`train_phobert.py`](../../../sim_vision/python/nlu/train_phobert.py)), local model cards ([`PhoASR-whisper-small-hospital-merged`](../../../models/PhoASR-whisper-small-hospital-merged/README.md), [`PhoBERT-base-v2-hospital-nlu`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md)), and benchmark summaries ([`experiments/results/`](../../../experiments/results/README.md), [`sim_vision/reports/`](../../../sim_vision/reports/nlu_compare.md)).
- **Detailed Plan**: §1 Executive Summary & System Role (with Branch Provenance); §2 Chronological Evolution; §3 Model Selection Rationale (Chosen vs. Rejected); §4 Data, Training & Runtime Inference Pipeline; §5 Quantitative Results; §6 Key Bugs & Findings; §7 Supervisor Q&A; §8 Limitations & Improvement Roadmap; §9 Complete Source Index.
- **References**: [`README.md`](../README.md), [`../VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md), [`../../models/PhoASR-whisper-small-hospital-merged/README.md`](../../../models/PhoASR-whisper-small-hospital-merged/README.md), [`../../models/PhoBERT-base-v2-hospital-nlu/README.md`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md), [`../../sim_vision/reports/stt_summary.md`](../../../sim_vision/reports/stt_summary.md), [`../../sim_vision/reports/nlu_compare.md`](../../../sim_vision/reports/nlu_compare.md), [`../shared/AUDIT_FULL_CODEBASE.md`](../../shared/AUDIT_FULL_CODEBASE.md).
- **Created**: 2026-12-10T20:35:00+07:00
- **Last Updated**: 2026-12-10T20:35:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Role](#1-executive-summary--system-role)
- [2. Chronological Evolution](#2-chronological-evolution)
- [3. Model Selection Rationale (Chosen vs. Rejected)](#3-model-selection-rationale-chosen-vs-rejected)
- [4. Data, Training & Runtime Inference Pipeline](#4-data-training--runtime-inference-pipeline)
- [5. Quantitative Results](#5-quantitative-results)
- [6. Key Bugs & Findings](#6-key-bugs--findings)
- [7. Supervisor Q&A (Defense Preparation)](#7-supervisor-qa-defense-preparation)
- [8. Limitations & Improvement Roadmap](#8-limitations--improvement-roadmap)
- [9. Complete Source Index](#9-complete-source-index)

---

## 1. Executive Summary & System Role

The ASR & NLU subsystem serves as the auditory comprehension and clinical dialogue routing engine of **Robo-helper-in-Hospital**, operating over a single localhost WebSocket microservice (`ws://127.0.0.1:8766`, [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py), `QUEUE_MAX = 4`):

1. **Noise-Hardened Vietnamese Hospital ASR (`PhoASR-whisper-small`):** Adapted from [`Qualcomm-AI-Research/PhoASR-whisper-small`](../../../models/PhoASR-whisper-small/README.md) (`244M` params) across three progressive data/training phases — culminating in **Phase-3 LoRA v2** (`r=32, lora_alpha=64`, 2-stage dynamic babble + distance + pitch augmentation). On the speaker-disjoint Gold Test (`N = 265`, 5 unseen speakers), LoRA v2 cuts WER from **`8.81% → 1.87%`** (`90.94%` Exact Match) at `clean_1m`, **`11.05% → 2.28%`** at `babble_20dB_1m`, and **`40.78% → 11.05%`** *(Colab `10.68%`)* at challenging `babble_10dB_2m` (`+3.98 dB` effective SNR) vs `33.70%` for clean-only LoRA v1.
2. **Safety-First Hybrid Hospital NLU (`emergency_rule` + `PhoBERT NLU v2`):** Classifies **20 hospital intents** (`19` clinical/navigation intents + `unknown`) via normalized text (`text_norm.normalize`), a deterministic **emergency hard-override (`cap_cuu`)** executed *before* neural inference, pure-Python `underthesea` word segmentation ([`segment.py`](../../../sim_vision/python/nlu/segment.py)), [`PhoBERT-base-v2-hospital-nlu`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md) (`conf_threshold = 0.35`), and map-grounded slot extraction ([`slots.py`](../../../sim_vision/python/nlu/slots.py) against [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json)). On `N = 265` Gold Test, PhoBERT NLU v2 achieves **`99.25%` Acc / `99.35%` F1** on ground truth and **`93.21%` Acc / `93.24%` F1** under `babble_10dB_2m` ASR noise (`5-Fold` unseen-speaker CV: **`99.33% ± 0.51%`** clean, **`94.03% ± 2.57%`** babble `10 dB / 2 m`).
3. **Closed-Loop Dialogue Policy (`policy.py`):** Maps `(intent, conf, slots)` + per-connection state `(clarify_count, last_response)` into `8` deterministic robot actions (`emergency`, `guide`, `answer`, `adjust`, `refuse`, `repeat`, `clarify`, `call_staff`), achieving **`100.00%`** `(action, target)` policy accuracy on `gt_clean` (`30.49 ms`), **`99.62%`** at `clean_1m` (`562.80 ms`) and `babble_20dB_1m` (`454.55 ms`), and **`93.21%`** at `babble_10dB_2m` (`672.17 ms`) on RTX 4060.

> [!IMPORTANT]
> **Branch Provenance Callout (`antigravity` vs. `feat/asr-v1-integration` & `feat/data`):**
> - **Current `antigravity` (`HEAD = f001a1b`):** Already wires **PhoBERT NLU v2** via commit `d04e61f` ([`sim_vision/python/nlu/config.py`](../../../sim_vision/python/nlu/config.py), [`phobert_intent.py`](../../../sim_vision/python/nlu/phobert_intent.py), [`segment.py`](../../../sim_vision/python/nlu/segment.py) using `underthesea` + CUDA + [`models/PhoBERT-base-v2-hospital-nlu/`](../../../models/PhoBERT-base-v2-hospital-nlu/model.safetensors), `540,078,752` B). On the ASR side, `antigravity` still points [`sim_vision/python/voice/config.py`](../../../sim_vision/python/voice/config.py) to legacy Phase-2 Full-FT weights ([`models_finetuned/phoasr_small_hospital_best/`](../../../models_finetuned/phoasr_small_hospital_best/config.json)) and defaults [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py) / [`run_simulation.py`](../../../run_simulation.py) to `--nlu rule` unless `--nlu phobert` is passed.
> - **Local Merged & Adapter Weights Present on Disk:** Both the standalone merged LoRA v2 weights ([`models/PhoASR-whisper-small-hospital-merged/model.safetensors`](../../../models/PhoASR-whisper-small-hospital-merged/model.safetensors), `966,995,080` B) and PEFT adapters ([`PhoASR-whisper-small-hospital-lora`](../../../models/PhoASR-whisper-small-hospital-lora/adapter_model.safetensors) & [`PhoASR-whisper-small-hospital-lora-v2`](../../../models/PhoASR-whisper-small-hospital-lora-v2/adapter_model.safetensors), `28,352,456` B each) already reside locally on disk.
> - **Unmerged Feature-Branch Assets:** The FP16 merged LoRA v2 runtime wiring in `voice/{config.py,transcriber.py}`, unified E2E benchmark report (`ASR_NLU_V2_E2E_REPORT.md`), progress logs (`docs/progress/audio_data_mining/...`, `docs/progress/nlu_finetune/...`), and 28/4 evaluation charts (`sim_vision/reports/figures/asr_nlu_v2_e2e/...`) reside on `feat/asr-v1-integration` (`7560577`) / `feat/data` (`ab64df9`) and are referenced as branch-qualified citations rather than local relative links.

---

## 2. Chronological Evolution

| Phase / Milestone | Date / Branch Provenance | Core Components & Dataset | Key Technical Leap | Status |
| :--- | :--- | :--- | :--- | :--- |
| **G11–G14: Pilot 70-Clip Base + Rule NLU** | `2026-10-21–22` (`antigravity`) | `PhoASR-whisper-small` zero-shot + [`voice/intent.py`](../../../sim_vision/python/voice/intent.py) + [`audio_sim.py`](../../../sim_vision/python/voice/audio_sim.py) | 70 clips (Speaker A, `40` ref-verified); 36-condition noise/distance grid (`16.3%` WER); deterministic keyword/slot rule engine (`G14`). | Baseline / Fallback |
| **G17–G23: NLU v1 (`PhoBERT`) & 40-Ep Batch** | `2026-10-22`, `2026-11-14` (`antigravity`) | [`build_dataset.py`](../../../sim_vision/python/nlu/build_dataset.py) (`2,643/360`), [`models_finetuned/phobert-intent/`](../../../models_finetuned/phobert-intent/train_report.md), `VnCoreNLP` | Trained 20-intent PhoBERT v1 (`100%` synthetic val F1, `conf=0.6`), McNemar test vs Rule (`test_stt`: `83.8%` vs `86.3%`), 40-ep E2E batch (`95%` completion, `1,212 ms`). | Superseded by NLU v2 |
| **Phase 2: 29-Speaker EDA & Full-FT ASR** | `2026-11-10` (`antigravity`) | [`VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md) (`1,726` usable clips), [`train_asr_finetune.py`](../../../scripts/asr/train_asr_finetune.py) | Full-weight fine-tuning ([`phoasr_small_hospital_best`](../../../models_finetuned/phoasr_small_hospital_best/config.json)) with multi-layer hospital noise aug (`n-weight=0.5`); cut test WER `19.05% → 9.44%`. | Active `voice/config.py` default |
| **Phase 3A: Gold Medallion & LoRA v1** | `feat/data` (`ab64df9`) / local [`lora`](../../../models/PhoASR-whisper-small-hospital-lora/adapter_model.safetensors) | `1,553` Bronze → `1,466` Silver → `946/255/265` Gold (`23` speakers) | 5-step DSP normalization + Gemini/human verbatim relabeling; Optuna 6-trial LoRA (`r=32, α=64`); clean test WER `8.22% → 1.96%` (`4-Fold CV 4.38%`). | Superseded by LoRA v2 |
| **Phase 3B: Noise-Hardened LoRA v2 & Merged** | `feat/asr-v1-integration` (`7560577`) / local [`merged`](../../../models/PhoASR-whisper-small-hospital-merged/README.md) | 2-stage dynamic babble+distance+pitch aug + `FP32` PEFT merge | Cut `babble_10dB_2m` WER **`33.70% → 11.05%`** *(Colab `10.68%`)* & `babble_5dB_3m` **`125.25% → 86.85%`** while holding `clean_1m` at **`1.87%`**. | **Weights on disk**; wiring on `feat/asr-v1-integration` |
| **Phase 3C: PhoBERT NLU v2 (`underthesea`)** | `d04e61f` / `025b523` (`antigravity`) | `1,504` Hybrid train + Optuna 10 trials → [`PhoBERT-base-v2-hospital-nlu`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md) | Switched segmentation to pure-Python `underthesea` (zero Java), calibrated `conf_threshold = 0.35`, lifted `babble_10dB_2m` intent Acc to **`93.21%`** (`5-Fold CV 94.03%`). | **Active NLU default** (`--nlu phobert`) |

---

## 3. Model Selection Rationale (Chosen vs. Rejected)

| Role | Chosen Model | Key Specs | Rejected / Alt Models & Exact Rationale |
| :--- | :--- | :--- | :--- |
| **Base ASR Backbone** | **`Qualcomm-AI-Research/PhoASR-whisper-small`** | `244M` params, `967 MB` (`966,995,080` B `safetensors`), `16 kHz` mono log-mel, `language="vi", task="transcribe"` | **`vinai/PhoWhisper-small` (Rejected):** Controlled zero-shot comparison on Phase-3 Gold splits showed `PhoASR-whisper-small` outperformed `PhoWhisper-small` by **`-6.56 pp`** on Val (`15.43%` vs `21.99%` WER) and **`-4.98 pp`** on Test (`8.22%` vs `13.20%` WER). |
| **ASR Adaptation** | **LoRA v2 (`r=32, α=64`) Merged `FP32` → `FP16`** | `28.35 MB` adapter (`q/k/v/out_proj`), `lora_dropout=0.1087`, merged standalone `967 MB` (zero PEFT runtime overhead) | **Full Fine-Tuning (`phoasr_small_hospital_best`):** High parameter drift risk on small `1.44–1.96 h` corpora and worse clean/noisy accuracy (`9.44%` Phase-2 test WER). **Clean-only LoRA v1:** Overfit to quiet speech — hallucinated catastrophically at `babble_5dB_3m` (`125.25%` WER vs `98.58%` Base) and `babble_10dB_2m` (`33.70%`). |
| **NLU Classifier** | **Hybrid `emergency_rule` + `PhoBERT-base-v2-hospital-nlu`** | `135M` params (`540,078,752` B `safetensors`), `MAX_SEQ_LEN=64`, `conf_threshold=0.35`, `~10–30 ms` GPU | **`G14` Rule Engine (Retained as Fallback & Emergency Guard):** Fast (`0.8 ms`) and `100%` on seen `test_ref`, **but** brittle to unseen phrasing and ASR typos (`85.66%` at `10 dB/2 m`, missed `17/72` `cap_cuu` when `"cấp cứu"` → `"cấp cũ"`). **`TF-IDF + LogReg` (`92.83%` @10dB):** Slightly below PhoBERT v2 (`93.21%`) and lacks contextual Vietnamese subword semantics. **`G19 PhoBERT v1` (`conf=0.6`):** Synthetic-only train + unsegmented test inference caused `83.8%` on `test_stt` and `89.06%` on `10 dB/2 m`. |
| **Word Segmenter** | **`underthesea` (`word_tokenize(..., format="text")`)** | Pure Python, in-memory cache in [`segment.py`](../../../sim_vision/python/nlu/segment.py), zero JVM startup | **`VnCoreNLP-1.2.jar` (`RDRSegmenter`):** Required `py_vncorenlp` + `JAVA_HOME` (hardcoded macOS Homebrew `openjdk@17` path in [`nlu/config.py`](../../../sim_vision/python/nlu/config.py#L33-L37)) + `os.chdir()` workaround. Retained only as opt-in via `NLU_SEGMENTER=vncorenlp`. |
| **Confidence Gate** | **`threshold.json = 0.35` (NLU v2)** | Calibrated on Composite Val + OOD (`95.22%` Macro-F1 vs `95.46%` unthresholded) | **`0.60` (`G19` default):** Over-rejected noisy valid ASR transcripts (`max_prob ∈ [0.35, 0.60)`) into `unknown`/`clarify` loops when coupled with class-weighted CrossEntropy and `label_smoothing=0.0569`. |

---

## 4. Data, Training & Runtime Inference Pipeline

### 4.1 Acoustic Physics & Runtime WebSocket Architecture

During simulation and offline noise stress-testing, [`audio_sim.py`](../../../sim_vision/python/voice/audio_sim.py) simulates microphone distance attenuation and concurrent hospital crowd babble reproducibly via deterministic `CRC32(utt_id:clip_id)` RNG seeding in [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py):

- **Distance Attenuation & Effective SNR:**
  $$\text{gain}(d) = \min\!\left(\frac{1.0}{\max(d, 0.3)},\ 1.5\right), \qquad \text{SNR}_{\text{eff}} = \text{snr\_db} + 20\log_{10}(\text{gain}(d))$$
  Specifically: `10 dB @ 2.0 m` (`gain = 0.5`) $\rightarrow$ **`+3.98 dB`** effective SNR; `5 dB @ 3.0 m` (`gain = 1/3`) $\rightarrow$ **`-4.54 dB`** effective SNR.
- **Hospital Crowd Babble (`make_babble`):** Mixes `k ∈ [4, 6]` random utterances from *disjoint* speakers (`babble_pool()` checks `voice`/`speaker` identity), each randomly time-shifted and attenuated by **`BABBLE_ATTEN_DB = 20.0 dB`** before scaling to target `snr_db` relative to `REF_DIST_M = 1.0 m`.

```mermaid
flowchart LR
    subgraph IN["Godot / Audio Input (:8766 WS, QUEUE_MAX=4)"]
        UTT["Utterance JSON\n(utt_id, clip_id, d, snr_db, noise)"]
        SIM["audio_sim.render()\ngain=min(1/max(d,0.3),1.5)\nbabble 4-6 disjoint spk (-20 dB)"]
    end

    subgraph ASR["PhoASR-whisper-small (16 kHz Mono float32)"]
        ENC["Log-Mel + Whisper Encoder/Decoder\nlanguage='vi', task='transcribe', beams=1"]
        NORM["text_norm.normalize()\nNFC -> lower -> strip punct"]
    end

    subgraph NLU["Hybrid NLU + Slot Grounding"]
        EMG["1. emergency_rule(t)\nHard cap_cuu Override (conf=1.0)"]
        SEG["2. segment(t) [underthesea]\nCached Pure-Python Word Seg"]
        BERT["3. PhoBERT-base-v2-hospital-nlu\n20 Intents (thr=0.35, CUDA/MPS)"]
        SLOT["4. slots.extract(t)\nhospital_map.json Only"]
    end

    subgraph POL["policy.decide() -> Transcript JSON"]
        ACT["8 Actions: emergency | guide | answer\nadjust | refuse | repeat | clarify | call_staff"]
        ST["Per-Connection State\n(clarify_count <= 2, last_response)"]
    end

    UTT --> SIM --> ENC --> NORM --> EMG
    EMG -- "Match" --> SLOT
    EMG -- "No match" --> SEG --> BERT --> SLOT
    SLOT --> ACT <--> ST
```

### 4.2 Complete 20-Intent Clinical Taxonomy (`label_map.json`)

All 20 intent IDs are ordered alphabetically in [`models/PhoBERT-base-v2-hospital-nlu/label_map.json`](../../../models/PhoBERT-base-v2-hospital-nlu/label_map.json) and enforced at startup by [`phobert_intent.py`](../../../sim_vision/python/nlu/phobert_intent.py#L27-L30) (`config.INTENTS`):

| ID | Intent Key | Vietnamese Clinical Scope / Example Utterance | Grounded Slots ([`slots.py`](../../../sim_vision/python/nlu/slots.py)) | Policy Action ([`policy.py`](../../../sim_vision/python/nlu/policy.py)) |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `bao_hiem` | Health insurance / BHYT / CCCD counter (*"đưa thẻ bảo hiểm ở quầy nào?"*) | `facility` → default `bhyt` | `answer` |
| `1` | `cam_on` | Patient gratitude (*"Cảm ơn bạn nhé"*) | — | `answer` |
| `2` | `cap_cuu` | **Emergency override** (*"khó thở quá, gọi bác sĩ"*, *"khoa cấp cứu"*) | `department` / `room` | **`emergency`** (`emergency_rule` FIRST) |
| `3` | `dan_duong` | Explicit escort request (*"dẫn tôi đến khoa sản / phòng siêu âm tim"*) | `department` \| `room` | `guide` (else `clarify` dept) |
| `4` | `dang_ky_kham` | Registration / queue number / priority counter (*"đăng ký khám ở đâu?"*) | `facility` (`tiep_don` \| `uu_tien`) | `answer` |
| `5` | `dieu_chinh_am_luong` | Speak louder (*"nói to lên chút được không?"*) | — | `adjust` |
| `6` | `dieu_chinh_toc_do` | Walk slower / faster (*"đi chậm thôi nhé, bố mình đi không nhanh được"*) | — | `adjust` |
| `7` | `dung_lai` | Pause / wait (*"khoan, dừng lại chút, bố mình mệt"*) | — | `adjust` |
| `8` | `gap_nhan_vien` | Request human staff (*"gọi nhân viên giúp tôi"*, *"con bị lạc mẹ"*) | — | `answer` |
| `9` | `ho_tro_di_chuyen` | Wheelchair / mobility assistance (*"có cho mượn xe lăn không?"*) | `facility` → default `xe_lan` | `answer` |
| `10` | `hoi_khoa` | Department location or symptom-to-dept query (*"đau bụng khám khoa nào?"*) | `department` \| `room` | `guide` (else `clarify` dept) |
| `11` | `hoi_phong` | Room / test location (*"phòng khám số 205 đi đường nào?"*) | `room` \| `department` | `guide` (else `clarify` room) |
| `12` | `khong_ho_tro` | Out-of-scope medical advice (*"có phải nhịn ăn / uống thuốc gì không?"*) | — | `refuse` |
| `13` | `nha_thuoc` | Hospital pharmacy location (*"nhà thuốc bệnh viện ở đâu?"*) | `facility` → default `nha_thuoc` | `answer` |
| `14` | `nhac_lai` | Repeat previous utterance (*"nói lại giúp tôi"*, *"chưa nghe kịp"*) | — | `repeat` (`last_response`) |
| `15` | `thanh_toan` | Billing / cashier / bank transfer (*"đóng tiền viện phí ở quầy nào?"*) | `facility` → default `thu_ngan` | `answer` |
| `16` | `thoi_gian_cho` | Wait time / queue turn (*"bao lâu thì có kết quả xét nghiệm?"*) | — | `answer` |
| `17` | `tien_ich` | Amenities: elevator, restroom, parking, canteen, seating | `facility` (`thang_may`, `nha_ve_sinh`, `gui_xe`, `ghe_cho`, `can_tin`) | `answer` (`ASK_FACILITY` if empty) |
| `18` | `tiep_tuc` | Resume walking (*"được rồi, đi tiếp đi"*) | — | `adjust` |
| `19` | `unknown` | Unrecognized, garbled ASR, or OOD query (`conf < 0.35`) | — | `clarify` (`>= 2` → `call_staff`) |

### 4.3 Dataset Construction Across Three Phases

1. **Phase 1 — Pilot Real Voice (`70` clips, `2026-10-21`):** Speaker `A` (male, 20) recorded `30` reading (`_r`), `30` natural (`_n`), and `10` common (`_C`) prompts from [`kich_ban_thu_am.md`](../../kich_ban_thu_am.md) (`315.88 s` total; `40` `_r`/`_C` clips `ref_verified=True` used for WER/NLU evaluation).
2. **Phase 2 — Multi-Speaker Hospital Corpus & EDA (`1,726` usable clips, [`VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md)):**
   - **Ingestion & Exclusion (`1,839 → 1,726`):** Decoded `1,206` Opus/WebM + `520` AAC/M4A files to `16 kHz` mono PCM-16 WAV and normalized speech RMS to `-23 dBFS` (`peak <= -1 dBFS`). Excluded **`113` files**: `70` `withdrawn_subject` (`LH_F30_05`), `25` `no_transcript` (`X_M30`), `13` `app_test_session` (`400 Hz` calibration tones at `89 dB` SNR), `3` `no_signal` (all-zero), and `2` `too_short`/`duplicate_take`.
   - **Two-Way Held-Out Splits (`29` speakers, `1.96 h`, `110` script prompts, `283` vocab):**
     - `train`: `924` clips (`64.6 min`, `20` speakers)
     - `val`: `230` clips (`15.2 min`, `3` speakers: `LH_A`, `LH_B7`, `LH_F30_03`)
     - `test`: `405` clips (`26.2 min`, `6` unseen speakers: `PU_M10`, `LH_A3`, `LH_B2`, `APP_1603b1`, `LH_M30`, `LH_F30_01`), of which `64` clips contain `heldout_text`
     - `test_newtext`: `167` clips (`11.5 min`, `17` train speakers reading `16` held-out prompts)
   - **Critical EDA Risk:** `823` `_n` files (`48%`) reused script prompts as approximate labels, and `18%` (`305` files) had `< 0.1 s` trailing silence (`LH_F30_04`: `57/70`).
3. **Phase 3 — Gold Medallion ASR & Hybrid NLU v2 Datasets (`feat/data` & [`PhoBERT-base-v2-hospital-nlu`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md)):**
   - **ASR Gold Medallion (`notworLe/robo-helper-hospital-vi-asr`):** `1,553` Bronze recordings $\rightarrow$ **`1,466` Silver** via 5-step DSP standardization (reducing cross-speaker RMS std from **`8.075 dB → 0.809 dB`**) + Gemini/human verbatim relabeling of `_n` takes $\rightarrow$ strictly speaker-disjoint Gold splits (`23` speakers, **`0` speaker leakage**): **`946` Train (`13` spk) / `255` Val (`5` spk) / `265` Test (`5` spk)**.
   - **NLU v1 (`data/nlu/`) vs. NLU v2 Hybrid:** NLU v1 (`G18`/`G19`) used `2,643` train / `360` val pure template/variant/nonsense sentences (`30%` synthetic `asr_noise.py` homophone/accent-strip perturbations). NLU v2 built a **`1,504`-sample Hybrid Training Pool** across all `20/20` intents combining Levenshtein $\ge 0.90$-filtered `seed.csv` templates + `hospital_map.json` slots + synthetic `unknown` OOD queries + real Gold Train (`946` clips clean GT and LoRA v2 transcripts at `clean_1m` & `babble_10dB_2m`), trained with inverse-frequency class weights **`[0.22, 3.27]`**, validated on `510 + 21` Composite Val + OOD samples, and evaluated on the `265`-clip 5-tier Gold Test.

![Speaker Demographics & Duration Balance](../../figures/voice_eda/03_demographics.png)

![SNR & Effective Bandwidth Distribution](../../figures/voice_eda/05_snr_bandwidth.png)

![Script Vocabulary & Intent Coverage](../../figures/voice_eda/09_text_coverage.png)

---

## 5. Quantitative Results

### 5.1 ASR Progression: Phase 1 Pilot → Phase 2 Full-FT → Phase 3 LoRA v1 & v2

1. **Phase 1 Pilot (`70` clips, `40` ref-verified, [`asr_summary.json`](../../../experiments/results/asr_summary.json) & [`stt_summary.md`](../../../sim_vision/reports/stt_summary.md)):**
   - Clean 70-sample Base `PhoASR-whisper-small`: **`31.49%` raw / `22.78%` norm WER**, `18.64%` norm CER, `42.86%` norm sentence accuracy, **`0.089` overall RTF** (`reading_r` `5.19%` norm WER, `common_c` `7.02%`, `natural_n` `43.70%` due to unverified verbatim drift).
   - 36-condition acoustic grid (`40` verified clips $\times 36 = 1,440$ rows): **`16.3%` overall WER** (`95% CI [13.1%, 20.5%]`, `12.0%` CER, `5.0%` number mismatch); `none 5.4%`, `white 13.4%`, `babble 21.8%`; by distance `0.5 m: 6.8%`, `1.0 m: 8.8%`, `2.0 m: 18.7%`, `3.0 m: 30.8%`; by SNR `30 dB: 5.9%`, `20 dB: 7.5%`, `10 dB: 18.7%`, `5 dB: 38.4%`.
2. **Phase 2 Full Fine-Tuning (`test` `n = 405`, `test_newtext` `n = 167`, [`baseline_phoasr_small_test`](../../../experiments/results/baseline_phoasr_small_test/summary.json) vs [`ft_best_test`](../../../experiments/results/ft_best_test/summary.json)):**

| Split & Cohort | Base `PhoASR` WER | Full-FT `phoasr_small_hospital_best` WER | Base → FT CER | Base → FT SentAcc | Hardware / RTF |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`test` Overall (`n=405`, 6 unseen spk)** | `19.05%` | **`9.44%`** (`-9.61 pp`) | `12.90% → 7.39%` | `41.23% → 68.89%` | MPS (`0.0537 → 0.0542`) |
| `test` Read `_r` (`n=215`) / Natural `_n` (`n=190`) | `13.33%` / `25.46%` | **`5.56%`** / **`13.78%`** | `8.38% → 4.27%` (`_r`) | `47.44% → 76.74%` (`_r`) | `APP_1603b1 _r`: `5.67% → 0.57%` |
| `test` Noisy `SNR < 30 dB` (`LH_A3`, `n=80`) | `47.45%` | **`25.08%`** (`-22.37 pp`) | `32.16% → 18.71%` | `10.00% → 40.00%` | `LH_A3 _r`: `36.94% → 16.82%` |
| `test` Seen-Prompt vs Held-Out `64` clips | `18.59%` / `21.46%` | `8.35%` / **`15.11%`** | `14.75% → 11.06%` (held) | `28.12% → 48.44%` (held) | `+6.76 pp` memorization gap |
| **`test_newtext` (`n=167`, unseen prompts)** | `18.73%` | **`11.68%`** (`-7.05 pp`) | `14.00% → 9.02%` | `39.52% → 63.47%` | MPS (`0.0524 → 0.0529`) |

![Phase 1 WER vs SNR Across Noise Types](../../../sim_vision/reports/wer_vs_snr.png)

![Phase 1 WER vs Microphone Distance](../../../sim_vision/reports/wer_vs_distance.png)

3. **Phase 3 Gold LoRA v1 & LoRA v2 (4-Condition Acoustic Test, `N = 265`, 5 Unseen Speakers, [`PhoASR-whisper-small-hospital-merged`](../../../models/PhoASR-whisper-small-hospital-merged/README.md)):**
   - **Base Selection (Gold Clean):** `PhoASR-whisper-small` (`15.43%` Val / `8.22%` Test WER) beat `PhoWhisper-small` (`21.99%` Val / `13.20%` Test).
   - **LoRA v1 (Optuna 6 Trials, Best Trial #0 `r=32, α=64, lr=5.13e-4, dropout=0.109`):** Best Epoch `9` Val WER **`4.93%`** (Colab) / **`5.23%`** (RTX 4060); Clean Gold Test (`N=265`) dropped **`8.22% → 1.96%` WER** (`1.21%` CER, **`88.7%` EM**, RTF **`0.0176`**). Across **4-Fold Speaker-Grouped CV** (`18` non-test speakers, `1,201` clips): **`4.38% ± 2.37%` WER**, **`2.74% ± 1.56%` CER**, **`80.3% ± 8.6%` EM**.
   - **LoRA v2 (2-Stage Dynamic Augmentation: `35%` clean `1m` / `45%` babble `4–6` train spk `5–20 dB` `0.8–2.5m` / `20%` pitch+tempo `+2.5..+4.5` st):** Stage-1 (`lr=3.5e-4`) reached `9.05%` composite Val WER; Stage-2 (`lr=1.5e-4`) reached **`8.19%` composite Val WER** at Best Epoch `7` (`2.96%` clean / `13.41%` noisy).

| Gold Test Acoustic Condition (`N=265`, RTX 4060 FP16) | Effective SNR | Base `PhoASR` WER (EM) | LoRA v1 WER (EM) | **LoRA v2 Merged WER (EM)** | RTX 4060 Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`clean_1m`** (`none`, `1.0 m`) | $\infty$ | `8.81%` (`60.38%`) | `1.96%` (`88.30%`) | **`1.87%`** *(Colab `1.92%`)* (`90.94%`) | `531.55 ms` |
| **`babble_20dB_1m`** (`babble`, `1.0 m`) | `+20.0 dB` | `11.05%` (`53.96%`) | `3.47%` (`84.91%`) | **`2.28%`** *(Colab `2.37%`)* (`90.19%`) | `433.32 ms` |
| **`babble_10dB_2m`** (`babble`, `2.0 m`) | `+3.98 dB` | `40.78%` (`22.64%`) | `33.70%` (`41.51%`) | **`11.05%`** *(Colab `10.68%`)* (`71.32%`) | `663.07 ms` |
| **`babble_5dB_3m`** (`babble`, `3.0 m`) | `-4.54 dB` | `98.58%` (`1.13%`) | `125.25%` (`2.64%`) | **`86.85%`** *(Colab `87.76%`)* (`14.72%`) | `948.86 ms` |
| **Child Voice (`Phuong_Uyen_Nu_10`, `N=25`)** | Clean | `18.32%` | **`12.57%`** | `14.66%` (`-3.66 pp` vs Base) | — |

### 5.2 NLU Evolution: G14 Rule vs. G19 PhoBERT v1 vs. PhoBERT NLU v2

1. **Legacy `G14` Rule vs. `G19` PhoBERT v1 ([`nlu_compare.md`](../../../sim_vision/reports/nlu_compare.md), [`dialogue_summary.md`](../../../sim_vision/reports/dialogue_summary.md)):**
   - On `test_ref` (`n = 40`): G14 Rule hit `100.0%` Acc (`1.000` Macro-F1, `0.8 ms`) vs G19 PhoBERT `92.5%` Acc (`0.964` Macro-F1, `36.6 ms`, McNemar `b=3, c=0, p=0.25`).
   - On `test_stt` (`n = 1,440` across 36 acoustic conditions): G14 Rule hit **`86.3%` Acc (`0.917` Macro-F1, `12.1%` clarify, `0.8 ms`)** vs G19 PhoBERT **`83.8%` Acc (`0.880` Macro-F1, `4.5%` clarify, `10.6 ms`)** (McNemar `b=78, c=42, p=0.0014`); both missed `17/72` and `16/72` `cap_cuu` utterances under severe STT distortion.
   - **Phase-1 Live Godot Batch (`40` episodes, `--nlu phobert`):** `38/40` (`95.0%`) completed (2 timeouts), `92.1%` intent accuracy, `100.0%` `cap_cuu` recall (`3/3`), `100.0%` TTS cache hit, mean total latency **`1,212 ms`** (`1,122 ms` STT + `88 ms` NLU/WS + `3 ms` cached TTS).

![Legacy G14 Rule vs G19 PhoBERT Macro-F1 by SNR](../../../sim_vision/reports/nlu_f1_vs_snr.png)

2. **PhoBERT NLU v2 (`10`-Trial Optuna HPO → Best Trial #9, [`models/PhoBERT-base-v2-hospital-nlu/README.md`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md)):**
   - **HPO Winner (Trial #9):** `lr = 5.1802e-5`, `batch_size = 16`, `label_smoothing = 0.0569`, `weight_decay = 1.23e-4`, `warmup_ratio = 0.0827`, Cosine LR, class weights `[0.22, 3.27]`, Composite Val F1 **`95.62%`** (`95.22%` with `conf_threshold = 0.35` vs `95.46%` unthresholded in [`threshold.json`](../../../models/PhoBERT-base-v2-hospital-nlu/threshold.json)).

| Gold Test Input Tier (`N = 265`) | G14 Rule Acc | G19 PhoBERT *(Unseg.)* Acc | TF-IDF + LogReg Acc | **PhoBERT NLU v2 Acc / Macro-F1** | Unified Policy `(action, target)` Acc (RTX 4060 E2E ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gt_clean`** (`WER 0.00%`) | `93.58%` | `94.34%` | `96.98%` | **`99.25%` / `99.35%`** | **`100.00%`** (`30.49 ms`) |
| **`asr_clean_1m`** (`WER 1.87%`) | `93.21%` | `94.72%` | `96.60%` | **`98.87%` / `98.91%`** | **`99.62%`** (`562.80 ms`) |
| **`asr_babble_20dB_1m`** (`WER 2.28%`) | `92.83%` | `93.96%` | `96.23%` | **`98.49%` / `98.42%`** | **`99.62%`** (`454.55 ms`) |
| **`asr_babble_10dB_2m`** (`WER 11.05%`) | `85.66%` | `89.06%` | `92.83%` | **`93.21%` / `93.24%`** | **`93.21%`** (`672.17 ms`) |
| **`asr_babble_5dB_3m`** (`WER 86.85%`) | `34.34%` | `34.34%` | `35.47%` | **`36.23%` / `35.53%`** | **`43.77%`** (`978.97 ms`) |

- **5-Fold Speaker-Grouped NLU CV (`18` Unseen Speakers, `1,201` Clips):** Clean v2 ASR **`99.33% ± 0.51%` Acc** (`99.38%` F1); Babble `10 dB / 2 m` **`94.03% ± 2.57%` Acc** (`93.81%` F1).
- **General Vietnamese Catastrophic Forgetting Benchmark:** `[Not recorded in repo]` — noted as an open evaluation gap in [`VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md#9-van-ban-intent-so-cau-va-ro-ri-cau-giua-train-va-test).

---

## 6. Key Bugs & Findings

1. **Branch Integration Drift on `antigravity` (`HEAD = f001a1b`):** While [`models/PhoBERT-base-v2-hospital-nlu/`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md) (`d04e61f`) is wired in [`nlu/config.py`](../../../sim_vision/python/nlu/config.py) and merged LoRA v2 weights ([`models/PhoASR-whisper-small-hospital-merged/`](../../../models/PhoASR-whisper-small-hospital-merged/model.safetensors)) are already on disk, [`voice/config.py`](../../../sim_vision/python/voice/config.py#L20-L25) still defaults to legacy Full-FT `models_finetuned/phoasr_small_hospital_best` and [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py#L284) / [`run_simulation.py`](../../../run_simulation.py#L204) default `--nlu rule`. The FP16 merged LoRA v2 runtime wiring remains on `feat/asr-v1-integration` (`7560577`).
2. **`_n` Natural-Take Systematic Label Noise (`823` clips, `48%` of Phase-2):** Assigning fixed script prompts as transcripts for spontaneous `_n` takes (where speakers added *"ờ, dạ"* or paraphrased) taught Whisper to output memorized script phrasing instead of verbatim audio (`_n` WER `25.46%` vs `_r` `13.33%`, `APP_1603b1`: `32.6%` vs `5.7%`). Resolved in Phase-3 Gold via Gemini + human verbatim relabeling.
3. **Extreme Loudness Variance (`35 dB`), End-Truncation (`305` files), & AGC Artifacts (`81` files):** Speaker medians spanned `-46 dBFS` (`LH_B`, needing `+30 dB` boost that amplified noise) to `-11 dBFS` (`LH_A2`); `18%` of files had `< 0.1 s` trailing silence (`LH_F30_04`: `57/70`); `81` clips had digital zero-silence (`>90 dB` SNR). Addressed in Phase-3 5-step DSP (`RMS std 8.075 → 0.809 dB`) + dynamic noise mixing.
4. **Spoken-Number Scoring Mismatch & Clinical Homophones ([`stt_trace_notes.md`](../../../sim_vision/reports/stt_trace_notes.md)):** Whisper decoded `"205"` as `"hai trăm linh lăm"`, inflating WER to `0.57` on acoustically exact clips until `num_to_words()` + `lẻ == linh` normalization was added in [`eval_asr_testset.py`](../../../scripts/asr/eval_asr_testset.py#L57-L65). Meanwhile, `"cấp cứu"` misheard as `"cấp cũ"` / `"sấp cứu"` caused `17/72` `cap_cuu` misses under G14 Rule NLU ([`nlu_compare.md`](../../../sim_vision/reports/nlu_compare.md)).
5. **G19 PhoBERT v1 Unsegmented-Input Trap & `unknown` Escort Bug (`run_0145`):** G19 reached `100%` Val F1 (`2,643/360`) yet lost to G14 Rule on `test_stt` (`83.8%` vs `86.3%`, `p=0.0014`) and dropped to `89.06%` on `babble_10dB_2m` when queried unsegmented. Worse, `policy.py` originally mapped `unknown` to `answer` (*"anh chị cần tôi giúp gì ạ?"*), causing Godot's escort-only state machine to guide confused patients to reception (`policy.py` L59–63 fixed `unknown` → `_clarify()`).
6. **`VnCoreNLP` Java/macOS Coupling & `train_phobert.py` Omitting CUDA (`AUD-8`, `AUD-12`):** [`segment.py`](../../../sim_vision/python/nlu/segment.py#L18-L35) originally required `VnCoreNLP-1.2.jar` + macOS Homebrew `openjdk@17` (`DEFAULT_JAVA_HOME`) + `os.chdir()` workaround, breaking Windows/Linux setups until `d04e61f` switched default segmentation to pure-Python `underthesea`. Audit `025b523` also fixed [`train_phobert.py:pick_device()`](../../../sim_vision/python/nlu/train_phobert.py#L53-L58) skipping CUDA.
7. **LoRA v1 Clean Overfit & Hallucination Collapse (`125.25%` WER at `5 dB / 3 m`):** Clean-only LoRA v1 cut clean WER (`8.22% → 1.96%`), **but** at `babble_5dB_3m` (`-4.54 dB` eff SNR) it hallucinated repetitive loops worse than Base (`125.25%` vs `98.58%`) and still suffered `33.70%` WER at `babble_10dB_2m` — cured by LoRA v2's 2-stage dynamic augmentation (`11.05%` / `86.85%`).
8. **Demographic & Pediatric Gap (`PU_M10`, `Phuong_Uyen_Nu_10`, Zero Speakers `>34` yrs):** Phase-2 training had `0` Northern speakers (`LH_B2` held out in test), `0` elderly speakers (`>34` yrs), and only `3.5 min` of child speech (`F0 262–271 Hz`, bandwidth cut `< 5.0–5.7 kHz`). Even with LoRA v2 pitch augmentation (`+2.5..+4.5` st), child `Phuong_Uyen_Nu_10` (`N=25`) landed at `14.66%` WER (vs `12.57%` v1, `18.32%` Base).
9. **Empty Legacy Weight Directories (`AUD-8`):** [`models/PhoBert-base-v2/`](../../../models/PhoBert-base-v2/config.json) and [`models_finetuned/phobert-intent_v1_20261022/`](../../../models_finetuned/phobert-intent_v1_20261022/config.json) hold config/tokenizer files without `model.safetensors`, which safely fail `missing_files()` validation in [`train_phobert.py`](../../../sim_vision/python/nlu/train_phobert.py#L46-L50) rather than silently loading random heads.

---

## 7. Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why choose Qualcomm PhoASR-whisper-small + LoRA v2 instead of VinAI PhoWhisper-small or Phase-2 Full Fine-Tuning?</strong></summary>

- On identical speaker-disjoint Gold splits, zero-shot `PhoASR-whisper-small` beat `PhoWhisper-small` by **`-6.56 pp`** on Val (`15.43%` vs `21.99%`) and **`-4.98 pp`** on Test (`8.22%` vs `13.20%`).
- Phase-2 Full-FT (`phoasr_small_hospital_best`) updated all `244M` weights on `924` clips with approximate `_n` labels (`9.44%` test WER, `+6.76 pp` held-out prompt memorization gap). By contrast, freezing the backbone and tuning **`28.35 MB` LoRA v2 adapters** (`r=32, α=64`) on verbatim Gold labels with 2-stage dynamic babble+distance+pitch augmentation achieved **`1.87%` clean WER** and **`11.05%` `babble_10dB_2m` WER** (`FP32`-merged back to standalone `967 MB` with zero PEFT inference overhead).

</details>

<details>
<summary><strong>Q2: Why did LoRA v1 explode to 125.25% WER at babble 5 dB / 3 m (worse than Base 98.58%), and how did LoRA v2 fix it?</strong></summary>

- At `5 dB @ 3.0 m`, [`audio_sim.py`](../../../sim_vision/python/voice/audio_sim.py) applies `distance_gain = 1/3` (`-9.54 dB`), making **effective SNR `-4.54 dB`** — background babble is nearly `3×` louder than target speech. Because LoRA v1 trained strictly on clean Gold audio, its decoder strongly expected clean hospital sentences and hallucinated multi-word loops (`ins` > `ref_words`, pushing WER above `100%`).
- LoRA v2 injected `45%` multi-speaker babble (`4–6` *train-only* speakers, `5–20 dB`, `0.8–2.5 m`) and `20%` pitch+tempo shifts across a 2-stage LR schedule (`3.5e-4 → 1.5e-4`), cutting `babble_10dB_2m` WER **`33.70% → 11.05%`** and `babble_5dB_3m` **`125.25% → 86.85%`**.

</details>

<details>
<summary><strong>Q3: Why keep a deterministic emergency_rule before PhoBERT NLU v2, and why is policy accuracy 100% on gt_clean when intent accuracy is 99.25%?</strong></summary>

- Clinical safety requires zero stochastic misses on life-safety cues (*"khó thở"*, *"ngất xỉu"*, *"cấp cứu"*, *"gọi bác sĩ"*). Running `emergency_rule(t)` in [`nlu.py`](../../../sim_vision/python/nlu/nlu.py#L57-L58) *before* PhoBERT guarantees `1.0` confidence `cap_cuu` routing whenever any strong/weak emergency phrase survives ASR.
- On `gt_clean` (`N=265`), the `0.75%` (`2`-sample) raw intent difference between two non-critical/equivalent labels mapped cleanly to the same `(action, target)` tuple in [`policy.py`](../../../sim_vision/python/nlu/policy.py) (e.g., `hoi_khoa` vs `dan_duong` on a valid department slot both emit `action="guide", target="dept_..."`), yielding **`100.00%` functional policy accuracy**; similarly at `babble_5dB_3m` (`36.23%` intent Acc → `43.77%` policy Acc), both misclassified non-actionable queries and `unknown` fall into `action="clarify"`.

</details>

<details>
<summary><strong>Q4: Why did G19 PhoBERT v1 lose to G14 Rules on test_stt (83.8% vs 86.3%), and what changed in PhoBERT NLU v2?</strong></summary>

- Three structural flaws held back G19: (1) its training set (`2,643` rows) came solely from synthetic templates + synthetic homophone corruption (`asr_noise.py`) rather than real ASR error distributions; (2) its `conf_threshold = 0.60` was calibrated on saturated `100%` synthetic val data; and (3) `G19` benchmarks ran without matching word segmentation (`unsegmented` input to a word-segmented BPE model).
- **PhoBERT NLU v2** fixed all three: `underthesea` segmentation aligned train/test, a **`1,504`-sample Hybrid pool** injected real LoRA v2 transcripts (`clean_1m` & `babble_10dB_2m`), Optuna Trial #9 tuned class weights `[0.22, 3.27]` + `label_smoothing = 0.0569`, and threshold calibration (`0.35`) lifted `babble_10dB_2m` accuracy from **`85.66%` (Rule) / `89.06%` (G19) → `93.21%`**.

</details>

<details>
<summary><strong>Q5: Why does 5-Fold Speaker CV show 99.33% ± 0.51% clean and 94.03% ± 2.57% noisy NLU accuracy — is there any speaker or prompt leakage?</strong></summary>

- Every Gold split and all `5` CV folds (`18` non-test speakers, `1,201` clips) are **strictly speaker-grouped**, so no validation speaker's voice ever appears in ASR or NLU training folds.
- For template mixing in NLU v2, `remove_similar()` ([`build_dataset.py`](../../../sim_vision/python/nlu/build_dataset.py#L182-L198)) strips any template/variant with normalized Levenshtein similarity $\ge 0.90$ against recorded/test utterances. The tight `±0.51%` (clean) and `±2.57%` (`10 dB/2 m`) fold variances confirm generalization across unseen speakers and regional accents rather than memorization.

</details>

<details>
<summary><strong>Q6: Why does babble 5 dB / 3 m still fail (86.85% ASR WER, 36.23% NLU Acc), and how does the dialogue policy handle it safely?</strong></summary>

- At `-4.54 dB` effective SNR, background voices overpower the target speaker by ~`3×` power, corrupting phonetic boundaries beyond single-channel Whisper recovery (`14.72%` Exact Match).
- Rather than acting on hallucinated rooms/departments, `PhoBERT NLU v2`'s `conf_threshold = 0.35` gate plus `policy.py` routes low-confidence or `unknown` outputs to **`clarify`** (*"Dạ, anh chị nói lại giúp tôi được không ạ?"*) and escalates after `MAX_CLARIFY = 2` failed turns to **`call_staff`** (*"Tôi sẽ gọi nhân viên hỗ trợ anh chị ạ."*), preventing false-destination escorts.

</details>

---

## 8. Limitations & Improvement Roadmap

1. **Complete Branch Merge of LoRA v2 Runtime Wiring (Immediate):** Merge `feat/asr-v1-integration` (`7560577`) changes in `voice/config.py` and `voice/transcriber.py` (FP16 `PhoASR-whisper-small-hospital-merged` default + `max_new_tokens=64`) into `antigravity`, and switch [`stt_server.py`](../../../sim_vision/python/voice/stt_server.py) / [`run_simulation.py`](../../../run_simulation.py) default `--nlu` from `rule` to `phobert` once verified against all [`sim_vision/python/tests/voice/`](../../../sim_vision/python/tests/voice/test_stt_server.py) and [`tests/nlu/`](../../../sim_vision/python/tests/nlu/test_nlu_policy.py) suites.
2. **Real Hospital Microphone, Elderly (`>50` yrs), & Pediatric Collection:** Current data has `0` speakers over age `34`, limited Northern (`LH_B2`) representation, and `14.66%` WER on child speech (`Phuong_Uyen_Nu_10`). Recording real elderly/pediatric voices through the physical robot mic array (with beamforming/AEC or DOA-steered enhancement) is essential before clinical trials.
3. **General Vietnamese Catastrophic Forgetting Audit:** Evaluate `PhoASR-whisper-small-hospital-merged` on an external general Vietnamese benchmark (e.g., VIVOS / Common Voice `vi`) vs Base `PhoASR-whisper-small` to quantify out-of-domain WER retention (`[Not recorded in repo]`).
4. **Live Microphone Streaming & Endpointing:** Replace clip-ID WebSocket simulation (`ClipStore`) with streaming VAD + WebRTC/Silero endpointing and test latency under `2–3` concurrent Godot/real speakers at `1–2 m`.

---

## 9. Complete Source Index

- **ASR Runtime & Physics:** [`sim_vision/python/voice/config.py`](../../../sim_vision/python/voice/config.py), [`sim_vision/python/voice/transcriber.py`](../../../sim_vision/python/voice/transcriber.py), [`sim_vision/python/voice/stt_server.py`](../../../sim_vision/python/voice/stt_server.py), [`sim_vision/python/voice/audio_sim.py`](../../../sim_vision/python/voice/audio_sim.py), [`sim_vision/python/voice/text_norm.py`](../../../sim_vision/python/voice/text_norm.py), [`sim_vision/python/voice/intent.py`](../../../sim_vision/python/voice/intent.py), [`sim_vision/python/voice/responses.py`](../../../sim_vision/python/voice/responses.py), [`sim_vision/python/voice/hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json)
- **NLU & Policy Runtime:** [`sim_vision/python/nlu/config.py`](../../../sim_vision/python/nlu/config.py), [`sim_vision/python/nlu/phobert_intent.py`](../../../sim_vision/python/nlu/phobert_intent.py), [`sim_vision/python/nlu/segment.py`](../../../sim_vision/python/nlu/segment.py), [`sim_vision/python/nlu/nlu.py`](../../../sim_vision/python/nlu/nlu.py), [`sim_vision/python/nlu/slots.py`](../../../sim_vision/python/nlu/slots.py), [`sim_vision/python/nlu/policy.py`](../../../sim_vision/python/nlu/policy.py), [`sim_vision/python/nlu/dialogue.py`](../../../sim_vision/python/nlu/dialogue.py), [`sim_vision/python/nlu/vi_numbers.py`](../../../sim_vision/python/nlu/vi_numbers.py)
- **Data Prep, Training & Eval Scripts:** [`scripts/asr/prepare_voice_dataset.py`](../../../scripts/asr/prepare_voice_dataset.py), [`scripts/asr/eda_voice_dataset.py`](../../../scripts/asr/eda_voice_dataset.py), [`scripts/asr/evaluate_asr.py`](../../../scripts/asr/evaluate_asr.py), [`scripts/asr/eval_asr_testset.py`](../../../scripts/asr/eval_asr_testset.py), [`scripts/asr/train_asr_finetune.py`](../../../scripts/asr/train_asr_finetune.py), [`sim_vision/python/nlu/build_dataset.py`](../../../sim_vision/python/nlu/build_dataset.py), [`sim_vision/python/nlu/asr_noise.py`](../../../sim_vision/python/nlu/asr_noise.py), [`sim_vision/python/nlu/train_phobert.py`](../../../sim_vision/python/nlu/train_phobert.py), [`sim_vision/python/nlu/eval_nlu.py`](../../../sim_vision/python/nlu/eval_nlu.py), [`run_simulation.py`](../../../run_simulation.py)
- **Model Cards & Weights (`models/`, `models_finetuned/`):** [`models/PhoASR-whisper-small/README.md`](../../../models/PhoASR-whisper-small/README.md), [`models/PhoASR-whisper-small-hospital-merged/README.md`](../../../models/PhoASR-whisper-small-hospital-merged/README.md), [`models/PhoASR-whisper-small-hospital-lora/adapter_model.safetensors`](../../../models/PhoASR-whisper-small-hospital-lora/adapter_model.safetensors), [`models/PhoASR-whisper-small-hospital-lora-v2/adapter_model.safetensors`](../../../models/PhoASR-whisper-small-hospital-lora-v2/adapter_model.safetensors), [`models_finetuned/phoasr_small_hospital_best/config.json`](../../../models_finetuned/phoasr_small_hospital_best/config.json), [`models/PhoBERT-base-v2-hospital-nlu/README.md`](../../../models/PhoBERT-base-v2-hospital-nlu/README.md), [`models/PhoBERT-base-v2-hospital-nlu/label_map.json`](../../../models/PhoBERT-base-v2-hospital-nlu/label_map.json), [`models/PhoBERT-base-v2-hospital-nlu/threshold.json`](../../../models/PhoBERT-base-v2-hospital-nlu/threshold.json), [`models_finetuned/phobert-intent/train_report.md`](../../../models_finetuned/phobert-intent/train_report.md)
- **Reports, EDA & Experiment Artifacts:** [`../VOICE_DATASET_EDA.md`](../../VOICE_DATASET_EDA.md), [`../kich_ban_thu_am.md`](../../kich_ban_thu_am.md), [`../../sim_vision/reports/stt_summary.md`](../../../sim_vision/reports/stt_summary.md), [`../../sim_vision/reports/stt_trace_notes.md`](../../../sim_vision/reports/stt_trace_notes.md), [`../../sim_vision/reports/nlu_compare.md`](../../../sim_vision/reports/nlu_compare.md), [`../../sim_vision/reports/dialogue_summary.md`](../../../sim_vision/reports/dialogue_summary.md), [`../../experiments/results/README.md`](../../../experiments/results/README.md), [`../../experiments/results/asr_summary.json`](../../../experiments/results/asr_summary.json), [`../../experiments/results/baseline_phoasr_small_test/summary.json`](../../../experiments/results/baseline_phoasr_small_test/summary.json), [`../../experiments/results/ft_best_test/summary.json`](../../../experiments/results/ft_best_test/summary.json)
- **Feature-Branch Reference Provenance (Not Linked on `antigravity`):** `feat/asr-v1-integration` (`7560577`: `voice/{config.py,transcriber.py}` FP16 merged LoRA v2 wiring, `ASR_NLU_V2_E2E_REPORT.md`, `sim_vision/reports/figures/asr_nlu_v2_e2e/...`); `feat/data` (`ab64df9`: `docs/progress/audio_data_mining/...`, `docs/progress/nlu_finetune/...`).
