# AUDIO_DATA_STATE_SUMMARY.md — Current State & Label-Alignment Audit on `feat/data`

- **Motivation/Background**: Work has shifted to the canonical dataset branch `feat/data` (`ebb8e1c`), where raw and processed STT audio assets are published via Git LFS alongside 2026-11-19 U50 additions (`M50`, `F50`), while 1,832 legacy local untracked files have been moved out into a gitignored archive ([data/external/legacy_local_backup_20261130/](../data/external/legacy_local_backup_20261130/README.md)). Any downstream agent cleaning labels or preparing ASR fine-tuning needs an exact, up-to-date map of what exists on `feat/data`, what remains unprocessed, what still lives on `origin/feat/fine-tuning`, and every verified manifest/audio-label error.
- **Purpose**: Provide the authoritative state report of `feat/data` (`ebb8e1c`), its 26 raw speaker folders, `src/data/stt/` manifests, unprocessed batches, and the six categories of audio-vs-label errors blocking ASR fine-tuning.
- **Overview Pipeline**: Audited every tracked directory and Git LFS binary on checked-out `feat/data` (`ebb8e1c`), inspected all CSVs under `src/data/stt/`, cross-checked against `origin/feat/fine-tuning` (`c438c82`), and compared `unannotated/metadata.csv` `model_prediction` and `eval_epoch1_test_real/predictions.csv` against script prompts (`origin/feat/fine-tuning:configs/voice_scripts.json`).
- **Detailed Plan**: §1 Current Branch State & Physical Inventory on `feat/data`; §2 Complete 26-Folder Audio Inventory & Processing Gaps; §3 Current State of `src/data/stt/` Manifests & Tools; §4 Concrete Manifest & Audio-vs-Label Errors Blocking Fine-Tuning; §5 Prioritized Action Plan for the Next Agent on `feat/data`.
- **References**: [MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../agents/rules/NAMING_CONVENTION.md), [GITHUB_DATA_BRANCH_REPORT.md](../GITHUB_DATA_BRANCH_REPORT.md), [LE_HA_U50_IMPORT_REPORT.md](../data/raw/archives/L%C3%AA%20H%C3%A0/LE_HA_U50_IMPORT_REPORT.md), [REPORT DATA.md](../REPORT%20DATA.md), [audio_inventory.csv](../audio_inventory.csv), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [NATURAL_SPEECH_GT_REPORT.md](../src/data/stt/NATURAL_SPEECH_GT_REPORT.md), [STT_QUALITY_AUDIT_REPORT.md](../src/data/stt/STT_QUALITY_AUDIT_REPORT.md), [STT_FINETUNING_READINESS_REPORT.md](../src/data/stt/STT_FINETUNING_READINESS_REPORT.md), [SCRIPT_MAPPING_AUDIT.md](../src/data/stt/finetuning/reports/SCRIPT_MAPPING_AUDIT.md), [validate_dataset.py](../src/data/stt/finetuning/scripts/validate_dataset.py).
- **Created**: 2026-11-30T22:07:00+07:00
- **Last Updated**: 2026-11-30T22:32:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Current Branch State & Physical Inventory on `feat/data`](#1-current-branch-state--physical-inventory-on-featdata)
- [2. Complete 26-Folder Audio Inventory & Processing Gaps](#2-complete-26-folder-audio-inventory--processing-gaps)
- [3. Current State of `src/data/stt/` Manifests & Tools](#3-current-state-of-srcdatastt-manifests--tools)
- [4. Concrete Manifest & Audio-vs-Label Errors Blocking Fine-Tuning](#4-concrete-manifest--audio-vs-label-errors-blocking-fine-tuning)
- [5. Prioritized Action Plan for the Next Agent on `feat/data`](#5-prioritized-action-plan-for-the-next-agent-on-featdata)

---

## 1. Current Branch State & Physical Inventory on `feat/data`

- **Checked-Out Branch:** `feat/data` at commit `ebb8e1c` (`feat(data): add Le Ha U50 male and female voice datasets`, 2026-11-19).
- **Git LFS Status:** **100% of tracked audio binaries are pulled locally as real media files** (`0` unpulled LFS pointer stubs in `data/raw/real_voice/` or `src/data/stt/processed/`).
- **Workspace Cleanup:** **1,832 leftover untracked local files** (including `1,669` simulation NPC clips from `data/processed/wav/`, `70` duplicate flat Speaker `A` `.m4a`s, `70` old `data/processed/real_voice/` WAVs, `2` Godot SFX WAVs, and RL scratch/benchmark files) were moved out of the active workspace and compressed into gitignored [data/external/legacy_local_backup_20261130/](../data/external/legacy_local_backup_20261130/README.md) (`legacy_local_files_20261130.zip`). Note that [data/processed/manifest.csv](../data/processed/manifest.csv) on `feat/data` is a tracked header-only file (0 rows) and remains in place.

### 1.1 Physical Assets on Disk (`feat/data`)

| Directory | Contents | Count / Volume | Role on `feat/data` |
| :--- | :--- | :---: | :--- |
| [data/raw/real_voice/](../data/raw/real_voice/) | Original collector recordings (`26` folders) | **1,553 audio** + `18 metadata.json` | Authoritative raw sources (includes `B7`, `B8`, `M50`, `F50`, withdrawn `F30_05`, synthetic `Giọng clone`). |
| [data/raw/archives/](../data/raw/archives/) | Collector ZIP archives + U50 report | **18 `.zip`** + [LE_HA_U50_IMPORT_REPORT.md](../data/raw/archives/L%C3%AA%20H%C3%A0/LE_HA_U50_IMPORT_REPORT.md) | Provenance archives (`M50.zip`, `F50.zip`, `A*`, `B*`, `M30`, `F30_01..05`). |
| [src/data/stt/processed/real_voice/wav/](../src/data/stt/processed/real_voice/wav/) | Converted 16 kHz / mono / PCM-16 WAVs | **1,304 `.wav`** | Standardized ASR input WAVs (`1,287` usable real + `7` clone + `10` `Nu_C` alias copies). Missing `B7`, `B8`, `M50`, `F50`. |
| [data/raw/_backup_f30_reimport_2026-10-30/](../data/raw/_backup_f30_reimport_2026-10-30/) | Historical `F30` audit backup | `280 audio` + `3 zip` + `4 csv` | Audit trail only — **never include in training or eval**. |
| [data/annotations.json](../data/annotations.json) | Initial 180-clip JSON annotations | `180 records` | Covers only Speaker `A` (`HT_M20` + `Nam_C`), Speaker `B` (`PU_F20_B` + `Nu_C`), and `A_01..30` / `B_01..30`. |

### 1.2 What Lives ONLY on `origin/feat/fine-tuning` (`c438c82`, NOT on `feat/data`)

Downstream agents working on `feat/data` should know that the following assets are **not checked out on `feat/data`**:

- **`origin/feat/fine-tuning:configs/voice_scripts.json`** — The canonical **110-prompt** text + intent dictionary (`COMMON`: 10, `K`: 15, `A`: 30, `B`: 30, `T`: 25, `N`: 25, `G`: 20 — 19 intents total). Without pulling this file, `feat/data` lacks text templates for `T01..T25`, `N01..N25`, and `K01..K15`.
- **`origin/feat/fine-tuning:data/raw/minio_app_voice/`** — **7 MinIO web-app speakers** (`APP_1603b1`, `APP_5ac354`, `APP_f91703`, `APP_c5de7e`, `APP_112ba0`, `APP_2ff99b`, `APP_ba76d1`; `296` usable clips + `13` excluded test tones).
- **Modern ASR Pipeline Scripts:** `origin/feat/fine-tuning:scripts/prepare_voice_dataset.py`, `origin/feat/fine-tuning:scripts/build_dataset_v2.py`, `origin/feat/fine-tuning:scripts/train_asr_finetune.py`, `origin/feat/fine-tuning:scripts/eval_asr_comprehensive.py`, `origin/feat/fine-tuning:docs/VOICE_DATASET_EDA.md`, and `origin/feat/fine-tuning:experiments/results/eval_epoch1_test_real/predictions.csv` (1,726-utterance Epoch-1 evaluation).

---

## 2. Complete 26-Folder Audio Inventory & Processing Gaps

| # | Folder under [data/raw/real_voice/](../data/raw/real_voice/) | Raw Audio | Processed WAVs | Manifest Allocation (`src/data/stt/`) | True Script Set | Actual Raw Container | State & Action Needed |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| 1–3 | `Lê Hà/Nam 20/{A, A2, A3}` | 80 × 3 = **240** | **240** | `240` (`unannotated`) | `A` + `COMMON` | WebM/Opus (`.wav`) | Processed; `A3` is noisy (SNR ~23 dB, heavy errors). |
| 4 | `Lê Hà/Nam 20/A4` | **1** | **1** | `1` (`unannotated`) | `A` (`A_01_r`) | WebM/Opus (`.wav`) | Incomplete session (`1/80` prompts only). |
| 5 | `Lê Hà/Nam 30/M30` | **70** | **70** | `70` (`unannotated`) | `T` + `COMMON` | WebM/Opus (`.wav`) | Processed; `50` `M30_T*` rows have **blank `script_reference`**. |
| 6 | `Lê Hà/Nam 50/M50` *(new `ebb8e1c`)* | **10** | **0** | **0** *(missing from all manifests)* | `N` + `COMMON` | WebM/Opus (`.wav`) | **UNPROCESSED**: `M50_C01..05_r`, `M50_N01..05_r` (age 50, Bắc / Quảng Ninh). |
| 7–10 | `Lê Hà/Nữ 20/{B, B1, B2, B3}` | 80 × 4 = **320** | **320** | `320` (`unannotated`) | `B` + `COMMON` | Opus (`B,B3`) / AAC (`B1,B2`) | Processed; `B2` is Northern (Hải Phòng); `B3` has **20 `C*` rows blank**. |
| 11 | `Lê Hà/Nữ 20/B7` | **80** | **0** | **0** *(missing)* | `B` + `COMMON` | WebM/Opus (`.wav`) | **UNPROCESSED**: raw + `metadata.json` + `B7.zip` ready; `in_manifest=False`. |
| 12 | `Lê Hà/Nữ 20/B8` | **79** | **0** | **0** *(missing)* | `B` + `COMMON` | WebM/Opus (`.wav`) | **UNPROCESSED**: missing `B_B_08_n.wav`; **`B_B_09_r.wav` speaks `B_08`**. |
| 13–16 | `Lê Hà/Nữ 30/{F30_01..F30_04}` | 70 × 4 = **280** | **280** | `280` (`unannotated`) | `T` + `COMMON` | WebM/Opus (`.wav`) | Processed; `200` `F30_T*` rows **blank**; `F30_04` is **81% end-cut**. |
| 17 | `Lê Hà/Nữ 30/F30_05` | **70** | **0** | **0** *(intentionally excluded)* | `T` + `COMMON` | WebM/Opus (`.wav`) | **WITHDRAWN (`withdrawn_subject`)**: raw archive only; **do NOT process or train**. |
| 18 | `Lê Hà/Nữ 50/F50` *(new `ebb8e1c`)* | **10** | **0** | **0** *(missing from all manifests)* | `N` + `COMMON` | WebM/Opus (`.wav`) | **UNPROCESSED**: **`realAge: 62`** (Bắc / Quảng Ninh); `F50_C01_n`, `C02..05_r`, `N01..05_r`. |
| 19 | `Female 30` (`X_F30`) | **71** | **71** | `71` (`unannotated`) | `T` + `COMMON` | AAC/M4A | Includes `F30_T08_n_wrong-order.m4a`; `51` `T*` rows **blank**; 31 noisy (<30 dB). |
| 20 | `Male 30` (`X_M30`) | **25** | **25** | `25` (`unannotated`) | `T` (`T01..T25`) | AAC/M4A | Named `Mơ Nướng.m4a`…`25.m4a`; `script_reference` **blank** despite matching `T01..T25`. |
| 21 | `Hoàng Tuấn/Nam 20 tuổi` | **70** | **70** | `30 r` (`pending_review`) + `30 n` (`pending_transcripts`) + `10` (`Nam_C`) | `A` + `COMMON` | `.aac` (48 kHz) | Covered in `data/annotations.json`; 36 end-truncated takes. |
| 22 | `Hoàng Tuấn/Nữ 20 tuổi` | **10** | **10** | `10` (`excluded` as `Nu_C` alias) | `COMMON` | `.m4a` (AAC) | **Duplicate audio**: byte-identical (PCM/MD5) to `Phương Uyên/Nữ 20 tuổi/B_C01..10_r`. |
| 23 | `Phương Uyên/Nữ 20 tuổi` | **160** | **160** | `50 r` + `50 n` + `60 (1)` (`unannotated`) | `A` (60) + `B` (100) | `.m4a` (AAC) | `B` in benchmark; `A_*_(1)` are separate takes (68% end-cut); likely same speaker (`F0` ~211 Hz). |
| 24–25 | `Phương Uyên/Trẻ con/{Nam 10, Nữ 10}` | 25 + 25 = **50** | **50** | `50` (`unannotated` as `KID_*`) | **`K`** + `COMMON` | `.m4a` (AAC) | **CRITICAL**: `A_01..15_r` clips actually read **Script `K`**, but manifest labeled **30 rows with Script `A`**! |
| 26 | `Phương Uyên/Giọng clone` | **7** | **7** | **0** *(excluded)* | Synthetic | WAV + M4A | Synthetic celebrity clones (`Trường Giang`, `Trần Thành`); **keep excluded**. |
| **Total** | **26 Raw Directories** | **1,553** | **1,304** | `90 + 80 + 10 + 1,117 = 1,297` (+7 clone = 1,304) | — | — | **1,466 unique usable real-voice clips** once `B7, B8, M50, F50` (`+179`) are converted and `Giọng clone` (`-7`) + `Nu_C` (`-10`) are excluded (`1,287 + 179 = 1,466`). |

*(Note: [audio_inventory.csv](../audio_inventory.csv) still lists the pre-`ebb8e1c` snapshot of `4,469` rows / `1,533` raw files — it does not yet reflect the `+20` `M50`/`F50` files nor their `2` archives `M50.zip`/`F50.zip`.)*

---

## 3. Current State of `src/data/stt/` Manifests & Tools

All ASR dataset tracking on `feat/data` resides under `src/data/stt/`:

- **Canonical Tracked Inventories:**
  - [stt_dataset_manifest.csv](../src/data/stt/manifests/stt_dataset_manifest.csv): **1,304 rows** matching the `1,304` processed WAVs (prior to `B7`, `B8`, `M50`, `F50`).
  - [download_manifest.csv](../src/data/stt/manifests/download_manifest.csv): **1,867 rows** recording Drive provenance, MD5s, and durations (also prior to `M50`/`F50` — see [LE_HA_U50_IMPORT_REPORT.md](../data/raw/archives/L%C3%AA%20H%C3%A0/LE_HA_U50_IMPORT_REPORT.md)).
- **Fine-Tuning Splits Under `src/data/stt/finetuning/datasets/`:**
  - [train/metadata.csv](../src/data/stt/finetuning/datasets/train/metadata.csv), [validation/metadata.csv](../src/data/stt/finetuning/datasets/validation/metadata.csv), [test/metadata.csv](../src/data/stt/finetuning/datasets/test/metadata.csv): **0 rows each** — intentionally emptied until human verification completes (enforced by [validate_dataset.py](../src/data/stt/finetuning/scripts/validate_dataset.py)).
  - [pending_review/metadata.csv](../src/data/stt/finetuning/datasets/pending_review/metadata.csv): **90 rows** (`_r` + `Nam_C` pilot candidates, all `verification_status=pending_review`).
  - [pending_transcripts/metadata.csv](../src/data/stt/finetuning/datasets/pending_transcripts/metadata.csv): **80 rows** (Speaker `A`/`B` `_n` natural takes, all `transcript_status=pending_transcription`, empty `verbatim_transcript`).
  - [excluded/metadata.csv](../src/data/stt/finetuning/datasets/excluded/metadata.csv): **10 rows** (`Nu_C01..10`, `excluded_duplicate` of `B_C01..10_r`).
  - [unannotated/metadata.csv](../src/data/stt/finetuning/datasets/unannotated/metadata.csv): **1,117 rows** across all newer batches (`Female 30`, `Male 30`, `Trẻ con`, `A`, `A2–A4`, `B`, `B1–B3`, `M30`, `F30_01–04`, `PU (1)`), **all `pending_transcription`** (`16` columns cleanly aligned). Notice **`B7`, `B8`, `M50`, and `F50` (`179` files) are not in this CSV yet**.
- **Existing Review & Validation Scripts:**
  - [validate_dataset.py](../src/data/stt/finetuning/scripts/validate_dataset.py): Read-only integrity validator verifying disk paths, 16 kHz mono PCM-16 WAV properties, cross-split MD5 uniqueness, and verification gates. **Current Windows run result:** `1,272` paths OK, `25` `missing audio_path` errors on `Male 30/Mơ Nướng*.wav` (explained by NFD vs. NFC Unicode mismatch in §4.6), and `1` expected warning (`supervised splits are EMPTY`).
  - [review_tool.py](../src/data/stt/finetuning/scripts/review_tool.py): CLI reviewer built for macOS (`afplay`). For Windows / team-wide label fixing, follow the standalone browser SPA architecture in [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md).

---

## 4. Concrete Manifest & Audio-vs-Label Errors Blocking Fine-Tuning

Auditing both [unannotated/metadata.csv](../src/data/stt/finetuning/datasets/unannotated/metadata.csv) on `feat/data` and the `1,726`-utterance `PhoASR-whisper-small` predictions (`origin/feat/fine-tuning:experiments/results/eval_epoch1_test_real/predictions.csv`) isolates **six verified error classes**:

### 4.1 Wrong & Missing `script_reference` in `unannotated/metadata.csv` (`376` Rows Broken Locally on `feat/data`)

1. **`Phương Uyên/Trẻ con` (`30` rows have WRONG labels):** Files `A_01..15_r.m4a` in `Nam 10` (`KID_M10_*`) and `Nữ 10` (`KID_F10_*`) are assigned **Adult Script `A_01..15`** in `script_reference`, **but the audio actually reads Child Script `K01..K15`** (confirmed directly in the CSV's `model_prediction` column!):
   - `KID_M10_A_01_r`: Assigned *"Chào bạn, cho mình hỏi chỗ đăng ký khám ở đâu vậy?"* (`A_01`) vs. `model_prediction` *"Robot ơi, chỗ khám cho dễ con ở đâu?"* (**true prompt: `K01`**).
   - `KID_M10_A_02_r`: Assigned *"Mình khám lần đầu thì phải làm thủ tục gì trước?"* (`A_02`) vs. `model_prediction` *"Con bị sốt, mẹ bảo đi khám như ở đâu ạ?"* (**true prompt: `K02`**).
   - `KID_M10_A_04_r`: Assigned *"Mình quên mang thẻ bảo hiểm..."* (`A_04`) vs. `model_prediction` *"Ngô bốt ơi, con bị lạc mẹ rồi"* (**true prompt: `K04`**).
   *(Meanwhile `KID_*_A_C01..10_r` (`20` rows) correctly use `C01..C10`.)*
2. **`301` Age-30 `T01..T25` rows are blank:** `Female 30` (`51` `F30_T*`), `Lê Hà/Nam 30/M30` (`50` `M30_T*`), and `Lê Hà/Nữ 30/F30_01..04` (`200` `F30_T*`) all have empty `script_reference`, even though their exact prompt text table (`T01..T25`) exists in `origin/feat/fine-tuning:configs/voice_scripts.json`.
3. **`Male 30` (`Mơ Nướng.m4a` … `Mơ Nướng 25.m4a`, `25` rows) solved:** Previously considered unmapped free-speech ([SCRIPT_MAPPING_AUDIT.md](../src/data/stt/finetuning/reports/SCRIPT_MAPPING_AUDIT.md)), but checking `model_prediction` inside `unannotated/metadata.csv` proves **`Mơ Nướng` (=1) through `Mơ Nướng 25` match Script `T01` through `T25` in exact numeric order** (e.g., `Mơ Nướng 10` $\to$ *"Phòng chụp cộng hưởng từ ở đâu?"* = `T10`; `Mơ Nướng 11` $\to$ *"Khoa da liễu đi lối nào?"* = `T11`; `Mơ Nướng 12` $\to$ *"Dẫn hai mẹ con tôi lên khoa vũ sản với"* = `T12`).
4. **`Lê Hà/Nữ 20/B3` (`20` rows):** Common prompts `B_C01_n_dup4` … `B_C10_r_dup4` were left with blank `script_reference` despite having identical `C01..C10` texts as `B`, `B1`, `B2`.

### 4.2 Systematic Natural-Mode (`_n`) Script-vs-Spoken Paraphrase Mismatch

- Speakers in `_n` mode were encouraged to paraphrase and add fillers (*ờ, dạ, cho tôi hỏi, nha, ạ*), so static prompt scripts **do not match spoken audio**.
- Across `823` `_n` utterances evaluated on `origin/feat/fine-tuning`, only **51.0%** match script text verbatim; **197 files (23.9%) have WER $\ge 0.30$** and **59 files have $\ge 3$ extra spoken words** (e.g., `PU_F20_A__C06_n`: Script *"Nhà thuốc ở đâu?"* vs. spoken *"Cho tôi hỏi nhà thuốc nằm ở đâu vậy?"*, **WER 125%**; `PU_F20_B__C10_n`: *"Cảm ơn nhé."* vs. *"Ok, ok, mình cảm ơn."*, **WER 133%**).

### 4.3 Shifted / Reordered Read-Mode (`_r` / `_n`) Takes

- **`Lê Hà/Nữ 20/B8/B_B_09_r.wav`:** In folder `B8` (`79/80` files, missing `B_B_08_n.wav`), file `B_B_09_r.wav` is named/indexed as `B_09` (*"Chỗ ngồi chờ khám ở đâu ạ?"*), **but the speaker recorded `B_08` verbatim** (*"Em cần nộp phiếu chỉ định ở đâu ạ?"* — **100% match to `B_08`**, **86% WER** against `B_09`), while `B_B_09_n.wav` matches `B_09`.
- **`Female 30/F30_T08_n_wrong-order.m4a`:** Filename flags clause swapping in spoken audio (*"muốn đăng ký nhanh thì khám ở đâu?"* vs. Script `T08` *"muốn khám nhanh thì đăng ký ở đâu?"*).

### 4.4 Boundary Truncation Cutting Off Label Words (`~18%` of Clips)

- **End truncation (`< 0.1 s` trailing silence):** Concentrated heavily in **`LH_F30_04` (57/70 = 81%)** and **`PU_F20_A` (54/80 = 68%)**, cutting off final syllables/particles present in the script label.
- **Start truncation (`< 0.1 s` leading silence):** Clips initial words in short takes (e.g., `LH_A3__C01_r` missing *"Cho tôi"*, `LH_B1__C10_r` missing *"Cảm"*).

### 4.5 Low-SNR Noise & Off-Script Recordings

- **`LH_A3` (`Lê Hà/Nam 20/A3`, 80 files, SNR ~23 dB):** Exhibits **30.92% `_r` WER** and **52.70% `_n` WER** (including `LH_A3__C06_n` at 1.08 s saying *"Dạ vâng"* for *"Nhà thuốc ở đâu?"*, and `LH_A3__C08_n` failing completely).
- **Incomplete / Special Files:** `A4` has only `1/80` takes (`A_A_01_r.wav`); `M50`/`F50` have only `10/70` prompts recorded (`C01..05` + `N01..05`).

### 4.6 Container & Text-Normalization Pitfalls

- **Mislabelled `.wav` containers (`~790+` files):** All `Lê Hà` browser-exported `.wav` files (including `B7`, `B8`, `M50`, `F50`) are **48 kHz WebM/Opus or AAC/M4A** streams under `.wav` extensions; `soundfile` / `scipy.io.wavfile` cannot read the raw files directly without `ffmpeg`/PyAV decoding ([convert_audio.py](../scripts/convert_audio.py)).
- **Digits vs. spoken Vietnamese numbers:** Script texts contain digits (`304`, `205`, `112`), whereas speakers read *"ba lẻ bốn"*, *"ba không bốn"*, or *"hai trăm linh lăm"* — training decoder targets must use spoken number text (or explicit normalization) so Whisper is not penalized for valid orthography.
- **Unicode NFD vs. NFC path mismatch (`25` `Male 30` files on Windows/Linux):** On macOS APFS, [unannotated/metadata.csv](../src/data/stt/finetuning/datasets/unannotated/metadata.csv) recorded the `25` `Male 30/Mơ Nướng*.wav` paths in **NFD** (decomposed Unicode), while Git on Windows NTFS checks out the `25` `.wav` files in **NFC** (`Mơ Nướng 10.wav` exists on disk, `NFC=True`). As a result, [validate_dataset.py](../src/data/stt/finetuning/scripts/validate_dataset.py) currently reports **25 `missing audio_path` errors** on Windows (`1,272 OK`, `25 FAIL`) until manifest strings are normalized to NFC (`unicodedata.normalize("NFC", ...)`).
- **`F50` folder vs. age metadata:** `Lê Hà/Nữ 50/F50/metadata.json` records `realAge: 62` — downstream demographic grouping must inspect `metadata.json` rather than folder name.

---

## 5. Prioritized Action Plan for the Next Agent on `feat/data`

1. **Pull Prompt Definitions (`configs/voice_scripts.json`):** Bring `origin/feat/fine-tuning:configs/voice_scripts.json` onto the audio workspace so every `C`, `K`, `A`, `B`, `T`, `N`, `G` script code maps cleanly to canonical text and intent. *(Optionally import the 7 `APP_*` speakers from `origin/feat/fine-tuning:data/raw/minio_app_voice/` if expanding speaker diversity beyond `feat/data`.)*
2. **Convert the `179` Unprocessed Real-Voice Files (`B7`, `B8`, `M50`, `F50`):** Decode via `ffmpeg`/PyAV to 16 kHz, mono, PCM-16 WAVs inside [src/data/stt/processed/real_voice/wav/](../src/data/stt/processed/real_voice/wav/) (maintaining speaker folders; **do NOT touch `F30_05` or mix `Giọng clone`**), and normalize speech loudness consistently (`-23 dBFS`).
3. **Fix Deterministic Manifest & Label Bugs First:**
   - Re-populate `30` `Phương Uyên/Trẻ con` (`A_01..15` $\to$ **`K01..K15`**), `301` blank `T01..T25` rows, `25` `Male 30` (`Mơ Nướng`..`Mơ Nướng 25` $\to$ **`T01..T25`**), and `20` blank `B3` `C01..10` rows, plus add the `179` new rows from `B7`, `B8`, `M50`, `F50`.
   - Re-tag `Lê Hà/Nữ 20/B8/B_B_09_r.wav` from `B_09` to `B_08` (after audio confirmation) and verify `F30_T08_n_wrong-order.m4a`.
4. **Run GPU `PhoASR-whisper-small` Discrepancy Audit + HTML Human Review ([ASR_LABEL_HUMAN_FIX_WORKFLOW.md](ASR_LABEL_HUMAN_FIX_WORKFLOW.md)):**
   - Run `models/PhoASR-whisper-small` via `.\.venv\Scripts\python.exe` (RTX 4060 GPU) on all **1,466** unique real-voice WAVs (excluding `Nu_C` duplicates and `Giọng clone`).
   - Flag every utterance with word similarity $< 0.85$, all `_n` takes, `LH_A3`, `Male 30`, and `< 0.1 s` boundary-truncated takes into a standalone browser HTML reviewer (`asr_review.html`) supporting `keep` / `edit` (verbatim transcription) / `drop` (corrupted/clipped/unintelligible).
5. **Reconcile Verified Manifest & Validate:**
   - Apply exported JSON decisions (`keep`/`edit`/`drop`) to emit verified `train` / `validation` / `test` splits (strictly speaker-disjoint AND keeping held-out prompts separated), normalize numbers to spoken forms on training targets, refresh [audio_inventory.csv](../audio_inventory.csv), and run [validate_dataset.py](../src/data/stt/finetuning/scripts/validate_dataset.py) to confirm **0 errors** before fine-tuning.
