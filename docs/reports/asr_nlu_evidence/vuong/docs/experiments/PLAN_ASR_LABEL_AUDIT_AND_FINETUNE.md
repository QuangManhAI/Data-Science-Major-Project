# PLAN_ASR_LABEL_AUDIT_AND_FINETUNE.md — DL-Assisted Label Audit, Sharded HTML v2 & Speaker-Disjoint ASR Fine-Tuning Plan

- **Motivation/Background**: On branch `feat/data` (`ebb8e1c`), the hospital voice corpus has scaled to **1,466 unique usable real-voice recordings** across **22 real speakers**, yet all supervised splits (`train`, `validation`, `test`) remain empty because of `376` broken/blank script references, `~50%` natural-mode (`_n`) paraphrases, shifted takes (`B8/B_B_09_r.wav`), `~18%` boundary-truncated clips, noisy takes (`LH_A3`), and digit-vs-spoken Vietnamese number mismatches. Reviewing ~1,500 clips naively in a v1 browser HTML tool is too slow, requiring a Deep Learning jury to triage easy matches and pre-draft paraphrases before focused human verification and parameter-efficient LoRA fine-tuning.
- **Purpose**: Establish the authoritative, end-to-end two-phase blueprint for (1) deterministic manifest repair, RTX 4060 2-family DL cross-checking, and 4-teammate sharded HTML v2 relabeling, followed by (2) strictly speaker-disjoint single-variable LoRA ASR fine-tuning experiments (`EXP-01` – `EXP-05`).
- **Overview Pipeline**: Stage 0 pulls canonical prompt scripts and converts the `179` pending recordings (`B7`, `B8`, `M50`, `F50`); Stage 1 runs a 2-family ASR jury (`PhoASR-whisper-small` + hotword-biased `Zipformer-30M-RNNT-6000h`) plus acoustic boundary/SNR gates; Stage 2 routes locked `Val`/`Test` speakers and `Train` disagreements into 4 teammate HTML v2 shards; Stage 3 reconciles human JSON decisions and `Train` consensus into validated splits; Stage 4 executes `EXP-01` – `EXP-05` on local RTX 4060 (8 GB VRAM).
- **Detailed Plan**: §1 Problem Diagnosis & ZAIC 2026 Transfers; §2 Speaker-Disjoint Dataset Partition & Governance; §3 Phase 1 Architecture (Repair, DL Jury & HTML v2); §4 Phase 2 Controlled Experiment Matrix (`EXP-01` – `EXP-05`); §5 Execution Checklist, Reproduction & Risk Mitigation.
- **References**: [AUDIO_DATA_STATE_SUMMARY.md](../AUDIO_DATA_STATE_SUMMARY.md), [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../ASR_LABEL_HUMAN_FIX_WORKFLOW.md), [STT_FINETUNING_READINESS_REPORT.md](../../src/data/stt/STT_FINETUNING_READINESS_REPORT.md), [NATURAL_SPEECH_GT_REPORT.md](../../src/data/stt/NATURAL_SPEECH_GT_REPORT.md), [validate_dataset.py](../../src/data/stt/finetuning/scripts/validate_dataset.py), [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../../agents/rules/NAMING_CONVENTION.md), [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md), [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md), [EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md), [README.md](README.md).
- **Created**: 2026-12-01T06:53:00+07:00
- **Last Updated**: 2026-12-21T09:30:00+07:00

---

[STATUS: ARCHIVED]

## Table of Contents

- [1. Problem Diagnosis & Knowledge Transferred from ZAIC 2026](#1-problem-diagnosis--knowledge-transferred-from-zaic-2026)
- [2. Speaker-Disjoint Dataset Partition & Verification Governance](#2-speaker-disjoint-dataset-partition--verification-governance)
- [3. Phase 1 Architecture — Automated Repair, RTX 4060 DL Jury & 4-Shard HTML v2](#3-phase-1-architecture--automated-repair-rtx-4060-dl-jury--4-shard-html-v2)
- [4. Phase 2 Controlled Experiment Matrix (`EXP-01` – `EXP-05`)](#4-phase-2-controlled-experiment-matrix-exp-01--exp-05)
- [5. Execution Checklist, Reproduction Commands & Risk Mitigation](#5-execution-checklist-reproduction-commands--risk-mitigation)

---

## 1. Problem Diagnosis & Knowledge Transferred from ZAIC 2026

### 1.1 Why Naive HTML Auditing of `1,466` Clips Fails

Per [AUDIO_DATA_STATE_SUMMARY.md](../AUDIO_DATA_STATE_SUMMARY.md), `feat/data` (`ebb8e1c`) contains **1,553 raw files** across 26 speaker folders, yielding **1,466 unique usable real-voice utterances** once we convert the `179` unprocessed files (`B7`: 80, `B8`: 79, `M50`: 10, `F50`: 10) and exclude invalid subsets (`LH_F30_05` withdrawn 70, `Giọng clone` synthetic 7, `HT_F20/Nu_C` MD5-duplicate 10). Feeding raw script labels directly into a v1 HTML reviewer (such as ZAIC's single-model `zipformer_review.html`) would waste ~80% of human reviewer time because six distinct issues are conflated:

1. **Deterministic Manifest Bugs (`376` rows + Unicode mismatch):** `30` `Trẻ con` (`A_01..15_r`) clips labeled as Adult Script `A` instead of Child Script `K01..K15`; `301` Age-30 `T*` rows left blank; `25` `Male 30/Mơ Nướng*` rows left blank (plus NFD-vs-NFC path mismatch on Windows); `20` `LH_B3` `C*` rows left blank. Code resolves **100%** of these before inference.
2. **Valid Natural-Mode (`_n`) Paraphrases (`~50%` of `_n` takes):** Speakers ad-libbed polite hospital phrasing (*"Cho tôi hỏi nhà thuốc nằm ở đâu vậy?"* instead of script *"Nhà thuốc ở đâu?"*). Pre-filling the textarea with the *script* forces reviewers to re-type full sentences instead of clicking a verified ASR draft.
3. **Shifted / Misindexed Takes:** E.g., `B8/B_B_09_r.wav` speaking `B_08` verbatim (`86%` WER against `B_09`, `100%` match to `B_08`) and `Female 30/F30_T08_n_wrong-order.m4a`.
4. **Boundary Truncation (`~18%` of clips):** Heavy trailing-silence cutoffs (`< 0.1 s`) in `LH_F30_04` (81%) and `PU_F20_A` (68%), plus leading cutoffs in short takes (`LH_A3__C01_r`).
5. **Low-SNR & Incomplete Takes:** `LH_A3` (80 clips, ~23 dB SNR, >30% `_r` WER / >52% `_n` WER) and short/empty misfires.
6. **Digit-vs-Spoken Orthography:** Scripts contain digits (`"304"`, `"205"`, `"112"`), whereas speakers utter *"ba lẻ bốn"*, *"hai trăm linh lăm"*, or *"ba lẻ tư"*.

### 1.2 Four Empirical Transfers from ZAIC 2026

| ZAIC 2026 Empirical Finding | Direct Application in `Robo-helper-in-Hospital` |
|---|---|
| **1. Orthogonal ASR Architectures Catch Different Failures** (`Whisper` vs. `ChunkFormer/Zipformer`) | Whisper-family encoder-decoders ([PhoASR-whisper-small](../../models/PhoASR-whisper-small/)) have strong Vietnamese LM priors—making them accurate on clean grammar **but prone to hallucinating cut-off endings or looping YouTube subtitles** under noise. Frame-synchronous `Zipformer-30M-RNNT-6000h` (`sherpa-onnx` + hospital hotwords) **cannot hallucinate unuttered tokens**: when an audio ends abruptly, Zipformer stops at the exact cut syllable, exposing truncation via `len(Whisper) > len(Zipformer)` + low trailing silence. |
| **2. Strict Val-Only Tuning & Locked Final Test** (`RUN_FINAL_TEST_EVAL = False`) | All prompt-matching thresholds, LoRA ranks, SpecAugment settings, and acoustic drop rules are tuned exclusively on **Validation**. **Test** remains locked and untouched until a single winning checkpoint is chosen in `EXP-05`. |
| **3. Label Cleanliness & Target Alignment Dominate Model Complexity** | Cleaning label noise and aligning training target orthography (exact **spoken Vietnamese words** for training targets, paired with deterministic digit normalization during evaluation) yields larger, cleaner WER gains than aggressive hyperparameter tuning on noisy text. |
| **4. Regularized LoRA Beats Full Fine-Tuning on Small Corpora** | With ~1.5–2 hours of domain speech across `Train`, full fine-tuning severely overfits voice characteristics and short phrases. Rank-bounded LoRA (`r=16, alpha=32`) + SpecAugment preserves base Vietnamese generalization while adapting hospital vocabulary and speaker accents. |

---

## 2. Speaker-Disjoint Dataset Partition & Verification Governance

### 2.1 Locked 22-Speaker Split (`1,466` Candidate Pool)

To guarantee honest speaker generalization and eliminate the prompt-group bottleneck documented in [STT_FINETUNING_READINESS_REPORT.md](../../src/data/stt/STT_FINETUNING_READINESS_REPORT.md), speakers are partitioned **before** any label review begins so that **100% of `Validation` and `Test` clips receive human verification**:

| Split | Target Volume | Speakers Included (`speaker_id`) | Demographics & Scripts Covered | Supervision & Verification Policy |
|---|---:|---|---|---|
| **Train** | ~1,146 clips (`16` speakers) | `LH_A` (80), `LH_A2` (80), `LH_A3` (80, ~23 dB noisy), `LH_A4` (1), `HT_M20` (70, Male 20), `LH_B` (80), `LH_B1` (80), `LH_B2` (80, Hải Phòng), `LH_B3` (80), `LH_B7` (80), `LH_F30_01..04` (280), `LH_M30` (70), `KID_M10` (25, Boy 10) | Male/Female 20–30, Boy 10 (`K`), multi-region; `A, B, T, K, COMMON` | **Tier 1 & 2 auto-accepted** via 2-model consensus (`norm_sim >= 0.95` + clean acoustics) + **5% spot-check**; **Tier 3 & 4** routed to HTML v2 (~200–250 clips). |
| **Validation** | **160 clips** (`3` unseen speakers) | `LH_B8` (79, Female 20), `X_F30` (71, Female 30, noisy mix), `LH_M50` (10, Male 50, Bắc/Quảng Ninh) | Female 20, Female 30, Older Male 50; `B, T, N, COMMON` | **100% Human-Verified in HTML v2** (`human_verified=1`). Used exclusively for checkpoint selection, `EXP-01..EXP-04`, and error analysis. |
| **Test** *(Locked)* | **160 clips** (`4` unseen speakers) | `PU_F20` (100 benchmark `B` + `COMMON` takes; `60` `A_*_(1)` end-cut duplicates excluded/quarantined), `X_M30` (25, `Mơ Nướng`), `KID_F10` (25, Girl 10), `LH_F50` (10, **`realAge: 62`**, Bắc/Quảng Ninh) | Female 20, Male 30, Girl 10 (`K`), Older Female 62 (`N`); `B, T, K, N, COMMON` | **100% Human-Verified in HTML v2** (`human_verified=1`). **Strictly locked** (`RUN_FINAL_TEST_EVAL = False`) until `EXP-05`. |
| **Excluded** | `87+` excluded | `LH_F30_05` (`70`, `withdrawn_subject`), `Giọng clone` (`7`, synthetic), `HT_F20/Nu_C` (`10`, MD5-identical to `B_C01..10_r`), plus `PU_F20/A_*_(1)` (`60`) and HTML-dropped corrupted audio | Withdrawn, synthetic, duplicate, or unintelligible audio | Never placed in `train`, `validation`, or `test`. Tracked in [excluded/metadata.csv](../../src/data/stt/finetuning/datasets/excluded/metadata.csv) with `excluded_reason`. |

### 2.2 Required Governance Updates to `validate_dataset.py`

When reconciling Phase 1 outputs, [validate_dataset.py](../../src/data/stt/finetuning/scripts/validate_dataset.py) must be updated from the legacy 2-speaker prompt-disjoint rules to reflect our 22-speaker corpus:

1. **Speaker-Disjoint Enforcement (Replaces Check #7 Prompt-Group Split Prohibition):** Assert `speakers(train) ∩ speakers(validation) ∩ speakers(test) == ∅`. Because all 22 speakers share standard hospital prompts (`COMMON`, `A`, `B`, `T`, `N`, `K`), prompt overlap is expected—add a secondary tag (`seen_prompt` vs. `unseen_prompt`, e.g., `N01..05` and `K01..15` eval slices) instead of failing validation on shared `prompt_group` codes.
2. **Split-Aware Verification Gate (Updates Check #5):**
   - On **`validation` and `test`**: strictly require `human_verified == "1"` and `verification_status in {"verified_match", "verified_corrected", "transcribed", "verified"}`.
   - On **`train`**: allow either human verification (`human_verified == "1"`) OR 2-model consensus verification (`verification_status == "consensus_verified"`, `transcript_source == "dl_jury_2model_v1"`, non-empty `transcript`, valid timestamp).
3. **NFC Path & MD5 Deduplication Preserved:** Keep Checks #2 and #4 strict after normalizing all CSV paths via `unicodedata.normalize("NFC", ...)` so `Male 30/Mơ Nướng*.wav` passes on Windows, macOS, and Linux.

---

## 3. Phase 1 Architecture — Automated Repair, RTX 4060 DL Jury & 4-Shard HTML v2

```mermaid
flowchart TD
    Raw["26 Raw Folders on feat/data (1,553 files)"] --> Excl["Exclude F30_05 (withdrawn: 70), Giọng clone (7), Nu_C dupes (10)"]
    Excl --> Ingest["Stage 0: PyAV Convert B7, B8, M50, F50 (+179 WAVs) + Pull voice_scripts.json"]
    Ingest --> DetFix["Auto-Fix 376 Broken Manifest Rows (KID K01..15, 301 T*, 25 Mơ Nướng NFC, 20 B3 C*)"]
    DetFix --> Pool["1,466 Clean Candidate WAVs (16 kHz mono PCM-16) + Split Lock (16 Train / 3 Val / 4 Test spk)"]

    Pool --> ModelA["Model A (Encoder-Decoder): PhoASR-whisper-small on RTX 4060"]
    Pool --> ModelB["Model B (Frame-Sync RNN-T): sherpa-onnx Zipformer-30M-6000h + Hospital Hotwords"]
    Pool --> Acoustic["Acoustic Gate: Leading/Trailing Silence (<0.1s cut), Duration, SNR"]

    ModelA & ModelB & Acoustic --> Jury["Stage 1: Cross-Prompt Shift Detector + Normalized 3-Way Alignment (Script vs A vs B)"]

    Jury --> T1["Train Tier 1 & 2 (~850-920 clips): Model A & B agree >=95% + No Cut -> Auto-Accept (5% spot-check)"]
    Jury --> T2["Val & Test Speakers (~320 clips): 100% Routed to HTML v2 (Consensus Pre-filled for 1-Click Verify)"]
    Jury --> T3["Train Tier 3 & 4 (~200-250 clips): Model Disagreement / End-Cut / Low-SNR -> HTML v2 Edit or Drop"]

    T2 & T3 --> Shards["Stage 2: 4 Self-Contained HTML v2 Shards (Manh / Tuan / Uyen / Vuong, ~135-145 clips each)"]
    Shards --> JSONOut["4 Exported *_decisions.json Files"]
    T1 & JSONOut --> Recon["Stage 3: Reconcile train / validation / test / excluded CSVs + validate_dataset.py (0 errors)"]
    Recon --> FT["Stage 4: Single-Variable Experiments EXP-01..EXP-05 (RTX 4060 LoRA FT + PhoBERT NLU Cascade)"]
```

### 3.1 Stage 0: Deterministic Ingestion & Manifest Repair (`repair_and_ingest_manifests.py` *(planned)*)

1. **Pull Prompt Catalog:** Extract `origin/feat/fine-tuning:configs/voice_scripts.json` (`110` canonical prompts across `COMMON`, `K`, `A`, `B`, `T`, `N`, `G`) into `configs/voice_scripts.json` *(planned)*.
2. **Convert `179` Unprocessed Clips:** Decode `LH_B7` (80), `LH_B8` (79), `LH_M50` (10), and `LH_F50` (10) via `av` (PyAV) to **16 kHz, mono, PCM-16 WAV** (`-23 dBFS` loudness normalization) in `src/data/stt/processed/real_voice/wav/`. *(Handles WebM/Opus streams disguised under `.wav` extensions; never touches `F30_05` or `Giọng clone`.)*
3. **Apply `376` Deterministic Manifest Fixes + Speaker Tags:**
   - Assign `K01..K15` text from `voice_scripts.json` to the `30` mislabeled `KID_M10_A_01..15` / `KID_F10_A_01..15` rows.
   - Populate `301` blank Age-30 `T01..T25` rows (`Female 30`, `LH_M30`, `LH_F30_01..04`).
   - Map `Male 30/Mơ Nướng.wav`..`Mơ Nướng 25.wav` (`25` rows) $\to$ `T01..T25` and normalize all path columns to **Unicode NFC**.
   - Populate `20` blank `LH_B3` `C01..C10` rows and ingest `179` new `B7/B8/M50/F50` rows.
   - Emit unified candidate manifest `src/data/stt/finetuning/manifests/candidates_1466.csv` *(planned)* with locked `proposed_split` per §2.1.

### 3.2 Stage 1: RTX 4060 2-Family DL Jury & Acoustic Triage (`run_dl_jury_audit.py` *(planned)*)

Install `sherpa-onnx` into `.venv` alongside existing `torch` (CUDA), `transformers`, `peft`, `datasets`, `jiwer`, `soundfile`, `librosa`, and `av`. Run three parallel checks on every candidate WAV (~4–6 min total on RTX 4060 8 GB):

1. **Model A (Encoder-Decoder):** Batched fp16 inference using local [PhoASR-whisper-small](../../models/PhoASR-whisper-small/) (`hyp_whisper`).
2. **Model B (Frame-Synchronous RNN-T):** `sherpa-onnx` Vietnamese `Zipformer-30M-RNNT-6000h` (`hyp_zipformer`), optionally boosted with a **hospital hotword file** extracted from `voice_scripts.json` (department names, *"siêu âm"*, *"cộng hưởng từ"*, *"bảo hiểm y tế"*, *"phiếu chỉ định"*).
3. **Acoustic Diagnostics (`soundfile` + energy/RMS envelope):** Compute `duration_s`, `leading_silence_s`, `trailing_silence_s`, `peak_dbfs`, `snr_db_est`, and flag `truncation_flag = (trailing_silence_s < 0.08 and len_tokens(hyp_whisper) > len_tokens(hyp_zipformer)) or leading_silence_s < 0.03`.
4. **Cross-Prompt Shift Detection:** Normalize `script_ref`, `hyp_whisper`, and `hyp_zipformer` using spoken-number equivalence (`scripts/vi_number_norm.py` *(exists on `feat/data` — verify exact normalization call)*) + lowercase + punctuation strip. If `max(sim(script_ref, hyp_A), sim(script_ref, hyp_B)) < 0.60`, compare consensus ASR against **all 110 scripts** in `voice_scripts.json`—automatically detecting takes like `B8/B_B_09_r.wav` (`best_match = B_08`, `sim = 1.00`).
5. **Triage Assignment Rules (`jury_triage_1466.csv` *(planned)*):**
   - `T1_AUTO_KEEP_SCRIPT`: `norm_sim(script, A) >= 0.92` AND `norm_sim(script, B) >= 0.92` AND `not truncation_flag` AND `snr_db_est >= 20`.
   - `T2_CONSENSUS_PARAPHRASE`: Script differs (`_n` paraphrase), **but `norm_sim(A, B) >= 0.95`** AND `not truncation_flag` AND `snr_db_est >= 20` $\to$ consensus transcript selected (`hyp_whisper` with spoken numbers preserved).
   - `T3_DISAGREEMENT_OR_CUT`: `norm_sim(A, B) < 0.95` OR `truncation_flag` OR `cross_prompt_shift` OR `snr_db_est < 20`.
   - `T4_CORRUPT_CANDIDATE`: Both `A` and `B` output `<= 1` token, non-speech noise, or duration `< 0.6 s`.

### 3.3 Stage 2: Sharded HTML v2 Review Workflow (`build_sharded_review_html_v2.py` *(planned)*)

Using the split-aware rule from **§2.1**:
- **`Train` `T1` & `T2` (~850–920 clips):** Auto-accepted as `consensus_verified` (`~5%` random subset = ~45 clips included in HTML for QA calibration).
- **`Validation` (160) + `Test` (160) + `Train` `T3/T4` (~200–240) + `5%` Audit (~45):** Total **~550–585 clips** split evenly into **4 speaker-grouped self-contained HTML v2 shards** (`experiments/results/asr_dl_jury_audit/html_shards/asr_review_{manh,tuan,uyen,vuong}.html` *(planned)*, ~140 clips each, compressed to 32 kbps MP3 Base64 via `av` with lazy `src` loading per [ASR_LABEL_HUMAN_FIX_WORKFLOW.md](../ASR_LABEL_HUMAN_FIX_WORKFLOW.md)).
- **Key UX Improvements Over [`zipformer_review.html`](file:///C:/Users/TDV/Downloads/zipformer_review.html):**
  1. **Smart Pre-Fill:** Pre-fills `textarea` with the **DL Consensus draft** (instead of the mismatched script) whenever `norm_sim(A, B) >= 0.90` on `_n` or shifted clips, enabling **1-click approval**.
  2. **3-Way Word Diff & Copy Pills:** Displays `Script`, `PhoASR`, and `Zipformer` aligned with color diffs (`sub`/`del`/`ins`) plus `[Dùng Nhãn]`, `[Dùng PhoASR]`, `[Dùng Zipformer]` quick-fill buttons.
  3. **Diagnostic Badges:** Shows `[CẮT CUỐI <0.08s]`, `[NHIỄU ~21dB]`, or `[LỆCH KỊCH BẢN -> khớp B_08 98%]`.
  4. **Keyboard Shortcuts & Playback Speed:** `Space` (Play/Pause), `1` (Keep Script), `2` (Confirm Edit Text & Advance), `3` (Drop & Advance), `R` (`1.0x`/`1.35x`). Estimated effort: **~12–15 minutes per teammate**.

### 3.4 Stage 3: Reconciliation & Spoken-Number Target Policy (`reconcile_review_decisions.py` *(planned)*)

1. Ingest the 4 exported JSON files (`asr_review_{manh,tuan,uyen,vuong}_decisions.json`) + `Train` `T1/T2` consensus rows.
2. Convert any `T1` retained script digits (`"304"`, `"205"`, `"112"`) to the **exact spoken Vietnamese words confirmed by the acoustic jury** (e.g., *"ba lẻ bốn"* vs. *"ba không bốn"*), so Whisper's decoder targets match acoustic reality cleanly.
3. Write populated CSVs into `train`, `validation`, `test`, and `excluded` under `src/data/stt/finetuning/datasets/` and run [validate_dataset.py](../../src/data/stt/finetuning/scripts/validate_dataset.py) asserting **0 errors**.

---

## 4. Phase 2 Controlled Experiment Matrix (`EXP-01` – `EXP-05`)

All Phase 2 experiments strictly obey the **Single-Variable Principle** ([MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md) §5, [EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md)) and report metrics using the mandatory **5W1H** protocol ([RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md)). Checkpoint logs, configs, and weights follow [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md) under `experiments/runs/<YYYYMMDD_HHMMSS>_<run_name>/`.

### 4.1 Evaluation Metrics (5W1H Specification)

| Metric | 5W1H Definition |
|---|---|
| `verbatim_norm_wer` / `cer` | **What:** Word/Character Error Rate after lowercase + punctuation strip (no digit rewriting). **Why:** Measures exact verbatim transcription quality on clean human-verified `_r` and `_n` references. **How:** `jiwer.wer` / `jiwer.cer` on `Validation` (`N=160`) and sliced by `seen_prompt` vs. `unseen_prompt`, `_r` vs. `_n`. |
| `numnorm_wer` / `cer` | **What:** WER/CER after applying deterministic Vietnamese spoken-number-to-digit normalization on *both* reference and hypothesis. **Why:** Prevents functionally equivalent orthographies (*"ba lẻ bốn"* vs. *"304"*) from inflating clinical navigation error rates. **How:** `vi_number_norm` post-processing prior to `jiwer`. |
| `hospital_entity_recall` | **What:** Exact recall over critical clinical entities (departments, room numbers, procedures, e.g., *"cộng hưởng từ"*, *"304"*, *"bảo hiểm y tế"*). **Why:** Measures whether patient-facing navigation commands preserve actionable entities even with filler differences. **How:** Regex/lexicon match after `vi_number_norm`. |
| `downstream_intent_acc` | **What:** End-to-end Top-1 intent accuracy when ASR output feeds [phobert-intent](../../models_finetuned/phobert-intent/). **Why:** Verifies real robot task completion rather than pure text WER alone. **How:** Compare `PhoBERT(ASR_hyp)` vs. `PhoBERT(Gold_GT)` across all 19 intents. |
| `rtf_rtx4060` | **What:** Real-Time Factor (`inference_time_s / audio_duration_s`) on local **NVIDIA RTX 4060 Laptop GPU (8 GB)**. **Why:** Ensures deployable real-time latency (`RTF < 0.20`) on the robot's onboard/tethered GPU. **How:** Warmed-up fp16 batch-1 timing across `Validation`. |

### 4.2 Single-Variable Experiment Table (`EXP-01` – `EXP-05`)

> [!NOTE]
> **Hardware Guardrail (8 GB RTX 4060 Laptop GPU):** All training runs fix `torch_dtype=fp16` (or `bf16` if supported), `gradient_checkpointing=True`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=2` (effective `bs=16`), `warmup_ratio=0.1`, `weight_decay=0.01`, `seed=42`, `eval_strategy="epoch"`, and `load_best_model_at_end=True` on **`Validation` `numnorm_wer`**.

| Exp ID | Title & Objective | Single Variable Changed | Held Constant | Conditions Compared & Success Criteria |
|---|---|---|---|---|
| **`EXP-01`** | **Zero-Shot Multi-Architecture Baseline** | Inference backbone (`PhoASR-whisper-small` vs. `Zipformer-30M-RNNT` plain vs. `Zipformer-30M-RNNT + Hospital Hotwords`) | Gold Human-Verified `Validation` (`N=160`), decoding norm, RTX 4060 fp16 | Measure `_r` vs. `_n`, `seen_prompt` vs. `unseen_prompt`, and `numnorm_wer` + `hospital_entity_recall`. Establishes zero-shot floor to beat (`target: beat best zero-shot Val numnorm_wer by >= 30% relative`). |
| **`EXP-02`** | **Data-Centric Label Cleaning Ablation** | Training supervision labels (`Raw Uncleaned Script Labels` vs. `Phase 1 DL-Jury + HTML v2 Cleaned Verbatim/Consensus Labels`) | `PhoASR-whisper-small` LoRA (`r=16, alpha=32, dropout=0.05`, `q/k/v/out_proj`), `lr=1e-4`, `epochs=5`, frozen encoder | Evaluates the exact WER gain purely from fixing the 6 label blockers on identical 16-speaker `Train` audio. **Hypothesis:** Cleaned labels reduce `Validation` `_n` hallucination & cut `numnorm_wer` by `>= 5.0 pp` vs. raw-script LoRA. |
| **`EXP-03`** | **Adaptation Capacity & Regularization Ablation** | Adaptation scope & SpecAugment (`Frozen-Encoder + Decoder LoRA r=16` vs. `Encoder+Decoder LoRA r=16` vs. `Encoder+Decoder LoRA r=16 + SpecAugment mask_time=0.05, mask_freq=0.04`) | Phase 1 cleaned `Train` + `Validation`, `lr=1e-4` (LoRA) cosine decay, `epochs=6`, `seed=42` | Tests whether adapting the Whisper acoustic encoder (paired with SpecAugment to avoid memorization on ~1.5h audio) outperforms decoder-only adaptation on unseen dialects (`LH_M50` / `LH_B8`). |
| **`EXP-04`** | **Acoustic Quality Gate (Cut & Noise Filtering)** | Inclusion vs. exclusion of severe boundary-truncated (`trailing_silence < 0.05s` + Whisper/Zipformer mismatch) and `<20 dB` SNR clips in `Train` (`LH_A3`, `LH_F30_04` cuts) | Winning backbone/LoRA recipe from `EXP-03`, `Validation` split (`N=160`), `seed=42` | Verifies whether dropping heavily clipped/noisy utterances prevents boundary hallucination without hurting generalization on noisy `Val` takes (`X_F30`). **Adopt** only if `Validation` `numnorm_wer` improves and `hospital_entity_recall` holds. |
| **`EXP-05`** | **Hospital NLU Cascade & Locked Final Test** | Evaluation stage: End-to-end cascade (`Winning ASR -> vi_number_norm -> phobert-intent`) + **One-Shot Unlock (`RUN_FINAL_TEST_EVAL = True`)** | Locked winning ASR checkpoint from `EXP-04`, frozen [phobert-intent](../../models_finetuned/phobert-intent/), Gold `Test` (`N=160`: `PU_F20`, `X_M30`, `KID_F10`, `LH_F50`) | Single final pass measuring `numnorm_wer`, `hospital_entity_recall`, `downstream_intent_acc` (target: **`>= 95%` intent parity with Gold transcript**), and `rtf_rtx4060 < 0.20` across Adult, Child (`KID_F10`), and Senior (`LH_F50` age 62) unseen speakers. |

---

## 5. Execution Checklist, Reproduction Commands & Risk Mitigation

### 5.1 Phased Execution Order

- [ ] **Step 0 — Data Ingestion & Manifest Repair:** Checkout `origin/feat/fine-tuning:configs/voice_scripts.json`, run `repair_and_ingest_manifests.py` to convert `179` files and repair `376` manifest rows + NFC normalization.
- [ ] **Step 1 — DL Jury Cross-Check:** Install `sherpa-onnx` in `.venv`, run `run_dl_jury_audit.py` across all `1,466` WAVs on RTX 4060 (~5 min), inspect triage breakdown (`T1..T4`).
- [ ] **Step 2 — 4-Shard Human Review:** Run `build_sharded_review_html_v2.py`, distribute `asr_review_{manh,tuan,uyen,vuong}.html` (~140 clips each), collect 4 JSON exports.
- [ ] **Step 3 — Reconcile & Validate:** Run `reconcile_review_decisions.py` + updated [validate_dataset.py](../../src/data/stt/finetuning/scripts/validate_dataset.py) until **0 errors**; export clean `train`/`validation`/`test`/`excluded` splits.
- [ ] **Step 4 — Run `EXP-01` through `EXP-04` (Val-Only):** Execute single-variable runs sequentially, writing per-experiment specs (`EXP_01_*.md` .. `EXP_04_*.md`) from [EXPERIMENT_TEMPLATE.md](../../agents/templates/EXPERIMENT_TEMPLATE.md).
- [ ] **Step 5 — Lock Model & Run `EXP-05` (Final Test):** Perform one-shot evaluation on locked `Test` (`N=160`) + PhoBERT NLU cascade benchmark.

### 5.2 Target CLI Flow *(To Be Implemented in Next Execution Phase)*

```powershell
# Activate Robo-helper-in-Hospital .venv
.\.venv\Scripts\python.exe src/data/stt/finetuning/scripts/repair_and_ingest_manifests.py
.\.venv\Scripts\python.exe src/data/stt/finetuning/scripts/run_dl_jury_audit.py --device cuda --fp16
.\.venv\Scripts\python.exe src/data/stt/finetuning/scripts/build_sharded_review_html_v2.py --shards manh tuan uyen vuong

# After collecting 4 *_decisions.json exports:
.\.venv\Scripts\python.exe src/data/stt/finetuning/scripts/reconcile_review_decisions.py --inputs experiments/results/asr_dl_jury_audit/decisions/*.json
.\.venv\Scripts\python.exe src/data/stt/finetuning/scripts/validate_dataset.py
```

### 5.3 Failure Modes & Re-Plan Triggers

- **High Zipformer OOV / Accent Mismatch on Initial Triage:** If `Zipformer-30M-RNNT` triggers false `T3` disagreements (`> 35%` of `Train`) due solely to regional particles (*"rứa"*, *"từng mô"*, *"hông"*), inject a normalized particle equivalence table into Stage 1 scoring before regenerating HTML shards so human effort stays focused on real errors.
- **Excessive Severe Truncation:** If dropping all cut clips in `EXP-04` shrinks `Train` below `750` utterances, evaluate trimming truncated-tail frames (`VAD`-guided) vs. retaining mild cuts with verbatim-prefix labels instead of hard-dropping the entire `LH_F30_04` batch.
- **8 GB VRAM OOM During Encoder+Decoder LoRA (`EXP-03`):** Reduce `per_device_train_batch_size` from `8` to `4` with `gradient_accumulation_steps=4` (holding effective batch size `= 16` invariant per the single-variable rule).
