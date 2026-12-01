# STT Audio Quality Report — Phase 6B

**Phase:** 6B — STT quality evaluation
**Status:** PASS WITH WARNINGS — baseline metrics reproduce exactly, but the natural-mode ground truth is prompt scripts, not verbatim transcripts (see L1)
**Model under test:** `Qualcomm-AI-Research/PhoASR-whisper-small` (local checkpoint, safetensors present)
**Evaluation set:** 180 samples / 854.63 s of audio — the canonical set in `src/data/stt/evaluation/` (annotations at `data/annotations.json`, WAVs under `src/data/stt/processed/real_voice/wav/`)
**Method:** re-ran `scripts/evaluate_asr.py` with output paths redirected to `logs/phase6/stt_eval/` so canonical artifacts were not touched. CPU inference, identical normalization (lowercase, punctuation strip, whitespace collapse) as the baseline.

## 1. Baseline reproduction

The Phase 6 re-run reproduced the canonical baseline **exactly** — two prior runs plus this run all report identical metrics:

| Metric | Baseline | Phase 6 re-run |
|---|---|---|
| Samples | 180 | 180 |
| Audio duration | 854.63 s | 854.63 s |
| Corpus normalized WER | **0.2873** | **0.2873** |
| Corpus normalized CER | 0.2304 | 0.2304 |
| Exact-sentence accuracy | 0.1722 (31/180) | 0.1722 |
| Mean RTF | 0.125 | 0.125 |
| Failed files | 0 | 0 |

Artifacts: `logs/phase6/stt_eval/metrics/asr_summary_phase6.json`,
`logs/phase6/stt_eval/predictions/asr_predictions_180_samples.csv`,
`logs/phase6/stt_eval/error_analysis/error_analysis_180_samples.csv`.
Canonical artifacts: `src/data/stt/evaluation/{metrics,predictions,error_analysis}/` (unchanged).

## 2. Corpus WER by category

| Category | n | Corpus norm. WER | Corpus norm. CER | Norm. exact-match acc. | S | D | I |
|---|---|---|---|---|---|---|---|
| `reading` (read speech) | 80 | **0.0875** | 0.0595 | 0.6125 | 44 | 4 | 11 |
| `natural` (spontaneous) | 80 | **0.5178** | 0.429 | 0.0125 | 89 | 12 | 248 |
| `common` (shared prompts) | 20 | **0.1053** | 0.0674 | 0.70 | 8 | 0 | 4 |
| **Overall** | 180 | **0.2873** | 0.2304 | 0.1722 | 141 | 16 | 263 |

Reading and common-prompt performance is good (WER ~0.09–0.11). The overall
figure is dominated by the natural split — see L1 for why that number cannot be
read as ASR accuracy.

## 3. Speaker-level results

Speakers are coded `A`/`B` in the annotations (90 samples each; physical dirs
`Hoàng Tuấn/Nam 20 tuổi` and `Phương Uyên/Nữ 20 tuổi`).

| Speaker | n | Corpus WER | Mean per-file WER | Mean CER | Mean latency | RTF |
|---|---|---|---|---|---|---|
| A | 90 | **0.256** | 0.2821 | 0.2352 | 0.608 s | 0.150 |
| B | 90 | **0.3169** | 0.3392 | 0.2765 | 0.579 s | 0.118 |

Speaker B is ~5.7 pp worse at corpus level. Both speakers cover the same
category mix, so the gap is not a composition artifact; it likely reflects
voice/recording differences between the two sessions. With n=90 per speaker the
gap is large enough to be worth tracking but is not statistically precise.

## 4. Substitution / deletion / insertion analysis

Natural mode is **insertion-dominated**: 248 insertions vs 89 substitutions
(I:S ratio 2.8). The model transcribes substantially more words than the
reference script — filler words ("à", "ạ", "vậy"), politeness particles, and
longer spontaneous phrasing. This is the signature of reference text that is a
*prompt script* rather than a *verbatim transcript*:

| Script reference (natural mode) | Model prediction |
|---|---|
| `Quầy thu ngân ở đâu?` | `À, cho tôi hỏi vài thủ nhân ở nền bãi thau.` |
| `Phòng siêu âm số 304 ở đâu?` | `Cho mình hỏi phòng sự ăn số ba lấy bốn là nằm ở đâu ạ?` |
| `Nhà thuốc ở đâu?` | `Cho tôi hỏi nhà thuốc nằm ở đâu vậy?` |

The predictions read as plausible verbatim transcriptions of spoken
paraphrases — the ASR is likely performing *better* than the 0.5178 figure
implies. Only 1/80 natural samples is an exact match, meaning even a perfect
ASR could not score well against these references.

Reading mode is substitution-dominated (44 S vs 11 I) — normal ASR error
profile on controlled read speech.

## 5. Acoustic-condition analysis

Joined per-sample predictions against Phase 6A probe metrics
(`logs/phase6/stt_eval/eval_acoustic_join.csv`, 180/180 rows matched on
`wav_path` suffix; `Nu_*` rows required the `Hoàng Tuấn/Nữ 20 tuổi/` prefix).

### Input level (RMS, dBFS)

| RMS bin | n | Corpus WER |
|---|---|---|
| -40 … -35 dBFS (quiet) | 52 | 0.2497 |
| -35 … -30 dBFS | 81 | 0.3846 |
| -30 … -20 dBFS | 47 | 0.2507 |

No files fall outside -40…-20 dBFS. The mid-bin degradation is **non-monotonic**
— quietest and loudest files both score ~0.25 while the middle bin scores
0.385 — so this is not a clean level-vs-WER relationship. Per-category
RMS–WER correlation is weakly negative (reading r=-0.163, natural r=-0.114).
Low-volume input is not demonstrably harming this eval set, though the quietest
bin (-40 dBFS) is still within usable range — the set does not contain truly
faint recordings.

### Silence

`silence_frac > 0.3` (n=38) → WER 0.3123 vs `≤ 0.3` (n=142) → 0.3102:
negligible difference. Silence fraction ranges 0.02–0.44, mean ~0.19. Trailing/
leading silence does not measurably hurt this pipeline (the model's own VAD/
windowing handles it).

### Clipping

No clipped files in the eval set (Phase 6A found `clip_frac` ≈ 0 across all 180
paths). Clipping robustness is **NOT TESTED** — no ground-truthed clipped
samples exist.

## 6. Latency

| Metric | Value |
|---|---|
| Mean inference time | ~0.59–0.61 s per file |
| Corpus RTF | 0.125 (~8× real-time on CPU) |
| Speaker A RTF | 0.150 |
| Speaker B RTF | 0.118 |

No per-file latency outliers correlate with WER. For comparison, Phase 5 found
OmniVoice TTS at RTF 4.4–6.5 — the ASR leg is ~35–50× faster than synthesis and
is not the pipeline bottleneck.

## 7. Limitations and caveats

**L1 — Natural-mode ground truth is prompt scripts, not verbatim transcripts
(headline limitation).** `finetuning/datasets/pending_transcripts/metadata.csv`
marks all 80 natural refs `transcript_status=pending_transcription` with empty
`verbatim_transcript`, and `proposed_finetune_splits.csv` flags them
`script_only_pending_verbatim`. The natural WER of 0.5178 conflates ASR error
with legitimate paraphrase and cannot be interpreted as accuracy. The insertion
skew (§4) and worst-file review support this: predictions look like correct
transcriptions of spontaneous speech. **Natural-mode true WER is UNKNOWN until
verbatim transcripts are produced.**

**L2 — No accent or speaking-speed metadata.** `data/annotations.json` carries
only `speaker` (A/B), `mode` (reading/natural), `intent`, and `text`. Accent
robustness and speed robustness are **NOT TESTED** — the dataset does not
support those claims.

**L3 — Single environment.** All 180 files come from the same recording
sessions (two speakers, quiet conditions, -40…-20 dBFS). No background-noise
or microphone-variety coverage; noise robustness is deferred to Phase 6D
(synthetic degradation).

**L4 — Two speakers.** Per-speaker numbers exist (§3) but two speakers cannot
support general speaker-independence claims.

**L5 — Proposed fine-tune split would leak.** `proposed_finetune_splits.csv`
earmarks **70 of the 180 eval file_ids for `train`**. It was never enacted —
`finetuning/datasets/{train,test,validation}/metadata.csv` are all 0-row
headers — so the current model is an untainted baseline. If fine-tuning
proceeds, the split must be redrawn so no eval file_id (or its transcript
family) appears in train.

**L6 — Number normalization untested in re-run.** A prior `numbernorm` variant
shows normalizing Vietnamese number words lifts overall WER 0.2873→0.2702
(common prompts 0.1053→0.0526 — the C-series has heavy digit content). The
canonical pipeline does not apply it; downstream NLU should, or the eval should
report both variants.

## 8. What can and cannot be claimed

Supported: read-speech WER ~0.09 and common-prompt WER ~0.11 are reproducible
and trustworthy (verbatim read of the reference). CPU RTF ~0.125. Speaker B is
measurably harder than speaker A.

Not supported: natural-speech accuracy (L1), accent robustness (L2), noise
robustness (L3), clipping robustness, speaker independence (L4).

## 9. Recommended remediation

1. Produce verbatim transcripts for the 80 natural-mode files (they already
   have model predictions as a starting point in `pending_transcripts`), then
   re-score. Expect natural WER to drop substantially toward the reading range.
2. Redraw `proposed_finetune_splits.csv` to exclude all 180 eval file_ids
   before any fine-tuning.
3. Add optional number-word normalization to `evaluate_asr.py` and report both
   variants (the numbernorm variant exists and shows +1.7 pp overall).
4. If accent/speed claims are ever needed, annotate recordings with speaker
   region and measured speech rate — current metadata cannot support them.
5. Keep `eval_acoustic_join.csv` join convention (suffix match on `wav_path`)
   — `validation_rows.csv` has basename collisions across speaker dirs.
