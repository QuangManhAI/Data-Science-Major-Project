# TTS Audio Quality Report — Phase 6C

**Phase:** 6C — TTS quality evaluation (Static / OmniVoice / VieNeu / Hybrid)
**Status:** PASS WITH WARNINGS — cloned/static output is highly intelligible (corpus WER 0.080), but VC_03 has a systemic number-rendering defect (F2) and VieNeu cannot be evaluated live because its ONNX weights are absent from this checkout (L1)
**STT judge:** `models/PhoASR-whisper-small` — the same checkpoint as the Phase 6B baseline, so round-trip WER is measured through the production STT path
**Evaluation set:** 125 WAVs — 25 speaker profiles × 5 canonical announcement clips (`VC_01`–`VC_05`) under `data/processed/voice_cloning/*/cloned_samples/`, plus the 19 residual VieNeu cache entries under `data/tts_cache/`
**Method:** round-trip STT — transcribe each TTS-generated WAV with the project STT model and score WER/CER against the canonical reference text, using `voice.text_norm.normalize` / `voice.eval_stt.score` (the same normalization used by `eval_tts_roundtrip.py`). Driver script: `scripts/eval_tts_cloned_roundtrip.py`. Artifacts: `logs/phase6/tts_eval/{roundtrip_rows.csv, roundtrip_summary.json, run.log}`.

## 1. Engine coverage

| Engine | Live synthesis? | Evaluated via | Prior coverage |
|---|---|---|---|
| Static | n/a (serves pre-rendered files) | the same 125 `cloned_samples` WAVs the static path plays | `TTS_INTEGRATION_TEST_REPORT.md` |
| OmniVoice | model available, but clone set already rendered | round-trip STT on all 125 cloned WAVs | `VOICE_CLONING_EVALUATION.md` (WER 0.051, speaker-similarity 0.92), `TTS_PERFORMANCE_REPORT.md` |
| VieNeu | **No — ONNX weights absent** (`models/` contains configs + voice embeddings only; both the VieNeu backbone and MOSS codec weights are missing, zero `.onnx` files) | the 19 residual `data/tts_cache` WAVs (section 7) | `TTS_OPTIMIZATION_REPORT.md` |
| Hybrid | routing wrapper — quality inherits from the three engines above | covered by the constituent engines; routing correctness in `TTS_INTEGRATION_TEST_REPORT.md` | `TTS_ERROR_HANDLING_REPORT.md` |

## 2. Headline round-trip results (125 cloned WAVs)

| Metric | Value |
|---|---|
| WAVs transcribed | 125 / 125 (0 errors) |
| Corpus normalized WER | **0.080** (CI95 [0.010, 0.229], bootstrap per clip) |
| Mean / median per-file WER | 0.093 / 0.000 |
| Corpus normalized CER | 0.081 |
| Exact-match rate | **67.2%** (84/125) |

Interpretation: the clones are highly intelligible to the production STT model —
two-thirds round-trip verbatim and the corpus error rate is far below the STT's
own baseline WER on human speech (0.287 reading+natural, Phase 6B). Because the
judge is the same STT used downstream, this WER is an *operational* measure: it
is what the NLU pipeline will actually see.

## 3. Per-clip breakdown

| Clip | n | Corpus WER | Notes |
|---|---|---|---|
| `VC_01` | 25 | 0.024 | clean |
| `VC_02` | 25 | **0.000** | all 25 round-trip verbatim |
| `VC_03` | 25 | **0.400** | number-rendering defect — see below |
| `VC_04` | 25 | 0.009 | clean |
| `VC_05` | 25 | 0.031 | clean |

**VC_03 anomaly — mostly a text-normalization defect, not a synthesis defect.**
Reference: *"Khoa Nội nằm ở tầng hai, phòng 205."* Every profile renders `205`
digit-by-digit ("hai không năm") instead of the cardinal form the normalizer
expects, and all 24 `number_mismatch` flags in the run are VC_03 files.
Scrubbing number tokens from both sides before scoring drops VC_03's corpus WER
from **0.400 → 0.053** — i.e. ~87% of the apparent error is number rendering,
which downstream code can absorb by normalizing digits on both sides. The
residual genuine errors are a recurring `Khoa Nội` → `Hoa nội` / `Qua nội`
mispronunciation (present in the audio, not an STT artifact — the transcripts
are consistent across profiles) and one-off renderings ("phòng 2005", "hai
nghìn lẻ năm", "hai, không có năm").

## 4. Per-speaker results (n = 5 clips each)

Corpus WER ranges **0.020 → 0.122** with a tight cluster; no speaker is an
outlier beyond the shared VC_03 defect.

| Speaker | Corpus WER | Mean WER | Mean CER |
|---|---|---|---|
| Lê Hà/Nữ 30/F30_03 (worst) | 0.1224 | 0.1304 | 0.0971 |
| cluster (8 speakers) | ~0.1020 | ~0.115 | ~0.089–0.101 |
| median speakers | ~0.061–0.082 | ~0.075–0.100 | ~0.031–0.093 |
| Lê Hà/Nữ 30/F30_05 (best) | 0.0204 | 0.0250 | 0.0182 |

All 25 profiles, worst-to-best, are in `roundtrip_summary.json` → `per_speaker`.
Since VC_03 contributes the same ~0.08 WER floor to every speaker, the ranking
is driven mostly by clips VC_01/VC_05, where the Lê Hà F30_05 set is
near-perfect.

## 5. Output conformance and level outliers

Format is uniform: **all 125 WAVs are 24 kHz / 16-bit / mono**.

Levels vary widely, but do **not** correlate with intelligibility:

| Check | Result | WER effect |
|---|---|---|
| RMS range | −33.4 to −15.8 dBFS | corr(RMS, WER) = **−0.085** — none |
| Quiet outliers | `Lê Hà/Nữ 20/B` profile's whole 5-clip set is systemically quiet (−28 to −33.4 dB); 9 files < −27 dB | quiet set mean WER 0.106 vs 0.092 rest — marginal, composition-driven |
| Near-clipping | 5 files peak > 0.9 (max **98.2%**) | mean WER 0.205, but 3/5 are VC_03 — the elevation is the number defect, not clipping |

The B-profile's quiet set and the five hot peaks are level-consistency defects
worth fixing for UX (volume jumps between announcements), but the round-trip
shows neither degrades STT intelligibility at current magnitudes.

## 6. VieNeu — live evaluation not possible (L1)

`VieneuEngine` cannot synthesize in this checkout: `models/` contains
`config.json`/`tokenizer.json` and voice embeddings but **no `.onnx` weights**
for either the VieNeu backbone or the MOSS codec, and the `vieneu` pip package
carries no bundled weights. The only VieNeu output available is the 19 residual
WAVs in `data/tts_cache/`.

**The 19 cache WAVs are unattributable.** They were written in a single batch
(29 Nov, 11:15–11:27) by an ad-hoc run. Exhaustive key-matching — 773 candidate
texts (the committed + working `all_responses()` corpus, `escort_lines`
expansions, `voice_scripts.json`, FIXED dict, transcripts and variants) × 10
voice strings × 7 `model_version` strings × normalization on/off, ~108k `sha1`
combinations — produced **zero hits** against the cache filenames
(`sha1(NFC(text_for_tts(text)) + voice + MODEL_VERSION)`). No source for their
filler/backchannel texts ("Ưm.", "Ừ.", "Nhưng.") exists anywhere in the repo,
so they were generated outside the checked-in code paths.

Transcribing them with the project STT recovered: 14 fillers/backchannels and 5
short phrases; all 24 kHz mono, peak-normalized to ~14.1%, RMS −20.5 ± 0.5 dB —
internally consistent but unusable as a quality sample (no ground-truth text,
no provenance). VieNeu round-trip scoring is deferred until its model weights
are restored.

## 7. Findings

- **F1 — Cloned announcements are production-intelligible.** Corpus WER 0.080
  through the production STT; 67% verbatim round-trip; worst clip apart from
  the number defect is 0.031.
- **F2 — Number rendering is systemically wrong.** Multi-digit numbers are
  spoken digit-by-digit, which neither `text_norm.normalize` nor
  `text_norm.numbers` (extraction only, no spoken-number expansion) can
  reconcile — the eval had to scrub number tokens to expose the true WER.
  Every profile is affected identically, so it is a TTS text-normalization gap,
  not a per-voice defect.
- **F3 — `Khoa Nội` is mispronounced as `Hoa nội`/`Qua nội` by multiple
  profiles.** Consistent across STT transcripts, so it is in the audio.
- **F4 — Level inconsistency across the set.** One profile systemically ~10 dB
  quiet, five files near-clipping; no WER impact measured, but it will produce
  audible volume jumps between announcements.
- **F5 — 19 unattributable cache WAVs.** Unknown provenance and no matching
  cache key; they pollute `data/tts_cache` and should be regenerated or removed.

## 8. Limitations

- **L1 — VieNeu unevaluated.** Weights absent; only conformance/transcription of
  orphaned cache files was possible.
- **L2 — One text per clip ID.** WER per clip is n=25 but the underlying text is
  fixed, so clip-level numbers measure rendering of that specific sentence.
- **L3 — Judge circularity.** Scoring TTS output with the same STT that consumes
  it downstream is operationally meaningful but can mask errors the STT makes
  identically on both sides.
- **L4 — No live OmniVoice latency measured here.** Synthesis timing is covered
  by `TTS_PERFORMANCE_REPORT.md`; this report covers output quality only.

## 9. Remediation

1. Add spoken-number expansion to `text_norm` (or pre-normalize digits in
   `text_for_tts`) so "205" renders as a cardinal; re-render VC_03 and expect
   corpus WER ≈ 0.04.
2. Re-record or phonetic-respell "Khoa Nội" in the VC_03 script (the dominant
   genuine residual error).
3. Normalize loudness of the cloned set to a common target (e.g. −20 dBFS RMS)
   and re-render/trim the five >0.9-peak files.
4. Restore VieNeu ONNX weights (`models/Vie-neu-v3-turbo/onnx_update/` +
   codec) to enable the deferred live eval; purge or regenerate the 19
   unattributable `data/tts_cache` entries.
5. Keep `logs/phase6/tts_eval/roundtrip_rows.csv` as the regression baseline —
   `scripts/eval_tts_cloned_roundtrip.py` reproduces it in ~80 s.
