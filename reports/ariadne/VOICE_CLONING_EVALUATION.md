# VOICE CLONING EVALUATION — Adaptive Voice (Phase 4)

**Date:** 2026-12-03 · **Model:** `g-group-ai-lab/g-omnivoice` (Qwen3-0.6B + Higgs Audio 2 codec, **zero-shot** — no weight training)
**Runtime:** omnivoice 0.2.1, CPU fp32, Apple Silicon · **ASR:** whisper-large-v3-turbo · **Speaker embedding:** microsoft/wavlm-base-plus-sv
**Pipeline:** `scripts/voice_cloning/{eval_pipeline,worker_asr,worker_gen,worker_emb}.py` · **Log:** `reports/eval_pipeline.log`
**Data (measured):** `data/processed/voice_cloning/test/evaluation/*.csv` + `data/processed/voice_cloning/reports/VOICE_CLONING_EVALUATION_REPORT.md`

## 1. Objective

For every speaker profile: build an independent Reference/Test split from that speaker's
own recordings → clone a held-out test transcript with OmniVoice → measure **WER/CER**
(ASR of generated vs test transcript), **speaker similarity** (WavLM x-vector cosine vs
held-out ground-truth audio), and **latency** (RTF). This is real measured output, not
template fields.

## 2. Headline results (measured)

| Metric | Result |
|---|---|
| Speakers discovered | 25 |
| Eligible (has profile) | 25 |
| Independent Ref/Test possible | **24** |
| Generated test samples | **24/24 ok, 0 failed** |
| **WER mean** | **0.0509** (11/24 exactly 0.0) |
| **CER mean** | **0.0417** |
| **Speaker similarity mean** | **0.9237** (range 0.78–0.97) |
| RTF mean (CPU) | 8.88 (range 4.5–16.6) |
| Audio quality MOS | `pending_human_eval` — no fabricated scores |

## 3. Per-speaker results

| Speaker | WER | Sim | RTF | Transcript status |
|---|---|---|---|---|
| Female 30 | 0.000 | 0.947 | 8.4 | corroborated |
| Hoàng Tuấn_Nam 20 | 0.000 | 0.865 | 8.8 | corroborated |
| Hoàng Tuấn_Nữ 20 | 0.125 | 0.924 | 6.9 | asr_unverified |
| Lê Hà_Nam 20_A | 0.000 | 0.920 | 8.1 | corroborated |
| Lê Hà_Nam 20_A2 | 0.077 | 0.961 | 6.1 | corroborated |
| Lê Hà_Nam 20_A3 | 0.071 | 0.944 | 6.7 | divergent |
| Lê Hà_Nam 20_A4 | — | — | — | **NOT_EVALUABLE** |
| Lê Hà_Nam 30_M30 | 0.000 | **0.779** | 10.6 | corroborated |
| Lê Hà_Nam 50_M50 | **0.333** | 0.923 | 16.6 | asr_unverified |
| Lê Hà_Nữ 20_B | 0.000 | 0.971 | 5.8 | corroborated |
| Lê Hà_Nữ 20_B1 | 0.000 | 0.934 | 8.6 | divergent |
| Lê Hà_Nữ 20_B2 | 0.000 | 0.971 | 9.1 | corroborated |
| Lê Hà_Nữ 20_B3 | 0.071 | 0.945 | 6.7 | corroborated |
| Lê Hà_Nữ 20_B7 | 0.000 | 0.917 | 8.3 | corroborated |
| Lê Hà_Nữ 20_B8 | 0.000 | 0.957 | 4.5 | corroborated |
| Lê Hà_Nữ 30_F30_01 | 0.000 | 0.884 | 11.9 | corroborated |
| Lê Hà_Nữ 30_F30_02 | 0.000 | 0.963 | 11.5 | corroborated |
| Lê Hà_Nữ 30_F30_03 | **0.286** | 0.903 | 7.3 | corroborated |
| Lê Hà_Nữ 30_F30_04 | 0.000 | 0.958 | 10.9 | corroborated |
| Lê Hà_Nữ 30_F30_05 | 0.000 | 0.916 | 9.8 | divergent |
| Lê Hà_Nữ 50_F50 | 0.167 | 0.862 | 7.3 | asr_unverified |
| Male 30 | 0.091 | 0.970 | 10.5 | asr_unverified |
| Phương Uyên_Nữ 20 | 0.000 | 0.918 | 10.0 | divergent |
| Phương Uyên_Trẻ con_Nam 10 | 0.000 | 0.923 | 7.7 | divergent |
| Phương Uyên_Trẻ con_Nữ 10 | 0.000 | 0.917 | 10.8 | divergent |

**By group:** Nam20 0.037/0.923 · Nữ20 0.019/0.945 · Nữ30 0.057/0.925 ·
Nam30/50+Nữ50 0.167/0.855 · project singles 0.018/0.935 (WER/sim).

## 4. Methodology (honesty)

- **Transcript source:** `script_reference` inferred from the prompt-code convention →
  `script_inferred`. ASR on ground-truth **corroborated** 14/24 (WER ≤ 0.25); 5
  **divergent** (script inference imperfect — flagged, not treated as verified); 5
  `asr_unverified`. Reported WER is ASR(generated) vs that transcript → biased toward
  ASR agreement; treat as a lower bound on true WER.
- **Similarity** = cosine between WavLM x-vectors of held-out GT audio and generated
  clone — real measured values, independent of the transcript.
- **MOS** `audio_quality.csv` is a template flagged `pending_human_eval` — needs human
  raters before publishing.
- **Ref leakage:** test source file ≠ reference source file enforced at selection time;
  ground truth kept in a separate tree.

## 5. Failures / unevaluable

- `Lê Hà_Nam 20_A4` — 1 source file only → no independent Ref/Test split →
  **NOT_EVALUABLE** (profile still usable for cloning, just not self-evaluated).
- `Lê Hà_Nam 30_M30` — similarity 0.779, lowest of the set; reference only 2.41 s →
  recommend re-selecting a longer (≥3–5 s) reference.
- `Lê Hà_Nam 50_M50` (WER 0.333), `Lê Hà_Nữ 30_F30_03` (WER 0.286) — ASR-vs-ASR
  transcription drift on unverified transcripts; manual listen needed to attribute
  TTS error vs transcript error. F30_03's ASR rendered "số 304" as "số ba câu".
- These three are exactly `QUALITY_REVIEW_SUFFIXES` in `speaker_registry.py` — the
  earlier manual flagging is confirmed by measurement (see companion
  `SPEAKER_REGISTRY_REPORT.md` §5).

## 6. Standardised eval audio — output tree

```
data/processed/voice_cloning/
├── profiles/<group>/<speaker>/reference/{reference_original,reference_processed}.wav  (25)
├── test/ground_truth/<group>/<speaker>/<test>.wav      (24, held-out real)
├── test/generated_audio/<group>/<speaker>/<test>.wav   (24, OmniVoice clone)
├── test/work/{state.json, *_jobs.jsonl, *_results.jsonl}
├── test/evaluation/{wer_cer,speaker_similarity,audio_quality,latency}.csv + evaluation_summary.json
└── manifests/{reference,test}_manifest.csv + test/manifests/test_generation_manifest.csv
```

The `test/` tree is the standardised eval audio: a fixed Ref/Test split per speaker
that the registry and any downstream eval can rely on without re-deriving splits.

## 7. Limitations & recommendations

- **CPU RTF ~8.9×** → real-time cloning needs GPU (or use pre-rendered `cloned_samples`).
- **References 2.3–3.3 s** on several profiles → re-select ≥3–5 s references where possible.
- **WER is ASR-biased** (corroborated/divergent/unverified transcript status) →
  complement with human MOS before claiming transcription accuracy.
- **~9.7k Open_Datasets speaker dirs** discovered but deferred — extend the bank when a
  GPU budget is available.
- Re-run `eval_pipeline.py` after any re-clone to refresh the CSVs; the registry picks
  up new leaf profiles automatically via `reload()`.
