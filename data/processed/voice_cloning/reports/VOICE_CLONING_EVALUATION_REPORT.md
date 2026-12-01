# VOICE CLONING EVALUATION REPORT — OmniVoice Zero-Shot

**Date:** 2026-11-27 · **Model:** `g-group-ai-lab/g-omnivoice` (Qwen3-0.6B + Higgs Audio 2 codec, zero-shot — **no weight training**)
**Runtime:** omnivoice 0.2.1, CPU fp32, Apple Silicon · **ASR:** whisper-large-v3-turbo · **Speaker embedding:** microsoft/wavlm-base-plus-sv
**Pipeline:** `scripts/voice_cloning/{eval_pipeline,worker_asr,worker_gen,worker_emb}.py` · **Log:** `reports/eval_pipeline.log`

## 1. Objective
Independent Reference/Test split per speaker → clone held-out test transcript → measure WER/CER, speaker similarity, latency.

## 2. Headline results (measured)

| Metric | Result |
|---|---|
| Speakers discovered | 25 (plus ~9.7k Open_Datasets dirs — deferred) |
| Eligible (has Voice Profile) | 25 |
| Independent Ref/Test possible | **24** (A4 = 1 file only → NOT_EVALUABLE) |
| Generated test samples | **24/24 ok, 0 failed** |
| **WER mean** | **0.0509** (11/24 = 0.0) |
| **CER mean** | **0.0417** |
| **Speaker similarity mean** | **0.9237** (range 0.78–0.97) |
| RTF mean (CPU) | 8.88 (range 4.5–16.6) |
| Audio quality MOS | pending_human_eval (template ready, no fabricated scores) |

## 3. Per-speaker results

| Speaker | WER | Sim | RTF | Transcript status |
|---|---|---|---|---|
| Female 30 | 0.000 | 0.947 | 8.4 | corroborated |
| Hoàng Tuấn/Nam 20 | 0.000 | 0.865 | 8.8 | corroborated |
| Hoàng Tuấn/Nữ 20 | 0.125 | 0.924 | 6.9 | asr_unverified |
| LH Nam20 A | 0.000 | 0.920 | 8.1 | corroborated |
| LH Nam20 A2 | 0.077 | 0.961 | 6.1 | corroborated |
| LH Nam20 A3 | 0.071 | 0.944 | 6.7 | divergent |
| LH Nam20 A4 | — | — | — | NOT_EVALUABLE |
| LH Nam30 M30 | 0.000 | **0.779** | 10.6 | corroborated |
| LH Nam50 M50 | 0.333 | 0.923 | 16.6 | asr_unverified |
| LH Nữ20 B | 0.000 | 0.971 | 5.8 | corroborated |
| LH Nữ20 B1 | 0.000 | 0.934 | 8.6 | divergent |
| LH Nữ20 B2 | 0.000 | 0.971 | 9.1 | corroborated |
| LH Nữ20 B3 | 0.071 | 0.945 | 6.7 | corroborated |
| LH Nữ20 B7 | 0.000 | 0.917 | 8.3 | corroborated |
| LH Nữ20 B8 | 0.000 | 0.957 | 4.5 | corroborated |
| LH Nữ30 F30_01 | 0.000 | 0.884 | 11.9 | corroborated |
| LH Nữ30 F30_02 | 0.000 | 0.963 | 11.5 | corroborated |
| LH Nữ30 F30_03 | 0.286 | 0.903 | 7.3 | corroborated |
| LH Nữ30 F30_04 | 0.000 | 0.958 | 10.9 | corroborated |
| LH Nữ30 F30_05 | 0.000 | 0.916 | 9.8 | divergent |
| LH Nữ50 F50 | 0.167 | 0.862 | 7.3 | asr_unverified |
| Male 30 | 0.091 | 0.970 | 10.5 | asr_unverified |
| PU Nữ 20 | 0.000 | 0.918 | 10.0 | divergent |
| PU Nam 10 | 0.000 | 0.923 | 7.7 | divergent |
| PU Nữ 10 | 0.000 | 0.917 | 10.8 | divergent |

By group: Nam20 mean WER 0.037 / sim 0.936 · Nữ20 0.012 / 0.949 · Nữ30 0.057 / 0.925 · Nam30/50 + Nữ50 0.17 / 0.855 · project singles 0.054 / 0.932.

## 4. Methodology notes (honesty)
- Test transcripts: `script_reference` from prompt-code convention → `script_inferred`; ASR on GT **corroborated** 14/24 (WER≤0.25), 5 divergent (script inference imperfect — transcript_status flagged, not treated as verified), 5 `asr_unverified`. WER measured = ASR(generated) vs that transcript → bias toward ASR agreement noted.
- Similarity = WavLM x-vector cosine between held-out GT audio and generated clone — real measured values.
- MOS: `audio_quality.csv` template created, `pending_human_eval` — needs human raters.
- Ref leakage check: test source file ≠ reference source file enforced by selection; GT preserved separately.

## 5. Failures / unevaluable
- `Lê Hà_Nam 20_A4`: 1 file → no independent split → NOT_EVALUABLE (profile still built).
- M30 sim 0.779 — lowest; ref only 2.4 s → recommend re-selecting/longer reference.
- M50 WER 0.333, F30_03 0.286 — ASR-vs-ASR transcription drift on unverified transcripts; manual listen needed to attribute (TTS vs transcript error).

## 6. Output tree
```
data/processed/voice_cloning/
├── profiles/<group>/<speaker>/reference/{reference_original,reference_processed}.wav  (25 profiles)
├── test/ground_truth/<group>/<speaker>/<test>.wav     (24)
├── test/generated_audio/<group>/<speaker>/<test>.wav  (24)
├── test/work/{state.json,*_jobs.jsonl,*_results.jsonl}
├── test/evaluation/{wer_cer,speaker_similarity,audio_quality,latency}.csv + evaluation_summary.json
└── manifests/{reference,test}_manifest.csv + test/manifests/test_generation_manifest.csv
```

## 7. Limitations & recommendations
- CPU RTF ~9× → GPU recommended for Open_Datasets tier.
- Prefer ≥3–5 s references (several at 2.3–3.3 s).
- Verify divergent script_reference prompts by listening before trusting those WERs.
- A/A2 possible same-subject — confirm then merge profiles.
- Overall: OmniVoice suitability = **HIGH** for Ariadne — mean sim 0.92, WER 5%, robust Vietnamese diacritics on CPU.

## 8. Resume / rerun
```bash
/opt/homebrew/anaconda3/bin/python3 scripts/voice_cloning/eval_pipeline.py          # full (resumable)
/opt/homebrew/anaconda3/bin/python3 scripts/voice_cloning/eval_pipeline.py --pilot  # 3-speaker pilot
```
