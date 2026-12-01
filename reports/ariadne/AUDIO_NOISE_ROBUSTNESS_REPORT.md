# Audio Noise Robustness Report — Phase 6D

**Phase:** 6D — STT noise robustness evaluation
**Status:** PASS WITH WARNINGS — transcription holds up at close range (≤1 m) and moderate noise (≥20 dB SNR), but degrades steadily with distance and collapses under low-SNR babble with a hallucination failure mode
**Model under test:** `Qualcomm-AI-Research/PhoASR-whisper-small` (local checkpoint), beams=1, CPU inference
**Evaluation set:** the same canonical 180 clips as Phase 6B (both speakers A and B, natural + reading takes), rendered through `audio_sim` over the `default` condition grid
**Method:** re-ran `scripts/eval_stt.py` (grid `default`, seed 0) with outputs redirected to `logs/phase6/noise_eval/reports/`. Per-clip renders cached in `stt_cache/`; scoring reuses `voice.eval_stt.score` and the Phase 6B normalization. A `--fake` smoke test on the `quick` grid (1,080 rows, WER 0.0) verified the pipeline before the full run.

## 1. Grid and coverage

The `default` grid renders every clip under 36 acoustic conditions:

| Dimension | Levels | Rows |
|---|---|---|
| distance | 0.5 / 1.0 / 2.0 / 3.0 m | ×4 |
| noise × SNR | babble, white × 5 / 10 / 20 / 30 dB | 2 × 4 |
| noise × SNR | none × 30 dB | 1 |

180 clips × 36 conditions = **6,480 rows, 0 errors** — `stt_eval_20261129_204342.csv`. Note `none` is evaluated only at 30 dB (720 rows), so pooled noise-type comparisons below are not perfectly balanced (babble/white: 2,880 rows each).

WER/CER are corpus-level (total errors / total reference words); 95% CIs are clip-bootstrap, 1,000 resamples. `number_mismatch` is the fraction of sentences containing digits in the reference where the hypothesis renders them differently.

## 2. Overall result

| Metric | Value | CI95 |
|---|---|---|
| Corpus WER (all conditions) | **0.470** | [0.423, 0.522] |
| Corpus CER | 0.373 | — |
| `number_mismatch` | 0.056 | — |

For calibration: the `none`/30 dB/0.5 m corner sits at the Phase 6B clean baseline (WER ≈ 0.28–0.29), so the degradation below is attributable to the simulated acoustics, not a pipeline change.

## 3. Degradation with distance

| Distance | WER | CI95 | Intent acc |
|---|---|---|---|
| 0.5 m | 0.339 | [0.296, 0.384] | 0.852 |
| 1.0 m | 0.384 | [0.341, 0.429] | 0.809 |
| 2.0 m | 0.502 | [0.457, 0.549] | 0.692 |
| 3.0 m | 0.655 | [0.580, 0.762] | 0.618 |

WER nearly doubles from 0.5 m to 3.0 m. `wer_vs_distance.png` shows the effect is almost entirely noise-mediated: the clean channel is flat (~0.28 at every distance — distance attenuation alone doesn't hurt), while babble climbs from 0.34 to 0.83 and white from 0.35 to 0.58.

## 4. Degradation with SNR

| SNR | WER | CI95 |
|---|---|---|
| 30 dB | 0.293 | [0.253, 0.338] |
| 20 dB | 0.343 | [0.302, 0.387] |
| 10 dB | 0.584 | [0.514, 0.685] |
| 5 dB | 0.752 | [0.689, 0.826] |

`wer_vs_snr.png`: both noise types are near-clean down to 20 dB, then degrade steeply between 20 and 10 dB. Babble stays slightly worse than white at every level; the gap widens at low SNR.

**Practical operating envelope: ≥20 dB SNR and ≤1 m keeps WER near the clean baseline. Below 10 dB or past 2 m the model is unreliable.**

## 5. Noise type and speaker/take breakdowns

| Noise | WER | Intent acc |
|---|---|---|
| none | 0.286 | 0.912 |
| white | 0.455 | 0.721 |
| babble | **0.531** | 0.722 |

Babble (multi-talker speech pooled from corpus voices) is consistently the harder interferer — matching expectations, since its spectra overlap the target speech and it supplies plausible competing phonemes. Intent accuracy drops ~19 points from clean to either noise type.

| Speaker | WER | | Take | WER | Intent acc |
|---|---|---|---|---|---|
| A | 0.351 | | reading | 0.316 | 0.762 |
| B | **0.583** | | natural | **0.650** | 0.718 |

The Phase 6B speaker/take gaps persist and are amplified by noise: Speaker B and natural takes degrade worst. The already-marginal natural-take transcriptions (prompt-script ground truth, per Phase 6B finding L1) lose a further ~0.13–0.15 WER under noise.

## 6. Failure mode: low-SNR babble hallucination loops

The worst rows are all **babble at 5–10 dB, ≥1 m** — and the failure is not garbled output but fluent, unrelated fabrication, often with repetition loops (WER 3.6–5.3, i.e. several times more errors than reference words):

| Clip | Ref | Hyp (abridged) | WER |
|---|---|---|---|
| A_C10_r, babble 5 dB, 3 m | "Cảm ơn nhé." | "Đi để cho nó ngồi bàn luộc chứ không để cho nó xoay tránh ra ngoài." | 5.33 |
| A_C09_r, babble 10 dB, 3 m | "Gọi nhân viên giúp tôi với." | "Người ta có thể xem như là một cái phần khi chơi game, hay là một trong số…" | 4.83 |
| B_23_r, babble 10 dB, 3 m | "Rồi, mình đi tiếp nha." | "…xem kỹ năng để xem kỹ năng để xem kỹ năng để nhận xét nhạc." (loop) | 4.60 |

Short utterances are hit hardest: when the competing babble dominates, Whisper hallucinates long continuations from its language-model prior rather than emitting silence. **This is the dangerous failure mode** — intent-wise it's still a wrong answer, but a confident, grammatical wrong answer is worse than an empty transcription for downstream NLU.

## 7. Caveats

- `stt_summary.md` line 6 claims "chỉ có 1 người nói (A, nam, 20 tuổi)" — a stale hardcoded string in `eval_stt.py`'s summary generator. The manifest and data cover both speakers A and B, both takes.
- Corpus WER is error-weighted: the hallucination-mode rows inflate pooled figures beyond what "typical" degradation looks like (median per-row WER is lower).
- `none` noise is only evaluated at 30 dB — pooled noise-type means are slightly imbalanced (§1).
- Acoustic simulation is deterministic-ish (`audio_sim` render + seed 0): real rooms add reverb, microphone coloration, and non-stationary noise not modelled here. Treat numbers as a lower bound on field performance.

## 8. Findings

| # | Finding |
|---|---|
| F1 | Operating envelope: STT stays near clean-baseline (WER ~0.3) at ≥20 dB SNR and ≤1 m — degradation is graceful inside this box |
| F2 | Distance hurts only through noise: clean-channel WER is flat 0.5–3.0 m; babble rises 0.34→0.83 over the same range |
| F3 | Babble > white noise at every SNR/distance; gap widens in adverse conditions |
| F4 | Speaker B and natural takes are systematically weaker and degrade faster — same gaps as Phase 6B, amplified |
| F5 | Intent accuracy falls 0.91→0.72 with noise and 0.85→0.62 across 0.5→3.0 m — NLU degrades even where transcription stays partly usable |
| F6 | Low-SNR babble triggers hallucination loops (fluent fabrication, WER up to 5.3) — needs a confidence/no-transcription guard rather than relying on partial WER recovery |
| F7 | `stt_summary.md` carries a stale "single speaker" caveat — fix the generator string in `eval_stt.py` |

## 9. Artifacts

- Rows: `logs/phase6/noise_eval/reports/stt_eval_20261129_204342.csv` (6,480 rows, 0 errors)
- Breakdowns: `logs/phase6/noise_eval/reports/stt_eval_20261129_204342_breakdowns.csv`
- Summary + plots: `logs/phase6/noise_eval/reports/stt_summary.md`, `wer_vs_snr.png`, `wer_vs_distance.png`
- Render cache: `logs/phase6/noise_eval/reports/stt_cache/`
- Analysis: `scripts/analyze_stt_noise_eval.py` (fixed for newer pandas `groupby([])`)
- Smoke test: `stt_eval_20261129_183149.csv` (`--fake`, quick grid, verified pipeline before the full run)
