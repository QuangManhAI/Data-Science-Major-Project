# Audio Engine Comparison — Phase 6F

**Phase:** 6F — cross-engine comparison matrix
**Status:** PASS WITH WARNINGS — the pipeline has one fast, reliable tier (STT + Static TTS) and one slow, fragile tier (OmniVoice dynamic); the dominant risks are the STT worker-death defect (6E-D1), the low-SNR hallucination mode (6D-F6), and the client-timeout/dynamic-latency mismatch
**Scope:** aggregates Phases 6A–6E with the Phase 4/5 TTS reports (`TTS_PERFORMANCE_REPORT.md`, `TTS_ERROR_HANDLING_REPORT.md`). No new measurements — this report is the synthesis layer; every number traces to a sibling report or a `logs/phase6/` artifact.

## 1. System under comparison

```
mic ──> STT server (PhoASR-whisper-small) ──> NLU/Dialogue/policy ──> TTS server ──> speaker
                                                                    ├─ Static    (pre-rendered WAVs, announce_id / canonical match)
                                                                    ├─ OmniVoice (g-group-ai-lab/g-omnivoice, dynamic clone, CPU)
                                                                    └─ VieNeu    (vieneu_fallback route; ONNX weights absent here)
                                              Hybrid router chooses among the three TTS routes
```

| Engine | Role | Model / assets | Live-synth in this checkout? |
|---|---|---|---|
| **PhoASR-whisper-small** | STT (only engine) | local safetensors checkpoint, beams=1, CPU | yes — measured live (6B/6D) |
| **Static** | TTS fast path | pre-rendered WAV corpus under `data/processed/voice_cloning/` | n/a — serves files |
| **OmniVoice** | TTS dynamic path | ~4.9 GB assets (main 2.45 GB + tokenizer 805 MB + whisper-large-v3-turbo 1.62 GB) | yes, but the evaluated set is the 125 already-rendered clones |
| **VieNeu** | TTS fallback | backbone + MOSS codec **ONNX weights absent**; configs/embeddings only | **no** — route exists mechanically, quality unevaluated (6C-L1) |
| **Hybrid** | TTS router | wrapper — quality/cost inherit from the route chosen | yes |

## 2. Master matrix

| Dimension | PhoASR STT | Static TTS | OmniVoice TTS | VieNeu TTS | Hybrid TTS |
|---|---|---|---|---|---|
| **Quality metric (operational)** | WER 0.2873 on human speech (6B); reading 0.0875 / natural 0.5178 / common 0.1053 | WER 0.080 round-trip through the production STT on the 125-clip announce set (6C) | same 0.080 set — the cloned WAVs are its rendered output; per-speaker 0.020–0.122 | **unmeasured** — 19 orphaned cache WAVs unattributable (6C §6) | inherits route: 0.080 when it resolves Static/OmniVoice clips |
| **Latency** | RTF 0.125 — ~8× faster than real-time on CPU (6B) | ~0.1 ms route decision, streamed from disk | **18–22 s/req, RTF ≈ 4.4–6.5× — not real-time** | proxy round-trip 11.6 ms (fake-engine, Phase 4) — true synth unmeasured | = chosen route |
| **Cold start** | n/a (loads with server) | none | **37.8 s** init + first synthesis (incl. Whisper ASR of reference) | unknown | = chosen route |
| **Memory** | small (whisper-small) | none beyond file IO | **peak RSS ~6.5 GB**, plateaus ~6.7 GB, no accumulation | unknown | = chosen route |
| **Noise robustness** | 6D: WER 0.339→0.655 across 0.5→3 m; 0.293→0.752 across 30→5 dB; babble 0.531 worst; clean channel flat ~0.28 at all distances | n/a (playback, no input) | level spread −33.4→−15.8 dBFS RMS with corr(RMS, WER)=−0.085 — intelligibility robust to level | unmeasured | n/a |
| **Backpressure** | `stt busy` at queue_max; disconnect-safe send path (6E-F9) | n/a | QUEUE_MAX=4; burst of 12 → 1 in-flight + 4 queued + 7 `tts busy` | via router | same contract |
| **Error contract** | structured `error` replies for parse/validate/audio faults — **but NLU/profile block unguarded (6E-D1)** | `voice not found`, `text empty`, `text too long`, `tts failed: <Type>` | catch-all in `TtsService.process` — any synth fault → `tts failed` reply | init-failure → `vieneu_fallback` route with real PCM16 | inherits |
| **Catastrophic failure mode** | **one NLU exception kills `_work` permanently → `queue.join()` hangs, queued jobs strand, symptom is silent hangs + `stt busy` (6E)** | unreadable file → `tts failed` (guarded) | corrupt reference audio detected only at synth time (Phase 5 warning) | no live path to fail in this checkout | falls back only on *init* failure, not per-request |
| **Verdict** | ship, with 6E-D1 fix + a no-transcription/low-energy guard (6D-F6, 6E-F-C) | ship — best quality-per-latency in the system | **gate behind latency budget** — unusable for interactive replies at 18–22 s vs 8 s client timeout | blocked pending ONNX weight restore | correct, but the fallback coverage is init-only |

## 3. Quality comparison

WER figures use different bases — STT is measured against human speech, TTS as a round-trip through the same STT — so the table labels each basis explicitly.

| Engine | Metric | Value | Basis |
|---|---|---|---|
| PhoASR STT | corpus WER | **0.2873** (CER 0.2304, exact 0.1722) | 180 human samples / 854.63 s (6B) |
| — worst split | natural spontaneous | 0.5178 | prompt-script ground truth, not verbatim (6B-L1) |
| — best split | reading | 0.0875 | verbatim transcripts |
| Static+OmniVoice | round-trip WER | **0.080** (CER 0.081, exact 67.2%) | 125 cloned WAVs judged by PhoASR (6C) |
| — worst clip | `VC_03` | 0.400 → **0.053** with number tokens scrubbed | digit-by-digit rendering vs cardinal GT (6C-F2) |
| — worst speaker | F30_03 | 0.1224 | n=5 clips |

**The cross-engine insight:** the TTS side is *easier for the STT than the actual users are*. Round-trip WER 0.080 vs human-speech 0.287 means downstream quality is bottlenecked on input acquisition (noise, distance, spontaneous speech), not on synthesis fidelity — improvement effort belongs on the STT side (number normalization gave 0.2873→0.2702; common-prompt 0.1053→0.0526) and on capture conditions.

## 4. Latency and cost comparison

| Path | Cost | Interactive fit |
|---|---|---|
| STT per utterance | RTF 0.125 (~12% of audio duration) | yes |
| Static announce | ~0.1 ms routing + disk stream | yes — preferred path |
| OmniVoice dynamic | 18–22 s + ~6.5 GB RSS + 37.8 s cold start | **no** — Godot `TTS_TIMEOUT_S` = 8 s fires before audio arrives; late replies are dropped client-side |
| VieNeu fallback | 11.6 ms proxy RTT (fake engine, Phase 4) | promising, unproven — no live weights |

There is **no server-side synthesis deadline** (Phase 5 warning): the server will spend ~20 s on a request whose client gave up after 8 s. Combined with QUEUE_MAX=4, a small burst of dynamic requests burns TTS capacity on already-dead work — a queued `check_deadline`/client-deadline propagation is the cheap fix.

## 5. Robustness comparison

| Axis | PhoASR STT | TTS (Static/OmniVoice output) |
|---|---|---|
| Distance | 0.5 m 0.339 → 3 m 0.655; attenuation alone harmless (clean flat ~0.28) — loss is noise-mediated | n/a |
| SNR | 30 dB 0.293 → 5 dB 0.752 | n/a |
| Noise type | none 0.286 / white 0.455 / **babble 0.531** | n/a |
| Degenerate mode | **low-SNR babble → hallucination loops (WER to 5.33)** — needs a no-transcription/energy gate (6D-F6) | near-silent TTS inputs: `check_audio` has no silence floor — 50 m distance still transcribes (6E-F-C), feeding the same hallucination mode |
| Output levels | n/a | −33.4→−15.8 dBFS RMS, 5 files peak >0.9; no WER impact (corr −0.085) but audible volume jumps (6C-F4) |

## 6. Failure-handling comparison — the cross-engine asymmetry

| | STT server | TTS server |
|---|---|---|
| Guarded scope | **only the audio path** (`process` lines 213–223) | catch-all wraps `speak` — every synth fault → `tts failed` |
| Unguarded surface | NLU call, `user_profile.attach`, `pick_voice`, `speech_hints` (lines 227–242) + `_work`'s `to_thread` (line 267) | none found in Phase 5 sweep |
| Consequence of one fault | **permanent worker death**: job never `task_done`s → `queue.join()` hangs; queued jobs strand; new work → `stt busy`; no `error` reply ever sent | one `tts failed` reply; service continues |
| Fallback | none | OmniVoice init failure → `vieneu_fallback` route (verified with raising stub; per-request fallback absent) |
| Client-visible | silent hangs + busy errors | structured `error` messages |

The STT defect is the single highest-severity finding across all audio phases: with the production dict-NLU being `DialogueEngine`, a dialogue/policy bug takes down the whole STT server rather than one utterance. Fix is cheap — wrap 227–242 in the same try/except and/or `try/finally: queue.task_done()` in `_work` (6E §3 fix sketch).

## 7. Engine selection recommendation

| Use case | Recommended route | Rationale |
|---|---|---|
| Speech capture | PhoASR as-is, + energy/no-transcription gate + 6E-D1 fix | only STT option; acceptable above ~1 m / 20 dB |
| Fixed announcements (departments, directions, escorts) | **Static** | 0.080 round-trip WER, sub-ms routing, zero marginal cost — covers the `announce_id`/canonical corpus |
| Unbounded dynamic text | OmniVoice **only if** latency budget ≥ ~25 s and a server-side deadline is added; otherwise reject at routing | current pairing with an 8 s client timeout guarantees dropped replies |
| Degradation fallback | VieNeu route — structurally correct, quality unverified | restore ONNX weights and run the deferred 6C eval before relying on it |
| Number-heavy text | any engine + spoken-number expansion in `text_for_tts` | VC_03 defect is systemic across all 25 profiles (0.400→0.053 scrubbed) |

## 8. Findings

| # | Finding | Severity |
|---|---|---|
| F1 | Two-tier pipeline: STT + Static are production-fit; OmniVoice dynamic is 2–3× over the client latency budget | high |
| F2 | STT error surface is asymmetric to TTS — the only catastrophic, non-recovering fault found lives on the STT path (6E-D1) | high |
| F3 | Bottleneck is capture-side: TTS round-trip (0.080) ≪ STT human-speech WER (0.287), and noise/distance dominate the STT number | high |
| F4 | Low-SNR babble triggers hallucination loops (WER 5.33); no silence/no-transcription guard anywhere on the input path (6D-F6 + 6E-F-C) | high |
| F5 | No server-side synth deadline; QUEUE_MAX=4 means a handful of dynamic requests consume ~20 s each of already-dead work | medium |
| F6 | Number rendering is the single largest TTS quality defect — systemic, fixable in `text_for_tts` normalization | medium |
| F7 | VieNeu fallback is structurally wired but empirically unverifiable (weights absent; 19 unattributable cache WAVs pollute `data/tts_cache`) | medium |
| F8 | Corpus data hygiene is the quiet risk: 63% of inventory rows carry issues (2,630 container mismatches, 390 duplicates) and the proposed fine-tune split leaks 70/180 eval ids (6A, 6B-L5) | medium |

## 9. Limitations

- **L1 — No apples-to-apples WER.** STT is scored on human speech; TTS is scored round-trip through the same STT — the 0.080 figure is operational, not an absolute synthesis-quality measure (6C-L3).
- **L2 — VieNeu absent.** One quarter of the TTS tier is structurally described but not measured.
- **L3 — OmniVoice dynamic latency not re-measured in Phase 6** — Phase 4 numbers (18–22 s) assumed stable; 6C evaluated already-rendered output.
- **L4 — Simulation-bound noise.** 6D acoustics come from `audio_sim`; real-room reverb/AEC behaviour may differ, though the clean-channel calibration (flat ~0.28) anchors the sim.
- **L5 — Synthesis, not measurement.** This phase adds no new runs; any number here is only as current as its source report.

## 10. Artifacts

- Source reports: `AUDIO_DATASET_VALIDATION_REPORT.md` (6A), `STT_AUDIO_QUALITY_REPORT.md` (6B), `TTS_AUDIO_QUALITY_REPORT.md` (6C), `AUDIO_NOISE_ROBUSTNESS_REPORT.md` (6D), `AUDIO_EDGE_CASE_REPORT.md` (6E), `TTS_PERFORMANCE_REPORT.md` (Phase 4), `TTS_ERROR_HANDLING_REPORT.md` (Phase 5)
- Eval data: `logs/phase6/{stt_eval,noise_eval,tts_eval}/` — row CSVs and summaries for every table above
- Regression suite: `tests/voice/test_stt_edge_cases.py` — 33/33 green
