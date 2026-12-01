# Ariadne — Hybrid TTS Architecture Report

**Date:** 2026-05-10 · **Branch:** `quang-manh` · **Status:** Implemented and verified through Phase 6 TEST D; Phase 6 TEST E (full stack) not run.

This document covers Phase 0 (project discovery & safety audit) and Phase 1–3 (hybrid architecture design). Test/performance/error reports live in sibling files produced in later phases.

---

## 1. Discovery summary (verified facts)

| Item | Finding |
| :-- | :-- |
| Project root | `/Users/pickapu/Documents/PyCharmMiscProject/Data-Science-Major-Project` |
| Git state | Branch `quang-manh`; uncommitted modifications present — **preserved, not committed** |
| Speech pipeline | `stt_server` (WS **:8766** — PhoASR STT + NLU + `responses.build`) → Godot → `tts_server` (WS **:8767**) |
| Existing TTS | `tts_server.py`: `{"type":"speak","utt_id","text","voice"}` → `pcm16_b64`; queue max 4, single worker; `VieneuEngine` (VieNeu-TTS ONNX); `TtsCache` at `data/tts_cache/`; 24 kHz mono PCM16; `TTS_TIMEOUT_S=8.0`; `ROBOT_VOICE="Ngọc Huyền"` |
| Godot side | `tts_client.gd` = TTS insertion point; `dialogue_manager.gd` already has subtitle fallback when audio fails |
| Fixed-response source | `sim_vision/python/voice/responses.py` `FIXED` dict (~11 canned Vietnamese strings) + dynamic builders (`_floor_text`, `_facility`, `_department`) composed from `hospital_map.json` |
| Text normalizer | `tts/text_for_tts.py` — numbers→words, room digits spelled, abbreviations expanded. **Must run before both VieNeu and OmniVoice.** |
| Pre-gen pattern | `tts/pregen.py` — `all_responses()` → synthesizer loop → cache. Reusable template for OmniVoice pre-generation |
| Eval harness pattern | `tts/eval_tts_roundtrip.py` — TTS → PhoWhisper round-trip WER. Reusable for OmniVoice output audit |
| Cloning pipeline | `scripts/voice_cloning/run_pipeline.py` — raw m4a `data/raw/real_voice` → `data/processed/voice_cloning/`; manifest `manifests/voice_cloning_manifest.csv`; `TARGET_SR=24000`; `EXCLUDE_DIRS = {"Open_Datasets", "Giọng clone"}` (synthetic dirs already excluded from references); resumable |
| Speaker artifacts | **25 profiles** under `data/processed/voice_cloning/` — each has `reference_processed.wav` (24 kHz mono); **24 `cloned_samples` dirs** with **125 `VC_*.wav`** total (5 sentences × 25 speakers) |
| Cloned sentences | VC_01 "Xin chào, tôi là robot hỗ trợ tại bệnh viện." · VC_02 "Bạn vui lòng đi thẳng đến cuối hành lang." · VC_03 "Khoa Nội nằm ở tầng hai, phòng 205." · VC_04 "Bạn cần tôi hỗ trợ tìm phòng khám nào?" · VC_05 "Cảm ơn bạn đã sử dụng dịch vụ hỗ trợ của chúng tôi." |
| OmniVoice | v0.2.1 + torch 2.14.1 in conda base; `OmniVoice.from_pretrained("g-group-ai-lab/g-omnivoice", device_map="cpu")`; `generate(text, language="vi", ref_audio)`; 24 kHz out; **CPU RTF ≈ 8.88 → NOT real-time; must be async** |
| Eval flags (audit) | `LH Nam30 M30` sim 0.779 (ref only 2.4 s — re-select ref); `LH Nam50 M50` WER 0.333; `LH Nữ30 F30_03` WER 0.286 — **flagged, not default**. Nữ20 0.012/0.949, Nam20 0.037/0.936 are the strongest profiles. WER is ASR-vs-ASR; 14/24 corroborated, 5 divergent, 5 unverified |

## 2. Key design constraints derived from discovery

1. **OmniVoice is ~9× slower than real-time on CPU.** A 3 s sentence ≈ 27 s generation — far above the current `TTS_TIMEOUT_S=8.0`. Dynamic path must be async, queue-controlled, and return a structured interim/timeout response rather than block.
2. **Existing protocol must stay backward-compatible.** `{"type":"speak","utt_id","text","voice"}` keeps working. New fields are additive only (`mode`, `announcement_id`, `speaker_id`).
3. **VieNeu remains the real-time tier.** It is the designated *safe fallback* when OmniVoice is unavailable, times out, or fails — it is already fast, cached, and stable. The hybrid adds OmniVoice, it does not replace VieNeu.
4. **Static WAVs exist only for the 5 VC_ sentences per speaker.** Other `FIXED` responses have no pre-generated cloned WAV → they route to dynamic (or Vieneu cache). The static registry must map *announcement_id → text → per-speaker WAV path*, not assume full coverage.
5. **Reference selection matters.** Registry defaults to an eval-validated speaker (Nữ20-tier); flagged speakers (M30/M50/F30_03) are registered but `evaluation_status: flagged` and never auto-selected.

## 3. Target architecture

```mermaid
flowchart TD
    subgraph Godot["Godot 4.7.2"]
        DM[dialogue_manager.gd]
        TC[tts_client.gd]
        AP[Audio playback]
        DM --> TC --> AP
        AP -. subtitle fallback .-> DM
    end

    subgraph Backend["Python backend — sim_vision/python"]
        STT[stt_server :8766<br/>PhoASR + NLU + responses.build]
        TS[tts_server :8767<br/>additive: mode/announcement_id/speaker_id]
        TR[TTS Router<br/>deterministic rules]
        SA[Static Audio Service<br/>announcement registry + WAV lookup]
        DY[Dynamic TTS Service<br/>OmniVoice lazy-load + async queue]
        VN[VieNeuEngine<br/>real-time safe fallback]
        SR[Speaker Registry<br/>25 profiles, eval flags]
        STT --> DM
        TS --> TR
        TR --> SA
        TR --> DY
        TR -. fallback .-> VN
        SR --> SA
        SR --> DY
    end

    subgraph Data["data/processed/voice_cloning"]
        WAV[125 cloned VC_*.wav<br/>24 kHz mono]
        REF[25 reference_processed.wav]
        MAN[manifests/voice_cloning_manifest.csv]
    end

    DM -->|ws :8767 speak| TS
    TS -->|pcm16_b64 / structured error| DM
    SA --> WAV
    DY --> REF
    SR --> MAN
    YOLO[YOLOv8n — untouched] --- Godot
```

## 4. New modules (Phase 1–3 implementation plan)

| Module (under `sim_vision/python/tts/`) | Responsibility |
| :-- | :-- |
| `speaker_registry.py` | Load 25 profiles from manifest + filesystem; validate `reference_processed.wav` existence/integrity (ffprobe); expose `default_speaker()` (eval-validated), `get(id)`, `available()`; mark `evaluation_status` / `availability_status` |
| `announcement_registry.json` | Centralized map `announcement_id → {text, vc_id}`; WAV paths resolved per-speaker at runtime — no scattered absolute paths |
| `static_audio.py` | Path A: `resolve(announcement_id|exact_text, speaker_id) → Path|None`; existence check, streaming read (no eager RAM load), fallback signal |
| `omnivoice_engine.py` | Path B: lazy `OmniVoice.from_pretrained` (model cache reused, no Gradio, no re-download); async generation worker; output validation (24 kHz mono WAV, non-empty, duration sanity); temp-file cleanup |
| `tts_router.py` | Deterministic routing per §5; returns `{mode, wav|pcm, speaker, error}` structured result |
| `hybrid_tts_server.py` | Extends `tts_server.py` contract additively; controlled inference queue (max 1 in-flight OmniVoice job — CPU-bound); per-mode timeouts |

Modified (minimal, additive): `tts_server.py` (or a thin subclass), `tts_client.gd` (optional new fields + longer dynamic timeout), `dialogue_manager.gd` untouched (existing fallback preserved).

## 5. Routing rules (deterministic, testable)

| # | Condition | Result |
| :-- | :-- | :-- |
| 1 | Empty/whitespace text | Structured error `EMPTY_TEXT` |
| 2 | `announcement_id` or exact `FIXED` text match **and** WAV exists for speaker | **Static WAV** (no OmniVoice call) |
| 3 | Static match but WAV missing/corrupt | → rule 4 (dynamic), log `STATIC_MISS` |
| 4 | Novel/contextual text | **Dynamic OmniVoice** (async) |
| 5 | OmniVoice unavailable / init failure / timeout / bad output | **VieNeu fallback** + `error: OMNIVOICE_FALLBACK` |
| 6 | Invalid `speaker_id` | Default available speaker + warning field |
| 7 | Speaker flagged & explicitly requested | Allowed, warning `SPEAKER_FLAGGED` |
| 8 | Generation failure after retry | Controlled error `TTS_FAILED`; robot stays responsive |

## 6. Phase 0 protection checklist — current status

| Rule | Status |
| :-- | :-- |
| Raw voice dataset unchanged | ✅ untouched (read-only so far) |
| Cloning artifacts unchanged | ✅ untouched |
| Evaluation results unchanged | ✅ untouched |
| YOLO model unchanged | ✅ untouched |
| STT model unchanged | ✅ untouched |
| No fine-tuning | ✅ none performed |
| No GitHub push | ✅ none performed; uncommitted user work preserved |
| Config backups before modify | ✅ `config.py` edits are additive-only; original preserved by git (uncommitted diff, recoverable) |

## 7. Known limitations / open risks

- **Dynamic latency vs `TTS_TIMEOUT_S`:** OmniVoice on CPU cannot meet 8 s. Mitigation: dynamic mode gets its own timeout; Godot plays subtitle + optional "please wait" static line while generating.
- **RAM budget (16 GB shared):** YOLO + Whisper + Godot + OmniVoice. Lazy single-load, controlled queue, bounded TTS cache — measured in Phase 4.
- **Reference quality ≠ uniform:** M30 ref is 2.4 s; flagged speakers excluded from default selection.
- **WER methodology caveat:** ASR-vs-ASR corroboration for 14/24 samples only; registry carries `evaluation_status` so human review can downgrade speakers later.
- **Static coverage:** only 5 sentences have cloned WAVs; extending coverage = new pre-gen run of `run_pipeline.py`-style job (Phase 1 optional extension, no raw-data changes).

## 8. Phase 4 measurements (Apple Silicon, CPU-only, conda base, real `g-omnivoice` weights)

Measured with the real OmniVoice model loaded (weights already in local HF cache — no download):

| Metric | Value |
| :-- | :-- |
| Model init + first synthesis | 37.8 s (load + Whisper auto-ASR of ref audio) |
| Warm synthesis latency | 18.5–22.1 s for 2.8–5.4 s of audio |
| Real-time factor (warm) | ≈ 4–6.5× — **NOT real-time on CPU** |
| RSS before model load | ≈ baseline (engine lazy-loads) |
| RSS after model load | 4 622 MB |
| Peak RSS after first synth | 6 639 MB |
| RSS plateau, requests 2–4 | 6 639 → 6 685 → 6 685 MB |
| RSS after `gc` | 6 685 MB — stable, **no accumulation/leak** |
| Output format | 24 kHz mono float32, finite, peak 0.68 (no clipping) |
| Sequential-request behaviour | Latency ~constant, scales with utterance length; memory plateaus |

Interpretation: peak RSS ~6.7 GB fits inside the 16 GB budget but is **tight** once Godot + YOLOv8n + STT coexist. The confirmed limitations in §7 stand — dynamic mode needs its own timeout and an async playback/subtitle story; no real-time claim is made.

## 9. Component status

| Component | Status |
| :-- | :-- |
| Discovery & safety audit | **PASS** |
| Architecture design | **PASS** |
| Speaker registry | **PASS** — 25/25 profiles discovered, flagged speakers (M30, M50, F30_03) excluded from default |
| Static audio service | **PASS** — `announce_id` + exact-text match verified over WS, no OmniVoice call |
| Dynamic OmniVoice service | **PASS WITH WARNINGS** — real model verified end-to-end; RTF ≈ 6.5× on CPU, ~6.7 GB RSS |
| TTS router | **PASS** — `static`, `omnivoice` and `vieneu_fallback` routes all verified (incl. fallback on synth failure via fake VieNeu server on :8767) |
| Performance & resource checks | **PASS WITH WARNINGS** — sequential requests stable, no memory accumulation; not real-time |
| Godot integration | NOT TESTED — requires running Godot + STT + YOLO stack (Phase 6 TEST E) |

**Overall integration status: CONDITIONALLY READY** — hybrid routing, speaker management and both TTS paths verified; dynamic path is CPU-bound (~6.5× RTF, ~6.7 GB RSS) so production use needs the async/timeout mitigations in §7 plus a full-stack TEST E run.
