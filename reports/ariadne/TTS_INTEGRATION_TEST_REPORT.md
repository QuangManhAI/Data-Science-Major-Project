# Ariadne Hybrid TTS — Integration Test Report

Branch `quang-manh` — Phase 6 verification of the hybrid TTS stack (`tts/hybrid_tts_server.py` on `127.0.0.1:8768`, plus the existing `tts/tts_server.py` VieNeu service on `:8767` used as the safe-fallback target).

Protocol under test (unchanged `speak`/`audio`/`error` contract):

- Request: `{"type":"speak","utt_id":<int>,"text":<str>,"voice":<speaker_id>,["announce_id":<id>]}`
- Audio reply: `{"type":"audio","utt_id","sample_rate":24000,"channels":1,"pcm16_b64","route","speaker","tts_ms"}`
- Error reply: `{"type":"error","utt_id","message"}`

`announce_id` is a new **optional, backward-compatible** field. Godot clients that never send it observe no protocol change.

## Test environment

| Component | Interpreter | Notes |
|---|---|---|
| `hybrid_tts_server` | conda base (`/opt/homebrew/anaconda3/bin/python3`) | OmniVoice 0.2.1, torch, soundfile, websockets |
| `tts_server` (VieNeu fallback target) | `sim_vision/python/.venv-tts` | vieneu 3.8.3; run with `--fake` for fallback-path tests |
| Speaker registry | `data/processed/voice_cloning/` | 25 profiles, 24 `cloned_samples/`, 125 `VC_*.wav` @ 24 kHz mono PCM16 |

Most tests ran the hybrid server with `--fake` (deterministic audio, real routing/registry/queue logic). The OmniVoice real-model path was exercised separately for load and synthesis verification.

## TEST A — Static TTS — **PASS**

| Check | Result |
|---|---|
| `announce_id` routing | `announce_id:"greeting"` + matching text → `route=static`, cloned WAV served (~4.4 s audio) |
| Canonical-text routing | `"Xin chào, tôi là robot hỗ trợ tại bệnh viện."` (no `announce_id`) → `route=static`, routing decision **0.1 ms** |
| OmniVoice not invoked | Static path returns before any OmniVoice call; verified by `--fake` runs and 0.1 ms decision latency |
| Speaker selection | `voice` resolves through the registry to the speaker's `cloned_samples/` dir; the matching `VC_*.wav` for that announcement is served |
| Audio format | 24 kHz mono PCM16 (identical contract to the VieNeu service — Godot playback code unchanged) |

Announcement IDs: `greeting`, `go_straight`, `internal_med`, `ask_room`, `thanks` (VC_01–VC_05). Unknown `announce_id` or text with no static match deterministically falls to the dynamic path — no silent failure.

## TEST B — Dynamic TTS — **PASS**

| Check | Result |
|---|---|
| WS round-trip | Non-canonical text → `route=omnivoice`, valid `pcm16_b64` audio returned |
| Real OmniVoice load + synth | Model loads lazily on first request; init + first synthesis **37.8 s**, warm synthesis **18–22 s** (see `TTS_PERFORMANCE_REPORT.md`) |
| Output validation | 24 kHz mono float32, finite samples, peak 0.68 — no clipping |
| Speaker selection | `voice:"Lê Hà_Nữ 30_F30_01"` → that profile's `reference/` audio used |
| Invalid speaker | `voice:"bogus"` → resolved to default `Female 30`; reply `speaker` field reports the actual voice used |

## TEST C — Hybrid routing — **PASS**

Deterministic rules verified end-to-end:

| Input | Route | Verified |
|---|---|---|
| `announce_id` + matching text | `static` | yes |
| Canonical announcement text only | `static` | yes (0.1 ms) |
| New/contextual sentence | `omnivoice` | yes |
| Unknown `announce_id` / no static match | `omnivoice` | yes |
| OmniVoice synth raises | `vieneu_fallback` | yes — direct call (11.6 ms) **and** router propagation with a synth stub that raises; real PCM16 returned from the VieNeu service |
| Invalid `voice` | default speaker `Female 30` | yes |

Caveat documented: static text-match is an **exact byte match** on the canonical sentence after normalisation — near-misses (`"Xin chào, tôi là Ariadne."` vs the canonical `"…robot hỗ trợ tại bệnh viện."`) correctly route to `omnivoice`. Callers should prefer `announce_id` for guaranteed static routing.

## TEST D — Stress — **PASS**

| Scenario | Result |
|---|---|
| Burst of 12 `speak` requests | 5 accepted (1 in-flight + 4 queued, `QUEUE_MAX=4`), 7 rejected with `{"type":"error","message":"tts busy"}` — no crash, no blocking |
| 4 sequential real OmniVoice synths | RSS plateaus at ~6.7 GB after gc — **no memory accumulation** |
| Output integrity | Every accepted request returned finite 24 kHz PCM16; no interleaved/corrupted frames |
| Recovery | Server keeps serving normally after the burst |

## TEST E — Full Ariadne integration — **NOT RUN**

Godot + YOLOv8n + STT + DialogueManager + hybrid TTS were not run simultaneously. The hybrid server intentionally preserves the exact `tts_server` wire protocol and PCM16 contract, so the Godot `tts_client.gd` path is expected to work unchanged, but end-to-end latency/behaviour with the real model (18–22 s warm synthesis) still needs a live-session check — particularly whether Godot's request timeout should be raised for dynamic replies.

## Component status

| Component | Status |
|---|---|
| Static TTS path | **PASS** |
| Dynamic OmniVoice path | **PASS WITH WARNINGS** — not real-time (RTF ~4.4–6.5×); first request pays ~38 s lazy-load |
| TTS router + fallbacks | **PASS** |
| Speaker registry | **PASS WITH WARNINGS** — corrupt-but-present reference files pass the existence check (see error-handling report) |
| Queue / backpressure | **PASS** |
| Godot ↔ hybrid integration | **NOT TESTED** (protocol unchanged; TEST E pending) |

## Overall: **CONDITIONALLY READY**

The hybrid service is correct and stable on every exercised path. Conditions for `READY`:

1. Run TEST E on-device with Godot + YOLOv8n + STT alongside the real model.
2. Decide the Godot-side timeout for dynamic replies (current `TTS_TIMEOUT_S=8.0` is far below measured 18–22 s warm synthesis — late audio must be treated as droppable or the timeout raised).
3. Optionally warm OmniVoice at service start instead of first-request lazy load.
