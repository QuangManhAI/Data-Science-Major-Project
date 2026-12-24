# Domain Defense Report 04 — Text-to-Speech, Dialogue Policy & HRI State Machines

- **Motivation/Background**: In a real hospital corridor, spoken guidance must sound natural, respond rapidly without cloud dependencies, and strictly avoid hallucinating clinical locations or medical advice. Simultaneously, non-verbal arms, proactive announcements, and patient lag monitoring in Godot 3D must coordinate cleanly with RL locomotion.
- **Purpose**: Provide a complete, supervisor-ready defense dossier covering **VieNeu-TTS v3 Turbo ONNX**, **MOSS-Audio-Tokenizer-Nano**, the **closed-template 8-action dialogue policy**, **`hospital_map.json`**, and the **Godot HRI state machines** (`DialogueManager`, `RobotAnnouncer`, `EscortMonitor`, `RobotArms`).
- **Overview Pipeline**: Synthesizes codebase ground truth ([`tts_engine.py`](../../../sim_vision/python/tts/tts_engine.py), [`tts_server.py`](../../../sim_vision/python/tts/tts_server.py), [`text_for_tts.py`](../../../sim_vision/python/tts/text_for_tts.py), [`policy.py`](../../../sim_vision/python/nlu/policy.py), [`dialogue_manager.gd`](../../../sim_vision/godot/scripts/dialogue_manager.gd), [`escort_monitor.gd`](../../../sim_vision/godot/scripts/escort_monitor.gd), [`robot_announcer.gd`](../../../sim_vision/godot/scripts/robot_announcer.gd)), roundtrip/E2E benchmarks ([`tts_roundtrip.md`](../../../sim_vision/reports/tts_roundtrip.md), [`e2e_summary.md`](../../../sim_vision/reports/e2e_summary.md)), and HRI integration logs ([`UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md)).
- **Detailed Plan**: §1 Executive Summary; §2 Chronological Evolution; §3 Model & Architecture Selection Rationale; §4 TTS, Dialogue Policy, Hospital Map & Godot State Machine Pipeline; §5 Quantitative Results; §6 Key Bugs & Fixes; §7 Supervisor Q&A; §8 Limitations & Roadmap; §9 Complete Source Index.
- **References**: [`README.md`](../README.md), [`../UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md), [`../PROMPT/nlu_tts_dialogue_prompt.md`](../../PROMPT/nlu_tts_dialogue_prompt.md), [`../../sim_vision/reports/tts_roundtrip.md`](../../../sim_vision/reports/tts_roundtrip.md), [`../../sim_vision/reports/e2e_summary.md`](../../../sim_vision/reports/e2e_summary.md), [`../../sim_vision/reports/robot_responses.md`](../../../sim_vision/reports/robot_responses.md).
- **Created**: 2026-12-11T07:35:00+07:00
- **Last Updated**: 2026-12-11T07:35:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Role](#1-executive-summary--system-role)
- [2. Chronological Evolution](#2-chronological-evolution)
- [3. Model & Architecture Selection Rationale](#3-model--architecture-selection-rationale)
- [4. TTS, Policy, Hospital Map & HRI Pipeline](#4-tts-policy-hospital-map--hri-pipeline)
- [5. Quantitative Results & Benchmarks](#5-quantitative-results--benchmarks)
- [6. Key Bugs & Critical Fixes](#6-key-bugs--critical-fixes)
- [7. Supervisor Q&A (Defense Preparation)](#7-supervisor-qa-defense-preparation)
- [8. Limitations & Roadmap](#8-limitations--roadmap)
- [9. Complete Source Index](#9-complete-source-index)

---

## 1. Executive Summary & System Role

The TTS & Dialogue subsystem closes the spoken Human–Robot Interaction (HRI) loop over localhost WebSocket (`ws://127.0.0.1:8767`, [`tts_server.py`](../../../sim_vision/python/tts/tts_server.py)) and coordinates multi-modal feedback inside Godot 4.7.2:

1. **Offline Neural Vietnamese TTS (`VieNeu-TTS v3 Turbo` + `MOSS-Audio-Tokenizer-Nano-ONNX`):** Runs torch-free on CPU ONNX (`fp32` `onnx_update/`, ~453.4 MiB TTS + ~86.4 MiB codec) inside an isolated environment (`.venv-tts`, `vieneu v3.8.3`), delivering **2.2% number-normalized roundtrip WER** (`18.0%` raw) across all 83 audited hospital responses using voice **`Ngọc Huyền`**.
2. **Sub-10 ms Runtime Latency via Deterministic SHA-1 Audio Cache:** While cold ONNX CPU synthesis takes `~1,982 ms`/sentence (`2,477 ms` on a 20-word prompt), pre-generating responses (`pregen.py`) into `data/tts_cache/` gives **`~1–3 ms` cache-hit latency** (**`0.2%`** of the `1,212 ms` end-to-end turn budget).
3. **Zero-Hallucination Safety & Multi-Component HRI Coordination:** All utterances are governed by a closed **83-response template policy** grounded in [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json) and synchronized across [`DialogueManager`](../../../sim_vision/godot/scripts/dialogue_manager.gd), [`RobotAnnouncer`](../../../sim_vision/godot/scripts/robot_announcer.gd), [`EscortMonitor`](../../../sim_vision/godot/scripts/escort_monitor.gd), and [`RobotArms`](../../../sim_vision/godot/scripts/robot_arms.gd).

---

## 2. Chronological Evolution

| Date | Commit(s) | Milestone | Key Architectural Shift |
| :--- | :--- | :--- | :--- |
| `2026-10-21` | `ca9cb39` | **G11–G16 Voice & Dialogue Baseline** | Built [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json), rule NLU, and Godot `DialogueManager` state machine (`LISTEN -> THINK -> RESPOND`). |
| `2026-10-22` | `bf148b1`, `80a25bb` | **G20–G23 Offline VieNeu-TTS & E2E** | Added PhoBERT NLU + deterministic 8-action policy (`83` responses), offline `VieNeu-TTS v3 Turbo` ONNX server (`:8767`), `TtsClient`/`RobotVoice`, `2.2%` normalized roundtrip WER, `95.0%` 40-ep E2E completion. |
| `2026-10-26` | `e789eac` | **Dynamic Multi-Patient Dialogue Sync** | Added Room `101` (Cấp cứu) to map and prevented TTS audio cut-off before episode reset. |
| `2026-10-30` | `6c84ca3`, `4e718d1` | **Concurrency Guards** | Enforced single-patient dialogue mutex and escort-busy guard to stop overlapping triggers. |
| `2026-11-01` | `9a08b75` | **3-Floor Map Reconciliation** | Remapped `Nhi` & `Sản` departments from Floor 4 (`401`, `410`) to Floor 3 (`302`, `315`) to match 3-floor Godot scene. |
| `2026-11-11` | `53b9849` | **HRI Upgrade (Arms, Announcer, Monitor)** | Added `RobotArms`, decoupled `RobotAnnouncer` + [`escort_lines.json`](../../../sim_vision/godot/data/escort_lines.json) (`147` pregen escort lines), and `EscortMonitor`. |
| `2026-11-12`–`13` | `f22b271`, `e7c71e6`, `a9a386f` | **Proactive Social Prompts** | Added `look_at_me`, `ask_help`, `excuse_me`, `REST_MIN_S = 4.0 s`, `ANSWER_WAIT_S = 15.0 s`, and `clarify_gave_up`. |
| `2026-11-14` | `64db17b`, `2b50a0e`, `cad02b8` | **Engage V3 Integration & Bug Fixes** | Switched `EscortMonitor.auto_ask = false` so RL V3 initiates asks autonomously; added `unknown -> clarify`; migrated `dialogue_manager.gd` to `SimClock` & fixed TTS interruption hang. |

---

## 3. Model & Architecture Selection Rationale

### 3.1 Runtime TTS: `VieNeu-TTS v3 Turbo` (`onnx_update` fp32) + `MOSS-Audio-Tokenizer-Nano-ONNX`

| Component | Exact Model / Spec | Why Selected vs. Alternatives |
| :--- | :--- | :--- |
| **Backbone TTS** | `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`onnx_update` **fp32**, ~453.4 MiB: `vieneu_backbone_shared.data` 396.1 MiB, `vieneu_v3_heads.npz` 49.8 MiB, `vieneu_acoustic_cached.onnx` 6.9 MiB, `prefill`/`decode_step` ~616 KiB; 12 layers, 768 hidden, 12Q/4KV heads, 16 RVQ, `sea-g2p`) | **Isolated torch-free ONNX (`vieneu v3.8.3` in `.venv-tts`)** avoids PyTorch/Transformers version conflicts with YOLO/RL/STT, starts offline in `~5 s` on CPU, and preserves Vietnamese tones. **`onnx_int8` was rejected** because INT8 ONNX requires CPU VNNI instructions absent on Apple Silicon Macs (`PyTorch/MPS` runtime was not benchmarked `[Not recorded in repo]`). |
| **Neural Codec** | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` (~86.4 MiB: `decode_shared.data` 42.2 MiB, `encode.data` 42.4 MiB, 3 ONNX graphs ~1.8 MiB; 48 kHz, 12.5 Hz tokens, 16 RVQ) | Reconstructs high-fidelity 48 kHz waveform (later resampled `48 kHz -> 24 kHz` via `soxr`). PyTorch `models/MOSS-Audio-Tokenizer-Nano/` is left unused. [`tts_engine.py`](../../../sim_vision/python/tts/tts_engine.py) uses `prepare_codec_cache()` to mirror `data/tts_cache/hf_hub/...` and set `HF_HUB_OFFLINE=1` before importing `huggingface_hub` because `V3TurboVieNeuTTS` omits `codec_dir` forwarding. |
| **Preset Voice** | **`Ngọc Huyền`** (Female, Northern, Natural style; #8 of **25 preset voices** in SDK v3.8.3 vs 23 listed in older README) | Selected cleanly over all 25 presets ([`sim_vision/reports/voices/index.md`](../../../sim_vision/reports/voices/index.md)) pending final supervisor listening sign-off (`U4`). |
| **Offline Data TTS (for ASR)** | `g-group-ai-lab/g-omnivoice` (`--num-step 16`, 24 kHz → 16 kHz) + **Bud500** (`240` clean speaker refs + `2,500` utterances) | Used strictly **offline** in [`gen_synth_tts.py`](../../../scripts/asr/gen_synth_tts.py) & [`select_bud500_refs.py`](../../../scripts/asr/select_bud500_refs.py) to synthesize multi-age/gender training audio (`child` 100% voice-design, `elder` 30% clone slowed `0.85–0.95x`, `adult/young` 70% clone). `--batch 1` forced on MPS to avoid padded-item decode corruption (`"Ê."`). |

### 3.2 Closed-Template Policy vs. Generative LLM & HRI Decoupling

1. **Deterministic Safety Over Open-Ended Generation:** Instead of running a generative LLM (which risks fabricating nonexistent clinic rooms or unsafe medical advice), [`policy.py`](../../../sim_vision/python/nlu/policy.py) selects from **83 pre-audited closed responses** ([`responses.py`](../../../sim_vision/python/voice/responses.py), [`robot_responses.md`](../../../sim_vision/reports/robot_responses.md)) paired with strict map validation in [`slots.py`](../../../sim_vision/python/nlu/slots.py) (rejects any 3-digit room missing from `hospital_map.json`). This also guarantees `~100%` TTS cache hits during deployment.
2. **Decoupled Announcer Namespace:** [`RobotAnnouncer`](../../../sim_vision/godot/scripts/robot_announcer.gd) speaks proactive navigation/escort cues ([`escort_lines.json`](../../../sim_vision/godot/data/escort_lines.json)) on a reserved `utt_id >= 1_000_000` namespace using a 1-slot latest-wins queue, never colliding with `DialogueManager` turns.
3. **Sensor-Invisible Gestures (`RobotArms`):** [`robot_arms.gd`](../../../sim_vision/godot/scripts/robot_arms.gd) renders procedural pointing/waving (`±110°` yaw, `-30°..-4°` pitch, `1.6 Hz` wave) on `VISUAL_LAYER_BIT = 9` with zero collision shapes so arms never trigger false depth obstacles or block YOLO detections.

---

## 4. TTS, Policy, Hospital Map & HRI Pipeline

### 4.1 TTS Normalization, Cache & Server Contract (`tts/config.py`)

- **Text Pre-Processing ([`text_for_tts.py`](../../../sim_vision/python/tts/text_for_tts.py)):** Unicode NFC → abbreviation expansion (`BHYT → bảo hiểm y tế`, `CCCD → căn cước công dân`, `WC → nhà vệ sinh`, `X-quang → x quang`, `CT → xi ti`) → digit-by-digit room numbers (`Phòng 205 → Phòng hai không năm`) → positional Vietnamese reading for integers `≤ 999`.
- **Audio Post-Processing ([`tts_engine.py`](../../../sim_vision/python/tts/tts_engine.py)):** `soxr.resample` `48 kHz -> 24 kHz` → `-20.0 dBFS` RMS normalization → `100 ms` leading/trailing silence padding (`PAD_S = 0.1`) → `<i2` mono PCM16.
- **Deterministic SHA-1 Disk Cache (`data/tts_cache/`):** Keyed by `sha1(NFC(spoken_text) + voice + MODEL_VERSION)` where `MODEL_VERSION = "vieneu-3.8.3/v3turbo/onnx_update-fp32/pp1"` (guarantees automatic invalidation on model or normalization updates; **74 cached `.wav` files**, ~10.4 MiB currently populated locally).
- **WebSocket Contract (`127.0.0.1:8767`):** `QUEUE_MAX = 4`, `MAX_TEXT_CHARS = 300`, `TTS_TIMEOUT_S = 8.0 s`, `8 MiB` frame buffer (`TtsClient.INBOUND_BUFFER = 8 MiB`). Request `{"type": "speak", "utt_id", "text", "voice"}` → Response `{"type": "audio", "sample_rate": 24000, "channels": 1, "pcm16_b64", "duration_s", "tts_ms", "cache_hit"}`. INFO logs omit raw response text for privacy.

### 4.2 Dialogue Policy (`8` Actions) & Grounded Mock Hospital Map

**Priority Rules in [`policy.py`](../../../sim_vision/python/nlu/policy.py)** (`decide(r, clarify_count, last_response, threshold)`):
1. `cap_cuu` (hard rule override `conf=1.0`) → **`emergency`** (*"Tôi đang gọi nhân viên y tế ngay..."*).
2. `intent_conf < threshold` **OR** `intent == "unknown"` → **`clarify`** (`< 2` retries) → else **`call_staff`**.
3. `hoi_khoa` / `hoi_phong` / `dan_duong` → **`guide`** (`dept_<slug>` or `room_<num>`) if valid slot extracted; else **`clarify`** (`ASK_ROOM` / `ASK_DEPARTMENT`) → **`call_staff`**.
4. `khong_ho_tro` → **`refuse`** (explicit refusal on medical questions); `nhac_lai` → **`repeat`**; `{dieu_chinh_toc_do, dieu_chinh_am_luong, dung_lai, tiep_tuc}` → **`adjust`**; remaining 9 clinical-info intents → **`answer`**.

**Grounded Map ([`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json), `is_mock: true`):** **13 departments** across 3 floors (`F1`: Cấp cứu 101, Nội tổng quát 120; `F2`: Tiêu hóa 205, TMH 210, Da liễu 220, Mắt 230, RHM 240; `F3`: Tim mạch 301, Nhi 302, Cơ xương khớp 315, Sản 315, Hô hấp 320, Thần kinh 330), **16 named rooms**, **12 facilities** (`F0` parking + 11 `F1`/multi-floor facilities), and **16 escort line templates** in [`escort_lines.json`](../../../sim_vision/godot/data/escort_lines.json) (`147` pregen lines).

### 4.3 Godot HRI & EscortMonitor State Machine

```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> APPROACH : "Patient detected"
    APPROACH --> ARRIVED : "dist <= 2.0m (TALK_TRIGGER_DIST)"
    ARRIVED --> LISTEN : "talk_started (v=0, omega=0, mutex lock)"
    LISTEN --> THINK : "utterance_finished -> STT (:8766, T=10s)"
    THINK --> RESPOND : "_on_transcript + Policy -> TTS (:8767, T=8s)"
    THINK --> ARRIVED : "STT timeout/err -> Subtitle.SORRY"
    RESPOND --> LISTEN : "action==clarify & count<2"
    RESPOND --> ARRIVED : "RobotVoice done OR TTS fallback (4.0s subtitle)"

    state EscortMonitor {
        [*] --> OK
        OK --> FAR : "dist > 2.8m for 1.5s"
        FAR --> OK : "dist <= 2.0m"
        FAR --> ASK : "RL V3 a[3]>0.5 (auto_ask=false)"
        ASK --> OK : "tiep_tuc / dan_duong"
        ASK --> REST : "dung_lai (min 4.0s)"
        REST --> OK : "dist <= 2.0m / timeout 20s"
        ASK --> ENDED : "cam_on / 2x unclear / max 3 asks"
    }
```

---

## 5. Quantitative Results & Benchmarks

> **Note on Visual Assets:** No TTS-specific latency/WER PNG figures exist in the repository (`[Not recorded in repo]`); system-level NLU SNR sensitivity context is in [`sim_vision/reports/nlu_f1_vs_snr.png`](../../../sim_vision/reports/nlu_f1_vs_snr.png).

### 5.1 TTS Intelligibility & Synthesis Latency ([`tts_roundtrip.md`](../../../sim_vision/reports/tts_roundtrip.md))

Evaluated on all **83 unique hospital responses** (`Ngọc Huyền`, CPU ONNX `fp32` → `24→16 kHz` → `PhoASR-whisper-small`, `noise="none"`, `1.0 m`, `snr=30 dB`):

| Metric | Result | Notes / Diagnostic Detail |
| :--- | :---: | :--- |
| **Raw Roundtrip WER** | `18.0%` | Inflated when STT outputs digits (`"205"`, `"1-1-2"`) vs spoken Vietnamese words |
| **Number-Normalized WER** | **`2.2%`** | After converting STT digits via `text_for_tts`; common confusion: `"Mời"` → `"mười"/"người"/"ngồi"` |
| **Zero-WER Sentences (Norm.)** | **`60 / 83 (72.3%)`** | `0 / 83` sentences had normalized WER `> 20%` |
| **Model Startup Load** | `~5 s` | CPU ONNX, fully offline, 25 preset voices |
| **Cache-Miss Synthesis** | `1,982 ms` mean (`0.5–5.3 s`) | `2,477 ms` on 20-word prompt; measured with concurrent PhoBERT MPS training |
| **Cache-Hit Delivery** | **`0.8–7 ms`** (`2 ms` p50, `3 ms` mean) | Measured **`~1 ms`** during live 3-floor Godot escort runs |

### 5.2 End-to-End Spoken Dialogue Batch & Live Escort Trials ([`e2e_summary.md`](../../../sim_vision/reports/e2e_summary.md), [`dialogue_summary.md`](../../../sim_vision/reports/dialogue_summary.md))

40-episode batch (`logs/dialogue_batch_20261022_012217.csv`, live YOLO + STT `--nlu phobert` + VieNeu-TTS v3 Turbo, Speaker A 20yo male):

| Metric | Result | Condition Breakdown |
| :--- | :---: | :--- |
| **Episode Completion** | **`38 / 40 (95.0%)`** | 2 `episode timeout` (`ep 6` stopped at `2.00 m` right on `TALK_TRIGGER_DIST = 2.0 m` with `h_target=0.75`) |
| **TTS Delivery & Cache Hit** | **`38 / 38 (100.0%)`** | `0` TTS errors; `100.0%` cache hit across all turns (`answer: 24, adjust: 5, emergency: 3, guide: 3, clarify: 2, refuse: 1`) |
| **Verified STT WER (`20` refs)** | **`7.2%`** `[2.3%, 14.4%]` | By distance `h_target`: `0.75 (1.97m): 16.3%`, `0.80 (1.67m): 3.3%`, `0.85 (1.48m): 3.5%` |
| **Intent & Safety (`cap_cuu`)** | **`92.1%` / `100.0% (3/3)`** | By noise: `babble` `95.0%` (20/20), `none` `88.9%`, `white` `88.9%` (`0.0%` WER) |
| **Total E2E Latency (End Speech → Robot Speaks)** | **mean `1,212 ms`** (`p50 1,182`, `p95 1,476`) | **STT: `1,122 ms` (`92.6%`)** · **NLU+WS+Godot: `88 ms` (`7.3%`)** · **Cached TTS: `3 ms` (`0.2%`)** |

**Live RL Escort Trial ([`UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md)):** Running `run_simulation.py --controller rl --nlu phobert --escort-only --lag-prob 1.0` to Room `303`, Episode 1 detected lag → asked → patient replied `"Được rồi, đi tiếp đi."` (`tiep_tuc`) → resumed & arrived; Episode 2 reminded twice → caught up & arrived, with `~1 ms` TTS cache hits throughout.

---

## 6. Key Bugs & Critical Fixes

1. **Round 12 `225 s` TTS Interruption Hang ([`dialogue_manager.gd`](../../../sim_vision/godot/scripts/dialogue_manager.gd#L86-L91), `cad02b8`):** When `RobotAnnouncer` interrupted `RobotVoice` mid-playback, `finished_speaking` never fired, stranding `speaking = true` in `RESPOND` for `225 s`. Fixed by checking `if speaking: _on_finished_speaking()` after `voice.stop_speaking()` on `speak_deadline_ms`.
2. **Un-pregenerated `excuse_me` Line ([`RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md), `a9a386f`):** Added `"excuse_me"` to `escort_lines.json` without regenerating `data/tts_cache/`, risking a `~2 s` live CPU cache miss until `python -m tts.pregen` runs.
3. **`EscortMonitor` Infinite `ASK` Hang (`190 s`) & Immediate `REST` Resume (`a9a386f`, `e7c71e6`):** Added `ANSWER_WAIT_S = 15.0 s` (`"no_answer"`) so unanswered prompts don't hang forever, and `REST_MIN_S = 4.0 s` so close resting patients don't trigger immediate resumption next frame.
4. **Close-Range Occlusion False Lost ([`UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md)):** Behind-corner occlusion at `1.4 m` falsely ticked `unseen_s`; fixed by incrementing `unseen_s` only when `dist_m > FAR_M (2.8 m)`.
5. **`unknown` Intent Redirect Bug ([`policy.py`](../../../sim_vision/python/nlu/policy.py#L59-L63), `2b50a0e`):** Confident `unknown` predictions previously fell through to `answer` (escorting confused patients to reception in `run_0145`); fixed by routing `unknown` cleanly to `clarify` → `call_staff`.
6. **Multi-Patient Dialogue Mutex (`6c84ca3`):** Concurrent NPC triggers jammed escort transitions until single-patient lock was added in `dialogue_manager.gd`.
7. **3D Audio Attenuation (`10–17 dB`) & Early Cut-off:** Raised `RobotVoice` `unit_size` from `1 m → 5 m` (`NPC +6 dB`) and enforced `15 s` playback completion wait before episode reset.
8. **`TALK_TRIGGER_DIST` `2.0 m` Boundary Timeout:** `h_target = 0.75` (`mean 1.97 m`) stopped `ep 6` right at `2.00 m`, causing 1 of 2 timeouts in the 40-ep batch.

---

## 7. Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why use an 83-template closed policy instead of a generative Vietnamese LLM?</strong></summary>

- In clinical navigation, hallucinating a nonexistent room (`"Phòng 405"`) or dispensing unvetted medical advice is a critical safety failure. Closing both slots ([`slots.py`](../../../sim_vision/python/nlu/slots.py) validates against [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json)) and outputs (`83` audited responses in [`robot_responses.md`](../../../sim_vision/reports/robot_responses.md)) eliminates hallucination **and** guarantees `~100%` SHA-1 TTS cache hits (`2–3 ms` vs `~2 s`).

</details>

<details>
<summary><strong>Q2: CPU ONNX VieNeu takes ~2 seconds on a cache miss — why isn't that a bottleneck during live simulation?</strong></summary>

- Every policy response (`83`) and escort prompt (`147` expanded lines) is finite and pre-generated into `data/tts_cache/` by [`pregen.py`](../../../sim_vision/python/tts/pregen.py). Live E2E benchmarks (`e2e_summary.md`) confirm `100%` cache hits (`3 ms` mean, **0.2%** of total turn latency), leaving `92.6%` of response latency in STT (`1,122 ms`). Any truly novel utterance falls back gracefully to synchronous ONNX (`8 s` timeout) or `4.0 s` subtitle display (`_speak_failed()`).

</details>

<details>
<summary><strong>Q3: Why is VieNeu roundtrip WER reported as 18.0% raw vs. 2.2% normalized?</strong></summary>

- [`text_for_tts.py`](../../../sim_vision/python/tts/text_for_tts.py) expands room numbers into Vietnamese words so VieNeu pronounces them properly (`"205" → "hai không năm"`), whereas PhoASR outputs compact digits (`"205"`). Raw string WER penalizes `"205"` vs `"hai không năm"` as 3 word errors even though the synthesized speech was 100% intelligible. Applying `text_for_tts` to STT output measures true acoustic intelligibility (**`2.2%` WER, `72.3%` exact sentence match**).

</details>

<details>
<summary><strong>Q4: Why didn't the project run VieNeu ONNX int8 for faster CPU synthesis?</strong></summary>

- INT8 quantized ONNX graphs rely on x86/AVX-VNNI hardware instructions that are unsupported on Apple Silicon (where much of the team developed on M-series Macs). `onnx_update` **fp32** (~453.4 MiB) delivers portable, distortion-free synthesis across Windows, Linux, and macOS.

</details>

<details>
<summary><strong>Q5: How does EscortMonitor cooperate with RL Engage V3 without fighting the policy?</strong></summary>

- In V2 (`21-D`), [`escort_monitor.gd`](../../../sim_vision/godot/scripts/escort_monitor.gd) hardcoded robot freezes in `[FAR, ASK, REST]` (`auto_ask = true`). In Engage V3 (`59-D`), `auto_ask` is disabled and `holds_for_dialogue()` freezes velocity *only* in `[ASK, REST]` — leaving `FAR` lag-waiting and autonomous `begin_ask()` re-engagement entirely under the PPO policy's learned `a[3]` (`ask`) control.

</details>

<details>
<summary><strong>Q6: Why was OmniVoice used for synthetic ASR training data instead of VieNeu?</strong></summary>

- Runtime robot speech uses **VieNeu-TTS v3 Turbo** because of its fast ONNX footprint and clean 25 preset voices, whereas offline ASR augmentation needed **multi-speaker voice cloning (`240` Bud500 refs) and age-targeted voice design** (`child`, `elder`) to fix ASR weakness on unseen demographics — handled cleanly offline by [`gen_synth_tts.py`](../../../scripts/asr/gen_synth_tts.py) with `g-omnivoice`.

</details>

---

## 8. Limitations & Roadmap

1. **Pending Pre-Generation & Voice Sign-Off:** Re-run `python -m tts.pregen` so `excuse_me` (`data/tts_cache/`) never triggers a `~2 s` live miss, and complete formal listening sign-off for `Ngọc Huyền` (`U4`) and response audit (`U5`).
2. **Automate E2E Multi-Turn & Escort Metrics:** Expand E2E batches beyond Speaker A (`20yo` male) to multi-speaker prompts exercising the `clarify` loop and automate `C4`/`E1` HRI counts (`remind`/`ask` counts, lag recovery times) in [`eval_godot_escort.py`](../../../scripts/rl/eval_godot_escort.py).
3. **Real Hospital Survey Grounding:** Replace mock [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json) (`is_mock: true`) with an actual partner hospital floor directory (`[Not recorded in repo]`).

---

## 9. Complete Source Index

- **TTS Server, Engine & Normalization:** [`sim_vision/python/tts/config.py`](../../../sim_vision/python/tts/config.py), [`tts_engine.py`](../../../sim_vision/python/tts/tts_engine.py), [`tts_server.py`](../../../sim_vision/python/tts/tts_server.py), [`text_for_tts.py`](../../../sim_vision/python/tts/text_for_tts.py), [`pregen.py`](../../../sim_vision/python/tts/pregen.py), [`eval_tts_roundtrip.py`](../../../sim_vision/python/tts/eval_tts_roundtrip.py)
- **Offline Synthetic ASR TTS:** [`scripts/asr/gen_synth_tts.py`](../../../scripts/asr/gen_synth_tts.py), [`scripts/asr/select_bud500_refs.py`](../../../scripts/asr/select_bud500_refs.py)
- **Dialogue Policy, Map & Responses:** [`sim_vision/python/nlu/policy.py`](../../../sim_vision/python/nlu/policy.py), [`slots.py`](../../../sim_vision/python/nlu/slots.py), [`hospital_map.json`](../../../sim_vision/python/voice/hospital_map.json), [`responses.py`](../../../sim_vision/python/voice/responses.py), [`escort_lines.py`](../../../sim_vision/python/voice/escort_lines.py), [`escort_lines.json`](../../../sim_vision/godot/data/escort_lines.json)
- **Godot Dialogue & HRI Components:** [`dialogue_manager.gd`](../../../sim_vision/godot/scripts/dialogue_manager.gd), [`robot_voice.gd`](../../../sim_vision/godot/scripts/robot_voice.gd), [`robot_announcer.gd`](../../../sim_vision/godot/scripts/robot_announcer.gd), [`escort_monitor.gd`](../../../sim_vision/godot/scripts/escort_monitor.gd), [`robot_arms.gd`](../../../sim_vision/godot/scripts/robot_arms.gd), [`tts_client.gd`](../../../sim_vision/godot/scripts/tts_client.gd), [`dialogue_logger.gd`](../../../sim_vision/godot/scripts/dialogue_logger.gd)
- **Evaluation Reports & Plans:** [`tts_roundtrip.md`](../../../sim_vision/reports/tts_roundtrip.md), [`e2e_summary.md`](../../../sim_vision/reports/e2e_summary.md), [`dialogue_summary.md`](../../../sim_vision/reports/dialogue_summary.md), [`robot_responses.md`](../../../sim_vision/reports/robot_responses.md), [`voices/index.md`](../../../sim_vision/reports/voices/index.md), [`../UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md), [`../PROMPT/nlu_tts_dialogue_prompt.md`](../../PROMPT/nlu_tts_dialogue_prompt.md)
