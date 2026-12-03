"""4-Condition Clean + Hospital Noise/Distance E2E STT + NLU Benchmark.

Runs the live `sim_vision/python` pipeline classes (`PhoWhisperTranscriber`, `voice.audio_sim.render`,
`nlu.nlu.Nlu("rule")`, `nlu.policy.decide`) on the 265 Gold Test clips comparing:
  - Base:        models/PhoASR-whisper-small
  - Merged LoRA: models/PhoASR-whisper-small-hospital-merged

Conditions evaluated per clip (deterministic CRC32 seed per clip+condition):
  1. clean_1m        (distance_m=1.0, noise="none",   snr_db=30.0)
  2. babble_20dB_1m  (distance_m=1.0, noise="babble", snr_db=20.0)
  3. babble_10dB_2m  (distance_m=2.0, noise="babble", snr_db=10.0)
  4. babble_5dB_3m   (distance_m=3.0, noise="babble", snr_db=5.0)

Usage:
  .\\.venv\\Scripts\\python.exe scripts/eval_e2e_stt_nlu_hospital.py --test-dir <staged_gold_test_dir>
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[1]
SIM_PY = REPO / "sim_vision" / "python"
if str(SIM_PY) not in sys.path:
    sys.path.insert(0, str(SIM_PY))

from nlu import config as nlu_config, policy  # noqa: E402
from nlu.nlu import Nlu  # noqa: E402
from voice import audio_sim, config as voice_config  # noqa: E402
from voice.text_norm import normalize  # noqa: E402
from voice.transcriber import PhoWhisperTranscriber  # noqa: E402


@dataclass(frozen=True)
class EvalCondition:
    name: str
    distance_m: float
    noise: str
    snr_db: float


CONDITIONS: tuple[EvalCondition, ...] = (
    EvalCondition("clean_1m", 1.0, "none", 30.0),
    EvalCondition("babble_20dB_1m", 1.0, "babble", 20.0),
    EvalCondition("babble_10dB_2m", 2.0, "babble", 10.0),
    EvalCondition("babble_5dB_3m", 3.0, "babble", 5.0),
)


def condition_seed(clip_id: str, cond: EvalCondition) -> int:
    return zlib.crc32(f"0:{clip_id}:{cond.distance_m}:{cond.snr_db}:{cond.noise}".encode())


def load_test_clips(test_dir: Path) -> list[dict]:
    """Load 265 Gold Test rows and 16 kHz mono float32 waveforms."""
    meta_path = test_dir / "metadata.csv"
    wav_dir = test_dir / "wav"
    rows: list[dict] = []
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            wav_name = Path(r["audio_path"]).name
            wav_path = wav_dir / wav_name
            if not wav_path.is_file():
                wav_path = REPO / r["audio_path"]
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            if sr != voice_config.SAMPLE_RATE:
                raise ValueError(f"{wav_path.name}: expected {voice_config.SAMPLE_RATE} Hz, got {sr}")
            mono = audio.mean(axis=1).astype(np.float32)
            rows.append(
                {
                    "sample_id": r["sample_id"],
                    "speaker_id": r["physical_speaker_id"],
                    "transcript_final": r["transcript_final"],
                    "audio": mono,
                    "duration_s": mono.size / voice_config.SAMPLE_RATE,
                }
            )
    return rows


def render_clip_audio(
    clip: dict,
    all_clips: list[dict],
    cond: EvalCondition,
) -> tuple[np.ndarray, float]:
    """Render acoustic condition deterministically matching voice.eval_stt & audio_sim."""
    rng = np.random.default_rng(condition_seed(clip["sample_id"], cond))
    if cond.noise == "none":
        return audio_sim.render(clip["audio"], cond.distance_m, cond.snr_db, "none", rng)

    others = [c["audio"] for c in all_clips if c["speaker_id"] != clip["speaker_id"]]
    if not others:
        others = [c["audio"] for c in all_clips if c["sample_id"] != clip["sample_id"]]

    def noise_fn(noise: str, n: int, local_rng: np.random.Generator) -> np.ndarray:
        k = min(int(local_rng.integers(audio_sim.BABBLE_MIN, audio_sim.BABBLE_MAX + 1)), len(others))
        picks = sorted(local_rng.choice(len(others), size=k, replace=False))
        return audio_sim.make_babble([others[i] for i in picks], n, local_rng)

    return audio_sim.render(
        clip["audio"],
        cond.distance_m,
        cond.snr_db,
        cond.noise,
        rng,
        noise_fn=noise_fn,
    )


def evaluate_model(
    label: str,
    model_dir: Path,
    clips: list[dict],
    nlu: Nlu,
    gt_refs: list[dict],
) -> dict:
    """Evaluate one PhoWhisperTranscriber across all 4 hospital acoustic conditions."""
    print(f"\n=== Evaluating [{label}] from {model_dir} ===")
    transcriber = PhoWhisperTranscriber(model_id=str(model_dir), device="auto", beams=1)
    print(f"Loaded on device={transcriber.device} dtype={transcriber.dtype}")

    cond_results: dict[str, dict] = {}
    for cond in CONDITIONS:
        word_errs = 0
        ref_words = 0
        char_errs = 0
        ref_chars = 0
        exact_matches = 0
        intent_hits = 0
        policy_hits = 0
        latencies_ms: list[float] = []
        total_audio_s = 0.0

        for clip, gt in zip(clips, gt_refs):
            rendered, _ = render_clip_audio(clip, clips, cond)
            t0 = time.perf_counter()
            hyp = transcriber.transcribe(rendered, voice_config.SAMPLE_RATE, clip["sample_id"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            total_audio_s += clip["duration_s"]

            ref_norm = gt["ref_norm"]
            hyp_norm = normalize(hyp)
            if ref_norm == hyp_norm:
                exact_matches += 1

            w = jiwer.process_words(ref_norm, hyp_norm)
            c = jiwer.process_characters(ref_norm, hyp_norm)
            word_errs += w.substitutions + w.deletions + w.insertions
            ref_words += len(ref_norm.split())
            char_errs += c.substitutions + c.deletions + c.insertions
            ref_chars += len(ref_norm)

            pred_intent = nlu.understand(hyp)
            pred_policy = policy.decide(pred_intent, 0, None, nlu_config.CONF_THRESHOLD_DEFAULT)
            if pred_intent.intent == gt["intent"]:
                intent_hits += 1
            if (pred_policy.action, pred_policy.target) == (gt["action"], gt["target"]):
                policy_hits += 1

        n = len(clips)
        total_infer_s = sum(latencies_ms) / 1000.0
        res = {
            "condition": asdict(cond),
            "n": n,
            "wer_pct": round(100.0 * word_errs / ref_words, 2),
            "cer_pct": round(100.0 * char_errs / ref_chars, 2),
            "exact_match_pct": round(100.0 * exact_matches / n, 2),
            "intent_agreement_pct": round(100.0 * intent_hits / n, 2),
            "policy_agreement_pct": round(100.0 * policy_hits / n, 2),
            "mean_latency_ms": round(sum(latencies_ms) / n, 2),
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "avg_rtf": round(total_infer_s / max(total_audio_s, 1e-6), 4),
        }
        cond_results[cond.name] = res
        print(
            f"  [{cond.name:15s}] WER={res['wer_pct']:5.2f}% | CER={res['cer_pct']:4.2f}% | "
            f"EM={res['exact_match_pct']:5.2f}% | Intent={res['intent_agreement_pct']:5.2f}% | "
            f"Policy={res['policy_agreement_pct']:5.2f}% | Lat={res['mean_latency_ms']:5.1f}ms (RTF={res['avg_rtf']:.4f})"
        )

    del transcriber
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"model_dir": str(model_dir), "conditions": cond_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="4-condition E2E STT+NLU benchmark")
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=REPO / "data" / "audio" / "gold" / "splits" / "test",
        help="Directory containing metadata.csv and wav/ for the 265 Gold Test clips",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "sim_vision" / "reports" / "e2e_stt_nlu_hospital_v1.json",
    )
    args = parser.parse_args()

    clips = load_test_clips(args.test_dir)
    nlu = Nlu("rule")
    gt_refs = []
    for c in clips:
        ref_norm = normalize(c["transcript_final"])
        gt_i = nlu.understand(c["transcript_final"])
        gt_p = policy.decide(gt_i, 0, None, nlu_config.CONF_THRESHOLD_DEFAULT)
        gt_refs.append(
            {
                "ref_norm": ref_norm,
                "intent": gt_i.intent,
                "action": gt_p.action,
                "target": gt_p.target,
            }
        )

    print(f"Loaded {len(clips)} Gold Test clips | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    base_res = evaluate_model(
        "base",
        REPO / "models" / "PhoASR-whisper-small",
        clips,
        nlu,
        gt_refs,
    )
    merged_res = evaluate_model(
        "merged_lora",
        REPO / "models" / "PhoASR-whisper-small-hospital-merged",
        clips,
        nlu,
        gt_refs,
    )

    payload = {
        "n_clips": len(clips),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "nlu_mode": "rule + policy.decide (vs GT transcript reference)",
        "models": {
            "base": base_res,
            "merged_lora": merged_res,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E2E benchmark JSON to {args.out_json}")


if __name__ == "__main__":
    main()
