"""Evaluate offline zero-shot PhoASR-whisper-small baseline on Gold Val, Test, and Human-95 diagnostic.

Loads `models/PhoASR-whisper-small` (`local_files_only=True`, FP16 CUDA on RTX 4060).
Computes both:
  - Raw-Script WER/CER (prediction vs pre-cleaning `script_reference`)
  - Verified-GT WER/CER (prediction vs cleaned `transcript_final`)
  - Stratified breakdowns by speaker, region, and recording_mode (`_r` vs `_n`) + RTF

Outputs:
  - data/audio/artifacts/evaluation/phoasr_baseline_gold_val_test.json
  - data/audio/artifacts/evaluation/phoasr_baseline_test_predictions.csv

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/evaluate_gold_baseline.py
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

REPO = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO / "models" / "PhoASR-whisper-small"
GOLD_SPLITS = REPO / "data" / "audio" / "gold" / "splits"
EVAL_DIR = REPO / "data" / "audio" / "artifacts" / "evaluation"
HUMAN_95_CSV = EVAL_DIR / "human_gold_95_manifest.csv"

OUT_JSON = EVAL_DIR / "phoasr_baseline_gold_val_test.json"
OUT_TEST_CSV = EVAL_DIR / "phoasr_baseline_test_predictions.csv"


def normalize_text(text: str) -> str:
    """Normalize Vietnamese text: lowercase, strip punctuation, collapse whitespace."""
    s = (text or "").lower().strip()
    s = re.sub(r"[.,?!\"'()\[\]{}:;\-—–]+", " ", s)
    return " ".join(s.split())


def compute_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Compute WER, CER, and exact-match % over (reference, hypothesis) normalized pairs."""
    refs = [normalize_text(r) for r, _ in pairs]
    hyps = [normalize_text(h) for _, h in pairs]
    exact = sum(1 for r, h in zip(refs, hyps) if r == h)
    return {
        "n": len(pairs),
        "wer_pct": round(jiwer.wer(refs, hyps) * 100.0, 2) if pairs else 0.0,
        "cer_pct": round(jiwer.cer(refs, hyps) * 100.0, 2) if pairs else 0.0,
        "exact_match_pct": round((exact / max(len(pairs), 1)) * 100.0, 2),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_DIR} on {device} ({torch_dtype})...")

    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()

    # Collect unique audio paths across Val (255), Test (265), and Human-95 (95)
    split_rows = {
        "validation": list(csv.DictReader((GOLD_SPLITS / "validation" / "metadata.csv").open("r", encoding="utf-8"))),
        "test": list(csv.DictReader((GOLD_SPLITS / "test" / "metadata.csv").open("r", encoding="utf-8"))),
        "human_gold_95": list(csv.DictReader(HUMAN_95_CSV.open("r", encoding="utf-8"))),
    }

    unique_paths: dict[str, Path] = {}
    for rows in split_rows.values():
        for r in rows:
            unique_paths[r["sample_id"]] = REPO / r["audio_path"]

    print(f"Transcribing {len(unique_paths)} unique clips with PhoASR-whisper-small...")
    preds_by_id: dict[str, dict] = {}
    batch_items = sorted(unique_paths.items())
    batch_size = 16

    for start in range(0, len(batch_items), batch_size):
        chunk = batch_items[start : start + batch_size]
        arrays = []
        durs = []
        for _, p in chunk:
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            assert sr == 16000
            arrays.append(y)
            durs.append(len(y) / sr)

        t0 = time.perf_counter()
        inputs = processor(arrays, sampling_rate=16000, return_tensors="pt", padding="longest")
        input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
        with torch.no_grad():
            pred_ids = model.generate(input_features, language="vi", task="transcribe", max_new_tokens=128)
        texts = processor.batch_decode(pred_ids, skip_special_tokens=True)
        elapsed = time.perf_counter() - t0
        total_dur = max(sum(durs), 1e-6)

        for (sid, _), txt, dur in zip(chunk, texts, durs):
            preds_by_id[sid] = {
                "prediction": txt.strip(),
                "audio_dur_s": round(dur, 3),
                "batch_rtf": elapsed / total_dur,
            }

    summary: dict = {
        "model": "models/PhoASR-whisper-small",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "splits": {},
    }

    for name, rows in split_rows.items():
        gt_pairs = [(r["transcript_final"], preds_by_id[r["sample_id"]]["prediction"]) for r in rows]
        raw_pairs = [(r["script_reference"], preds_by_id[r["sample_id"]]["prediction"]) for r in rows]
        durs = [preds_by_id[r["sample_id"]]["audio_dur_s"] for r in rows]
        rtfs = [preds_by_id[r["sample_id"]]["batch_rtf"] for r in rows]

        by_mode: dict[str, list[tuple[str, str]]] = defaultdict(list)
        by_region: dict[str, list[tuple[str, str]]] = defaultdict(list)
        by_speaker: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in rows:
            pair = (r["transcript_final"], preds_by_id[r["sample_id"]]["prediction"])
            by_mode[r["recording_mode"]].append(pair)
            by_region[r["region"]].append(pair)
            by_speaker[r["physical_speaker_id"]].append(pair)

        summary["splits"][name] = {
            "vs_verified_gt": compute_metrics(gt_pairs),
            "vs_raw_script": compute_metrics(raw_pairs),
            "avg_audio_dur_s": round(float(np.mean(durs)), 3),
            "avg_rtf": round(float(np.mean(rtfs)), 4),
            "by_recording_mode": {k: compute_metrics(v) for k, v in sorted(by_mode.items())},
            "by_region": {k: compute_metrics(v) for k, v in sorted(by_region.items())},
            "by_speaker": {k: compute_metrics(v) for k, v in sorted(by_speaker.items())},
        }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export detailed Test predictions CSV
    test_fields = [
        "sample_id",
        "physical_speaker_id",
        "true_age",
        "gender",
        "region",
        "recording_mode",
        "prompt_code",
        "verification_status",
        "human_verified",
        "script_reference",
        "transcript_final",
        "phoasr_prediction",
        "sample_wer_vs_gt",
        "sample_wer_vs_raw",
    ]
    with OUT_TEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=test_fields)
        w.writeheader()
        for r in split_rows["test"]:
            pred = preds_by_id[r["sample_id"]]["prediction"]
            w_gt = jiwer.wer(normalize_text(r["transcript_final"]), normalize_text(pred))
            w_raw = jiwer.wer(normalize_text(r["script_reference"]), normalize_text(pred))
            w.writerow({
                "sample_id": r["sample_id"],
                "physical_speaker_id": r["physical_speaker_id"],
                "true_age": r["true_age"],
                "gender": r["gender"],
                "region": r["region"],
                "recording_mode": r["recording_mode"],
                "prompt_code": r["prompt_code"],
                "verification_status": r["verification_status"],
                "human_verified": r["human_verified"],
                "script_reference": r["script_reference"],
                "transcript_final": r["transcript_final"],
                "phoasr_prediction": pred,
                "sample_wer_vs_gt": round(w_gt, 4),
                "sample_wer_vs_raw": round(w_raw, 4),
            })

    print("\n=== ZERO-SHOT PhoASR-whisper-small BASELINE SUMMARY ===")
    for name in ("validation", "test", "human_gold_95"):
        sp = summary["splits"][name]
        gt = sp["vs_verified_gt"]
        rw = sp["vs_raw_script"]
        print(
            f"  {name:14s} (N={gt['n']:3d}): Verified-GT WER={gt['wer_pct']:5.2f}% CER={gt['cer_pct']:5.2f}% EM={gt['exact_match_pct']:5.1f}% "
            f"| Pre-Clean Raw-Script WER={rw['wer_pct']:5.2f}% | RTF={sp['avg_rtf']:.4f}"
        )


if __name__ == "__main__":
    main()
