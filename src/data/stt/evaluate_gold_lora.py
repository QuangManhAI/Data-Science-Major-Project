"""Evaluate offline fine-tuned PhoASR-whisper-small LoRA adapter on Gold Val, Test, and Human-95.

Loads offline `models/PhoASR-whisper-small` (`local_files_only=True`) + PEFT LoRA adapter
at `models/PhoASR-whisper-small-hospital-lora`, merges weights via `merge_and_unload()`,
and compares directly against the saved zero-shot baseline (`phoasr_baseline_gold_val_test.json`).

Outputs:
  - data/audio/artifacts/evaluation/phoasr_lora_gold_val_test.json
  - data/audio/artifacts/evaluation/phoasr_lora_test_predictions_compare.csv

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/evaluate_gold_lora.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

REPO = Path(__file__).resolve().parents[3]
BASE_MODEL_DIR = REPO / "models" / "PhoASR-whisper-small"
LORA_ADAPTER_DIR = REPO / "models" / "PhoASR-whisper-small-hospital-lora"
GOLD_SPLITS = REPO / "data" / "audio" / "gold" / "splits"
EVAL_DIR = REPO / "data" / "audio" / "artifacts" / "evaluation"
HUMAN_95_CSV = EVAL_DIR / "human_gold_95_manifest.csv"
BASELINE_JSON = EVAL_DIR / "phoasr_baseline_gold_val_test.json"
BASELINE_TEST_CSV = EVAL_DIR / "phoasr_baseline_test_predictions.csv"

OUT_JSON = EVAL_DIR / "phoasr_lora_gold_val_test.json"
OUT_TEST_CSV = EVAL_DIR / "phoasr_lora_test_predictions_compare.csv"

sys.path.insert(0, str(REPO / "src" / "data" / "stt"))
from evaluate_gold_baseline import compute_metrics, normalize_text  # noqa: E402


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading base {BASE_MODEL_DIR} + LoRA {LORA_ADAPTER_DIR} on {device} ({torch_dtype})...")

    processor = AutoProcessor.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    base_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
        torch_dtype=torch_dtype,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(LORA_ADAPTER_DIR))
    model = peft_model.merge_and_unload().to(device)
    model.eval()

    split_rows = {
        "validation": list(csv.DictReader((GOLD_SPLITS / "validation" / "metadata.csv").open("r", encoding="utf-8"))),
        "test": list(csv.DictReader((GOLD_SPLITS / "test" / "metadata.csv").open("r", encoding="utf-8"))),
        "human_gold_95": list(csv.DictReader(HUMAN_95_CSV.open("r", encoding="utf-8"))),
    }

    unique_paths: dict[str, Path] = {}
    for rows in split_rows.values():
        for r in rows:
            unique_paths[r["sample_id"]] = REPO / r["audio_path"]

    print(f"Transcribing {len(unique_paths)} unique clips with merged LoRA model...")
    preds_by_id: dict[str, dict] = {}
    batch_items = sorted(unique_paths.items())
    batch_size = 16

    for start in range(0, len(batch_items), batch_size):
        chunk = batch_items[start : start + batch_size]
        arrays, durs = [], []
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
            pred_ids = model.generate(
                input_features,
                language="vi",
                task="transcribe",
                max_new_tokens=64,
                use_cache=True,
            )
        texts = processor.batch_decode(pred_ids, skip_special_tokens=True)
        elapsed = time.perf_counter() - t0
        total_dur = max(sum(durs), 1e-6)

        for (sid, _), txt, dur in zip(chunk, texts, durs):
            preds_by_id[sid] = {
                "prediction": txt.strip(),
                "audio_dur_s": round(dur, 3),
                "batch_rtf": elapsed / total_dur,
            }

    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    summary: dict = {
        "base_model": "models/PhoASR-whisper-small",
        "lora_adapter": "models/PhoASR-whisper-small-hospital-lora",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "splits": {},
    }

    for name, rows in split_rows.items():
        gt_pairs = [(r["transcript_final"], preds_by_id[r["sample_id"]]["prediction"]) for r in rows]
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

        m_gt = compute_metrics(gt_pairs)
        b_gt = baseline["splits"][name]["vs_verified_gt"]
        summary["splits"][name] = {
            "vs_verified_gt": m_gt,
            "baseline_vs_verified_gt": b_gt,
            "delta_wer_pp": round(m_gt["wer_pct"] - b_gt["wer_pct"], 2),
            "delta_cer_pp": round(m_gt["cer_pct"] - b_gt["cer_pct"], 2),
            "delta_em_pp": round(m_gt["exact_match_pct"] - b_gt["exact_match_pct"], 2),
            "avg_audio_dur_s": round(float(np.mean(durs)), 3),
            "avg_rtf": round(float(np.mean(rtfs)), 4),
            "by_recording_mode": {k: compute_metrics(v) for k, v in sorted(by_mode.items())},
            "by_region": {k: compute_metrics(v) for k, v in sorted(by_region.items())},
            "by_speaker": {k: compute_metrics(v) for k, v in sorted(by_speaker.items())},
        }

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Side-by-side Test predictions CSV
    base_test_by_id = {
        r["sample_id"]: r["phoasr_prediction"]
        for r in csv.DictReader(BASELINE_TEST_CSV.open("r", encoding="utf-8"))
    }
    test_fields = [
        "sample_id", "physical_speaker_id", "region", "recording_mode",
        "transcript_final", "baseline_pred", "lora_pred",
        "baseline_wer", "lora_wer", "improved",
    ]
    with OUT_TEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=test_fields)
        w.writeheader()
        for r in split_rows["test"]:
            sid = r["sample_id"]
            gt_n = normalize_text(r["transcript_final"])
            bp = base_test_by_id[sid]
            lp = preds_by_id[sid]["prediction"]
            bw = jiwer.wer(gt_n, normalize_text(bp))
            lw = jiwer.wer(gt_n, normalize_text(lp))
            w.writerow({
                "sample_id": sid,
                "physical_speaker_id": r["physical_speaker_id"],
                "region": r["region"],
                "recording_mode": r["recording_mode"],
                "transcript_final": r["transcript_final"],
                "baseline_pred": bp,
                "lora_pred": lp,
                "baseline_wer": round(bw, 4),
                "lora_wer": round(lw, 4),
                "improved": int(lw < bw),
            })

    print("\n=== OFFLINE RTX 4060 VERIFICATION: BASELINE vs. FINE-TUNED LoRA ===")
    for name in ("validation", "test", "human_gold_95"):
        sp = summary["splits"][name]
        b = sp["baseline_vs_verified_gt"]
        m = sp["vs_verified_gt"]
        print(
            f"  {name:14s} (N={m['n']:3d}): Baseline {b['wer_pct']:5.2f}% -> LoRA {m['wer_pct']:5.2f}% "
            f"(Delta={sp['delta_wer_pp']:+5.2f} pp) | CER {b['cer_pct']:4.2f}%->{m['cer_pct']:4.2f}% "
            f"| EM {b['exact_match_pct']:5.1f}%->{m['exact_match_pct']:5.1f}% | RTF={sp['avg_rtf']:.4f}"
        )


if __name__ == "__main__":
    main()
