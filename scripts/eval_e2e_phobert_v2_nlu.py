"""End-to-End Verification: Live LoRA v2 ASR + PhoBERT NLU v2 (underthesea) + Dialogue Policy.

Runs:
  1. Full 265 Gold Test evaluation across all 5 input tiers (`gt_clean`, `asr_clean_1m`,
     `asr_babble_20dB_1m`, `asr_babble_10dB_2m`, `asr_babble_5dB_3m`) comparing:
       - `rule`:    `dialogue.build_engine("rule")`
       - `phobert`: `dialogue.build_engine("phobert")` (PhoBERT NLU v2 + underthesea on CUDA)
     Saves `sim_vision/reports/e2e_asr_v2_phobert_v2_nlu.json`.
  2. Live WAV -> PhoWhisperTranscriber (LoRA v2) -> DialogueEngine("phobert") smoke test on 5 real clips.

Usage:
  .\\.venv\\Scripts\\python.exe scripts/eval_e2e_phobert_v2_nlu.py --staged-dir <gold_test_265_dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import accuracy_score, f1_score

REPO = Path(__file__).resolve().parents[1]
SIM_PY = REPO / "sim_vision" / "python"
if str(SIM_PY) not in sys.path:
    sys.path.insert(0, str(SIM_PY))

from nlu import config as nlu_config, dialogue, policy  # noqa: E402
from voice import audio_sim, config as voice_config  # noqa: E402
from voice.transcriber import PhoWhisperTranscriber  # noqa: E402


TIERS = (
    ("gt_clean", "clean_1m", "transcript_gt"),
    ("asr_clean_1m", "clean_1m", "asr_hyp"),
    ("asr_babble_20dB_1m", "babble_20dB_1m", "asr_hyp"),
    ("asr_babble_10dB_2m", "babble_10dB_2m", "asr_hyp"),
    ("asr_babble_5dB_3m", "babble_5dB_3m", "asr_hyp"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E LoRA v2 ASR + PhoBERT NLU v2 verification")
    parser.add_argument(
        "--staged-dir",
        type=Path,
        required=True,
        help="Directory containing gold_asr_v2_transcripts.csv, metadata.csv, and wav/",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "sim_vision" / "reports" / "e2e_asr_v2_phobert_v2_nlu.json",
    )
    args = parser.parse_args()

    print(f"Resolved STT model : {voice_config.STT_MODEL_ID}")
    print(f"Resolved NLU model : {nlu_config.PHOBERT_FT_DIR}")

    rows_all = list(csv.DictReader((args.staged_dir / "gold_asr_v2_transcripts.csv").open("r", encoding="utf-8")))
    by_cond: dict[str, list[dict]] = {}
    for r in rows_all:
        if r["split"] == "test":
            by_cond.setdefault(r["condition"], []).append(r)

    rule_eng = dialogue.build_engine("rule")
    phobert_eng = dialogue.build_engine("phobert", device="auto")
    print(f"PhoBERT NLU threshold={phobert_eng.threshold} | device={phobert_eng.nlu.model.device}")

    labels_19 = sorted({r["intent"] for r in by_cond["clean_1m"]})

    # Reference clean Policy decisions from true GT transcripts
    gt_ref_policies = []
    for r in by_cond["clean_1m"]:
        gt_out = phobert_eng(r["transcript_gt"], {})
        gt_ref_policies.append((gt_out["action"], gt_out["target"]))

    results: dict = {
        "stt_model": str(voice_config.STT_MODEL_ID),
        "nlu_model": str(nlu_config.PHOBERT_FT_DIR),
        "nlu_device": str(phobert_eng.nlu.model.device),
        "nlu_threshold": phobert_eng.threshold,
        "tiers": {},
        "live_audio_smoke_test": [],
    }

    print("\n=== HELD-OUT GOLD TEST E2E EVALUATION (N=265 x 5 TIERS) ===")
    for tier_name, cond_key, col in TIERS:
        rows = by_cond[cond_key]
        y_true = [r["intent"] for r in rows]
        texts = [r[col] for r in rows]

        tier_res = {}
        for eng_name, eng in (("rule", rule_eng), ("phobert_v2", phobert_eng)):
            preds_i, preds_pol, lats = [], [], []
            for txt in texts:
                out = eng(txt, {})
                preds_i.append(out["intent"])
                preds_pol.append((out["action"], out["target"]))
                lats.append(out["nlu_ms"])
            acc = accuracy_score(y_true, preds_i) * 100.0
            f1_19 = f1_score(y_true, preds_i, labels=labels_19, average="macro", zero_division=0) * 100.0
            pol_agree = sum(a == b for a, b in zip(preds_pol, gt_ref_policies)) / len(rows) * 100.0
            tier_res[eng_name] = {
                "intent_accuracy_pct": round(acc, 2),
                "macro_f1_19_pct": round(f1_19, 2),
                "policy_vs_gt_pct": round(pol_agree, 2),
                "mean_nlu_ms": round(sum(lats) / len(lats), 2),
            }

        results["tiers"][tier_name] = tier_res
        r_m, p_m = tier_res["rule"], tier_res["phobert_v2"]
        print(
            f"  [{tier_name:19s}] Rule: Acc={r_m['intent_accuracy_pct']:5.2f}% Pol={r_m['policy_vs_gt_pct']:5.2f}% | "
            f"PhoBERT-v2: Acc={p_m['intent_accuracy_pct']:5.2f}% F1={p_m['macro_f1_19_pct']:5.2f}% "
            f"Pol={p_m['policy_vs_gt_pct']:5.2f}% ({p_m['mean_nlu_ms']:.1f}ms)"
        )

    # Live WAV -> PhoWhisperTranscriber -> PhoBERT NLU v2 smoke test on 5 diverse test clips
    stt = PhoWhisperTranscriber(device="auto", beams=1)
    test_meta = list(csv.DictReader((args.staged_dir / "metadata.csv").open("r", encoding="utf-8")))
    picks = []
    seen_intents = set()
    for row in test_meta:
        if row["intent"] not in seen_intents and len(picks) < 5:
            picks.append(row)
            seen_intents.add(row["intent"])

    print("\n=== LIVE AUDIO -> LORA V2 ASR -> PHOBERT V2 NLU -> POLICY SMOKE TEST ===")
    for row in picks:
        wav_path = args.staged_dir / "wav" / Path(row["audio_path"]).name
        y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = y.mean(axis=1).astype(np.float32)
        t0 = time.perf_counter()
        hyp = stt.transcribe(mono, sr, row["sample_id"])
        asr_ms = (time.perf_counter() - t0) * 1000.0
        nlu_out = phobert_eng(hyp, {})
        rec = {
            "sample_id": row["sample_id"],
            "true_intent": row["intent"],
            "gt_text": row["transcript_final"],
            "asr_hyp": hyp,
            "asr_ms": round(asr_ms, 1),
            "pred_intent": nlu_out["intent"],
            "intent_conf": nlu_out["intent_conf"],
            "action": nlu_out["action"],
            "target": nlu_out["target"],
            "response": nlu_out["response"],
        }
        results["live_audio_smoke_test"].append(rec)
        print(
            f"  {row['sample_id']} ({row['intent']}): ASR='{hyp}' ({asr_ms:.0f}ms) -> "
            f"{nlu_out['intent']} ({nlu_out['intent_conf']:.3f}) | action={nlu_out['action']} target={nlu_out['target']}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E2E ASR+NLU v2 report -> {args.out_json}")


if __name__ == "__main__":
    main()
