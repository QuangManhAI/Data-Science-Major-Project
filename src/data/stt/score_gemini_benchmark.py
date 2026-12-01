"""Score Gemini Hydrogen / Neon / Carbon benchmark predictions against human gold labels.

Reads `human_gold_20.json` (exported from `label_20.html`) and evaluates all
`predictions/*_predictions_20.json` files plus the baseline `PhoASR-whisper-small`
predictions stored in `master_benchmark_20.csv`.

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/score_gemini_benchmark.py
  .\\.venv\\Scripts\\python.exe src/data/stt/score_gemini_benchmark.py --gold path/to/human_gold_20.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import jiwer

REPO = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO / "data" / "audio" / "artifacts" / "benchmarks" / "gemini_relabel_20"
DEFAULT_MASTER = BENCH_DIR / "master_benchmark_20.csv"
DEFAULT_PRED_DIR = BENCH_DIR / "predictions"
DEFAULT_GOLD = DEFAULT_PRED_DIR / "human_gold_20.json"


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, normalize NFC and spaces."""
    s = unicodedata.normalize("NFC", text or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def evaluate_model(
    model_name: str,
    gold_by_id: dict[str, dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    usable_refs: list[str] = []
    usable_hyps: list[str] = []
    exact_matches = 0
    tp_mm = fp_mm = tn_mm = fn_mm = 0
    tp_un = fp_un = fn_un = 0
    covered = 0

    for bid, g in sorted(gold_by_id.items()):
        p = preds_by_id.get(bid)
        if not p:
            continue
        covered += 1
        g_status = (g.get("human_status") or "").upper()
        g_unusable = g_status == "UNUSABLE_AUDIO"
        g_label = (g.get("human_gold_label") or "").strip()
        orig_norm = normalize_text(g.get("original_label", ""))
        g_norm = normalize_text(g_label)
        g_mismatch = g_unusable or (g_norm != orig_norm)

        p_status = (p.get("status") or "").upper()
        p_unusable = p_status == "UNUSABLE_AUDIO"
        p_label = (p.get("corrected_label") or p.get("detected_transcription") or "").strip()
        p_norm = normalize_text(p_label)
        p_mismatch = bool(p.get("has_mismatch")) if "has_mismatch" in p else (p_unusable or p_norm != orig_norm)

        if g_mismatch and p_mismatch:
            tp_mm += 1
        elif not g_mismatch and p_mismatch:
            fp_mm += 1
        elif g_mismatch and not p_mismatch:
            fn_mm += 1
        else:
            tn_mm += 1

        if g_unusable and p_unusable:
            tp_un += 1
        elif not g_unusable and p_unusable:
            fp_un += 1
        elif g_unusable and not p_unusable:
            fn_un += 1

        if not g_unusable and g_norm:
            usable_refs.append(g_norm)
            usable_hyps.append(p_norm if not p_unusable else "")
            if g_norm == p_norm and not p_unusable:
                exact_matches += 1

    wer = jiwer.wer(usable_refs, usable_hyps) if usable_refs else float("nan")
    cer = jiwer.cer(usable_refs, usable_hyps) if usable_refs else float("nan")
    em = (exact_matches / len(usable_refs)) if usable_refs else float("nan")
    mm_acc = (tp_mm + tn_mm) / max(covered, 1)
    mm_prec = tp_mm / max(tp_mm + fp_mm, 1)
    mm_rec = tp_mm / max(tp_mm + fn_mm, 1)
    mm_f1 = (2 * mm_prec * mm_rec / (mm_prec + mm_rec)) if (mm_prec + mm_rec) else 0.0
    g_unusable_cnt = tp_un + fn_un

    return {
        "model": model_name,
        "covered": covered,
        "usable_n": len(usable_refs),
        "wer": wer,
        "cer": cer,
        "exact_match": em,
        "mm_acc": mm_acc,
        "mm_f1": mm_f1,
        "unusable_str": f"{tp_un}/{g_unusable_cnt} (FP={fp_un})",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="Path to exported human_gold_20.json")
    ap.add_argument("--master", type=Path, default=DEFAULT_MASTER, help="Path to master_benchmark_20.csv")
    ap.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR, help="Directory with *_predictions_20.json")
    args = ap.parse_args()

    if not args.gold.is_file():
        print(f"ERROR: Gold file not found: {args.gold}")
        print("Open label_20.html, verify all 20 clips, export `human_gold_20.json`, and place it there (or pass --gold).")
        return 1

    gold_list = json.loads(args.gold.read_text(encoding="utf-8"))
    gold_by_id = {r["bench_id"]: r for r in gold_list}

    master_rows = list(csv.DictReader(args.master.open("r", encoding="utf-8")))
    for mr in master_rows:
        if mr["bench_id"] in gold_by_id and not gold_by_id[mr["bench_id"]].get("original_label"):
            gold_by_id[mr["bench_id"]]["original_label"] = mr["original_label"]

    results = []
    # Baseline PhoASR-whisper-small from master CSV
    phoasr_preds = {
        mr["bench_id"]: {
            "bench_id": mr["bench_id"],
            "corrected_label": mr["phoasr_prediction"],
            "status": "VERIFIED_CORRECTED",
            "has_mismatch": normalize_text(mr["phoasr_prediction"]) != normalize_text(mr["original_label"]),
        }
        for mr in master_rows
    }
    results.append(evaluate_model("PhoASR-whisper-small (baseline)", gold_by_id, phoasr_preds))

    pred_files = sorted(
        p for p in args.pred_dir.glob("*_predictions_20.json")
        if p.name != args.gold.name
    )
    for pf in pred_files:
        plist = json.loads(pf.read_text(encoding="utf-8"))
        pdict = {r["bench_id"]: r for r in plist}
        mname = pf.stem.replace("_predictions_20", "")
        results.append(evaluate_model(mname, gold_by_id, pdict))

    print("\n### Gemini Benchmark 20 Leaderboard\n")
    print("| Model | Covered | Usable N | Verbatim WER | Verbatim CER | Exact Match % | Mismatch Acc | Mismatch F1 | Unusable Audio |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['model']} | {r['covered']}/20 | {r['usable_n']} | "
            f"{r['wer']*100:.2f}% | {r['cer']*100:.2f}% | {r['exact_match']*100:.1f}% | "
            f"{r['mm_acc']*100:.1f}% | {r['mm_f1']*100:.1f}% | {r['unusable_str']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
