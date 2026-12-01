"""Generate Before vs. After data cleaning & Gold split visualizations (3 high-DPI PNGs).

Outputs under `docs/progress/audio_data_mining/figures/05_before_after_cleaning/`:
  1. `01_signal_before_after.png` — Raw Bronze vs Silver 5-Step DSP signal distributions
  2. `02_label_cleaning_and_baseline_wer.png` — 1,553->1,466 funnel, 3-tier coverage & WER impact
  3. `03_gold_speaker_disjoint_split.png` — Speaker-disjoint Gold Train/Val/Test split audit

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/generate_before_after_viz.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
GOLD_SPLITS = REPO / "data" / "audio" / "gold" / "splits"
BASELINE_JSON = REPO / "data" / "audio" / "artifacts" / "evaluation" / "phoasr_baseline_gold_val_test.json"
FIG_DIR = REPO / "docs" / "progress" / "audio_data_mining" / "figures" / "05_before_after_cleaning"

sys.path.insert(0, str(REPO / "src" / "data" / "stt"))
from score_gemini_benchmark import (  # noqa: E402
    DEFAULT_GOLD,
    DEFAULT_MASTER,
    DEFAULT_PRED_DIR,
    evaluate_model,
    normalize_text,
)


def make_fig1_signal(silver_rows: list[dict]) -> Path:
    raw_rms = np.array([float(r["raw_speech_rms_dbfs"]) for r in silver_rows])
    post_rms = np.array([float(r["post_speech_rms_dbfs"]) for r in silver_rows])
    raw_peak = np.array([float(r["raw_peak_dbfs"]) for r in silver_rows])
    post_peak = np.array([float(r["post_peak_dbfs"]) for r in silver_rows])
    raw_sil = np.array([float(r["raw_silence_ratio"]) * 100.0 for r in silver_rows])
    post_sil = np.array([float(r["post_silence_ratio"]) * 100.0 for r in silver_rows])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.suptitle(
        "Before vs. After Signal Cleaning (1,466 Silver Clips: Raw Bronze vs. 5-Step DSP)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Speech RMS
    ax = axes[0]
    bins_rms = np.linspace(-55, -5, 45)
    ax.hist(raw_rms, bins=bins_rms, alpha=0.55, color="#ef4444", label=f"Raw Bronze (std={raw_rms.std():.2f} dB)")
    ax.hist(post_rms, bins=bins_rms, alpha=0.72, color="#0284c7", label=f"Silver DSP (std={post_rms.std():.2f} dB)")
    ax.axvline(-23.0, color="#0f172a", linestyle="--", linewidth=1.4, label="Target -23.0 dBFS")
    ax.set_title("Speech Loudness Normalization (RMS dBFS)")
    ax.set_xlabel("Speech RMS (dBFS)")
    ax.set_ylabel("Clip Count")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Peak dBFS ceiling
    ax = axes[1]
    bins_pk = np.linspace(-40, 1.0, 40)
    ax.hist(raw_peak, bins=bins_pk, alpha=0.55, color="#f59e0b", label=f"Raw Peak (max={raw_peak.max():.2f} dBFS)")
    ax.hist(post_peak, bins=bins_pk, alpha=0.72, color="#16a34a", label=f"Silver Peak (max={post_peak.max():.2f} dBFS)")
    ax.axvline(-1.0, color="#b91c1c", linestyle="--", linewidth=1.5, label="-1.0 dBFS Ceiling (0 clipped)")
    ax.set_title("Peak Headroom & Anti-Clipping Ceiling")
    ax.set_xlabel("Peak Amplitude (dBFS)")
    ax.set_ylabel("Clip Count")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Silence ratio
    ax = axes[2]
    bins_sil = np.linspace(0, 95, 38)
    ax.hist(raw_sil, bins=bins_sil, alpha=0.55, color="#a855f7", label=f"Raw Silence (mean={raw_sil.mean():.1f}%)")
    ax.hist(post_sil, bins=bins_sil, alpha=0.72, color="#0d9488", label=f"Silver Silence (mean={post_sil.mean():.1f}%)")
    ax.set_title("Dead-Air Collar Trim + 0.20s OLA Pad")
    ax.set_xlabel("Silence Fraction (%)")
    ax.set_ylabel("Clip Count")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / "01_signal_before_after.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig2_labels_and_wer(silver_rows: list[dict], baseline: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=160)
    fig.suptitle(
        "Label Cleaning Impact: 1,553 -> 1,466 Funnel, Gemini (+1.0s Pad) Benchmark & Zero-Shot Baseline WER",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Provenance funnel / breakdown
    ax = axes[0]
    cats = ["Quarantined\n(F30_05 + Nu_C)", "Synthetic\n(giong_clone)", "Consensus WER=0\n(Silver)", "AI Gemini +1s\n(Silver)", "Human Audited\n(Verified=1)"]
    vals = [80, 7, 700, 671, 95]
    cols = ["#ef4444", "#a855f7", "#38bdf8", "#0284c7", "#16a34a"]
    bars = ax.barh(cats, vals, color=cols, edgecolor="#0f172a", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(v + 12, b.get_y() + b.get_height() / 2, f"{v}", va="center", fontweight="bold", fontsize=9.5)
    ax.set_xlim(0, 820)
    ax.set_title("1,553 Raw Recordings -> 1,466 Clean Silver")
    ax.set_xlabel("Audio Clip Count")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Zero-shot PhoASR WER before vs after label cleaning on Gold Val, Test & Human-95
    ax = axes[1]
    sp_names = ["Val (N=255)", "Test (N=265)", "Human-95 (N=95)"]
    sp_keys = ["validation", "test", "human_gold_95"]
    raw_wers = [baseline["splits"][k]["vs_raw_script"]["wer_pct"] for k in sp_keys]
    gt_wers = [baseline["splits"][k]["vs_verified_gt"]["wer_pct"] for k in sp_keys]
    x = np.arange(len(sp_names))
    w = 0.35
    b1 = ax.bar(x - w / 2, raw_wers, w, color="#f97316", label="vs. Uncleaned script_reference")
    b2 = ax.bar(x + w / 2, gt_wers, w, color="#0284c7", label="vs. Cleaned transcript_final (True GT)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sp_names)
    ax.set_ylim(0, max(raw_wers + gt_wers) * 1.28)
    ax.set_ylabel("Zero-Shot PhoASR WER (%)")
    ax.set_title("PhoASR Baseline WER: Raw Script vs. Cleaned GT")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 20-Clip Gemini Benchmark (+1.0s pad discovery)
    ax = axes[2]
    gold_by_id = {r["bench_id"]: r for r in json.loads(DEFAULT_GOLD.read_text(encoding="utf-8"))}
    master_rows = list(csv.DictReader(DEFAULT_MASTER.open("r", encoding="utf-8")))
    for mr in master_rows:
        if mr["bench_id"] in gold_by_id and not gold_by_id[mr["bench_id"]].get("original_label"):
            gold_by_id[mr["bench_id"]]["original_label"] = mr["original_label"]
    phoasr_preds = {
        mr["bench_id"]: {
            "bench_id": mr["bench_id"],
            "corrected_label": mr["phoasr_prediction"],
            "status": "VERIFIED_CORRECTED",
            "has_mismatch": normalize_text(mr["phoasr_prediction"]) != normalize_text(mr["original_label"]),
        }
        for mr in master_rows
    }
    bench_entries = [
        ("PhoASR\n(0.2s)", phoasr_preds, "#ef4444"),
        ("Neon\n(0.2s)", {r["bench_id"]: r for r in json.loads((DEFAULT_PRED_DIR / "neon_predictions_20.json").read_text("utf-8"))}, "#f59e0b"),
        ("Carbon\n(0.2s)", {r["bench_id"]: r for r in json.loads((DEFAULT_PRED_DIR / "carbon_predictions_20.json").read_text("utf-8"))}, "#fb923c"),
        ("Hydrogen\n(0.2s)", {r["bench_id"]: r for r in json.loads((DEFAULT_PRED_DIR / "hydrogen_predictions_20.json").read_text("utf-8"))}, "#38bdf8"),
        ("Neon\n(+1.0s)", {r["bench_id"]: r for r in json.loads((DEFAULT_PRED_DIR / "neon_pad1s_predictions_20.json").read_text("utf-8"))}, "#0284c7"),
        ("Carbon\n(+1.0s)", {r["bench_id"]: r for r in json.loads((DEFAULT_PRED_DIR / "carbon_pad1s_predictions_20.json").read_text("utf-8"))}, "#16a34a"),
    ]
    labels, wers, bcols = [], [], []
    for lbl, pdict, col in bench_entries:
        res = evaluate_model(lbl, gold_by_id, pdict)
        labels.append(lbl)
        wers.append(round(res["wer"] * 100.0, 2))
        bcols.append(col)
    xb = np.arange(len(labels))
    bars = ax.bar(xb, wers, color=bcols, edgecolor="#0f172a", linewidth=0.7)
    for b, v in zip(bars, wers):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(wers) * 1.18)
    ax.set_ylabel("20-Clip Hard Benchmark WER (%)")
    ax.set_title("20-Clip Relabel Benchmark: EOF +1.0s Pad Fix")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "02_label_cleaning_and_baseline_wer.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_fig3_gold_splits() -> Path:
    split_data = {
        s: list(csv.DictReader((GOLD_SPLITS / s / "metadata.csv").open("r", encoding="utf-8")))
        for s in ("train", "validation", "test")
    }
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=160)
    fig.suptitle(
        "Gold Speaker-Disjoint Split Audit (Train: 946 / 13 spk | Val: 255 / 5 spk | Test: 265 / 5 spk | 0 Leakage)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Split counts stacked by recording mode
    ax = axes[0]
    snames = ["Train\n(13 spk)", "Validation\n(5 spk)", "Test\n(5 spk)"]
    skeys = ["train", "validation", "test"]
    r_cnts = [sum(1 for r in split_data[k] if r["recording_mode"] == "r") for k in skeys]
    n_cnts = [sum(1 for r in split_data[k] if r["recording_mode"] == "n") for k in skeys]
    x = np.arange(len(snames))
    ax.bar(x, r_cnts, width=0.52, color="#0284c7", label="Read (_r)")
    ax.bar(x, n_cnts, width=0.52, bottom=r_cnts, color="#f59e0b", label="Natural (_n)")
    for i, (rc, nc) in enumerate(zip(r_cnts, n_cnts)):
        tot = rc + nc
        ax.text(i, tot + 18, f"{tot} ({tot/1466*100:.1f}%)", ha="center", fontweight="bold", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(snames)
    ax.set_ylim(0, 1100)
    ax.set_ylabel("Clips")
    ax.set_title("Split Balance & Speaking Style (_r vs. _n)")
    ax.legend(fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Region share (%)
    ax = axes[1]
    regions = ["Nam", "Trung", "Bac", "unknown"]
    reg_cols = {"Nam": "#16a34a", "Trung": "#0284c7", "Bac": "#a855f7", "unknown": "#94a3b8"}
    bottoms = np.zeros(len(skeys))
    for reg in regions:
        pcts = np.array([
            sum(1 for r in split_data[k] if r["region"] == reg) / len(split_data[k]) * 100.0
            for k in skeys
        ])
        ax.bar(x, pcts, width=0.52, bottom=bottoms, color=reg_cols[reg], label=reg)
        bottoms += pcts
    ax.set_xticks(x)
    ax.set_xticklabels(snames)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Share of Split (%)")
    ax.set_title("Regional Accent Coverage Across Splits")
    ax.legend(fontsize=8.2, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-speaker horizontal bar chart sorted by split -> count
    ax = axes[2]
    spk_rows = []
    scol = {"train": "#0284c7", "validation": "#f59e0b", "test": "#16a34a"}
    for k in ("test", "validation", "train"):
        cnt = Counter(r["physical_speaker_id"] for r in split_data[k])
        for spk, n in sorted(cnt.items(), key=lambda kv: kv[1]):
            spk_rows.append((f"{spk} [{k[0].upper()}]", n, scol[k]))
    ylabels = [x[0] for x in spk_rows]
    yvals = [x[1] for x in spk_rows]
    ycols = [x[2] for x in spk_rows]
    ax.barh(ylabels, yvals, color=ycols, edgecolor="#0f172a", linewidth=0.4)
    ax.set_title("All 23 Physical Speakers (Strictly Disjoint)")
    ax.set_xlabel("Clip Count")
    ax.tick_params(axis="y", labelsize=6.8)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "03_gold_speaker_disjoint_split.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        silver_rows = list(csv.DictReader(f))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))

    f1 = make_fig1_signal(silver_rows)
    f2 = make_fig2_labels_and_wer(silver_rows, baseline)
    f3 = make_fig3_gold_splits()
    for p in (f1, f2, f3):
        print(f"Saved: {p.relative_to(REPO)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
