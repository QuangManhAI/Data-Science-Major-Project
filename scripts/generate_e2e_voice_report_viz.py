"""Generate unified E2E robot policy accuracy and latency comparison figure.

Reads live RTX 4060 evaluation JSONs from ``sim_vision/reports/`` and saves
``sim_vision/reports/figures/asr_nlu_v2_e2e/04_e2e_robot_policy_and_latency.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "sim_vision" / "reports"
OUT_PATH = (
    REPORTS_DIR / "figures" / "asr_nlu_v2_e2e" / "04_e2e_robot_policy_and_latency.png"
)


def main() -> None:
    """Build 2-panel comparison figure for E2E policy accuracy and latency."""
    v1_data = json.loads(
        (REPORTS_DIR / "e2e_stt_nlu_hospital_v1.json").read_text(encoding="utf-8")
    )
    v2_data = json.loads(
        (REPORTS_DIR / "e2e_stt_nlu_hospital_v2.json").read_text(encoding="utf-8")
    )
    nlu_e2e_data = json.loads(
        (REPORTS_DIR / "e2e_asr_v2_phobert_v2_nlu.json").read_text(encoding="utf-8")
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )

    fig, (ax_pol, ax_lat) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Left Panel: Apples-to-Apples Gold Policy Action+Target Accuracy (%)
    # ------------------------------------------------------------------
    tier_keys = [
        "gt_clean",
        "asr_clean_1m",
        "asr_babble_20dB_1m",
        "asr_babble_10dB_2m",
        "asr_babble_5dB_3m",
    ]
    tier_labels = [
        "GT Clean\n(Text)",
        "Clean\n(1m, ∞ dB)",
        "Babble\n(20dB, 1m)",
        "Babble\n(10dB, 2m)",
        "Babble\n(5dB, 3m)",
    ]

    rule_pol = [
        nlu_e2e_data["tiers"][k]["rule"]["policy_vs_gt_pct"] for k in tier_keys
    ]
    phobert_pol = [
        nlu_e2e_data["tiers"][k]["phobert_v2"]["policy_vs_gt_pct"] for k in tier_keys
    ]

    x_pol = np.arange(len(tier_keys))
    w_pol = 0.36

    bars_rule = ax_pol.bar(
        x_pol - w_pol / 2,
        rule_pol,
        width=w_pol,
        color="#94a3b8",
        edgecolor="#475569",
        linewidth=0.8,
        label="LoRA v2 ASR + Rule NLU",
        zorder=3,
    )
    bars_pho = ax_pol.bar(
        x_pol + w_pol / 2,
        phobert_pol,
        width=w_pol,
        color="#0f766e",
        edgecolor="#134e4a",
        linewidth=0.8,
        label="LoRA v2 ASR + PhoBERT NLU v2",
        zorder=3,
    )

    for b_r, b_p, r_val, p_val in zip(bars_rule, bars_pho, rule_pol, phobert_pol):
        ax_pol.text(
            b_r.get_x() + b_r.get_width() / 2,
            r_val + 1.2,
            f"{r_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
            fontweight="semibold",
        )
        ax_pol.text(
            b_p.get_x() + b_p.get_width() / 2,
            p_val + 1.2,
            f"{p_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0f766e",
            fontweight="bold",
        )
        delta = p_val - r_val
        ax_pol.text(
            b_p.get_x() + b_p.get_width() / 2,
            p_val + 5.6,
            f"+{delta:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#047857",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#ecfdf5",
                edgecolor="#a7f3d0",
                linewidth=0.6,
            ),
        )

    ax_pol.set_xticks(x_pol)
    ax_pol.set_xticklabels(tier_labels, fontsize=9.2)
    ax_pol.set_ylabel("Policy Action + Target Accuracy vs Gold (%)", fontsize=10.5)
    ax_pol.set_ylim(0, 118)
    ax_pol.set_yticks(range(0, 101, 20))
    ax_pol.grid(axis="y", zorder=0)
    ax_pol.spines["top"].set_visible(False)
    ax_pol.spines["right"].set_visible(False)
    ax_pol.set_title(
        "E2E Robot Policy Accuracy (N=265 Gold Test)",
        fontsize=11.5,
        fontweight="bold",
        pad=34,
        color="#0f172a",
    )
    ax_pol.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )

    # ------------------------------------------------------------------
    # Right Panel: Mean E2E Live Latency (ms, batch=1, RTX 4060 CUDA)
    # ------------------------------------------------------------------
    cond_keys = [
        "clean_1m",
        "babble_20dB_1m",
        "babble_10dB_2m",
        "babble_5dB_3m",
    ]
    cond_labels = [
        "Clean\n(1m)",
        "Babble\n(20dB, 1m)",
        "Babble\n(10dB, 2m)",
        "Babble\n(5dB, 3m)",
    ]
    nlu_tier_for_cond = [
        "asr_clean_1m",
        "asr_babble_20dB_1m",
        "asr_babble_10dB_2m",
        "asr_babble_5dB_3m",
    ]

    base_ms = [
        v2_data["models"]["base"]["conditions"][c]["mean_latency_ms"] for c in cond_keys
    ]
    v1_ms = [
        v1_data["models"]["merged_lora"]["conditions"][c]["mean_latency_ms"]
        for c in cond_keys
    ]
    v2_asr_ms = [
        v2_data["models"]["merged_lora"]["conditions"][c]["mean_latency_ms"]
        for c in cond_keys
    ]
    v2_nlu_ms = [
        nlu_e2e_data["tiers"][t]["phobert_v2"]["mean_nlu_ms"]
        for t in nlu_tier_for_cond
    ]
    v2_total_ms = [a + n for a, n in zip(v2_asr_ms, v2_nlu_ms)]

    x_lat = np.arange(len(cond_keys))
    w_lat = 0.25

    b_base = ax_lat.bar(
        x_lat - w_lat,
        base_ms,
        width=w_lat,
        color="#cbd5e1",
        edgecolor="#64748b",
        linewidth=0.8,
        label="Base PhoASR",
        zorder=3,
    )
    b_v1 = ax_lat.bar(
        x_lat,
        v1_ms,
        width=w_lat,
        color="#fb923c",
        edgecolor="#c2410c",
        linewidth=0.8,
        label="LoRA v1 ASR",
        zorder=3,
    )
    b_v2_asr = ax_lat.bar(
        x_lat + w_lat,
        v2_asr_ms,
        width=w_lat,
        color="#2563eb",
        edgecolor="#1e40af",
        linewidth=0.8,
        label="LoRA v2 ASR",
        zorder=3,
    )
    ax_lat.bar(
        x_lat + w_lat,
        v2_nlu_ms,
        bottom=v2_asr_ms,
        width=w_lat,
        color="#facc15",
        edgecolor="#a16207",
        linewidth=0.8,
        label="+ PhoBERT NLU v2 (9-31 ms)",
        zorder=3,
    )

    for bar, val in zip(b_base, base_ms):
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            val + 22,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#475569",
        )
    for bar, val in zip(b_v1, v1_ms):
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            val + 22,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#9a3412",
            fontweight="semibold",
        )
    for bar, tot, n_val in zip(b_v2_asr, v2_total_ms, v2_nlu_ms):
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            tot + 22,
            f"{tot:.0f}\n(+{n_val:.0f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1e3a8a",
            fontweight="bold",
            linespacing=1.05,
        )

    ax_lat.set_xticks(x_lat)
    ax_lat.set_xticklabels(cond_labels, fontsize=9.2)
    ax_lat.set_ylabel("Mean Live Latency (ms, batch=1)", fontsize=10.5)
    ax_lat.set_ylim(0, 1720)
    ax_lat.grid(axis="y", zorder=0)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)
    ax_lat.set_title(
        "Live E2E Inference Latency (RTX 4060 CUDA FP16)",
        fontsize=11.5,
        fontweight="bold",
        pad=42,
        color="#0f172a",
    )
    ax_lat.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8.4,
    )

    fig.suptitle(
        "Hospital Voice AI (LoRA v2 ASR + PhoBERT NLU v2) — End-to-End Robot Policy & Latency",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
        color="#0f172a",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(OUT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
