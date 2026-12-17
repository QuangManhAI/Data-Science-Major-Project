"""Generate audit-ready visualizations for EXP-01 (Zero-Shot & Few-Shot Generalization).

Reads consolidated JSON/CSV outputs under experiments/generalization_test/ and saves
five 200-DPI PNG figures under experiments/generalization_test/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"

# Clean light theme & colorblind-friendly palette (Okabe-Ito inspired)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#1F2937"
C_GRAY = "#6B7280"


def load_data():
    zs = json.loads((BASE_DIR / "zeroshot_summary.json").read_text(encoding="utf-8"))
    fs = json.loads((BASE_DIR / "fewshot_summary.json").read_text(encoding="utf-8"))
    train_df = pd.read_csv(BASE_DIR / "fewshot_train_curve.csv")
    all_df = pd.read_csv(BASE_DIR / "exp01_all_results.csv")
    return zs, fs, train_df, all_df


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _add_jitter_dots(ax, x_center, values, color, seed=42, width=0.14):
    rng = np.random.default_rng(seed)
    xs = x_center + rng.uniform(-width, width, size=len(values))
    ax.scatter(
        xs, values, color=color, edgecolor="white", linewidth=0.7,
        s=34, zorder=4, alpha=0.92,
    )


def plot_fig1_zeroshot(zs: dict, out_path: Path):
    runs = zs["runs"]
    order = ["T0_round11c", "T0_best", "T4_round11c", "T4_best"]
    labels = [
        "T0 (Train)\nPPO-Sim\n(Python)",
        "T0 (Train)\nPPO-Godot\n(T0 Fine-tuned)",
        "T4 (OOD)\nPPO-Sim\n(Python)",
        "T4 (OOD)\nPPO-Godot\n(T0 Fine-tuned)",
    ]
    colors = [C_SKY, C_BLUE, C_AMBER, C_ORANGE]
    x = np.arange(len(order))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    fig.suptitle("EXP-01 Zero-Shot Generalization Audit: T0 (Training) vs T4 (Unseen Test Hospital, n=6 x 480s)", y=0.98)

    # (a) Episode Score
    ax = axes[0, 0]
    _clean_spines(ax)
    means = [runs[k]["metrics"]["score"]["mean"] for k in order]
    stds = [runs[k]["metrics"]["score"]["std"] for k in order]
    ax.axhline(0, color=C_DARK, linewidth=0.9, alpha=0.6)
    ax.bar(x, means, yerr=stds, capsize=5, width=0.56, color=colors, alpha=0.85,
           edgecolor=C_DARK, linewidth=0.8, error_kw={"elinewidth": 1.3, "ecolor": C_DARK}, zorder=2)
    for i, k in enumerate(order):
        vals = runs[k]["metrics"]["score"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=10 + i)
        y_pos = means[i] + (10 if means[i] >= 0 else -12)
        if k == "T0_best":
            y_pos = 14
        ax.text(x[i], y_pos, f"{means[i]:+.2f}\n(±{stds[i]:.1f})", ha="center",
                va="bottom" if y_pos >= 0 else "top", fontsize=8.5, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9})
    ax.set_xticks(x, labels)
    ax.set_ylabel("Episode Score")
    ax.set_ylim(-135, 58)
    ax.set_title("(a) Composite Episode Score (Mean ± SD & Episodes)")

    # (b) Patients Helped / Shift
    ax = axes[0, 1]
    _clean_spines(ax)
    h_means = [runs[k]["metrics"]["helped"]["mean"] for k in order]
    h_stds = [runs[k]["metrics"]["helped"]["std"] for k in order]
    ax.axhline(1.8, color=C_TEAL, linestyle="--", linewidth=1.4, label="H1 Target (1.80 / ep)", zorder=1)
    ax.bar(x, h_means, yerr=h_stds, capsize=5, width=0.56, color=colors, alpha=0.85,
           edgecolor=C_DARK, linewidth=0.8, error_kw={"elinewidth": 1.3, "ecolor": C_DARK}, zorder=2)
    ret_labels = {
        "T0_round11c": "ref (100%)",
        "T0_best": "ref (100%)",
        "T4_round11c": "75% retained",
        "T4_best": "43% retained",
    }
    for i, k in enumerate(order):
        vals = runs[k]["metrics"]["helped"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=20 + i)
        top = max(max(vals), h_means[i] + h_stds[i]) + 0.18
        ax.text(x[i], min(top, 4.45), f"{h_means[i]:.2f} ± {h_stds[i]:.2f}\n[{ret_labels[k]}]",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#D1D5DB", "alpha": 0.92})
    ax.set_xticks(x, labels)
    ax.set_ylabel("Patients Helped / Shift")
    ax.set_ylim(0, 5.1)
    ax.legend(loc="upper right")
    ax.set_title("(b) Patients Helped / Shift & Zero-Shot Retention")

    # (c) Collisions vs Stagnation
    ax = axes[1, 0]
    _clean_spines(ax)
    w = 0.34
    col_means = [runs[k]["metrics"]["collisions"]["mean"] for k in order]
    stag_means = [runs[k]["metrics"]["stagnation"]["mean"] for k in order]
    ax.axhline(2.5, color=C_BLUE, linestyle=":", linewidth=1.2, label="H1 Collisions Target (≤ 2.5)")
    ax.axhline(1.5, color=C_ORANGE, linestyle="--", linewidth=1.2, label="H1 Stagnation Target (≤ 1.5)")
    b1 = ax.bar(x - w / 2, col_means, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.8, label="Collisions / ep")
    b2 = ax.bar(x + w / 2, stag_means, width=w, color=C_ORANGE, alpha=0.88, edgecolor=C_DARK, linewidth=0.8, label="Stagnation / ep")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Events / Shift")
    ax.set_ylim(0, 7.0)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.set_title("(c) Physical Safety & Navigation Deadlocks")

    # (d) Wasted Asks
    ax = axes[1, 1]
    _clean_spines(ax)
    aw_means = [runs[k]["metrics"]["ask_wasted"]["mean"] for k in order]
    aw_stds = [runs[k]["metrics"]["ask_wasted"]["std"] for k in order]
    ax.bar(x, aw_means, yerr=aw_stds, capsize=5, width=0.56, color=colors, alpha=0.85,
           edgecolor=C_DARK, linewidth=0.8, error_kw={"elinewidth": 1.3, "ecolor": C_DARK}, zorder=2)
    for i, k in enumerate(order):
        vals = runs[k]["metrics"]["ask_wasted"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=30 + i)
        if k == "T0_best":
            ax.text(x[i] + 0.34, aw_means[i] + 4.0, f"{aw_means[i]:.2f}\n(3 loop eps:\n44, 49, 67)",
                    ha="left", va="center", fontsize=8.3, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "#FEF3C7", "ec": C_AMBER})
        else:
            ax.text(x[i], max(max(vals), aw_means[i]) + 2.5, f"{aw_means[i]:.2f}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Ask Wasted / Shift")
    ax.set_ylim(0, 76)
    ax.set_title("(d) Wasted / Misdirected Asks per Shift")

    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig2_fewshot_curve(zs: dict, fs: dict, out_path: Path):
    runs_fs = fs["runs"]
    t4_0shot = zs["runs"]["T4_best"]
    t4_r11c = zs["runs"]["T4_round11c"]

    stages = [
        ("0-shot\n(0 steps)", t4_0shot),
        ("5-shot\n(12.3k steps)", runs_fs["T4_5shot"]),
        ("15-shot\n(32.8k steps)", runs_fs["T4_15shot"]),
        ("30-shot\n(65.5k steps)", runs_fs["T4_30shot"]),
    ]
    x = np.arange(len(stages))
    xlabels = [s[0] for s in stages]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    fig.suptitle("EXP-01 Few-Shot Adaptation on Unseen T4 (Starting from PPO-Godot T0 Fine-tuned, Eval n=6 x 480s)", y=0.98)

    # (a) Episode Score
    ax = axes[0, 0]
    _clean_spines(ax)
    s_means = np.array([s[1]["metrics"]["score"]["mean"] for s in stages])
    s_stds = np.array([s[1]["metrics"]["score"]["std"] for s in stages])
    ax.axhline(0, color=C_DARK, linewidth=0.8, alpha=0.5)
    ax.axhline(t4_r11c["metrics"]["score"]["mean"], color=C_AMBER, linestyle="--", linewidth=1.4,
               label=f"T4 PPO-Sim (Python) 0-shot ({t4_r11c['metrics']['score']['mean']:+.2f})")
    ax.fill_between(x, s_means - s_stds, s_means + s_stds, color=C_BLUE, alpha=0.14, label="± 1 SD")
    ax.plot(x, s_means, marker="o", markersize=8, linewidth=2.4, color=C_BLUE, label="PPO-Godot + T4 Few-Shot (mean)")
    for i, (_, r) in enumerate(stages):
        vals = r["metrics"]["score"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=40 + i, width=0.07)
        if i == 0:
            offset_x, offset_y = 0.16, -7.0
        elif i == 2:
            offset_x, offset_y = 0.14, -6.8
        else:
            offset_x, offset_y = 0.14, 5.0
        ax.text(x[i] + offset_x, s_means[i] + offset_y, f"{s_means[i]:+.2f}", fontsize=9, fontweight="bold",
                color=C_BLUE, bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#D1D5DB", "alpha": 0.94}, zorder=5)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Episode Score")
    ax.set_ylim(-32, 36)
    ax.legend(loc="lower right")
    ax.set_title("(a) T4 Episode Score Progression")

    # (b) Helped / ep
    ax = axes[0, 1]
    _clean_spines(ax)
    h_means = np.array([s[1]["metrics"]["helped"]["mean"] for s in stages])
    h_stds = np.array([s[1]["metrics"]["helped"]["std"] for s in stages])
    ax.axhline(1.8, color=C_TEAL, linestyle="--", linewidth=1.4, label="H1 Target (1.80 / ep)")
    ax.axhline(t4_r11c["metrics"]["helped"]["mean"], color=C_AMBER, linestyle=":", linewidth=1.5,
               label=f"T4 PPO-Sim (Python) 0-shot ({t4_r11c['metrics']['helped']['mean']:.2f})")
    ax.fill_between(x, h_means - h_stds, h_means + h_stds, color=C_TEAL, alpha=0.14, label="± 1 SD")
    ax.plot(x, h_means, marker="s", markersize=7.5, linewidth=2.4, color=C_TEAL, label="PPO-Godot + T4 Few-Shot (mean)")
    for i, (_, r) in enumerate(stages):
        vals = r["metrics"]["helped"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=50 + i, width=0.10)
        ax.text(x[i] + 0.08, h_means[i] + 0.22, f"{h_means[i]:.2f}", fontsize=9, fontweight="bold",
                color=C_TEAL, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#D1D5DB", "alpha": 0.9})
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Patients Helped / Shift")
    ax.set_ylim(-0.2, 4.6)
    ax.legend(loc="upper left")
    ax.set_title("(b) T4 Patients Helped / Shift")

    # (c) Stagnation & Collisions
    ax = axes[1, 0]
    _clean_spines(ax)
    stag_m = [s[1]["metrics"]["stagnation"]["mean"] for s in stages]
    col_m = [s[1]["metrics"]["collisions"]["mean"] for s in stages]
    ax.plot(x, stag_m, marker="^", markersize=8, linewidth=2.3, color=C_ORANGE, label="Stagnation / ep (timeouts)")
    ax.plot(x, col_m, marker="D", markersize=7, linewidth=2.3, color=C_PURPLE, label="Collisions / ep")
    for i in range(len(stages)):
        ax.text(x[i], stag_m[i] + 0.25 if i != 2 else stag_m[i] - 0.40, f"{stag_m[i]:.2f}",
                ha="center", va="bottom" if i != 2 else "top", fontsize=8.8, fontweight="bold", color=C_ORANGE)
        c_up = (i in (2, 3))
        ax.text(x[i], col_m[i] + 0.25 if c_up else col_m[i] - 0.38, f"{col_m[i]:.2f}",
                ha="center", va="bottom" if c_up else "top", fontsize=8.8, fontweight="bold", color=C_PURPLE)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Mean Events / Shift")
    ax.set_ylim(2.2, 6.8)
    ax.legend(loc="upper right")
    ax.set_title("(c) Deadlocks & Collisions During Adaptation")

    # (d) Task Funnel & Wasted Asks
    ax = axes[1, 1]
    _clean_spines(ax)
    ts_m = [s[1]["metrics"]["task_started"]["mean"] for s in stages]
    aw_m = [s[1]["metrics"]["ask_wasted"]["mean"] for s in stages]
    ax.plot(x, ts_m, marker="o", markersize=7.5, linewidth=2.2, color=C_BLUE, label="Tasks Started / ep")
    ax.plot(x, h_means, marker="s", markersize=7.0, linewidth=2.2, color=C_TEAL, label="Patients Helped / ep")
    ax.plot(x, aw_m, marker="x", markersize=8, linewidth=2.0, linestyle="--", color=C_AMBER, label="Ask Wasted / ep")
    for i in range(len(stages)):
        ax.text(x[i], ts_m[i] + 0.16, f"{ts_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_BLUE)
        ax.text(x[i], aw_m[i] + 0.16, f"{aw_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B45309")
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Mean Count / Shift")
    ax.set_ylim(0, 4.7)
    ax.legend(loc="upper left")
    ax.set_title("(d) Engagement Funnel & Wasted Asks")

    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig3_forgetting_audit(zs: dict, fs: dict, out_path: Path):
    if "T0_30shot_forgetting" in fs["runs"]:
        t0_30 = fs["runs"]["T0_30shot_forgetting"]
        is_partial = False
        t0_30_label = f"PPO-Godot +\nT4 30-shot\n(n={t0_30['n_episodes']})"
    else:
        t0_30 = fs["runs"]["T0_30shot_forgetting_partial"]
        is_partial = True
        t0_30_label = f"PPO-Godot +\nT4 30-shot\n(PARTIAL n={t0_30['n_episodes']}/6)"

    runs = [
        ("PPO-Sim\n(Python 0-shot)\n(n=6)", zs["runs"]["T0_round11c"], C_SKY, None),
        ("PPO-Godot\n(T0 0-shot)\n(n=6)", zs["runs"]["T0_best"], C_BLUE, None),
        (t0_30_label, t0_30, C_TEAL, "//" if is_partial else None),
    ]
    x = np.arange(len(runs))
    labels = [r[0] for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), dpi=200)
    fig.suptitle("EXP-01 Catastrophic Forgetting Audit on Training Hospital (T0, seed=100, lag=0.7)", y=0.99)

    # (a) Episode Score
    ax = axes[0]
    _clean_spines(ax)
    s_m = [r[1]["metrics"]["score"]["mean"] for r in runs]
    s_sd = [r[1]["metrics"]["score"]["std"] for r in runs]
    ax.axhline(0, color=C_DARK, linewidth=0.9, alpha=0.6)
    for i, (_, run_obj, col, hatch) in enumerate(runs):
        ax.bar(x[i], s_m[i], yerr=s_sd[i], capsize=5, width=0.55, color=col, alpha=0.85,
               hatch=hatch, edgecolor=C_DARK, linewidth=0.9, error_kw={"elinewidth": 1.3, "ecolor": C_DARK}, zorder=2)
        vals = run_obj["metrics"]["score"]["values"]
        _add_jitter_dots(ax, x[i], vals, C_DARK, seed=60 + i, width=0.12)
        y_lbl = 39 if i == 1 else max(max(vals), s_m[i] + s_sd[i]) + 3.5
        ax.text(x[i], y_lbl, f"{s_m[i]:+.2f} ± {s_sd[i]:.1f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#D1D5DB"})
    if is_partial:
        ax.annotate("PARTIAL (3/6 eps)\nstopped early", xy=(2.0, 29.0), xytext=(1.95, 48.0),
                    ha="center", fontsize=8, fontweight="bold", color=C_DARK,
                    arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": C_TEAL})
    ax.set_xticks(x, labels)
    ax.set_ylabel("Episode Score")
    ax.set_ylim(-135, 68)
    ax.set_title("(a) T0 Score Before vs After T4 Adaptation")

    # (b) Helped & Stagnation
    ax = axes[1]
    _clean_spines(ax)
    w = 0.34
    h_m = [r[1]["metrics"]["helped"]["mean"] for r in runs]
    st_m = [r[1]["metrics"]["stagnation"]["mean"] for r in runs]
    for i, (_, _, _, hatch) in enumerate(runs):
        b1 = ax.bar(x[i] - w / 2, h_m[i], width=w, color=C_TEAL, alpha=0.88, hatch=hatch,
                    edgecolor=C_DARK, linewidth=0.8, label="Helped / ep" if i == 0 else None)
        b2 = ax.bar(x[i] + w / 2, st_m[i], width=w, color=C_ORANGE, alpha=0.88, hatch=hatch,
                    edgecolor=C_DARK, linewidth=0.8, label="Stagnation / ep" if i == 0 else None)
        ax.text(b1[0].get_x() + w / 2, h_m[i] + 0.08, f"{h_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(b2[0].get_x() + w / 2, st_m[i] + 0.08, f"{st_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean Events / Shift")
    ax.set_ylim(0, 4.6)
    ax.legend(loc="upper right")
    ax.set_title("(b) Task Throughput & Stagnation on T0")

    # (c) Ask Wasted & Collisions
    ax = axes[2]
    _clean_spines(ax)
    aw_m = [r[1]["metrics"]["ask_wasted"]["mean"] for r in runs]
    co_m = [r[1]["metrics"]["collisions"]["mean"] for r in runs]
    for i, (_, _, _, hatch) in enumerate(runs):
        b1 = ax.bar(x[i] - w / 2, aw_m[i], width=w, color=C_AMBER, alpha=0.90, hatch=hatch,
                    edgecolor=C_DARK, linewidth=0.8, label="Ask Wasted / ep" if i == 0 else None)
        b2 = ax.bar(x[i] + w / 2, co_m[i], width=w, color=C_PURPLE, alpha=0.88, hatch=hatch,
                    edgecolor=C_DARK, linewidth=0.8, label="Collisions / ep" if i == 0 else None)
        ax.text(b1[0].get_x() + w / 2, aw_m[i] + 0.6, f"{aw_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(b2[0].get_x() + w / 2, co_m[i] + 0.6, f"{co_m[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean Events / Shift")
    ax.set_ylim(0, 33)
    ax.legend(loc="upper right")
    ax.set_title("(c) Ask Wasted & Collisions on T0")

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig4_train_dynamics(train_df: pd.DataFrame, out_path: Path):
    ep_df = train_df[(train_df["row_type"] == "train_ep") & (train_df["short"] == False)].copy()
    ep_df["global_ep"] = ep_df["global_ep"].astype(int)
    ep_df = ep_df.sort_values("global_ep")

    upd_df = train_df[train_df["row_type"] == "update"].copy()
    upd_df["global_update"] = upd_df["global_update"].astype(int)
    upd_df = upd_df.sort_values("global_update")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=200)
    fig.suptitle("EXP-01 Few-Shot Training Dynamics on T4 (31 Full Episodes, 16 PPO Updates, 65,545 Steps)", y=0.99)

    # (a) Train Episode Score
    ax = axes[0]
    _clean_spines(ax)
    ge = ep_df["global_ep"].to_numpy()
    sc = ep_df["score"].to_numpy()
    roll_sc = ep_df["score"].rolling(5, min_periods=1).mean().to_numpy()
    ax.axhline(0, color=C_DARK, linewidth=0.8, alpha=0.5)
    ax.axvline(16.5, color=C_GRAY, linestyle="--", linewidth=1.3)
    ax.plot(ge, sc, marker="o", markersize=4.5, linewidth=1.0, alpha=0.45, color=C_BLUE, label="Episode score")
    ax.plot(ge, roll_sc, linewidth=2.5, color=C_BLUE, label="5-ep rolling mean")
    ax.text(8.5, 27.5, "Part 1 (--envs 2)\n7 short crashes", ha="center", va="top", fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FEF2F2", "ec": C_ORANGE})
    ax.text(24.0, 27.5, "Part 2 (--envs 1)\n0 crashes", ha="center", va="top", fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#ECFDF5", "ec": C_TEAL})
    ax.set_xlabel("Full Training Episode (1..31)")
    ax.set_ylabel("Train Episode Score")
    ax.set_xlim(0, 32.5)
    ax.set_ylim(-40, 30)
    ax.legend(loc="lower left")
    ax.set_title("(a) Training Score Trajectory")

    # (b) Helped & Stagnation
    ax = axes[1]
    _clean_spines(ax)
    hlp = ep_df["helped"].to_numpy()
    stg = ep_df["stagnation"].to_numpy()
    roll_h = ep_df["helped"].rolling(5, min_periods=1).mean().to_numpy()
    roll_s = ep_df["stagnation"].rolling(5, min_periods=1).mean().to_numpy()
    ax.axvline(16.5, color=C_GRAY, linestyle="--", linewidth=1.3)
    ax.plot(ge, hlp, marker="s", markersize=4, linewidth=0.9, alpha=0.35, color=C_TEAL)
    ax.plot(ge, roll_h, linewidth=2.4, color=C_TEAL, label="Helped (5-ep roll)")
    ax.plot(ge, stg, marker="^", markersize=4, linewidth=0.9, alpha=0.35, color=C_ORANGE)
    ax.plot(ge, roll_s, linewidth=2.4, color=C_ORANGE, label="Stagnation (5-ep roll)")
    ax.set_xlabel("Full Training Episode (1..31)")
    ax.set_ylabel("Count / Episode")
    ax.set_xlim(0, 32.5)
    ax.set_ylim(-0.3, 9.5)
    ax.legend(loc="upper left")
    ax.set_title("(b) Train Helped vs Stagnation")

    # (c) PPO Value Loss & KL
    ax = axes[2]
    _clean_spines(ax)
    gu = upd_df["global_update"].to_numpy()
    v_loss = pd.to_numeric(upd_df["v"], errors="coerce").to_numpy()
    kl_vals = pd.to_numeric(upd_df["kl"], errors="coerce").to_numpy()
    valid_kl = ~np.isnan(kl_vals)

    ax.axvline(8.5, color=C_GRAY, linestyle="--", linewidth=1.3)
    l1 = ax.plot(gu, v_loss, marker="o", markersize=5.5, linewidth=2.2, color=C_PURPLE, label="Value loss (v)")
    ax.set_xlabel("Cumulative PPO Update (1..16)")
    ax.set_ylabel("Value Loss (v)", color=C_PURPLE)
    ax.tick_params(axis="y", labelcolor=C_PURPLE)
    ax.set_xticks(np.arange(1, 17, 2))
    ax.set_ylim(0.65, 1.40)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(gu[valid_kl], kl_vals[valid_kl], marker="D", markersize=5, linewidth=2.0,
                  linestyle="--", color=C_BLUE, label="Approx KL (finite)")
    ax2.set_ylabel("Approx KL", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0.0, 0.004)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
    ax.set_title("(c) PPO Value Loss & KL (Updates 1..16)")

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig5_heatmap(all_df: pd.DataFrame, out_path: Path):
    has_full_t0 = "T0_30shot_forgetting" in set(all_df["run_id"])
    last_row = (
        ("T0_30shot_forgetting", "T0 | PPO-Godot + T4 30-shot (n=6)")
        if has_full_t0
        else ("T0_30shot_forgetting_partial", "T0 | PPO-Godot + T4 30-shot (PARTIAL 3/6)")
    )
    run_order = [
        ("T0_round11c", "T0 | PPO-Sim (Python 0-shot)"),
        ("T0_best", "T0 | PPO-Godot (T0 Fine-tuned 0-shot)"),
        ("T4_round11c", "T4 | PPO-Sim (Python 0-shot)"),
        ("T4_best", "T4 | PPO-Godot (T0 Fine-tuned 0-shot)"),
        ("T4_5shot", "T4 | PPO-Godot + T4 5-shot (12.3k)"),
        ("T4_15shot", "T4 | PPO-Godot + T4 15-shot (32.8k)"),
        ("T4_30shot", "T4 | PPO-Godot + T4 30-shot (65.5k)"),
        last_row,
    ]
    n_rows = len(run_order)
    n_cols = 6

    score_mat = np.full((n_rows, n_cols), np.nan)
    help_mat = np.full((n_rows, n_cols), np.nan)
    for r_idx, (rid, _) in enumerate(run_order):
        sub = all_df[all_df["run_id"] == rid]
        for _, row in sub.iterrows():
            c_idx = int(row["ep"])
            if 0 <= c_idx < n_cols:
                score_mat[r_idx, c_idx] = float(row["score"])
                help_mat[r_idx, c_idx] = float(row["helped"])

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=200, sharey=True)
    subtitle_tail = "All 8 Runs Complete (n=6)" if has_full_t0 else "Ep 3–5 of T0 30-Shot Pending"
    fig.suptitle(f"EXP-01 Per-Episode Audit Matrix (seed=100, 480s Shifts; {subtitle_tail})", y=0.98)

    row_labels = [lbl for _, lbl in run_order]
    col_labels = [f"Ep {i}" for i in range(n_cols)]

    # Left: Score
    ax = axes[0]
    cmap_s = plt.cm.RdYlGn.copy()
    cmap_s.set_bad("#E5E7EB")
    im1 = ax.imshow(score_mat, cmap=cmap_s, vmin=-45, vmax=35, aspect="auto")
    ax.set_xticks(np.arange(n_cols), col_labels)
    ax.set_yticks(np.arange(n_rows), row_labels)
    ax.grid(False)
    for r in range(n_rows):
        for c in range(n_cols):
            val = score_mat[r, c]
            if np.isnan(val):
                ax.text(c, r, "PENDING", ha="center", va="center", fontsize=8, fontweight="bold", color="#4B5563")
            else:
                txt_col = "white" if (val <= -28 or val >= 28) else C_DARK
                ax.text(c, r, f"{val:+.1f}", ha="center", va="center", fontsize=9, fontweight="bold", color=txt_col)
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.045, pad=0.03)
    cb1.set_label("Episode Score (clamped -45..+35)")
    ax.set_title("(a) Episode Score by Seed Episode")

    # Right: Helped
    ax = axes[1]
    cmap_h = plt.cm.YlGnBu.copy()
    cmap_h.set_bad("#E5E7EB")
    im2 = ax.imshow(help_mat, cmap=cmap_h, vmin=0, vmax=4, aspect="auto")
    ax.set_xticks(np.arange(n_cols), col_labels)
    ax.grid(False)
    for r in range(n_rows):
        for c in range(n_cols):
            val = help_mat[r, c]
            if np.isnan(val):
                ax.text(c, r, "PENDING", ha="center", va="center", fontsize=8, fontweight="bold", color="#4B5563")
            else:
                txt_col = "white" if val >= 3 else C_DARK
                ax.text(c, r, f"{int(round(val))}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col)
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.03)
    cb2.set_label("Patients Helped")
    ax.set_title("(b) Patients Helped by Seed Episode")

    # Grid lines between cells for clean visual separation
    for a in axes:
        a.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        a.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        a.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        a.tick_params(which="minor", bottom=False, left=False)
        a.axhline(3.5, color=C_DARK, linewidth=2.0)  # Separate Zero-Shot vs Few-Shot

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    zs, fs, train_df, all_df = load_data()

    outputs = [
        (FIG_DIR / "fig1_zeroshot_t0_vs_t4.png", lambda p: plot_fig1_zeroshot(zs, p)),
        (FIG_DIR / "fig2_fewshot_adaptation_curve.png", lambda p: plot_fig2_fewshot_curve(zs, fs, p)),
        (FIG_DIR / "fig3_forgetting_t0_audit.png", lambda p: plot_fig3_forgetting_audit(zs, fs, p)),
        (FIG_DIR / "fig4_fewshot_training_dynamics.png", lambda p: plot_fig4_train_dynamics(train_df, p)),
        (FIG_DIR / "fig5_per_episode_heatmap.png", lambda p: plot_fig5_heatmap(all_df, p)),
    ]
    for path, fn in outputs:
        fn(path)
        size_kb = path.stat().st_size / 1024.0
        print(f"Generated {path.relative_to(BASE_DIR)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
