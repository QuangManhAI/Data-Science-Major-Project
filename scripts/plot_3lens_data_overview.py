"""Generate 3-Lens EDA Overview Figures & Summary JSON for RL, Vision, ASR, and NLU.

Lens 1: Global Topology (shape, dtypes, memory footprint, null counts)
Lens 2: Univariate Distributions (Mean, Median, Skewness, Kurtosis, Histograms, KDE)
Lens 3: Multivariate Interactions (Spearman correlation heatmaps, Mutual Information)

Outputs:
  - latex/figures/rl/rl_3lens_data_overview.png
  - latex/figures/vision/vision_3lens_data_overview.png
  - latex/figures/stt/asr_3lens_data_overview.png
  - latex/figures/nlu/nlu_3lens_data_overview.png
  - experiments/results/data_3lens_summary.json
"""

from __future__ import annotations

import io
import json
import re
import sys
import wave
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUT_SUMMARY = REPO_ROOT / "experiments" / "results" / "data_3lens_summary.json"
FIG_RL = REPO_ROOT / "latex" / "figures" / "rl" / "rl_3lens_data_overview.png"
FIG_VIS = REPO_ROOT / "latex" / "figures" / "vision" / "vision_3lens_data_overview.png"
FIG_ASR = REPO_ROOT / "latex" / "figures" / "stt" / "asr_3lens_data_overview.png"
FIG_NLU = REPO_ROOT / "latex" / "figures" / "nlu" / "nlu_3lens_data_overview.png"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfd",
    }
)

TEAL = "#0f766e"
BLUE = "#1d4ed8"
AMBER = "#d97706"
SLATE = "#475569"
RED = "#b91c1c"


def uni_stats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "median": round(float(np.median(a)), 4),
        "std": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 4),
        "skew": round(float(stats.skew(a)) if len(a) > 2 else 0.0, 3),
        "kurt": round(float(stats.kurtosis(a)) if len(a) > 3 else 0.0, 3),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
    }


def plot_hist_kde(
    ax: plt.Axes,
    values: np.ndarray,
    title: str,
    xlabel: str,
    color: str = TEAL,
    bins: int = 24,
    badge_loc: str = "right",
) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    st = uni_stats(a)
    ax.hist(a, bins=bins, density=True, color=color, alpha=0.35, edgecolor="white", linewidth=0.6)
    if np.std(a) > 1e-9 and len(a) > 5:
        xs = np.linspace(a.min(), a.max(), 200)
        try:
            kde = stats.gaussian_kde(a)
            ax.plot(xs, kde(xs), color=color, linewidth=2.0, label="KDE")
        except Exception:
            pass
    ax.axvline(st["mean"], color=RED, linestyle="--", linewidth=1.3, label=f"Mean {st['mean']:.2f}")
    ax.axvline(st["median"], color=BLUE, linestyle=":", linewidth=1.5, label=f"Med {st['median']:.2f}")
    badge = (
        f"n = {st['n']}\n"
        f"Mean = {st['mean']:.2f}\n"
        f"Med = {st['median']:.2f}\n"
        f"Skew = {st['skew']:+.2f}\n"
        f"Kurt = {st['kurt']:+.2f}"
    )
    bx = 0.03 if badge_loc == "left" else 0.97
    bha = "left" if badge_loc == "left" else "right"
    ax.text(
        bx,
        0.95,
        badge,
        transform=ax.transAxes,
        ha=bha,
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mật độ")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    return st


def plot_corr_heatmap(ax: plt.Axes, corr: pd.DataFrame, labels: list[str], title: str) -> None:
    mat = corr.to_numpy(dtype=float)
    im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.8)
    ax.set_yticklabels(labels, fontsize=7.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if abs(v) >= 0.58 else "#0f172a"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold" if i == j else "normal")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)
    ax.set_title(title)


def levenshtein_wer(ref: str, hyp: str) -> float:
    r = re.sub(r"[^\w\s]", "", str(ref).lower()).split()
    h = re.sub(r"[^\w\s]", "", str(hyp).lower()).split()
    if not r:
        return 0.0 if not h else 1.0
    dp = np.arange(len(h) + 1, dtype=int)
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[len(h)] / len(r))


def build_rl() -> dict:
    from src.training.hospital_env_engage_v3 import HospitalEngageV3Env

    env = HospitalEngageV3Env(seed=42)
    rng = np.random.default_rng(42)
    n_steps = 4096
    obs_buf = np.zeros((n_steps, 59), dtype=np.float32)
    act_buf = np.zeros((n_steps, 4), dtype=np.float32)
    rew_buf = np.zeros(n_steps, dtype=np.float32)

    obs = env.reset(seed=42)
    for t in range(n_steps):
        obs_buf[t] = obs
        act = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        act_buf[t] = act
        obs, rew, done, _ = env.step(act)
        rew_buf[t] = float(rew)
        if done:
            obs = env.reset()

    # Load logged Godot eval episodes (EXP-01 + EXP-02)
    ep_dfs = []
    p_e1 = REPO_ROOT / "experiments" / "generalization_test" / "exp01_all_results.csv"
    if p_e1.is_file():
        d1 = pd.read_csv(p_e1)
        d1["source"] = "EXP-01"
        ep_dfs.append(d1)
    for mp in (REPO_ROOT / "experiments" / "vision_rl_benchmark").glob("*/runs/*/metrics.jsonl"):
        det = mp.parents[2].name
        rows = []
        for line in mp.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ep = rec.get("episode")
            if isinstance(ep, dict) and ep.get("kind") == "eval" and not ep.get("short"):
                r = dict(ep)
                r["source"] = f"EXP-02:{det}"
                rows.append(r)
        if rows:
            ep_dfs.append(pd.DataFrame(rows))
    df_ep = pd.concat(ep_dfs, ignore_index=True, sort=False)

    obs_nulls = int(np.isnan(obs_buf).sum() + np.isinf(obs_buf).sum())
    obs_mem_kb = float(obs_buf.nbytes / 1024.0)
    act_mem_kb = float(act_buf.nbytes / 1024.0)
    ep_mem_kb = float(df_ep.memory_usage(deep=True).sum() / 1024.0)
    ep_nulls = int(df_ep[["score", "helped", "collisions", "stagnation", "steps", "return"]].isna().sum().sum())

    # Lens 2 & 3 on logged episodes + obs group sparsity
    metric_cols = ["score", "return", "helped", "collisions", "stagnation", "task_started", "steps"]
    metric_cols = [c for c in metric_cols if c in df_ep.columns]
    df_num = df_ep[metric_cols].apply(pd.to_numeric, errors="coerce").dropna()
    corr = df_num.corr(method="spearman")

    mi_cols = [c for c in metric_cols if c != "score"]
    mi_vals = mutual_info_regression(df_num[mi_cols], df_num["score"], random_state=42, n_neighbors=min(5, len(df_num) - 1))
    mi_series = pd.Series(mi_vals, index=mi_cols).sort_values(ascending=True)

    # Obs group stats (59-D: Obstacles 0-11, Humans 12-36, Task 37-46, Voice 47-52, Self 53-58)
    groups = [
        ("Vật cản (0–11)", obs_buf[:, 0:12]),
        ("Con người (12–36)", obs_buf[:, 12:37]),
        ("Nhiệm vụ (37–46)", obs_buf[:, 37:47]),
        ("Giọng nói (47–52)", obs_buf[:, 47:53]),
        ("Robot (53–58)", obs_buf[:, 53:59]),
    ]
    grp_std = [float(g.std()) for _, g in groups]
    grp_nz = [float((np.abs(g) > 1e-6).mean() * 100.0) for _, g in groups]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300)
    fig.suptitle(
        "RL (PPO Engage V3) — Tổng quan Dữ liệu 3 Góc nhìn\n"
        f"Lens 1: Rollout buffer ({n_steps}×59 float32, {obs_mem_kb:.1f} KB, {obs_nulls} NaN) + "
        f"Godot Eval Logs ({len(df_ep)} ca, {ep_mem_kb:.1f} KB, {ep_nulls} null cốt lõi)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )

    st_score = plot_hist_kde(axes[0, 0], df_num["score"].to_numpy(), "Lens 2: Phân phối Score mỗi ca (Godot)", "Score ca trực", color=TEAL, bins=16, badge_loc="left")
    st_rew = plot_hist_kde(axes[0, 1], rew_buf, "Lens 2: Phân phối Step Reward (N=4.096 bước)", "Reward mỗi bước", color=BLUE, bins=28, badge_loc="left")

    label_map = {
        "score": "Score",
        "return": "Return",
        "helped": "Helped",
        "collisions": "Va chạm",
        "stagnation": "Kẹt",
        "task_started": "Nhận ca",
        "steps": "Số bước",
    }
    plot_corr_heatmap(axes[1, 0], corr, [label_map.get(c, c) for c in corr.columns], "Lens 3: Tương quan Spearman giữa các chỉ số ca trực")

    # Bottom-right: dual panel MI -> Score + bar inset of 59-D obs active ratio
    ax_mi = axes[1, 1]
    y_pos = np.arange(len(mi_series))
    bars = ax_mi.barh(y_pos, mi_series.values, color=AMBER, alpha=0.88, edgecolor="white")
    ax_mi.set_yticks(y_pos)
    ax_mi.set_yticklabels([label_map.get(c, c) for c in mi_series.index])
    ax_mi.set_xlabel("Mutual Information với Score (nats)")
    ax_mi.set_title("Lens 3: Mutual Information dự báo Score")
    for b, v in zip(bars, mi_series.values):
        ax_mi.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax_mi.set_xlim(0, max(mi_series.max() * 1.28, 0.3))
    ax_mi.grid(axis="x", alpha=0.25, linestyle="--")

    obs_note = " | ".join(f"{re.sub(r'\\s*\\(.*\\)', '', name)}: {nz:.0f}% khác 0" for (name, _), nz in zip(groups, grp_nz))
    fig.text(0.5, 0.01, f"Độ phủ tín hiệu 59-D obs (N={n_steps}): {obs_note}", ha="center", fontsize=8.0, color=SLATE)

    fig.tight_layout(rect=[0, 0.03, 1, 0.935])
    FIG_RL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_RL, dpi=300, facecolor="white")
    plt.close(fig)

    return {
        "rollout_shape": [n_steps, 59],
        "action_shape": [n_steps, 4],
        "obs_dtype": str(obs_buf.dtype),
        "obs_mem_kb": round(obs_mem_kb, 2),
        "act_mem_kb": round(act_mem_kb, 2),
        "obs_nulls": obs_nulls,
        "obs_group_nonzero_pct": {n: round(v, 1) for (n, _), v in zip(groups, grp_nz)},
        "obs_group_std": {n: round(v, 4) for (n, _), v in zip(groups, grp_std)},
        "episodes_shape": list(df_ep.shape),
        "episodes_mem_kb": round(ep_mem_kb, 2),
        "episodes_core_nulls": ep_nulls,
        "univariate_score": st_score,
        "univariate_step_reward": st_rew,
        "univariate_helped": uni_stats(df_num["helped"].to_numpy()),
        "univariate_collisions": uni_stats(df_num["collisions"].to_numpy()),
        "mi_to_score": {k: round(float(v), 4) for k, v in mi_series.sort_values(ascending=False).items()},
    }


def build_vision() -> dict:
    audit = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "bushle_v4_audit.json").read_text(encoding="utf-8"))
    integ = audit["integrity"]

    g_v6 = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate.json").read_text(encoding="utf-8"))["sim_v6"]
    g_m2 = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate_M2.json").read_text(encoding="utf-8"))["M2"]
    g_t2b = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate_T2b.json").read_text(encoding="utf-8"))["T2b"]

    dets = [("v6 (Sim)", g_v6), ("M2 (Lai)", g_m2), ("T2b (Thật)", g_t2b)]
    dists = ["1.0", "1.5", "2.0", "3.0", "4.0", "5.0", "6.0"]
    angs = ["-90", "-45", "0", "45", "90", "180"]

    dist_mat = np.array([[d["by_dist"].get(x, np.nan) for x in dists] for _, d in dets], dtype=float)
    ang_mat = np.array([[d["by_angle"].get(x, np.nan) for x in angs] for _, d in dets], dtype=float)

    # Person-level distributions (11 real-person grids)
    per_person = {lbl: np.array(list(d["by_person"].values()), dtype=float) for lbl, d in dets}
    person_stats = {lbl: uni_stats(vals) for lbl, vals in per_person.items()}

    # Build synthetic long table for distance & angle Spearman/MI vs detection rate
    long_rows = []
    for det_idx, (lbl, d) in enumerate(dets):
        for x in dists:
            long_rows.append({"detector": det_idx, "dist_m": float(x), "rate": float(d["by_dist"][x])})
    df_dist = pd.DataFrame(long_rows)
    rho_dist = float(stats.spearmanr(df_dist["dist_m"], df_dist["rate"]).statistic)
    mi_dist = float(mutual_info_regression(df_dist[["dist_m"]], df_dist["rate"], random_state=42, n_neighbors=3)[0])

    ang_rows = []
    for det_idx, (lbl, d) in enumerate(dets):
        for a in angs:
            ang_rows.append({"detector": det_idx, "abs_angle": abs(float(a)), "rate": float(d["by_angle"][a])})
    df_ang = pd.DataFrame(ang_rows)
    rho_ang = float(stats.spearmanr(df_ang["abs_angle"], df_ang["rate"]).statistic)
    mi_ang = float(mutual_info_regression(df_ang[["abs_angle"]], df_ang["rate"], random_state=42, n_neighbors=3)[0])

    # Totals for bushle v4
    tot_img = sum(integ[s]["images"] for s in ("train", "val", "test"))
    tot_p = sum(integ[s]["box_patient"] for s in ("train", "val", "test"))
    tot_d = sum(integ[s]["box_doctor"] for s in ("train", "val", "test"))
    tot_empty = sum(integ[s]["empty"] for s in ("train", "val", "test"))
    tot_port = sum(integ[s]["portrait"] for s in ("train", "val", "test"))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300)
    fig.suptitle(
        "Vision (YOLO26 Detection) — Tổng quan Dữ liệu 3 Góc nhìn\n"
        f"Lens 1: Godot v6 (10.800 ảnh, 17 lớp) · Hale485 (623 ảnh gốc, 2 lớp) · bushle v4 ({tot_img} ảnh, {tot_p+tot_d} box, {tot_empty} rỗng)",
        fontsize=11.3,
        fontweight="bold",
        y=0.985,
    )

    # Top-left: bushle v4 split composition
    ax0 = axes[0, 0]
    splits = ["train", "val", "test"]
    x = np.arange(len(splits))
    w = 0.20
    ax0.bar(x - 1.5 * w, [integ[s]["box_patient"] for s in splits], width=w, color=TEAL, label="Box patient")
    ax0.bar(x - 0.5 * w, [integ[s]["box_doctor"] for s in splits], width=w, color=BLUE, label="Box doctor")
    ax0.bar(x + 0.5 * w, [integ[s]["empty"] for s in splits], width=w, color=AMBER, label="Ảnh rỗng (neg)")
    ax0.bar(x + 1.5 * w, [integ[s]["portrait"] for s in splits], width=w, color=SLATE, label="Ảnh dọc (portrait)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{s}\n({integ[s]['images']} ảnh)" for s in splits])
    ax0.set_ylabel("Số lượng (box / ảnh)")
    ax0.set_title(f"Lens 1 & 2: Phân bố lớp & split của bushle v4 (P/D = {tot_p/tot_d:.2f}×)")
    ax0.legend(fontsize=7.6, frameon=True, facecolor="white")
    ax0.grid(axis="y", alpha=0.25, linestyle="--")

    # Top-right: Univariate box+strip of detection rate across 11 real-person grids
    ax1 = axes[0, 1]
    labels_det = [lbl for lbl, _ in dets]
    data_list = [per_person[lbl] for lbl in labels_det]
    bp = ax1.boxplot(data_list, tick_labels=labels_det, patch_artist=True, widths=0.5, showmeans=True)
    colors = [SLATE, TEAL, AMBER]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.38)
    for i, vals in enumerate(data_list, 1):
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax1.scatter(i + jitter, vals, color=colors[i - 1], s=26, zorder=4, alpha=0.9)
        st = person_stats[labels_det[i - 1]]
        ax1.text(
            i,
            -21,
            f"μ={st['mean']:.1f}%\nMed={st['median']:.1f}%\nSkew={st['skew']:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
        )
    ax1.set_ylim(-25, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Tỉ lệ phát hiện (%)")
    ax1.set_title("Lens 2: Phân phối phát hiện trên lưới 11 người thật")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Bottom-left: Multivariate heatmap Distance x Detector
    ax2 = axes[1, 0]
    im2 = ax2.imshow(dist_mat, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(range(len(dists)))
    ax2.set_xticklabels([f"{d} m" for d in dists])
    ax2.set_yticks(range(len(labels_det)))
    ax2.set_yticklabels(labels_det)
    for i in range(dist_mat.shape[0]):
        for j in range(dist_mat.shape[1]):
            v = dist_mat[i, j]
            ax2.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.6, color="white" if v > 60 else "#0f172a", fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    ax2.set_title(f"Lens 3: Khoảng cách × Detector (Spearman ρ={rho_dist:+.2f}, MI={mi_dist:.2f})")

    # Bottom-right: Multivariate heatmap Angle x Detector
    ax3 = axes[1, 1]
    im3 = ax3.imshow(ang_mat, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax3.set_xticks(range(len(angs)))
    ax3.set_xticklabels([f"{a}°" for a in angs])
    ax3.set_yticks(range(len(labels_det)))
    ax3.set_yticklabels(labels_det)
    for i in range(ang_mat.shape[0]):
        for j in range(ang_mat.shape[1]):
            v = ang_mat[i, j]
            ax3.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.6, color="white" if v > 60 else "#0f172a", fontweight="bold")
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.03)
    ax3.set_title(f"Lens 3: Góc nhìn × Detector (Spearman ρ={rho_ang:+.2f}, MI={mi_ang:.2f})")

    fig.tight_layout(rect=[0, 0.0, 1, 0.935])
    FIG_VIS.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_VIS, dpi=300, facecolor="white")
    plt.close(fig)

    return {
        "bushle_v4_integrity": integ,
        "bushle_v4_totals": {
            "images": tot_img,
            "box_patient": tot_p,
            "box_doctor": tot_d,
            "empty": tot_empty,
            "portrait": tot_port,
            "pd_ratio": round(tot_p / max(tot_d, 1), 3),
        },
        "grid_n_photos": int(g_v6["n"]),
        "grid_n_persons": len(g_v6["by_person"]),
        "per_person_stats": person_stats,
        "spearman_dist_vs_rate": round(rho_dist, 3),
        "mi_dist_vs_rate": round(mi_dist, 3),
        "spearman_abs_angle_vs_rate": round(rho_ang, 3),
        "mi_abs_angle_vs_rate": round(mi_ang, 3),
    }


def build_asr() -> dict:
    zip_path = REPO_ROOT / "data" / "audio" / "artifacts" / "colab" / "gold_asr_colab_bundle.zip"
    dfs = []
    durations = []
    rms_vals = []
    with zipfile.ZipFile(zip_path) as z:
        for split_name, csv_name in [
            ("train", "splits/train/metadata.csv"),
            ("val", "splits/validation/metadata.csv"),
            ("test", "splits/test/metadata.csv"),
        ]:
            d = pd.read_csv(z.open(csv_name))
            d["split"] = split_name
            dfs.append(d)
        df = pd.concat(dfs, ignore_index=True)

        wav_set = set(z.namelist())
        for ap in df["audio_path"].astype(str):
            key = ap.replace("\\", "/")
            if key not in wav_set:
                durations.append(np.nan)
                rms_vals.append(np.nan)
                continue
            raw_bytes = z.read(key)
            with wave.open(io.BytesIO(raw_bytes)) as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                pcm = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0
            dur = n_frames / float(sr) if sr > 0 else np.nan
            rms = float(np.sqrt(np.mean(pcm * pcm))) if len(pcm) > 0 else 0.0
            dbfs = float(20.0 * np.log10(max(rms, 1e-7)))
            durations.append(dur)
            rms_vals.append(dbfs)

    df["duration_s"] = durations
    df["rms_dbfs"] = rms_vals
    df["word_count"] = df["transcript_final"].fillna("").astype(str).apply(lambda s: len(s.split()))
    df["char_count"] = df["transcript_final"].fillna("").astype(str).apply(len)
    df["speaking_rate"] = df["word_count"] / df["duration_s"].replace(0, np.nan)
    df["is_natural"] = (df["recording_mode"].astype(str) == "n").astype(int)
    df["is_human_ver"] = df["human_verified"].astype(int)
    df["true_age_num"] = pd.to_numeric(df["true_age"], errors="coerce")

    mem_kb = float(df.memory_usage(deep=True).sum() / 1024.0)
    core_cols = ["duration_s", "rms_dbfs", "word_count", "speaking_rate", "is_natural", "is_human_ver"]
    null_counts = {c: int(df[c].isna().sum()) for c in ["sample_id", "transcript_final", "duration_s", "rms_dbfs", "intent", "region"]}

    corr_cols = ["duration_s", "word_count", "char_count", "speaking_rate", "rms_dbfs", "is_natural", "true_age_num"]
    corr_labels = ["Thời lượng", "Số từ", "Số ký tự", "Tốc độ nói", "RMS dBFS", "Tự nhiên", "Tuổi"]
    df_corr = df[corr_cols].dropna()
    corr = df_corr.corr(method="spearman")

    mi_feat_cols = ["duration_s", "word_count", "char_count", "speaking_rate", "rms_dbfs", "true_age_num"]
    mi_labels = ["Thời lượng", "Số từ", "Số ký tự", "Tốc độ nói", "RMS dBFS", "Tuổi"]
    df_mi = df[mi_feat_cols + ["is_natural"]].dropna()
    mi_vals = mutual_info_classif(df_mi[mi_feat_cols], df_mi["is_natural"], random_state=42, n_neighbors=5)
    mi_series = pd.Series(mi_vals, index=mi_labels).sort_values(ascending=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300)
    fig.suptitle(
        "ASR (Gold Speaker-Disjoint Corpus) — Tổng quan Dữ liệu 3 Góc nhìn\n"
        f"Lens 1: shape gốc=({df.shape[0]}×16, {df.shape[1]} sau dẫn xuất), {df['physical_speaker_id'].nunique()} người nói, "
        f"{df['duration_s'].sum()/3600:.2f} giờ WAV 16 kHz, 593.7 KB gốc, {sum(null_counts.values())} null cốt lõi",
        fontsize=11.2,
        fontweight="bold",
        y=0.985,
    )

    st_dur = plot_hist_kde(axes[0, 0], df["duration_s"].to_numpy(), "Lens 2: Phân phối thời lượng clip (giây)", "duration_s (s)", color=TEAL, bins=26)
    st_rate = plot_hist_kde(axes[0, 1], df["speaking_rate"].to_numpy(), "Lens 2: Phân phối tốc độ nói (từ/giây)", "speaking_rate (từ/s)", color=BLUE, bins=26)

    plot_corr_heatmap(axes[1, 0], corr, corr_labels, "Lens 3: Tương quan Spearman đặc trưng âm học & văn bản")

    ax_mi = axes[1, 1]
    y_pos = np.arange(len(mi_series))
    bars = ax_mi.barh(y_pos, mi_series.values, color=AMBER, alpha=0.88, edgecolor="white")
    ax_mi.set_yticks(y_pos)
    ax_mi.set_yticklabels(mi_series.index)
    ax_mi.set_xlabel("Mutual Information với chế độ nói tự nhiên / đọc (nats)")
    ax_mi.set_title("Lens 3: Mutual Information phân biệt câu tự nhiên vs đọc")
    for b, v in zip(bars, mi_series.values):
        ax_mi.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax_mi.set_xlim(0, max(mi_series.max() * 1.32, 0.035))
    ax_mi.grid(axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout(rect=[0, 0.0, 1, 0.935])
    FIG_ASR.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ASR, dpi=300, facecolor="white")
    plt.close(fig)

    return {
        "shape": list(df.shape),
        "total_hours": round(float(df["duration_s"].sum() / 3600.0), 3),
        "n_speakers": int(df["physical_speaker_id"].nunique()),
        "n_intents": int(df["intent"].nunique()),
        "mem_kb": round(mem_kb, 2),
        "null_counts": null_counts,
        "split_counts": df["split"].value_counts().to_dict(),
        "univariate_duration_s": st_dur,
        "univariate_speaking_rate": st_rate,
        "univariate_rms_dbfs": uni_stats(df["rms_dbfs"].to_numpy()),
        "univariate_word_count": uni_stats(df["word_count"].to_numpy()),
        "mi_to_recording_mode": {k: round(float(v), 4) for k, v in mi_series.sort_values(ascending=False).items()},
    }


def build_nlu() -> dict:
    df = pd.read_csv(REPO_ROOT / "data" / "nlu" / "gold_asr_v2_transcripts.csv")
    df_seed = pd.read_csv(REPO_ROOT / "data" / "nlu" / "seed.csv")

    df["gt_words"] = df["transcript_gt"].fillna("").astype(str).apply(lambda s: len(s.split()))
    df["gt_chars"] = df["transcript_gt"].fillna("").astype(str).apply(len)
    df["hyp_words"] = df["asr_hyp"].fillna("").astype(str).apply(lambda s: len(s.split()))
    df["asr_wer"] = [levenshtein_wer(r, h) for r, h in zip(df["transcript_gt"], df["asr_hyp"])]
    df["has_digit_slot"] = df["transcript_gt"].fillna("").astype(str).str.contains(r"\d", regex=True).astype(int)
    df["is_natural"] = (df["recording_mode"].astype(str) == "n").astype(int)
    noise_map = {"clean_1m": 0, "babble_20dB_1m": 1, "babble_10dB_2m": 2, "babble_5dB_3m": 3}
    df["noise_lvl"] = df["condition"].map(noise_map).fillna(-1).astype(int)

    mem_kb = float(df.memory_usage(deep=True).sum() / 1024.0)
    seed_mem_kb = float(df_seed.memory_usage(deep=True).sum() / 1024.0)
    null_counts = {c: int(df[c].isna().sum()) for c in ["split", "condition", "intent", "transcript_gt", "asr_hyp"]}

    # Intent counts on unique clean_1m (1,466) vs full 3,462
    ic_clean = df[df["condition"] == "clean_1m"]["intent"].value_counts().sort_values(ascending=True)
    ic_stats = uni_stats(ic_clean.to_numpy())
    imbal_ratio = float(ic_clean.max() / max(ic_clean.min(), 1))

    # Lens 2: WER on babble_10dB_2m (1,466 rows)
    wer_10db = df[df["condition"] == "babble_10dB_2m"]["asr_wer"].to_numpy() * 100.0

    # Lens 3: Spearman correlation & MI -> intent
    corr_cols = ["gt_words", "gt_chars", "hyp_words", "asr_wer", "has_digit_slot", "is_natural", "noise_lvl"]
    corr_labels = ["Số từ GT", "Ký tự GT", "Số từ ASR", "ASR WER", "Có số phòng", "Tự nhiên", "Mức ồn"]
    corr = df[corr_cols].corr(method="spearman")

    y_intent = pd.Categorical(df["intent"]).codes
    mi_cols = ["gt_words", "gt_chars", "hyp_words", "asr_wer", "has_digit_slot", "is_natural", "noise_lvl"]
    mi_vals = mutual_info_classif(
        df[mi_cols],
        y_intent,
        discrete_features=[False, False, False, False, True, True, True],
        random_state=42,
        n_neighbors=5,
    )
    mi_series = pd.Series(mi_vals, index=corr_labels).sort_values(ascending=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300)
    fig.suptitle(
        "NLU (Gold ASR v2 Transcripts + Seed) — Tổng quan Dữ liệu 3 Góc nhìn\n"
        f"Lens 1: gold_asr_v2 ({df.shape[0]}×9 gốc, 802.1 KB, {sum(null_counts.values())} null) + "
        f"seed.csv ({df_seed.shape[0]}×4, {seed_mem_kb:.1f} KB, {df_seed['intent'].nunique()} intent)",
        fontsize=11.2,
        fontweight="bold",
        y=0.985,
    )

    # Top-left: Intent class counts (clean_1m, N=1,466)
    ax0 = axes[0, 0]
    y0 = np.arange(len(ic_clean))
    ax0.barh(y0, ic_clean.values, color=TEAL, alpha=0.85, edgecolor="white")
    ax0.set_yticks(y0)
    ax0.set_yticklabels(ic_clean.index, fontsize=6.7)
    ax0.set_xlabel("Số mẫu (tập Gold clean_1m, N=1.466)")
    ax0.set_title(f"Lens 2: Mất cân bằng {len(ic_clean)} intent (max/min = {imbal_ratio:.1f}×)")
    ax0.text(
        0.97,
        0.05,
        f"Mean = {ic_stats['mean']:.1f}\nMed = {ic_stats['median']:.1f}\nSkew = {ic_stats['skew']:+.2f}\nKurt = {ic_stats['kurt']:+.2f}",
        transform=ax0.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    ax0.grid(axis="x", alpha=0.25, linestyle="--")

    # Top-right: Univariate gt_words Hist+KDE
    st_words = plot_hist_kde(
        axes[0, 1],
        df[df["condition"] == "clean_1m"]["gt_words"].to_numpy(),
        "Lens 2: Phân phối độ dài câu (số từ GT, clean_1m)",
        "gt_words (số từ)",
        color=BLUE,
        bins=22,
    )

    # Bottom-left: Spearman correlation heatmap
    plot_corr_heatmap(axes[1, 0], corr, corr_labels, "Lens 3: Tương quan Spearman đặc trưng NLU & nhiễu ASR")

    # Bottom-right: MI -> intent
    ax_mi = axes[1, 1]
    y_pos = np.arange(len(mi_series))
    bars = ax_mi.barh(y_pos, mi_series.values, color=AMBER, alpha=0.88, edgecolor="white")
    ax_mi.set_yticks(y_pos)
    ax_mi.set_yticklabels(mi_series.index)
    ax_mi.set_xlabel("Mutual Information với nhãn intent (nats)")
    ax_mi.set_title("Lens 3: Mutual Information dự báo intent")
    for b, v in zip(bars, mi_series.values):
        ax_mi.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax_mi.set_xlim(0, max(mi_series.max() * 1.28, 0.25))
    ax_mi.grid(axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout(rect=[0, 0.0, 1, 0.935])
    FIG_NLU.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_NLU, dpi=300, facecolor="white")
    plt.close(fig)

    return {
        "asr_shape": list(df.shape),
        "asr_mem_kb": round(mem_kb, 2),
        "seed_shape": list(df_seed.shape),
        "seed_mem_kb": round(seed_mem_kb, 2),
        "null_counts": null_counts,
        "seed_nulls": int(df_seed.isna().sum().sum()),
        "n_intents_asr": int(df["intent"].nunique()),
        "n_intents_seed": int(df_seed["intent"].nunique()),
        "imbalance_ratio_clean1m": round(imbal_ratio, 2),
        "intent_count_stats_clean1m": ic_stats,
        "univariate_gt_words_clean1m": st_words,
        "univariate_wer_10db_pct": uni_stats(wer_10db),
        "mi_to_intent": {k: round(float(v), 4) for k, v in mi_series.sort_values(ascending=False).items()},
    }


def main() -> None:
    summary = {
        "rl": build_rl(),
        "vision": build_vision(),
        "asr": build_asr(),
        "nlu": build_nlu(),
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSaved figures:")
    for fp in (FIG_RL, FIG_VIS, FIG_ASR, FIG_NLU):
        print(f"  {fp} ({fp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
