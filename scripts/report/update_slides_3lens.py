#!/usr/bin/env python3
"""Inject 3 selective 3-Lens Data Overview slides + Q&A 2x2 lightbox into slides_10p_standalone.html.

Idempotent: replaces previously injected [data-3lens-slide] sections, [data-3lens-style],
and [data-3lens-script] blocks cleanly.

Outputs:
  - docs/reports/slides/slides_10p_standalone.html
  - C:\\Users\\TDV\\Downloads\\slides_10p_standalone.html
"""
from __future__ import annotations

import base64
import io
import json
import pathlib
import re
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SLIDE_REPO = REPO_ROOT / "docs" / "reports" / "slides" / "slides_10p_standalone.html"
SLIDE_DL = pathlib.Path(r"C:\Users\TDV\Downloads\slides_10p_standalone.html")
SUMMARY_JSON = REPO_ROOT / "experiments" / "results" / "data_3lens_summary.json"

FULL_FIGS = {
    "rl": REPO_ROOT / "latex" / "figures" / "rl" / "rl_3lens_data_overview.png",
    "vision": REPO_ROOT / "latex" / "figures" / "vision" / "vision_3lens_data_overview.png",
    "asr": REPO_ROOT / "latex" / "figures" / "stt" / "asr_3lens_data_overview.png",
    "nlu": REPO_ROOT / "latex" / "figures" / "nlu" / "nlu_3lens_data_overview.png",
}

TEAL = "#0A7C77"
BLUE = "#1D4ED8"
AMBER = "#E39A14"
INK = "#121B23"
SLATE = "#55636E"
RED = "#B91C1C"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#C3CCD2",
    "axes.linewidth": 1.0,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
})


def fig_to_b64_png(fig: plt.Figure, dpi: int = 180) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def file_to_b64_webp(path: pathlib.Path, max_w: int = 1800, quality: int = 86) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        nh = int(im.height * max_w / im.width)
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_rl_chart(summary: dict) -> str:
    label_map = {
        "helped": "Helped\n(giúp được)",
        "return": "Return\n(tổng reward)",
        "stagnation": "Stagnation\n(đứng yên)",
        "task_started": "Task started\n(nhận ca)",
        "steps": "Steps\n(số bước)",
        "collisions": "Collisions\n(va chạm)",
    }
    mi = pd.Series(summary["rl"]["mi_to_score"]).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    y = np.arange(len(mi))
    colors = [AMBER if v >= 0.55 else "#D9A441" if v >= 0.35 else "#94A3B8" for v in mi.values]
    bars = ax.barh(y, mi.values, color=colors, height=0.64, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map.get(k, k) for k in mi.index], color=INK, fontweight="medium")
    ax.set_xlabel("Mutual Information với Score ca trực (nats)", color=SLATE, labelpad=8)
    ax.set_title("Mức độ dự báo Score ca trực (Mutual Information)", color=INK, pad=12, loc="left")
    for b, v in zip(bars, mi.values):
        ax.text(v + 0.018, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.set_xlim(0, 1.02)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.28, linestyle="--")
    ax.text(
        0.99,
        0.04,
        "n = 59 ca Godot hợp lệ\nSpearman score vs helped: +0.77\nSpearman score vs kẹt: −0.83",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.5,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    return fig_to_b64_png(fig)


def make_vision_chart(summary: dict) -> str:
    g_v6 = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate.json").read_text(encoding="utf-8"))["sim_v6"]
    g_m2 = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate_M2.json").read_text(encoding="utf-8"))["M2"]
    g_t2b = json.loads((REPO_ROOT / "experiments" / "vision_real_first" / "eval" / "grid_detect_rate_T2b.json").read_text(encoding="utf-8"))["T2b"]
    dets = [("v6\n(Sim)", g_v6), ("M2\n(Lai)", g_m2), ("T2b\n(Thật)", g_t2b)]
    dists = ["1.0", "1.5", "2.0", "3.0", "4.0", "5.0", "6.0"]
    mat = np.array([[d["by_dist"][x] for x in dists] for _, d in dets], dtype=float)

    rho = summary["vision"]["spearman_dist_vs_rate"]
    mi = summary["vision"]["mi_dist_vs_rate"]

    fig, ax = plt.subplots(figsize=(7.9, 4.9))
    im = ax.imshow(mat, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(dists)))
    ax.set_xticklabels([f"{d} m" for d in dists], color=INK, fontweight="bold")
    ax.set_yticks(range(len(dets)))
    ax.set_yticklabels([lbl for lbl, _ in dets], color=INK, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(
                j, i, f"{v:.1f}%",
                ha="center", va="center",
                fontsize=12.5, fontweight="bold",
                color="white" if v >= 62 else INK,
            )
    cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Tỉ lệ phát hiện (%)", color=SLATE, fontsize=11.5)
    cbar.ax.tick_params(labelsize=10.5)
    ax.set_title(f"Khoảng cách × Detector (Spearman ρ = {rho:+.2f}, MI = {mi:.2f})", color=INK, pad=12, loc="left")
    ax.set_xlabel("Cự ly trên lưới 683 ảnh / 11 người thật", color=SLATE, labelpad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return fig_to_b64_png(fig)


def make_asr_chart(summary: dict) -> str:
    zip_path = REPO_ROOT / "data" / "audio" / "artifacts" / "colab" / "gold_asr_colab_bundle.zip"
    import wave
    durations = []
    with zipfile.ZipFile(zip_path) as z:
        for csv_name in ["splits/train/metadata.csv", "splits/validation/metadata.csv", "splits/test/metadata.csv"]:
            df = pd.read_csv(z.open(csv_name))
            for ap in df["audio_path"].astype(str):
                key = ap.replace("\\", "/")
                with wave.open(io.BytesIO(z.read(key))) as wf:
                    durations.append(wf.getnframes() / float(wf.getframerate()))
    arr = np.asarray(durations, dtype=float)
    st = summary["asr"]["univariate_duration_s"]

    fig, ax = plt.subplots(figsize=(6.8, 3.85))
    ax.hist(arr, bins=24, density=True, color=TEAL, alpha=0.34, edgecolor="white", linewidth=0.7)
    xs = np.linspace(arr.min(), arr.max(), 240)
    kde = stats.gaussian_kde(arr)
    ax.plot(xs, kde(xs), color=TEAL, linewidth=2.6, label="KDE")
    ax.axvline(st["mean"], color=RED, linestyle="--", linewidth=2.0, label=f"Mean {st['mean']:.2f} s")
    ax.axvline(st["median"], color=BLUE, linestyle=":", linewidth=2.2, label=f"Med {st['median']:.2f} s")
    ax.set_title("Phân phối thời lượng clip WAV (n = 1.466)", color=INK, pad=10, loc="left", fontsize=13.5)
    ax.set_xlabel("Thời lượng clip (giây)", color=SLATE)
    ax.set_ylabel("Mật độ", color=SLATE)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.5)
    ax.text(
        0.97, 0.56,
        f"Std = {st['std']:.2f} s\nSkew = {st['skew']:+.2f}\nKurt = {st['kurt']:+.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=10.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    return fig_to_b64_png(fig)


def make_nlu_chart(summary: dict) -> str:
    df = pd.read_csv(REPO_ROOT / "data" / "nlu" / "gold_asr_v2_transcripts.csv")
    ic = df[df["condition"] == "clean_1m"]["intent"].value_counts().sort_values(ascending=True)
    imbal = summary["nlu"]["imbalance_ratio_clean1m"]
    st = summary["nlu"]["intent_count_stats_clean1m"]

    fig, ax = plt.subplots(figsize=(6.8, 3.85))
    y = np.arange(len(ic))
    colors = [RED if v == ic.max() else AMBER if v == ic.min() else TEAL for v in ic.values]
    ax.barh(y, ic.values, color=colors, height=0.72, alpha=0.88, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(ic.index, fontsize=8.3, color=INK)
    ax.set_xlabel("Số mẫu trên Gold clean_1m (N = 1.466)", color=SLATE)
    ax.set_title(f"Mất cân bằng 19 intent trên clean_1m (max/min = {imbal:.1f}×)", color=INK, pad=10, loc="left", fontsize=13.5)
    ax.text(ic.max() + 4, len(ic) - 1, f"{ic.max()}", va="center", fontsize=10.5, fontweight="bold", color=RED)
    ax.text(ic.min() + 4, 0, f"{ic.min()}", va="center", fontsize=10.5, fontweight="bold", color="#9A6100")
    ax.set_xlim(0, ic.max() * 1.15)
    ax.text(
        0.97, 0.14,
        f"Mean = {st['mean']:.1f}\nMed = {st['median']:.1f}\nSkew = {st['skew']:+.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    return fig_to_b64_png(fig)


EXTRA_CSS = """
<style data-3lens-style>
.lens-chips{display:flex;flex-wrap:wrap;gap:9px;margin:10px 0 18px}
.lens-chip{font-family:var(--mono);font-size:16.5px;color:var(--ink);background:var(--shell);border:1px solid var(--line);border-radius:6px;padding:6px 11px;white-space:nowrap}
.lens-chip.teal{background:var(--teal-wash);border-color:#9bd0cb;color:var(--teal-ink);font-weight:600}
.lens-chip.amber{background:var(--amber-wash);border-color:#e8c47a;color:var(--amber-ink);font-weight:600}
.lens-list{list-style:none;margin-top:8px}
.lens-list li{position:relative;padding-left:28px;margin-bottom:14px;font-size:22px;line-height:1.42;color:var(--ink-2)}
.lens-list li::before{content:"";position:absolute;left:0;top:.68em;width:13px;height:3px;background:var(--teal)}
.lens-list li.amber::before{background:var(--amber)}
.lens-btn{display:inline-flex;align-items:center;gap:10px;margin-top:16px;padding:11px 18px;border-radius:8px;border:1.5px solid var(--teal);background:var(--shell);color:var(--teal-ink);font-family:var(--display);font-weight:600;font-size:19px;cursor:pointer;transition:background .18s,color .18s,transform .15s}
.lens-btn:hover{background:var(--teal);color:#fff;transform:translateY(-1px)}
.lens-btn svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:2.1}
.lens-card{background:var(--shell);border:1px solid var(--line);border-radius:12px;padding:22px 24px 20px;box-shadow:0 10px 28px -20px rgba(18,27,35,.32);display:flex;flex-direction:column;height:100%}
.lens-card h3{font-size:27px;margin-bottom:4px;display:flex;align-items:center;gap:10px}
.lens-card .lens-chips{margin:8px 0 12px}
.lens-card .lens-chip{font-size:14.5px;padding:4px 9px}
.lens-card .lens-plot{flex:1;display:flex;align-items:center;justify-content:center;background:#fff;border:1px solid var(--line-2);border-radius:8px;padding:8px}
.lens-card .lens-plot img{width:100%;height:auto;max-height:390px;object-fit:contain;display:block}
.lens-card .lens-take{margin-top:12px;font-size:18.5px;line-height:1.38;color:var(--ink-2)}
.lens-card .lens-btn{margin-top:12px;align-self:flex-start;font-size:17px;padding:8px 14px}
.lens-plate{background:var(--shell);border:1px solid var(--line);border-radius:12px;padding:16px 18px 14px;box-shadow:0 12px 32px -20px rgba(18,27,35,.35)}
.lens-plate img{width:100%;height:auto;display:block;border-radius:6px}
.lens-plate figcaption{font-size:17px;color:var(--ink-3);margin-top:8px;font-family:var(--mono)}
.lens-sub{font-size:22px;color:var(--ink-3);margin:-6px 0 22px}
</style>
"""

ZOOM_ICON = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3M11 8v6M8 11h6"/></svg>'


def build_slides(rl_img: str, vis_img: str, asr_img: str, nlu_img: str) -> tuple[str, str, str]:
    s_rl = f"""
<section class="slide" data-sec="rl" data-3lens-slide="rl">
  <h2 class="rv">Dữ liệu huấn luyện RL: 3 góc nhìn</h2>
  <p class="lens-sub rv">Rollout lấy mẫu từ <code>HospitalEngageV3Env</code> và toàn bộ ca đánh giá Godot (<code>EXP-01</code>, <code>EXP-02</code>)</p>
  <div class="row rv" style="gap:44px;align-items:flex-start">
    <div class="w45">
      <div class="lens-chips">
        <span class="lens-chip teal">obs 4.096×59 float32</span>
        <span class="lens-chip">944,0 KB · 0 NaN</span>
        <span class="lens-chip">act 4.096×4 (64 KB)</span>
        <span class="lens-chip">66 ca đánh giá Godot · 19,6 KB · 7 null</span>
      </div>
      <ul class="lens-list">
        <li><strong>Độ phủ vector trạng thái 59 chiều:</strong> nhóm vật cản chiếm <strong>49,8%</strong>, con người <strong>35,9%</strong>, nhiệm vụ <strong>20,3%</strong> phần tử khác 0; nhóm giọng nói và robot bằng 0% do rollout ngẫu nhiên chưa kích hoạt hội thoại.</li>
        <li class="amber"><strong>Phân phối điểm ca và va chạm:</strong> trên 59 ca hợp lệ, <code>score</code> lệch trái (TB −0,95, Med 3,00, skew −2,26), còn <code>collisions</code> lệch phải mạnh (skew +5,86) vì một số ít ca bị kẹt góc.</li>
        <li><strong>Quan hệ với hàm thưởng:</strong> <code>helped</code> (MI 0,807), <code>return</code> (0,793) và <code>stagnation</code> (0,596) liên hệ chặt nhất với <code>score</code>; va chạm đơn lẻ chỉ đạt MI 0,142.</li>
      </ul>
      <button type="button" class="lens-btn" data-full-3lens="rl">{ZOOM_ICON}Xem chi tiết phân tích RL (4 biểu đồ)</button>
    </div>
    <div class="w55">
      <figure class="lens-plate">
        <img src="{rl_img}" alt="Mức độ ảnh hưởng của các biến ca trực lên Score tổng hợp">
        <figcaption>Mức độ ảnh hưởng (Mutual Information) của các biến ca trực lên Score tổng hợp.</figcaption>
      </figure>
    </div>
  </div>
</section>
"""

    s_vis = f"""
<section class="slide" data-sec="vision" data-3lens-slide="vision">
  <h2 class="rv">Dữ liệu Vision (YOLO26): 3 góc nhìn</h2>
  <p class="lens-sub rv">Kiểm toán tập <code>bushle v4</code>, dữ liệu mô phỏng/ảnh thật và lưới 683 ảnh trên 11 người thật</p>
  <div class="row rv" style="gap:44px;align-items:flex-start">
    <div class="w45">
      <div class="lens-chips">
        <span class="lens-chip">Godot v6: 10.800 · 17 lớp</span>
        <span class="lens-chip">Hale485: 623 ảnh gốc</span>
        <span class="lens-chip teal">bushle v4: 3.563 ảnh · P/D = 1,44×</span>
        <span class="lens-chip amber">550 ảnh rỗng · 102 ảnh dọc</span>
      </div>
      <ul class="lens-list">
        <li><strong>Cấu trúc tập thật:</strong> <code>bushle v4</code> chia 2.363 / 500 / 700, gồm 2.962 box bệnh nhân, 2.061 box bác sĩ và 550 ảnh nền âm tính để hạn chế báo giả.</li>
        <li><strong>Độ ổn định theo từng người (11 người):</strong> <code>v6</code> dao động mạnh (TB 62,2%, Med 73,3%), <code>M2</code> nâng lên (88,8%, 100%), còn <strong>T2b ổn định sát trần (TB 97,9%, Med 100%)</strong>.</li>
        <li class="amber"><strong>Ảnh hưởng của khoảng cách và góc nhìn:</strong> cự ly tương quan nghịch vừa với tỉ lệ phát hiện (<code>ρ = −0,53</code>, MI 0,014), mạnh hơn <code>|angle|</code> (<code>ρ = −0,27</code>, MI 0,000); T2b giữ <strong>95,4% ở 6 m</strong>.</li>
      </ul>
      <button type="button" class="lens-btn" data-full-3lens="vision">{ZOOM_ICON}Xem chi tiết phân tích Vision (4 biểu đồ)</button>
    </div>
    <div class="w55">
      <figure class="lens-plate">
        <img src="{vis_img}" alt="Tỉ lệ phát hiện theo khoảng cách của 3 mô hình v6, M2, T2b">
        <figcaption>Tỉ lệ phát hiện theo khoảng cách của 3 mô hình (v6, M2, T2b) trên lưới 683 ảnh / 11 người thật.</figcaption>
      </figure>
    </div>
  </div>
</section>
"""

    s_voice = f"""
<section class="slide" data-sec="voice" data-3lens-slide="voice">
  <h2 class="rv">Dữ liệu Giọng nói (ASR &amp; NLU): 3 góc nhìn</h2>
  <p class="lens-sub rv">Thống kê trên gói âm thanh Gold tách người nói và bảng phiên âm ASR dùng huấn luyện PhoBERT</p>
  <div class="row rv" style="gap:34px;align-items:stretch">
    <div class="col">
      <div class="lens-card">
        <h3>ASR · Gold Speaker-Disjoint</h3>
        <div class="lens-chips">
          <span class="lens-chip teal">1.466×16 gốc (25 dẫn xuất)</span>
          <span class="lens-chip">23 người · 1,23h WAV 16 kHz</span>
          <span class="lens-chip">593,7 KB · 0 null</span>
        </div>
        <div class="lens-plot">
          <img src="{asr_img}" alt="Phân phối thời lượng clip WAV tập Gold ASR">
        </div>
        <p class="lens-take">Thời lượng hơi lệch phải (skew +0,85), tốc độ nói <strong>2,92 từ/s</strong> gần đối xứng (skew +0,23); MI giữa các đặc trưng âm học với kiểu nói tự nhiên/đọc đều rất thấp (≤ 0,025).</p>
        <button type="button" class="lens-btn" data-full-3lens="asr">{ZOOM_ICON}Xem chi tiết ASR (4 biểu đồ)</button>
      </div>
    </div>
    <div class="col">
      <div class="lens-card">
        <h3>NLU · Gold ASR v2 + Seed</h3>
        <div class="lens-chips">
          <span class="lens-chip teal">3.462×9 gốc · 802,1 KB · 0 null</span>
          <span class="lens-chip amber">seed.csv: 152×4 · 20 intent</span>
        </div>
        <div class="lens-plot">
          <img src="{nlu_img}" alt="Phân bố mất cân bằng 19 intent NLU trên clean_1m">
        </div>
        <p class="lens-take">Lệch lớp <strong>11,0×</strong> (254 so với 23) nên cần dùng class weights; ở mức nhiễu 10 dB, WER lệch phải mạnh (skew +3,11, Med 0%), còn <strong>độ dài ký tự GT</strong> mang thông tin phân biệt intent cao nhất (MI = <strong>1,561</strong>).</p>
        <button type="button" class="lens-btn" data-full-3lens="nlu">{ZOOM_ICON}Xem chi tiết NLU (4 biểu đồ)</button>
      </div>
    </div>
  </div>
</section>
"""
    return s_rl, s_vis, s_voice


def build_script(full_b64: dict[str, str]) -> str:
    caps = {
        "rl": "RL (PPO Engage V3) — Đầy đủ 3 góc nhìn: Topology, Phân phối Score/Step Reward, Spearman & MI",
        "vision": "Vision (YOLO26 Detection) — Đầy đủ 3 góc nhìn: bushle v4, Boxplot 11 người thật, Heatmap khoảng cách & góc nhìn",
        "asr": "ASR (Gold Speaker-Disjoint Corpus) — Đầy đủ 3 góc nhìn: Thời lượng, Tốc độ nói, Spearman & MI",
        "nlu": "NLU (Gold ASR v2 Transcripts + Seed) — Đầy đủ 3 góc nhìn: Mất cân bằng 19 intent, Độ dài câu, Spearman & MI",
    }
    data_json = json.dumps({"imgs": full_b64, "caps": caps}, ensure_ascii=False)
    return f"""
<script data-3lens-script>
(() => {{
  const LENS = {data_json};
  const lb = document.getElementById('lb');
  const lbImg = lb?.querySelector('img');
  const lbCap = lb?.querySelector('p');
  document.querySelectorAll('[data-full-3lens]').forEach(btn => {{
    btn.addEventListener('click', e => {{
      e.stopPropagation();
      const k = btn.getAttribute('data-full-3lens');
      if (!lb || !lbImg || !LENS.imgs[k]) return;
      lbImg.src = LENS.imgs[k];
      lbImg.alt = LENS.caps[k] || k;
      if (lbCap) lbCap.textContent = LENS.caps[k] || '';
      lb.classList.add('on');
    }});
  }});
}})();
</script>
"""


def insert_before_section_with_heading(html: str, heading: str, snippet: str) -> str:
    pos = html.find(heading)
    if pos < 0:
        raise RuntimeError(f"Could not find slide heading: {heading}")
    sec_start = html.rfind("<section", 0, pos)
    if sec_start < 0:
        raise RuntimeError(f"Could not find <section> before heading: {heading}")
    return html[:sec_start] + snippet + html[sec_start:]


def main() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    print("Generating 4 single-focus slide charts...")
    rl_img = make_rl_chart(summary)
    vis_img = make_vision_chart(summary)
    asr_img = make_asr_chart(summary)
    nlu_img = make_nlu_chart(summary)

    print("Encoding 4 full 2x2 3-Lens charts for Q&A lightbox...")
    full_b64 = {k: file_to_b64_webp(p, max_w=1850, quality=86) for k, p in FULL_FIGS.items()}

    html = SLIDE_REPO.read_text(encoding="utf-8")

    # Strip any previous injected blocks for idempotency
    html = re.sub(r'\n?<style data-3lens-style>.*?</style>\n?', '\n', html, flags=re.S)
    html = re.sub(r'\n?<section class="slide"[^>]*data-3lens-slide="[^"]*"[^>]*>.*?</section>\n?', '\n', html, flags=re.S)
    html = re.sub(r'\n?<script data-3lens-script>.*?</script>\n?', '\n', html, flags=re.S)

    # Inject CSS before </head>
    if "</head>" not in html:
        raise RuntimeError("Missing </head>")
    html = html.replace("</head>", EXTRA_CSS + "\n</head>", 1)

    # Remove mouse-click slide advance (idempotent: handles original and .lens-btn variants)
    html = re.sub(
        r"\s*addEventListener\('click',\s*e\s*=>\s*\{\s*if\s*\(e\.target\.closest\([^)]*\)\)\s*return;\s*go\(e\.clientX\s*>\s*innerWidth\*0\.3\s*\?\s*i\+1\s*:\s*i-1\);\s*\}\);\s*",
        "\n  ",
        html,
    )

    # Build and insert the 3 new slides at their exact field positions
    s_rl, s_vis, s_voice = build_slides(rl_img, vis_img, asr_img, nlu_img)
    html = insert_before_section_with_heading(html, "Thả policy vào bệnh viện chưa từng thấy", s_rl)
    html = insert_before_section_with_heading(html, "Sim2Real: ba detector cho ba trường hợp", s_vis)
    html = insert_before_section_with_heading(html, "Kết quả giọng nói: Gipformer-1.5 INT8 + PhoBERT v3.1", s_voice)

    # Inject Q&A lightbox script before </body>
    if "</body>" not in html:
        raise RuntimeError("Missing </body>")
    html = html.replace("</body>", build_script(full_b64) + "\n</body>", 1)

    SLIDE_REPO.write_text(html, encoding="utf-8")
    shutil.copy2(SLIDE_REPO, SLIDE_DL)

    # Audit result
    slides = re.findall(r'<section\b[^>]*>.*?</section>', html, flags=re.S)
    print(f"Updated slide count: {len(slides)}")
    print(f"Repo copy size:      {SLIDE_REPO.stat().st_size:,} bytes ({SLIDE_REPO.stat().st_size/1024/1024:.2f} MB)")
    print(f"Downloads copy size: {SLIDE_DL.stat().st_size:,} bytes ({SLIDE_DL.stat().st_size/1024/1024:.2f} MB)")
    print(f"Byte-identical:      {SLIDE_REPO.read_bytes() == SLIDE_DL.read_bytes()}")
    for idx, s in enumerate(slides, 1):
        h = re.findall(r'<h[12][^>]*>(.*?)</h[12]>', s, flags=re.S)
        t = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', h[0])).strip()[:75] if h else "(no heading)"
        mark = " <-- NEW 3-LENS" if "data-3lens-slide" in s else ""
        print(f"  {idx:2d}. {t}{mark}")


if __name__ == "__main__":
    main()
