"""Generate `03_data_preparation_pipeline.ipynb` (CRISP-DM Phase III, Vietnamese).

Visualizes and documents all 5 non-destructive DSP signal processing steps (C2-C4),
the 376+179 deterministic manifest repairs (C5-C6.2), and the 20-clip Gemini relabel
benchmark cohort directly from `silver_master_manifest.csv` and Bronze vs. Silver audio.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

BASE = Path(__file__).resolve().parents[1]
NB_PATH = BASE / "03_data_preparation_pipeline.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def main() -> None:
    cells = []

    # ------------------------------------------------------------------ Cell 0: Header
    cells.append(md("""
# Giai đoạn III CRISP-DM: Tiền xử lý Âm thanh Tầng Silver & Kiểm chứng Phân phối Trước/Sau (C2–C6)
### Quy trình Xử lý Tín hiệu 5 Bước (`PyAV -> Collar VAD 0,22s -> Ambient Pad 0,20s -> Gain-Capped -23 dBFS -> Thermal Dither -65 dBFS`), Chuẩn hóa Tên Không Dấu & Vá Nhãn Xác định

- **Created**: 2026-12-01T09:30:00+07:00
- **Last Updated**: 2026-12-01T09:30:00+07:00
- **Author**: Nhóm Đồ án Robot Trợ lý Bệnh viện (Antigravity AI + Vương)
- **Objective**: Trực quan hóa và kiểm chứng định lượng hiệu quả của toàn bộ pipeline tiền xử lý dữ liệu âm thanh tầng Silver trên `1.466` tệp giọng thật + `7` tệp tổng hợp (từ `data/audio/bronze/` sang `data/audio/silver/`), đồng thời khóa bộ 20 mẫu kiểm thử gán nhãn tự động bằng Gemini.

---

## References & Consumed Artifacts

- **Kế hoạch Tổng thể CRISP-DM**: [`00_CRISP_DM_PLAN_AND_FALLBACK.md`](00_CRISP_DM_PLAN_AND_FALLBACK.md)
- **Kế hoạch Làm sạch 7 Tầng**: [`03_DATA_CLEANING_PLAN.md`](03_DATA_CLEANING_PLAN.md)
- **Báo cáo Giai đoạn III**: [`03_DATA_PREPARATION.md`](03_DATA_PREPARATION.md)
- **Mã nguồn Xây dựng Tầng Silver**: [`src/data/stt/build_silver_dataset.py`](../../../src/data/stt/build_silver_dataset.py)
- **Manifest Hợp nhất Tầng Silver**: [`silver_master_manifest.csv`](../../../data/audio/silver/manifests/silver_master_manifest.csv)
- **Bộ 20 Mẫu Kiểm thử Gemini**: [`gemini_relabel_benchmark_20.csv`](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)
- **Thống kê Tiền xử lý**: [`cache/silver_cleaning_summary_stats.json`](cache/silver_cleaning_summary_stats.json)
"""))

    # ------------------------------------------------------------------ Setup cell
    cells.append(code("""
import json
from pathlib import Path

import av
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
from scipy import stats

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

NB_DIR = Path.cwd()
if not (NB_DIR / "cache").exists():
    NB_DIR = Path("docs/progress/audio_data_mining").resolve()
REPO = NB_DIR.parents[2]
FIG_DIR = NB_DIR / "figures" / "03_data_preparation"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPO / "data/audio/silver/manifests/silver_master_manifest.csv")
df_syn = pd.read_csv(REPO / "data/audio/silver/manifests/silver_synthetic_manifest.csv")
df_gem = pd.read_csv(REPO / "data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv")
stats_summary = json.loads((NB_DIR / "cache/silver_cleaning_summary_stats.json").read_text(encoding="utf-8"))

print(f"Silver real_voice      : {len(df):,} clips across {df['speaker_slug'].nunique()} ASCII speaker folders ({df['physical_speaker_id'].nunique()} physical speakers)")
print(f"Silver synthetic_voice : {len(df_syn)} clone clips (Train-augment only)")
print(f"Missing script_ref     : {int(df['script_reference'].isna().sum())} | Non-ASCII audio_path: {sum(not str(p).isascii() for p in df['audio_path'])}")
print(f"DSP triggers           : {stats_summary['dsp_counts']}")
print(f"Auto-triage breakdown  : {stats_summary['triage_counts']}")
"""))

    cells.append(md("""
### Diễn giải Khởi tạo & Chuẩn hóa Định danh

- **Hoàn tất phủ sóng 100% tập giọng thật (`1.466 / 1.466` clip):** Không còn tệp bị bỏ sót từ `B7` (`80`), `B8` (`79`), `M50` (`10`) và `F50` (`10`). Toàn bộ `1.466` đường dẫn WAV tầng Silver đã chuyển sang dạng **ASCII không dấu tường minh** (`Collector_Gender_TrueAge[_Batch]__<PromptCode>_<r|n>.wav`), loại bỏ triệt để rủi ro mã hóa Unicode NFD/NFC khi huấn luyện đa nền tảng.
- **Tách riêng 2 lớp danh tính và nguồn tổng hợp:** `PU_F20_A` và `PU_F20_B` được đặt thành `Phuong_Uyen_Nu_20_LoA` / `LoB` nhưng chia sẻ chung `physical_speaker_id = Phuong_Uyen_Nu_20`, bảo đảm bước chia tập Gold không bao giờ tách hai lô này sang hai phía Train/Test.
"""))

    # ------------------------------------------------------------------ Fig 01: Duration, Silence & Boundary Cuts
    cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))

# Panel A: Duration before vs after + Skewness
ax = axes[0]
sns.histplot(df["raw_duration_s"], bins=35, kde=True, stat="density", color="#c44e52", alpha=0.35, label="Trước DSP (Bronze)", ax=ax)
sns.histplot(df["post_duration_s"], bins=35, kde=True, stat="density", color="#2f7ed8", alpha=0.40, label="Sau DSP (Silver)", ax=ax)
ax.set_title("A. Phân phối Thời lượng Trước vs. Sau DSP", fontweight="bold")
ax.set_xlabel("Thời lượng (giây)")
ax.set_ylabel("Mật độ")
b_sk = stats_summary["before_after_metrics"]["duration_s"]["before"]["skewness"]
a_sk = stats_summary["before_after_metrics"]["duration_s"]["after"]["skewness"]
b_m = stats_summary["before_after_metrics"]["duration_s"]["before"]["mean"]
a_m = stats_summary["before_after_metrics"]["duration_s"]["after"]["mean"]
ax.text(0.97, 0.72, f"Trước: mean={b_m:.2f}s, Skew={b_sk:+.2f}\\nSau: mean={a_m:.2f}s, Skew={a_sk:+.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
ax.legend(loc="upper right")

# Panel B: Silence Ratio Before vs After
ax = axes[1]
sns.kdeplot(df["raw_silence_ratio"], fill=True, color="#c44e52", alpha=0.35, label="Trước DSP", ax=ax)
sns.kdeplot(df["post_silence_ratio"], fill=True, color="#2f7ed8", alpha=0.40, label="Sau Collar VAD 0,22s", ax=ax)
ax.set_title("B. Tỷ lệ Khoảng lặng Biên (Collar VAD 0,22s)", fontweight="bold")
ax.set_xlabel("silence_ratio (0 = toàn tiếng, 1 = toàn im lặng)")
b_sr = stats_summary["before_after_metrics"]["silence_ratio"]["before"]["mean"]
a_sr = stats_summary["before_after_metrics"]["silence_ratio"]["after"]["mean"]
ax.text(0.97, 0.72, f"Trung bình trước: {b_sr:.1%}\\nTrung bình sau  : {a_sr:.1%}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
ax.legend()

# Panel C: Edge Cuts < 0.10 s Eliminated by 0.20s Ambient Pad
ax = axes[2]
cats = ["Cắt sát đầu (<0,1s)", "Cắt sát cuối (<0,1s)", "Im lặng đầu >0,4s", "Im lặng cuối >0,4s"]
before_cnt = [
    int((df["raw_lead_silence_s"] < 0.10).sum()),
    int((df["raw_trail_silence_s"] < 0.10).sum()),
    int((df["raw_lead_silence_s"] > 0.40).sum()),
    int((df["raw_trail_silence_s"] > 0.40).sum()),
]
after_cnt = [
    int((df["post_lead_silence_s"] < 0.10).sum()),
    int((df["post_trail_silence_s"] < 0.10).sum()),
    int((df["post_lead_silence_s"] > 0.40).sum()),
    int((df["post_trail_silence_s"] > 0.40).sum()),
]
x = np.arange(len(cats))
w = 0.36
ax.bar(x - w / 2, before_cnt, width=w, color="#c44e52", label="Trước DSP")
ax.bar(x + w / 2, after_cnt, width=w, color="#2f7ed8", label="Sau DSP")
for xi, bv, av_ in zip(x, before_cnt, after_cnt):
    ax.text(xi - w / 2, bv + 15, str(bv), ha="center", va="bottom", fontsize=8)
    ax.text(xi + w / 2, av_ + 15, str(av_), ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(cats, rotation=18, ha="right", fontsize=9)
ax.set_ylabel("Số bản ghi")
ax.set_title("C. Khắc phục Biên Cắt Sát & Khoảng lặng Thừa", fontweight="bold")
ax.legend()

fig.tight_layout()
fig.savefig(FIG_DIR / "fig01_duration_and_silence_before_after.png", dpi=160)
plt.show()
"""))

    cells.append(md("""
### Phân tích Bước 2–3 (Collar VAD `0,22 s` & Ambient Edge Padding `0,20 s`)

- **Cắt khoảng lặng dư thừa (`> 0,40 s`) có đệm bảo vệ `0,22 s`:** Thực hiện cắt đầu trên **`1.002` clip** và cắt cuối trên **`1.011` clip**, giảm tỷ lệ im lặng trung bình từ **`39,5%` xuống `19,2%`** và kéo `median` im lặng đầu/cuối về đúng vùng **`0,22–0,23 s`** mà vẫn bảo toàn nguyên vẹn phụ âm đầu/thanh điệu cuối.
- **Đệm nhiễu phòng tự nhiên `0,20 s` cho ca cắt sát biên (`< 0,10 s`):** Cứu vùng chuyển tiếp STFT cho **`210` ca cắt sát đầu** và **`182` ca cắt sát cuối** bằng mẫu nhiễu `p05–p20` overlap-add kết hợp crossfade `10 ms` (kéo `min(post_trail_silence_s)` từ `0,00 s` lên `0,10 s` không chèn số `0` cứng).
"""))

    # ------------------------------------------------------------------ Fig 02: Loudness, Peak & AGC Noise Floor
    cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

# Panel A: Speech RMS Distribution Before vs After
ax = axes[0]
sns.histplot(df["raw_speech_rms_dbfs"], bins=35, kde=True, stat="density", color="#c44e52", alpha=0.35, label="Trước DSP", ax=ax)
sns.histplot(df["post_speech_rms_dbfs"], bins=35, kde=True, stat="density", color="#2ca02c", alpha=0.45, label="Sau DSP (-23 dBFS có trần)", ax=ax)
ax.axvline(-23.0, color="#1a5e1a", linestyle="--", linewidth=1.3, label="Đích -23,0 dBFS")
ax.set_title("A. Co hẹp Độ phân tán Âm lượng (`speech_rms_dbfs`)", fontweight="bold")
ax.set_xlabel("Speech RMS (dBFS)")
ax.set_ylabel("Mật độ")
b_rms = stats_summary["before_after_metrics"]["speech_rms_dbfs"]["before"]
a_rms = stats_summary["before_after_metrics"]["speech_rms_dbfs"]["after"]
ax.text(0.03, 0.72,
        f"Trước: std={b_rms['std']:.2f} dB, Skew={b_rms['skewness']:+.2f}\\nSau  : std={a_rms['std']:.2f} dB, Skew={a_rms['skewness']:+.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
ax.legend(loc="upper left", fontsize=8.5)

# Panel B: Per-Speaker Median RMS Before vs After (highlights gain cap on noisy LH_A3 & quiet LH_B boost)
ax = axes[1]
spk_med = df.groupby("speaker_slug")[["raw_speech_rms_dbfs", "post_speech_rms_dbfs"]].median().sort_values("raw_speech_rms_dbfs")
y_pos = np.arange(len(spk_med))
ax.hlines(y_pos, spk_med["raw_speech_rms_dbfs"], spk_med["post_speech_rms_dbfs"], color="#888888", linewidth=1.5)
ax.scatter(spk_med["raw_speech_rms_dbfs"], y_pos, color="#c44e52", s=35, label="Trước DSP", zorder=3)
ax.scatter(spk_med["post_speech_rms_dbfs"], y_pos, color="#2ca02c", s=35, label="Sau DSP", zorder=3)
ax.axvline(-23.0, color="#1a5e1a", linestyle="--", linewidth=1.0)
ax.set_yticks(y_pos)
ax.set_yticklabels(spk_med.index, fontsize=7.5)
ax.set_xlabel("Trung vị Speech RMS (dBFS)")
ax.set_title("B. Dịch chuyển Trung vị Âm lượng theo 24 Người nói", fontweight="bold")
ax.legend(loc="lower right", fontsize=8)

# Panel C: Peak Ceiling & AGC Zero-Floor Conditioning
ax = axes[2]
sns.kdeplot(df["raw_noise_floor_p10_dbfs"], color="#c44e52", linestyle="--", label="Nền p10 trước DSP", ax=ax)
sns.kdeplot(df["post_noise_floor_p10_dbfs"], color="#2f7ed8", linewidth=2.0, label="Nền p10 sau DSP (dither -65 dBFS)", ax=ax)
ax.axvline(-85.0, color="gray", linestyle=":", label="Ngưỡng AGC (-85 dBFS)")
ax.axvline(-65.0, color="#2f7ed8", linestyle=":", label="Mức dither (-65 dBFS)")
ax.set_xlim(-125, -10)
ax.set_xlabel("Mức nền p10 (dBFS)")
ax.set_title("C. Khử Khoảng lặng -120 dBFS AGC & Trần Peak -1 dBFS", fontweight="bold")
ax.text(0.04, 0.72,
        f"File dither AGC (-65 dBFS): {stats_summary['dsp_counts']['agc_dither_applied']}\\n"
        f"File trần gain (+20 dB SNR<35): {stats_summary['dsp_counts']['gain_capped_20db']}\\n"
        f"Max post peak_dbfs: {df['post_peak_dbfs'].max():.2f} dBFS\\n"
        f"Post clip_ratio > 0: {int((df['post_clip_ratio'] > 0).sum())}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
ax.legend(loc="upper left", fontsize=8)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig02_loudness_rms_and_peak_before_after.png", dpi=160)
plt.show()
"""))

    cells.append(md("""
### Phân tích Bước 4–5 (`Gain-Capped -23 dBFS Normalization` & `-65 dBFS Thermal Dither`)

- **Co hẹp biên độ giọng nói giữa 24 người nói:** Độ lệch chuẩn âm lượng (`speech_rms_dbfs`) giảm **`10×`** từ **`8,07 dB` xuống `0,81 dB`** (`median = -23,00 dBFS`, `IQR = 0,04 dB`, `max post peak = -1,00 dBFS`, `0` mẫu bị clipping bão hòa sau DSP).
- **Trần bảo vệ `+20 dB` cho nhóm ồn (`SNR < 35 dB`):** Áp dụng khóa trần trên **`19` clip ồn yếu tiếng**, giúp không kéo tiếng tạp âm hành lang lên ngang tiếng nói.
- **Triệt tiêu đáy `0.0` tuyệt đối của AGC:** **`102` bản ghi** có nền `< -85 dBFS` (chủ yếu ở `Le_Ha_Nam_18_A2`) được bổ sung nền nhiệt `-65 dBFS` gần như vô thanh, kéo `min(noise_floor_p10)` từ `-100,0 dBFS` lên `-85,8 dBFS` (`Skewness` từ `-0,315` về `-0,066`) để Log-Mel Spectrogram tự nhiên như micro thu thực tế.
"""))

    # ------------------------------------------------------------------ Fig 03: Waveform & Log-Mel 5-Step Showcase
    cells.append(code("""
def load_raw_16k(raw_rel: str) -> np.ndarray:
    chunks = []
    with av.open(str(REPO / raw_rel)) as c:
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for pkt in c.demux(st):
            try:
                for fr in pkt.decode():
                    for rf in rs.resample(fr):
                        chunks.append(rf.to_ndarray().reshape(-1))
            except Exception:
                pass
        for rf in rs.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) / 32768.0

cases = [
    ("1. Thu nhỏ tiếng -> Đích -23 dBFS", df.sort_values("raw_speech_rms_dbfs").iloc[0]),
    ("2. Cắt sát cuối -> Đệm p10 0,20s", df[df["dsp_padded_end"] == 1].sort_values("raw_trail_silence_s").iloc[0]),
    ("3. AGC nền -120 dBFS -> Dither -65 dBFS", df[df["dsp_agc_dither_applied"] == 1].iloc[0]),
    ("4. Ồn hành lang <35 dB -> Khóa trần Gain", df[(df["legacy_speaker_id"] == "LH_A3") & (df["raw_snr_db"] < 30)].iloc[0]),
]

fig, axes = plt.subplots(len(cases), 2, figsize=(15, 11.5))
for r_idx, (title, row) in enumerate(cases):
    y_before = load_raw_16k(row["raw_path"])
    y_after, _ = sf.read(str(REPO / row["audio_path"]), dtype="float32")
    for c_idx, (sig, label) in enumerate([(y_before, "Trước DSP (Bronze)"), (y_after, "Sau DSP (Silver)")]):
        ax = axes[r_idx, c_idx]
        mel = librosa.feature.melspectrogram(y=sig, sr=16000, n_fft=400, hop_length=160, n_mels=80, fmax=8000)
        mel_db = librosa.power_to_db(mel + 1e-10, ref=1.0)
        img = librosa.display.specshow(mel_db, sr=16000, hop_length=160, x_axis="time", y_axis="mel", fmax=8000, vmin=-90, vmax=0, cmap="magma", ax=ax)
        ax.set_title(f"{title} — {label}\\n[{row['sample_id']}]", fontsize=9.5, fontweight="bold")
        if r_idx < len(cases) - 1:
            ax.set_xlabel("")
        if c_idx == 1:
            ax.set_ylabel("")
fig.colorbar(img, ax=axes, orientation="vertical", fraction=0.015, pad=0.02, label="Năng lượng Log-Mel (dB)")
fig.suptitle("So sánh Phổ Log-Mel 80 Kênh Trước vs. Sau 5 Bước DSP trên 4 Ca Bệnh lý Điển hình", fontsize=12, fontweight="bold", y=1.01)
fig.savefig(FIG_DIR / "fig03_waveform_and_logmel_5step_showcase.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
### Quan sát Trực quan trên Phổ Log-Mel 80 Kênh (Hình 3)

- **Ca 1 (Thu nhỏ tiếng):** Các formant giọng nói từ mờ nhạt được nâng lên dải năng lượng rõ nét đồng đều với các loa chuẩn.
- **Ca 2 (Cắt sát cuối):** Đoạn cuối không còn cụt đột ngột sát mép `t = T`, nhờ lớp đệm `0,20 s` mang phổ nền tự nhiên của chính phòng thu.
- **Ca 3 (AGC nền `-120 dBFS`):** Phần khoảng lặng đen kịt hoàn toàn (`-90 dB` đáy cứng) nay có hạt nhiễu nhiệt `-65 dBFS` đồng đều cùng biên cắt gọn còn `0,22 s` ở hai đầu.
- **Ca 4 (Ồn hành lang `LH_A3`):** Vẫn giữ nguyên đặc trưng âm học thực tế của hành lang bệnh viện (không bị méo giọng bởi spectral denoising), sẵn sàng cho fine-tuning chống nhiễu.
"""))

    # ------------------------------------------------------------------ Fig 04: Deterministic Label Repair, Post-DSP ASR & Gemini 20 Cohort
    cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

# Panel A: Deterministic Label Repair & Batch Ingestion Impact
ax = axes[0]
repair_cats = [
    ("Trẻ em sai A->K", int((df["legacy_speaker_id"].isin(["PU_M10", "PU_F10"]) & (df["prompt_group"] == "K")).sum())),
    ("Tuổi 30 T* (gồm Mơ Nướng)", int(df["manifest_label_issue"].isin(["blank_script_T", "unmapped_mo_nuong"]).sum())),
    ("B3 thiếu C01..10", int((df["manifest_label_issue"] == "blank_script_B3_C").sum())),
    ("Lô mới B7/B8/M50/F50", int((df["old_split_bucket"] == "missing").sum())),
    ("Dịch nhãn B8_09->B08 / T08", int((df["repair_flag"] != "").sum())),
]
labels = [c[0] for c in repair_cats]
vals = [c[1] for c in repair_cats]
sns.barplot(x=vals, y=labels, hue=labels, palette="viridis", legend=False, ax=ax)
for yi, v in enumerate(vals):
    ax.text(v + 5, yi, f"{v}", va="center", fontsize=9, fontweight="bold")
ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel("Số bản ghi đã vá / nạp mới")
ax.set_title("A. Kết quả Vá Nhãn & Nạp Lô Mới (0 dòng trống)", fontweight="bold")

# Panel B: Post-DSP Word Similarity vs True Script by Mode (_r vs _n)
ax = axes[1]
sns.histplot(data=df, x="word_sim_vs_script", hue="recording_mode", bins=25, element="step", stat="density", common_norm=False, palette={"r": "#2f7ed8", "n": "#dd8452"}, ax=ax)
ax.axvline(0.85, color="crimson", linestyle="--", linewidth=1.3, label="Ngưỡng nghi ngờ (0,85)")
ax.set_title("B. Độ giống Từ Sau DSP (`PhoASR` vs. Kịch bản)", fontweight="bold")
ax.set_xlabel("word_sim_vs_script")
triage_txt = "\\n".join([f"{k}: {v}" for k, v in stats_summary["triage_counts"].items()])
ax.text(0.03, 0.72, f"Phân tầng Auto-Triage:\\n{triage_txt}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
ax.legend(fontsize=8.5)

# Panel C: 20-Clip Gemini Benchmark Cohort Breakdown
ax = axes[2]
gem_cnt = df_gem["benchmark_category"].value_counts()
sns.barplot(x=gem_cnt.values, y=gem_cnt.index, hue=gem_cnt.index, palette="rocket", legend=False, ax=ax)
for yi, v in enumerate(gem_cnt.values):
    ax.text(v + 0.08, yi, str(v), va="center", fontsize=8.5, fontweight="bold")
ax.set_xlim(0, max(gem_cnt.values) + 0.8)
ax.set_xlabel("Số mẫu trong bộ test Gemini (tổng = 20)")
ax.set_title("C. Bộ 20 Mẫu Lỗi Nặng Thử nghiệm Gemini", fontweight="bold")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig04_label_repair_and_post_dsp_asr_impact.png", dpi=160)
plt.show()
"""))

    cells.append(md("""
### Q&A

- **Vì sao áp dụng đủ 5 bước DSP (thay vì chỉ convert 16 kHz thô) ngay ở tầng Silver?**
  Vì dữ liệu thu thực tế mang 5 khuyết tật đồng thời (sai container/gói ADTS, `36,2%` khoảng lặng chết, `~18%` biên cắt đột ngột `< 0,1 s`, chênh âm lượng `43,5 dB` và nền `-120 dBFS` do AGC). Xử lý 1 lần bằng quy trình bất biến và tái lập được giúp mọi thí nghiệm ASR / Gemini relabeling tiếp theo đọc cùng một đầu vào sạch mà không làm lệch phân phối khi nạp vào DataLoader.
- **Silver đã sẵn sàng đẩy thẳng vào Gold (`train/val/test`) chưa?**
  **Chưa.** Phần **tín hiệu âm thanh** và **kịch bản tham chiếu tĩnh** (`100%` đủ `1.466` dòng) đã sạch, nhưng cột `transcript_final` và `human_verified` vẫn đang ở trạng thái chờ (`0`), do còn nhóm lệch tự nhiên (`_n`), câu ồn (`LH_A3`), câu đọc nhầm và cắt biên cần bước thẩm định nhãn tiếp theo (thử nghiệm benchmark 20 mẫu bằng Gemini Hydrogen/Neon/Carbon hoặc rà soát thủ công).

### Data Analysis Key Findings

- **Hợp nhất `1.466` clip thật + `7` clip tổng hợp với tên ASCII không dấu hoàn toàn:** Chuyển đổi thành công `100%` lô tồn đọng (`B7`: `80`, `B8`: `79`, `M50`: `10`, `F50`: `10`), gom các manifest phân mảnh về [silver_master_manifest.csv](../../../data/audio/silver/manifests/silver_master_manifest.csv) và đạt `0` lỗi khi chạy [validate_dataset.py](../../../src/data/stt/validate_dataset.py).
- **Hiệu quả đo lường của 5 bước DSP:** Co hẹp độ lệch chuẩn âm lượng `speech_rms_dbfs`, chặn hoàn toàn bão hòa `peak_dbfs <= -1,00 dBFS` (`0` mẫu clipping), bơm nền `-65 dBFS` cho các ca AGC nền `-120 dBFS`, và giảm mạnh tỷ lệ cắt biên `< 0,10 s` nhờ đệm `0,20 s` nhiễu phòng tự nhiên.
- **Chuẩn bị sẵn bộ kiểm thử 20 mẫu khó ([gemini_relabel_benchmark_20.csv](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv)):** Bao phủ đầy đủ các ca diễn đạt `_n`, nhiễu hành lang `LH_A3`, cắt sát đầu/cuối, đọc lệch `B8_09 -> B08`, đảo mệnh đề `T08_n`, trẻ em `K`, người cao tuổi giọng Bắc `F50`/`M50` và câu chứa chữ số.

### Insights or Next Steps

- **Bước tiếp theo cho nhãn tầng Silver:** Chạy đối chiếu mô hình Gemini Hydrogen làm baseline trên 20 mẫu tại [gemini_relabel_benchmark_20.csv](../../../data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv) rồi so sánh với Neon và Carbon; nếu đạt độ tin cậy cao thì nhân rộng gán nhãn cho nhóm `needs_relabel`, sau đó con người chỉ rà soát mẫu biên/khó trước khi nâng cấp sang [data/audio/gold/](../../../data/audio/gold/README.md).
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, str(NB_PATH))
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
