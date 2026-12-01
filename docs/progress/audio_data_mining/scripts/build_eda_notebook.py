"""Generate `02_data_understanding_eda.ipynb` (CRISP-DM Phase II, Vietnamese).

Reads the verified 1,553-file audit outputs (`cache/collection_phase_audit_1553.csv`
and `cache/collection_phase_summary_stats.json`) so every code cell and paired
Vietnamese Markdown interpretation cell stays 100% grounded in measured data.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

BASE = Path(__file__).resolve().parents[1]
NB_PATH = BASE / "02_data_understanding_eda.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def main() -> None:
    cells = []

    # ------------------------------------------------------------------ Cell 0: Header
    cells.append(md("""
# Giai đoạn II CRISP-DM: Thấu hiểu Dữ liệu Âm thanh & Phân tích Phân phối (EDA)
### Khảo sát toàn diện 1.553 bản ghi thô trên nhánh `feat/data` — Định dạng, Nhân khẩu học, Phân phối Độ lệch (Skewness) & Sai lệch Nhãn–Âm thanh

- **Created**: 2026-12-01T07:55:00+07:00
- **Last Updated**: 2026-12-01T07:55:00+07:00
- **Author**: Nhóm Đồ án Robot Trợ lý Bệnh viện (Antigravity AI + Vương)
- **Objective**: Phân tích sâu đặc trưng vật lý, chất lượng tín hiệu âm học, độ lệch phân phối (Skewness, Kurtosis, Gini, ngoại lai) và sai lệch giữa âm thanh thu âm thực tế với nhãn văn bản trên toàn bộ 1.553 file thô nhánh `feat/data`, phục vụ trực tiếp cho Giai đoạn III (Tiền xử lý).

---

## References & Consumed Artifacts

- **Kế hoạch Tổng thể CRISP-DM**: [`00_CRISP_DM_PLAN_AND_FALLBACK.md`](00_CRISP_DM_PLAN_AND_FALLBACK.md)
- **Tài liệu Thấu hiểu Nghiệp vụ**: [`01_BUSINESS_UNDERSTANDING.md`](01_BUSINESS_UNDERSTANDING.md)
- **Script Kiểm toán Dữ liệu**: [`scripts/compute_collection_audit.py`](scripts/compute_collection_audit.py)
- **Dữ liệu Kiểm toán 1.553 File**: [`cache/collection_phase_audit_1553.csv`](cache/collection_phase_audit_1553.csv)
- **Dữ liệu Thô Gốc (Medallion Bronze)**: [`data/audio/bronze/real_voice/`](../../../data/audio/bronze/real_voice/)
- **Chuẩn Tiêu đề Notebook**: [`agents/rules/NOTEBOOK_HEADER_CONVENTION.md`](../../../agents/rules/NOTEBOOK_HEADER_CONVENTION.md)
"""))

    # ------------------------------------------------------------------ Setup
    cells.append(code("""
import json
import pathlib
import unicodedata
import warnings

import av
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# Cấu hình font tiếng Việt sắc nét trên Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
sns.set_theme(style="whitegrid", font="Segoe UI")

ROOT = pathlib.Path(".").resolve()
REPO_ROOT = ROOT.parents[2]
CACHE_CSV = ROOT / "cache" / "collection_phase_audit_1553.csv"
CACHE_JSON = ROOT / "cache" / "collection_phase_summary_stats.json"
FIG_DIR = ROOT / "figures" / "02_data_understanding"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CACHE_CSV)
summary = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
usable = df[df["pool_status"].isin(["usable_processed", "usable_unprocessed"])].copy()

print(f"Tổng số file kiểm toán : {len(df):,} ({df['duration_s'].sum()/3600:.3f} giờ)")
print(f"Tập hợp lệ (usable)    : {len(usable):,} ({usable['duration_s'].sum()/3600:.3f} giờ, {usable['speaker_id'].nunique()} người nói)")
print(f"Lỗi giải mã (decode)   : {int(df['decode_error'].sum())} | Khác đuôi .wav: {int(df['extension_mismatch'].sum())}")
print(f"Các cột dữ liệu ({len(df.columns)}): {list(df.columns[:18])} ...")
"""))

    cells.append(md("""
**Nhận xét Khởi tạo & Kiểm tra Schema:**
- Bảng kiểm toán [collection_phase_audit_1553.csv](cache/collection_phase_audit_1553.csv) bao phủ trọn vẹn **1.553 file âm thanh thô** (`1,856 giờ`) thuộc 26 thư mục thu thập gốc (sau `D-080` đã quy hoạch vào `data/audio/bronze/` và `data/audio/quarantine/`), không ghi nhận bất kỳ file nào bị hỏng hoàn toàn không giải mã được (`decode_error = 0`).
- Khi loại trừ `70` file rút quyền sử dụng (`F30_05`), `10` bản sao trùng nội dung (`Nu_C*` trùng MD5 với `B_C*_r`) và `7` file giọng tổng hợp (`Giọng clone`), nguồn giọng người thật hợp lệ (`usable`) còn lại **1.466 file (`1,733 giờ`, `24 người nói`)** để đưa vào phân tích phân phối bên dưới.
"""))

    # ------------------------------------------------------------------ Fig 01
    cells.append(code("""
# 1. Tổng quan số lượng, trạng thái xử lý, codec thật vs. đuôi file & tần số lấy mẫu
pool_labels = {
    "usable_processed": "Hợp lệ - Đã chuyển WAV",
    "usable_unprocessed": "Hợp lệ - Chưa chuyển WAV (B7,B8,M50,F50)",
    "withdrawn_subject": "Đã rút quyền (F30_05)",
    "duplicate_alias": "Trùng MD5 (Nu_C vs B_C_r)",
    "synthetic_clone": "Giọng tổng hợp (Clone)",
}
pool_counts = df["pool_status"].value_counts()
ct_codec = pd.crosstab(df["file_ext"], df["true_codec"])
sr_counts = df["src_sr"].astype(str).value_counts()

print("Phân bố trạng thái thu thập:")
for k, v in pool_counts.items():
    print(f"  - {pool_labels.get(k, k):42s}: {v:4d} ({v/len(df)*100:5.1f}%)")
print("\\nMa trận Đuôi file vs Codec thật:")
print(ct_codec)
print("\\nTần số lấy mẫu gốc (Hz):")
print(sr_counts)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# Panel A: Pool status
ax = axes[0]
y_lbls = [pool_labels.get(k, k) for k in pool_counts.index]
colors_a = ["#2a9d8f", "#e9c46a", "#e76f51", "#8d99ae", "#6c757d"]
bars = ax.barh(y_lbls[::-1], pool_counts.values[::-1], color=colors_a[:len(pool_counts)][::-1], edgecolor="#222")
for b in bars:
    w = b.get_width()
    ax.text(w + 18, b.get_y() + b.get_height()/2, f"{int(w)} ({w/len(df)*100:.1f}%)", va="center", fontsize=9.5)
ax.set_xlim(0, pool_counts.max() * 1.28)
ax.set_title("A. Phân loại 1.553 file thu thập thô", fontweight="bold")
ax.set_xlabel("Số lượng bản ghi")

# Panel B: Ext vs True Codec heatmap
ax = axes[1]
sns.heatmap(ct_codec, annot=True, fmt="d", cmap="YlOrRd", cbar=False, linewidths=0.8, ax=ax, annot_kws={"size": 11, "weight": "bold"})
ax.set_title("B. Đuôi file (Extension) vs. Codec thật", fontweight="bold")
ax.set_xlabel("Codec giải mã thực tế (PyAV)")
ax.set_ylabel("Đuôi file trên ổ đĩa")

# Panel C: Sample rate & packet anomalies
ax = axes[2]
sr_lbls = [f"{int(k)//1000} kHz" if k.isdigit() else k for k in sr_counts.index]
bars_c = ax.bar(sr_lbls, sr_counts.values, color=["#264653", "#2a9d8f", "#e9c46a", "#e76f51"], edgecolor="#222")
for b in bars_c:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h + 20, f"{int(h)}", ha="center", fontsize=10, fontweight="bold")
ax.set_ylim(0, sr_counts.max() * 1.15)
ax.set_title("C. Tần số lấy mẫu gốc & 70 file lỗi gói ADTS", fontweight="bold")
ax.set_xlabel("Tần số lấy mẫu (Sample Rate)")
ax.set_ylabel("Số lượng file")
ax.annotate("Hoàng Tuấn/Nam 20:\\n70/70 file có 1 gói ADTS cuối\\nbị cắt cụt (PyAV skip an toàn)",
            xy=(0, sr_counts.iloc[0]*0.72), xytext=(1.1, sr_counts.max()*0.68),
            fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#fff3cd", ec="#d39e00"))

fig.suptitle("Hình 1: Tổng quan Kho dữ liệu Thu thập — Phân nhóm, Codec giả danh `.wav` & Tần số Lấy mẫu", fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig01_collection_inventory_and_types.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 1 (Cơ cấu Dữ liệu & Sai lệch Định dạng):**
- **99,6% file `.wav` là container giả danh:** Trong `1.165` file mang đuôi `.wav`, chỉ có đúng **5 file** (đều là giọng clone `Giọng clone`) là `PCM 16-bit`, còn lại **1.000 file thực chất là WebM/Opus (`48 kHz`)** và **160 file là AAC (`48 kHz`)** do trình duyệt thu âm xuất trực tiếp với phần mở rộng `.wav`. Tổng cộng có **1.160 file** sai lệch đuôi file (`extension_mismatch`).
- **Chênh lệch tần số lấy mẫu:** `1.382` file (`89,0%`) thu ở `48 kHz`, chỉ `166` file (`10,7%`) ở `16 kHz` (chuẩn Whisper) và `5` file ở `24 / 44,1 kHz`. Nếu không giải mã bằng PyAV (`resampler 16 kHz mono s16`), các thư viện đọc `.wav` thuần như `scipy.io.wavfile` hay `soundfile` sẽ thất bại hàng loạt.
- **Lỗi gói tin ADTS cục bộ (`70` file):** Toàn bộ `70/70` file `.aac` trong `Hoàng Tuấn/Nam 20 tuổi/` đều có đúng **1 gói tin cuối bị cắt cụt** (`Input buffer exhausted before END element found`), đòi hỏi cơ chế giải mã chịu lỗi từng packet trong Giai đoạn III.
- **Khối lượng chờ chuẩn hóa:** Có **179 file hợp lệ** (`B7`: 80, `B8`: 79, `M50`: 10, `F50`: 10) hiện chưa có bản WAV 16 kHz trong `data/audio/silver/wav/real_voice/`.
"""))

    # ------------------------------------------------------------------ Fig 02
    cells.append(code("""
# 2. Phân phối thời lượng theo người nói (Gini), Nhóm tuổi x Giới tính & Vùng miền
spk_stats = (
    usable.groupby(["speaker_id", "declared_gender", "declared_age_group", "region"])
    .agg(n_files=("rel_path", "size"), minutes=("duration_s", lambda s: s.sum() / 60.0))
    .reset_index()
    .sort_values("minutes", ascending=True)
)
age_gender = (
    usable.groupby(["declared_age_group", "declared_gender"])["duration_s"].sum().div(60.0).unstack(fill_value=0)
)
region_min = usable.groupby("region")["duration_s"].sum().div(60.0).sort_values(ascending=False)

print(f"Hệ số bất bình đẳng thời lượng người nói (Gini): {summary['speaker_duration_gini']:.4f}")
print("\\nThời lượng (phút) theo Nhóm tuổi x Giới tính:")
print(age_gender.round(2))
print("\\nThời lượng (phút) theo Vùng miền:")
print(region_min.round(2))

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0, 0.9]})

# Panel A: Per-speaker minutes
ax = axes[0]
c_map = {"Nam": "#457b9d", "Nữ": "#e63946"}
bar_colors = [c_map.get(g, "#6c757d") for g in spk_stats["declared_gender"]]
bars = ax.barh(spk_stats["speaker_id"], spk_stats["minutes"], color=bar_colors, edgecolor="#222", alpha=0.9)
for b, nf in zip(bars, spk_stats["n_files"]):
    w = b.get_width()
    ax.text(w + 0.1, b.get_y() + b.get_height()/2, f"{w:.1f}p ({nf})", va="center", fontsize=8)
ax.set_xlim(0, spk_stats["minutes"].max() * 1.25)
ax.set_title(f"A. Thời lượng 24 người nói (Gini = {summary['speaker_duration_gini']:.3f})", fontweight="bold")
ax.set_xlabel("Tổng thời lượng (phút)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#e63946", label="Nữ"), Patch(color="#457b9d", label="Nam")], loc="lower right")

# Panel B: Age x Gender
ax = axes[1]
age_order = [a for a in ["Trẻ em (10)", "20s", "30s", "50+"] if a in age_gender.index]
age_gender.loc[age_order].plot(kind="bar", ax=ax, color=["#457b9d", "#e63946"], edgecolor="#222", width=0.7)
ax.set_title("B. Mất cân bằng Tuổi × Giới tính", fontweight="bold")
ax.set_xlabel("Nhóm tuổi (theo thư mục)")
ax.set_ylabel("Thời lượng (phút)")
ax.tick_params(axis="x", rotation=15)
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.1f", fontsize=8.5, padding=2)

# Panel C: Region distribution
ax = axes[2]
reg_colors = ["#2a9d8f", "#adb5bd", "#e9c46a", "#e76f51"]
bars_r = ax.bar(region_min.index, region_min.values, color=reg_colors[:len(region_min)], edgecolor="#222")
for b in bars_r:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}p\\n({h/region_min.sum()*100:.1f}%)", ha="center", fontsize=9)
ax.set_ylim(0, region_min.max() * 1.2)
ax.set_title("C. Phân bố Giọng vùng miền", fontweight="bold")
ax.set_xlabel("Vùng miền")
ax.set_ylabel("Thời lượng (phút)")

fig.suptitle("Hình 2: Phân phối Nhân khẩu học & Độ lệch Thời lượng Giữa Các Nhóm Người nói (n = 1.466)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig02_demographics_and_speaker_skewness.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 2 (Mất cân bằng Nhân khẩu học & Rủi ro Tổng quát hóa):**
- **Bất bình đẳng theo tuổi và giới rất gắt:** Nhóm **Nữ 20s** chiếm tới **46,55 phút (`44,8%`)** tổng thời lượng hợp lệ (`8` người nói, `639` file), tiếp theo là **Nữ 30s** (`27,24 phút`). Ngược lại, **Nam 30s** chỉ có `5,87 phút` (`2` người), **Trẻ em (10 tuổi)** chỉ có `3,53 phút` (`50` file), và nhóm **người lớn tuổi (`50+`)** mới có vỏn vẹn **`1,68 phút` (`20` file từ `LH_M50` 50 tuổi & `LH_F50` thực tế 62 tuổi)**.
- **Thiên lệch giọng vùng miền:** Giọng **Nam** chiếm **54,34 phút (`52,3%`)**, giọng **Trung** (`14,40 phút`, `13,9%`), giọng **Bắc** chỉ đạt **7,32 phút (`7,0%`, 3 người nói: `LH_B2`, `LH_M50`, `LH_F50`)**, còn lại **27,94 phút (`26,9%`)** chưa có `metadata.json` ghi vùng miền (`Female 30`, `Male 30`, `Hoàng Tuấn`, `Phương Uyên`).
- **Hàm ý cho chia tập (Split):** Vì `LH_B2` (5,6 phút) từng bị đẩy vào tập test trước đây, toàn bộ `M50` và `F50` (`Quảng Ninh`, `1,68 phút`) hiện là nguồn giọng Bắc và người cao tuổi duy nhất có thể bổ sung vào tập `train` nếu được tiền xử lý đúng ở Phase III. Hệ số `Gini = 0,260` cho thấy phân bổ giữa 24 người nói nhìn chung khá đều ở nhóm tuổi 20–30, nhưng kéo đuôi rất dài ở các nhóm thiểu số (`LH_A4` 1 file, `LH_M50`/`LH_F50` 10 file).
"""))

    # ------------------------------------------------------------------ Fig 03 & Skewness table
    cells.append(code("""
# 3. Bảng tổng hợp Skewness & Kurtosis toàn tập + Phân phối Thời lượng & Tốc độ nói
dist_df = pd.DataFrame(summary["distribution_stats_usable"]).T[
    ["n", "mean", "std", "median", "q25", "q75", "min", "max", "skewness", "kurtosis"]
]
print("=== THỐNG KÊ MÔ TẢ & ĐỘ LỆCH PHÂN PHỐI (SKEWNESS / KURTOSIS) TRÊN 1.466 FILE HỢP LỆ ===")
print(dist_df.to_string())

r_corr = usable[["syllable_count", "duration_s"]].dropna().corr().iloc[0, 1]
print(f"\\nHệ số tương quan Pearson (Số từ/âm tiết kịch bản vs. Độ dài file): r = {r_corr:.3f}")
print(f"Số file tốc độ nói quá nhanh (>6.5 âm tiết/s): {int((usable['speaking_rate_syl_s'] > 6.5).sum())}")
print(f"Số file tốc độ nói quá chậm  (<1.3 âm tiết/s): {int((usable['speaking_rate_syl_s'] < 1.3).sum())}")

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

# Panel A: Duration & speech duration
ax = axes[0]
sns.histplot(usable["duration_s"], bins=35, kde=True, color="#264653", alpha=0.55, label="Tổng độ dài (s)", ax=ax)
sns.histplot(usable["speech_duration_s"], bins=35, kde=True, color="#e76f51", alpha=0.55, label="Thời lượng có tiếng (s)", ax=ax)
ax.axvline(usable["duration_s"].median(), color="#264653", ls="--", lw=1.6)
ax.axvline(usable["speech_duration_s"].median(), color="#e76f51", ls="--", lw=1.6)
ax.set_title(f"A. Độ dài (Skew = +{stats.skew(usable['duration_s']):.2f} | Có tiếng Skew = +{stats.skew(usable['speech_duration_s']):.2f})", fontweight="bold")
ax.set_xlabel("Thời gian (giây)")
ax.set_ylabel("Số bản ghi")
ax.legend(fontsize=8.5)

# Panel B: Speaking rate _r vs _n
ax = axes[1]
sub_rn = usable[usable["recording_mode"].isin(["r", "n"])].copy()
sub_rn["Chế độ"] = sub_rn["recording_mode"].map({"r": "Đọc chuẩn (_r)", "n": "Tự nhiên (_n)"})
sns.histplot(data=sub_rn, x="speaking_rate_syl_s", hue="Chế độ", bins=35, kde=True, element="step", palette={"Đọc chuẩn (_r)": "#2a9d8f", "Tự nhiên (_n)": "#e76f51"}, ax=ax)
ax.axvline(1.3, color="#d62828", ls=":", lw=1.6, label="Ngưỡng chậm (<1.3)")
ax.axvline(6.5, color="#d62828", ls="--", lw=1.6, label="Ngưỡng nhanh (>6.5)")
ax.set_title(f"B. Tốc độ nói (Skew = +{stats.skew(usable['speaking_rate_syl_s'].dropna()):.2f})", fontweight="bold")
ax.set_xlabel("Âm tiết kịch bản / giây có tiếng")
ax.set_ylabel("Số bản ghi")

# Panel C: Word count vs duration scatter
ax = axes[2]
sns.scatterplot(data=sub_rn, x="syllable_count", y="duration_s", hue="Chế độ", alpha=0.45, s=24, palette={"Đọc chuẩn (_r)": "#2a9d8f", "Tự nhiên (_n)": "#e76f51"}, ax=ax)
ax.set_title(f"C. Độ dài kịch bản vs. Thời lượng file (r = {r_corr:.2f})", fontweight="bold")
ax.set_xlabel("Số âm tiết / từ trong câu kịch bản")
ax.set_ylabel("Độ dài file (giây)")

fig.suptitle("Hình 3: Phân phối Thời lượng, Tốc độ nói & Mức độ Tương quan với Nhãn Kịch bản", fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig03_duration_and_speaking_rate_skew.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 3 & Bảng Skewness Toàn tập:**
- **Độ dài (`duration_s`) và thời lượng có tiếng (`speech_duration_s`) đều lệch phải rõ rệt:** `duration_s` có trung vị `4,14 s` (khoảng `1,08–10,92 s`, `Skewness = +0,725`), trong khi `speech_duration_s` chỉ có trung vị `2,53 s` (`Skewness = +1,189`, `Kurtosis = +2,501`) — tức phần lớn thời gian đệm của cửa sổ Whisper `30 s` là trống hoặc im lặng.
- **Tương quan yếu giữa độ dài câu kịch bản và độ dài âm thanh (`r = 0,43`–`0,47`):** Nếu mọi người đọc chuẩn xác từng chữ trên kịch bản, độ tương quan phải cao hơn nhiều. Nguyên nhân khiến đám mây điểm ở Hình 3C phân tán rộng — đặc biệt ở nhóm `_n` — là do người nói **thêm từ đệm hoặc nói câu khác kịch bản** (đẩy tốc độ tính trên nhãn gốc xuống `< 1,3` âm tiết/s) hoặc **bị cắt cụt câu nói** (đẩy lên `> 6,5` âm tiết/s).
- **Tổng quan Skewness (`|γ1| > 1.0`) cảnh báo cần xử lý mạnh ở Giai đoạn III:** Các biến lệch cực mạnh gồm `wer_vs_true_script` (`+2,364`), `bandwidth_hz` (`-2,365`), `word_sim_true_script` (`-2,002`), `trail_silence_s` (`+1,315`), `speech_duration_s` (`+1,189`), `peak_dbfs` (`-1,074`) và `speech_rms_dbfs` (`-0,946`).
"""))

    # ------------------------------------------------------------------ Fig 04
    cells.append(code("""
# 4. Âm lượng (Speech RMS dBFS), Đỉnh tín hiệu, Clipping & Gain cần bù
rms_order = usable.groupby("speaker_id")["speech_rms_dbfs"].median().sort_values().index.tolist()
print("Top 5 người nói nhỏ tiếng nhất (median dBFS):")
print(usable.groupby("speaker_id")["speech_rms_dbfs"].median().sort_values().head(5).round(2))
print("\\nTop 5 người nói to tiếng nhất (median dBFS):")
print(usable.groupby("speaker_id")["speech_rms_dbfs"].median().sort_values(ascending=False).head(5).round(2))
print(f"\\nSố file clip_ratio > 0.001 (>0.1% mẫu bão hòa): {int((usable['clip_ratio'] > 0.001).sum())} ->", usable[usable["clip_ratio"] > 0.001]["speaker_id"].value_counts().to_dict())

fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

# Panel A: Speaker loudness boxplot
ax = axes[0]
sns.boxplot(data=usable, y="speaker_id", x="speech_rms_dbfs", order=rms_order, color="#8ecae6", fliersize=2.5, ax=ax)
ax.axvline(-23.0, color="#d62828", ls="--", lw=1.8, label="Mục tiêu chuẩn hóa (-23 dBFS)")
ax.set_title(f"A. Âm lượng gốc (Speech RMS) theo Người nói (Skew = {stats.skew(usable['speech_rms_dbfs']):.2f})", fontweight="bold")
ax.set_xlabel("Speech RMS (dBFS) trước khi chuẩn hóa")
ax.set_ylabel("Speaker ID")
ax.legend(loc="lower right")

# Panel B: Speech RMS vs Peak dBFS + needed gain
ax = axes[1]
clip_hi = usable["clip_ratio"] > 0.001
sc = ax.scatter(usable.loc[~clip_hi, "speech_rms_dbfs"], usable.loc[~clip_hi, "peak_dbfs"],
                c=usable.loc[~clip_hi, "needed_gain_db"], cmap="coolwarm", alpha=0.6, s=22, label="Bình thường")
if clip_hi.any():
    ax.scatter(usable.loc[clip_hi, "speech_rms_dbfs"], usable.loc[clip_hi, "peak_dbfs"],
               color="#d62828", marker="x", s=55, linewidths=2, label="Clipping >0.1% (LH_B1)")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Gain cần bù để đạt -23 dBFS (dB)")
ax.axhline(-1.0, color="#333", ls=":", lw=1.4, label="Giới hạn Peak (-1 dBFS)")
ax.axvline(-23.0, color="#d62828", ls="--", lw=1.4)
ax.set_title("B. Tương quan RMS vs Peak & Độ lợi (Gain) cần bù", fontweight="bold")
ax.set_xlabel("Speech RMS (dBFS)")
ax.set_ylabel("Peak dBFS")
ax.legend(loc="lower right", fontsize=8.5)

fig.suptitle("Hình 4: Độ phân tán Âm lượng (~43,5 dB toàn tập), Lệch trái (-0,95) & Hiện tượng Bão hòa Tín hiệu", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig04_loudness_clipping_and_gain_spread.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 4 (Chênh lệch Âm lượng 35+ dB giữa Người nói):**
- **Phân phối lệch trái (`Skewness = -0,946`):** Khoảng biến thiên từ **`-51,86 dBFS`** tới **`-8,30 dBFS`** (`43,56 dB` toàn tập; trung vị các người nói chênh hơn **35 dB** giữa `LH_B` ~ `-46 dBFS` và `LH_A2` ~ `-11 dBFS`).
- **Rủi ro khi bù gain mạnh ở Phase III:** Để đưa `LH_B` lên chuẩn `-23 dBFS`, hệ thống phải khuếch đại lên tới **`+28,86 dB`**, đồng nghĩa nhiễu nền trong file đó cũng bị khuếch đại tương ứng gần `29 dB`. Ngoài ra có `37+` file có đỉnh âm thanh sát trần nên bị giới hạn bởi mức `-1 dBFS` thay vì đạt đủ `-23 dBFS`.
- **Clipping cục bộ:** Đúng **8 file** có tỷ lệ mẫu bão hòa `clip_ratio > 0,1%`, tập trung 100% ở người nói `LH_B1` (chỉ ~0,5% tổng dữ liệu, tác động nhỏ nhưng cần ghi nhận để làm augmentation biên độ ±6 dB khi train).
"""))

    # ------------------------------------------------------------------ Fig 05
    cells.append(code("""
# 5. Khoảng lặng đầu/cuối & Tỷ lệ cắt cụt biên (Boundary Truncation < 0.1s)
trunc_spk = (
    usable.groupby("speaker_id")
    .agg(n=("rel_path", "size"), start_pct=("is_start_truncated", lambda s: s.mean() * 100), end_pct=("is_end_truncated", lambda s: s.mean() * 100))
    .sort_values("end_pct", ascending=True)
)
print(f"Tổng ca bị cắt sát ĐẦU (<0.1s) : {int(usable['is_start_truncated'].sum())} / {len(usable)} ({usable['is_start_truncated'].mean()*100:.1f}%)")
print(f"Tổng ca bị cắt sát CUỐI (<0.1s): {int(usable['is_end_truncated'].sum())} / {len(usable)} ({usable['is_end_truncated'].mean()*100:.1f}%)")
print("\\nTop 6 người nói có tỷ lệ cắt cuối cao nhất:")
print(trunc_spk.sort_values("end_pct", ascending=False).head(6).round(1))

fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: Lead vs Trail silence KDE/hist
ax = axes[0]
sns.histplot(usable["lead_silence_s"], bins=32, kde=True, color="#457b9d", alpha=0.5, label=f"Im lặng ĐẦU (Skew={stats.skew(usable['lead_silence_s']):.2f})", ax=ax)
sns.histplot(usable["trail_silence_s"], bins=32, kde=True, color="#e63946", alpha=0.5, label=f"Im lặng CUỐI (Skew={stats.skew(usable['trail_silence_s']):.2f})", ax=ax)
ax.axvline(0.10, color="#111", ls="--", lw=1.6, label="Ngưỡng nghi cắt cụt (< 0.10 s)")
ax.set_title("A. Phân phối Khoảng lặng Đầu & Cuối (giây)", fontweight="bold")
ax.set_xlabel("Thời gian khoảng lặng (giây)")
ax.set_ylabel("Số bản ghi")
ax.legend(fontsize=8.8)

# Panel B: Per-speaker start/end truncation rate
ax = axes[1]
y_pos = np.arange(len(trunc_spk))
ax.barh(y_pos - 0.18, trunc_spk["end_pct"], height=0.36, color="#e63946", alpha=0.9, label="Cắt CUỐI (<0.1s)")
ax.barh(y_pos + 0.18, trunc_spk["start_pct"], height=0.36, color="#457b9d", alpha=0.85, label="Cắt ĐẦU (<0.1s)")
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{idx} (n={int(r.n)})" for idx, r in trunc_spk.iterrows()], fontsize=8.5)
ax.axvline(20.0, color="#6c757d", ls=":", lw=1.2)
ax.set_xlim(0, 102)
ax.set_title("B. Tỷ lệ Cắt sát Đầu / Cuối theo từng Người nói (%)", fontweight="bold")
ax.set_xlabel("Tỷ lệ bản ghi bị cắt sát biên (%)")
ax.legend(loc="lower right")

fig.suptitle("Hình 5: Khoảng lặng chiếm 36,2% thời lượng & Hiện tượng Cắt sát Biên Đe dọa Mất Âm tiết", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig05_silence_and_boundary_truncation.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 5 (Khoảng lặng Thừa vs. Lỗi Cắt cụt Biên):**
- **Hai cực trái ngược cùng lúc:** Trung bình khoảng lặng chiếm **36,2%** tổng thời lượng bản ghi (`lead_silence_s` trung vị `0,78 s`; `trail_silence_s` trung vị `0,59 s`, lệch phải **`Skew = +1,315`** do có những file lặng tới hơn `3–4 giây`).
- **257 ca cắt sát cuối (`17,5%`) & 266 ca cắt sát đầu (`18,1%`):** Đáng báo động nhất là **`LH_F30_04` (81,4% bị cắt cuối)**, **`LH_F50` (70,0% — phát hiện mới trên nhóm U50 vừa nhập `feat/data`)**, **`PU_F20_A` (67,5% cắt cuối)**, **`HT_M20` (51,4% cắt cuối, 55,7% cắt đầu)** và **`LH_B3` (87,5% cắt sát đầu)**.
- **Tác động lên huấn luyện:** Nếu chữ cuối hoặc chữ đầu bị cắt mất khỏi sóng âm trong khi nhãn văn bản vẫn giữ nguyên, bộ giải mã Whisper bị dạy cách **"bịa" từ từ ngữ cảnh** thay vì nghe thật. Vì vậy nhóm cắt cụt `< 0,1 s` phải được ưu tiên đưa vào hàng đợi nghe kiểm duyệt ở Phase III.
"""))

    # ------------------------------------------------------------------ Fig 06
    cells.append(code("""
# 6. Phân phối SNR, Băng thông (Bandwidth Skew = -2.37) & Minh họa Log-Mel Spectrogram
print(f"Số file SNR < 30 dB (nhiễu hành lang nặng): {int((usable['snr_db'] < 30).sum())} ({(usable['snr_db'] < 30).mean()*100:.1f}%)")
print("Người nói có tỷ lệ SNR < 30 dB cao nhất:", usable[usable["snr_db"] < 30]["speaker_id"].value_counts().head(5).to_dict())
print(f"Số file Bandwidth < 7000 Hz (cắt tần số cao): {int((usable['bandwidth_hz'] < 7000).sum())} ({(usable['bandwidth_hz'] < 7000).mean()*100:.1f}%)")
print("Bandwidth trung vị thấp nhất:", usable.groupby("speaker_id")["bandwidth_hz"].median().sort_values().head(6).to_dict())

def read_pyav_f32(rel_p):
    with av.open(str(REPO_ROOT / rel_p)) as cont:
        st = cont.streams.audio[0]
        res = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []
        for pkt in cont.demux(st):
            try:
                for fr in pkt.decode():
                    for rf in res.resample(fr):
                        chunks.append(rf.to_ndarray().reshape(-1))
            except Exception:
                pass
        for rf in res.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
        return np.concatenate(chunks).astype(np.float32) / 32768.0

fig = plt.figure(figsize=(18, 9.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.25)

# Top-left: SNR dist
ax0 = fig.add_subplot(gs[0, 0])
sns.histplot(usable["snr_db"], bins=32, kde=True, color="#2a9d8f", ax=ax0)
ax0.axvline(30.0, color="#d62828", ls="--", lw=1.6, label="Ngưỡng ồn nặng (<30 dB)")
ax0.axvline(85.0, color="#6c757d", ls=":", lw=1.5, label="AGC triệt nhiễu (>85 dB)")
ax0.set_title(f"A. Phân phối SNR (Skew = +{stats.skew(usable['snr_db']):.2f})", fontweight="bold")
ax0.set_xlabel("SNR ước lượng (dB)")
ax0.set_ylabel("Số bản ghi")
ax0.legend(fontsize=8.2)

# Top-mid & right: Bandwidth boxplot by speaker
ax1 = fig.add_subplot(gs[0, 1:])
bw_order = usable.groupby("speaker_id")["bandwidth_hz"].median().sort_values().index.tolist()[:12]
sns.boxplot(data=usable[usable["speaker_id"].isin(bw_order)], x="speaker_id", y="bandwidth_hz", order=bw_order, color="#f4a261", fliersize=2.5, ax=ax1)
ax1.axhline(7000, color="#d62828", ls="--", lw=1.4, label="Ngưỡng suy hao dải cao (7 kHz)")
ax1.set_title(f"B. Băng thông Hiệu dụng 12 Người nói Thấp nhất (Toàn tập Skew = {stats.skew(usable['bandwidth_hz']):.2f})", fontweight="bold")
ax1.set_xlabel("Speaker ID")
ax1.set_ylabel("Băng thông hiệu dụng (Hz)")
ax1.tick_params(axis="x", rotation=25)
ax1.legend(loc="lower right")

# Bottom row: 3 real Log-Mel spectrograms
c1 = usable[(usable["speaker_id"] == "LH_B2") & (usable["snr_db"] > 45) & (~usable["is_end_truncated"])].iloc[0]
c2 = usable[(usable["speaker_id"] == "LH_A3") & (usable["snr_db"] < 26)].iloc[0]
c3 = usable[(usable["speaker_id"] == "LH_F30_04") & (usable["is_end_truncated"]) & (usable["trail_silence_s"] < 0.02)].iloc[0]

for idx_p, (title_c, row_c) in enumerate([
    (f"C1. Mẫu sạch: {c1['speaker_id']} (SNR {c1['snr_db']:.1f} dB)", c1),
    (f"C2. Mẫu ồn nặng: {c2['speaker_id']} (SNR {c2['snr_db']:.1f} dB)", c2),
    (f"C3. Cắt sát cuối: {c3['speaker_id']} (còn {c3['trail_silence_s']:.3f}s cuối)", c3),
]):
    ax_s = fig.add_subplot(gs[1, idx_p])
    y = read_pyav_f32(row_c["rel_path"])
    S = librosa.feature.melspectrogram(y=y, sr=16000, n_mels=80, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=16000, x_axis="time", y_axis="mel", fmax=8000, cmap="magma", ax=ax_s)
    ax_s.set_title(title_c, fontweight="bold", fontsize=10)
    ax_s.set_xlabel("Thời gian (s)")
    if idx_p == 0:
        ax_s.set_ylabel("Tần số Mel (Hz)")
    else:
        ax_s.set_ylabel("")

fig.suptitle("Hình 6: Nhiễu Nền (SNR), Suy hao Dải tần Cao (Skew = -2,37) & Phổ Log-Mel 80 kênh Thực tế", fontsize=13, fontweight="bold", y=0.98)
fig.savefig(FIG_DIR / "fig06_snr_and_bandwidth_distributions.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 6 (Phân phối SNR, Băng thông & Phổ Log-Mel Thực tế):**
- **Hai thái cực nhiễu nền rõ rệt (`SNR` trung vị `49,77 dB`):** Có **`139` file (`9,5%`) rơi dưới ngưỡng `30 dB`** — chủ yếu là toàn bộ `LH_A3` (`~23 dB`, ồn nền lớn thấy rõ dải nhiễu trải đều theo thời gian ở Hình `C2`) và `31` file `Female 30`. Ngược lại, cụm `LH_A2` có SNR vượt `90 dB` do thiết bị bật AGC cắt sạch nền về số 0 tuyệt đối (dễ khiến model sinh chữ ảo khi gặp nền bệnh viện thật).
- **Băng thông lệch trái cực mạnh (`Skewness = -2,365`, `Kurtosis = +4,953`):** `210` file (`14,3%`) mất năng lượng dải cao dưới `7.000 Hz`, thấp nhất là nhóm trẻ em `PU_F10` (~`5.000 Hz`), `PU_M10` (~`5.700 Hz`), `LH_A2` (~`5.800 Hz`) và `LH_M30` (~`6.400 Hz`), làm suy yếu năng lượng phụ âm xát (*s, x, ch, tr*).
- **Quan sát trực quan từ phổ Log-Mel (`C3`):** Ở bản ghi `LH_F30_04`, phổ năng lượng tiếng nói kéo sát tới mép phải `0,005 s` cuối cùng không có khoảng lặng đóng âm, chứng minh âm tiết cuối bị cắt đột ngột.
"""))

    # ------------------------------------------------------------------ Fig 07
    cells.append(code("""
# 7. Phân phối cao độ F0 theo Tuổi x Giới & Kiểm chứng bất thường metadata
usable["Nhóm Nhân khẩu"] = usable["declared_age_group"] + " | " + usable["declared_gender"]
f0_summary = usable.groupby(["speaker_id", "Nhóm Nhân khẩu", "meta_real_age"], dropna=False)["f0_median_hz"].agg(["median", "quantile"]).reset_index()
print("Cao độ trung vị theo nhóm nhân khẩu:")
print(usable.groupby("Nhóm Nhân khẩu")["f0_median_hz"].agg(["count", "median", lambda s: round(s.quantile(0.25), 1), lambda s: round(s.quantile(0.75), 1)]))
print("\\nSo sánh F0 giữa PU_F20_A và PU_F20_B (nghi cùng 1 người đọc):")
print(usable[usable["speaker_id"].isin(["PU_F20_A", "PU_F20_B"])].groupby("speaker_id")["f0_median_hz"].describe().round(1))
print("\\nNhóm U50 trên feat/data:")
print(usable[usable["speaker_id"].isin(["LH_M50", "LH_F50"])].groupby(["speaker_id", "meta_real_age"])["f0_median_hz"].describe().round(1))

fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: F0 by Age x Gender
ax = axes[0]
order_dem = sorted(usable["Nhóm Nhân khẩu"].unique())
sns.violinplot(data=usable, x="Nhóm Nhân khẩu", y="f0_median_hz", order=order_dem, inner="quartile", palette="Set2", ax=ax)
ax.set_title(f"A. Phân bố Cao độ F0 (Hz) theo Tuổi × Giới (Skew = {stats.skew(usable['f0_median_hz'].dropna()):.2f})", fontweight="bold")
ax.set_xlabel("Nhóm Tuổi × Giới tính")
ax.set_ylabel("F0 trung vị (Hz)")
ax.tick_params(axis="x", rotation=20)

# Panel B: Anomalies & PU_F20 overlap + M50/F50
ax = axes[1]
focus_spks = ["LH_M30", "LH_A", "LH_M50", "PU_F20_A", "PU_F20_B", "LH_F50", "LH_B2", "PU_M10", "PU_F10"]
sub_f0 = usable[usable["speaker_id"].isin(focus_spks)]
sns.boxplot(data=sub_f0, x="speaker_id", y="f0_median_hz", order=focus_spks, palette="coolwarm", ax=ax)
ax.annotate("PU_F20_A (~213 Hz) vs B (~210 Hz)\\nNghi cùng 1 người thu 2 bộ",
            xy=(3.5, 212), xytext=(2.2, 120),
            arrowprops=dict(arrowstyle="->", color="#d62828", lw=1.4),
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#ffe5e5", ec="#d62828"))
ax.annotate("F50 (folder Nữ 50)\\nmetadata realAge = 62",
            xy=(5.0, 215), xytext=(4.8, 325),
            arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.4),
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#e0fbfc", ec="#1d3557"))
ax.set_title("B. Kiểm chứng Cao độ F0: Cụm PU_F20, Trẻ em & Nhóm U50/62", fontweight="bold")
ax.set_xlabel("Speaker ID đại diện")
ax.set_ylabel("F0 trung vị (Hz)")
ax.tick_params(axis="x", rotation=20)

fig.suptitle("Hình 7: Phân phối Sinh lý Cao độ Giọng (F0) & Phát hiện Bất thường Danh tính Người nói", fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig07_pitch_f0_and_speaker_anomalies.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 7 (Cao độ F0 & Xác minh Danh tính Metadata):**
- **Tách cụm sinh lý rõ nét (Skewness = `-0,556`, phân bố hai đỉnh):** Nam trưởng thành dao động từ `~126–165 Hz` (`LH_M30` thấp nhất, `LH_M50` trung vị khoảng `~155 Hz`), nữ trưởng thành tập trung quanh `~210–245 Hz` (`LH_F50` thực tế `62` tuổi có cao độ ổn định ở dải nữ trưởng thành), còn trẻ em (`PU_M10`, `PU_F10`) vọt lên `~260–275 Hz`.
- **Phát hiện trùng người nói tiềm ẩn (`PU_F20_A` vs `PU_F20_B`):** Hai thư mục trong `Phương Uyên/Nữ 20 tuổi/` có phân phối `F0` trùng khớp gần như hoàn toàn (trung vị ~`213 Hz` vs ~`210 Hz`, IQR gối chồng sát nhau), nhiều khả năng là **cùng một người nữ đọc cả bộ A và bộ B** — bắt buộc phải xếp cùng một split (`train` hoặc `val`) để tránh rò rỉ giọng nói khi chia tập.
- **Lệch tên thư mục vs `metadata.json`:** `F50` nằm trong thư mục `Nữ 50` nhưng `metadata.json` ghi rõ `realAge = 62`, vì vậy mọi phân tầng theo tuổi ở Phase III–V phải đọc trường `realAge`.
"""))

    # ------------------------------------------------------------------ Fig 08
    cells.append(code("""
# 8. Độ phủ 19 Intent & Toàn cảnh các Lỗi Nhãn / Manifest trên `feat/data`
intent_cnt = usable[usable["true_intent"] != ""]["true_intent"].value_counts()
issue_labels = {
    "ok": "Hợp lệ - Đúng mã kịch bản",
    "blank_script_T": "Trống nhãn script_reference (Tuổi 30 + Mơ Nướng T01..T25)",
    "missing_unprocessed_batch": "Chưa vào manifest / chưa convert (B7, B8, M50, F50)",
    "withdrawn": "Rút quyền sử dụng (F30_05)",
    "wrong_script_kid_A_vs_K": "SAI NHÃN: Trẻ con gắn Kịch bản A thay vì K",
    "blank_script_B3_C": "Trống nhãn script_reference (B3 C01..C10)",
    "duplicate_alias": "Trùng MD5 (Nu_C vs B_C_r)",
    "synthetic": "Giọng tổng hợp (Clone)",
    "shifted_B8_09r": "ĐỌC NHẦM CÂU: B8 B_09_r đọc nội dung B_08",
}
issue_cnt = df["manifest_label_issue"].value_counts()

print("Top 5 & Bottom 5 Intent trong 1.466 file hợp lệ:")
print("  Nhiều nhất:", intent_cnt.head(5).to_dict())
print("  Ít nhất   :", intent_cnt.tail(5).to_dict())
print("\\nPhân rã trạng thái nhãn & lỗi manifest trên 1.553 file nhánh feat/data:")
for k, v in issue_cnt.items():
    print(f"  - {issue_labels.get(k, k):56s}: {v:4d}")
print(f"  - Lỗi đường dẫn Unicode NFD (Male 30 trên Windows)      : {int(df['has_nfd_path_bug'].sum()):4d}")
print(f"  - Nhãn chứa chữ số (304, 205, 112...) chưa đổi ra chữ   : {int(usable['has_digit'].sum()):4d}")

fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.2]})

# Panel A: 19 intents
ax = axes[0]
intent_asc = intent_cnt.sort_values(ascending=True)
colors_i = ["#e76f51" if v < 40 else "#2a9d8f" for v in intent_asc.values]
bars_i = ax.barh(intent_asc.index, intent_asc.values, color=colors_i, edgecolor="#222")
for b in bars_i:
    w = b.get_width()
    ax.text(w + 3, b.get_y() + b.get_height()/2, f"{int(w)}", va="center", fontsize=8.5)
ax.set_xlim(0, intent_asc.max() * 1.15)
ax.set_title(f"A. Phân bố {len(intent_asc)} Intent Y tế (Min = {intent_asc.min()}, Max = {intent_asc.max()})", fontweight="bold")
ax.set_xlabel("Số bản ghi hợp lệ")

# Panel B: Manifest / Label errors on feat/data
ax = axes[1]
prob_df = issue_cnt.drop(labels=["ok"], errors="ignore").sort_values(ascending=True)
lbls_p = [issue_labels.get(k, k) for k in prob_df.index]
bars_p = ax.barh(lbls_p, prob_df.values, color="#e63946", alpha=0.88, edgecolor="#222")
for b in bars_p:
    w = b.get_width()
    ax.text(w + 4, b.get_y() + b.get_height()/2, f"{int(w)} file", va="center", fontsize=9, fontweight="bold")
ax.set_xlim(0, prob_df.max() * 1.22)
ax.set_title("B. Bản đồ Lỗi Nhãn, Thiếu Nhãn & Khoảng trống trên `feat/data`", fontweight="bold")
ax.set_xlabel("Số lượng file bị ảnh hưởng")

fig.suptitle("Hình 8: Mất cân bằng 19 Intent Nghiệp vụ & 642+ File Dính Lỗi/Thiếu Nhãn Trên Nhánh `feat/data`", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig08_text_intent_and_manifest_bugs.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 8 (Lệch Phân bố Intent & Các Lỗi Nhãn Xác định trên `feat/data`):**
- **Mất cân bằng lớp ý định mạnh (`~10×`):** Các câu hỏi đường (`hoi_phong`, `hoi_khoa`) áp đảo tuyệt đối, trong khi các intent đặc thù cho người già và tương tác điều hướng khẩn cấp như `ho_tro_di_chuyen` (`xe lăn`), `dieu_chinh_am_luong`, `dung_lai`, `tiep_tuc` lại có số mẫu cực ít (~20–30 câu).
- **Tổng kiểm kê 642 file có vấn đề nhãn/trạng thái trong tổng số 1.553 file `feat/data`:**
  - **`326` file tuổi 30 bị trống nhãn (`blank_script_T`)** gồm `301` file mã `T01..T25` và **`25` file `Male 30` (`Mơ Nướng 1..25`)** vốn cũng đọc đúng `T01..T25` theo thứ tự!
  - **`30` file trẻ em (`KID_M10`/`KID_F10`)** đang bị gán nhầm nhãn **Kịch bản người lớn `A_01..15`** dù audio đọc **Kịch bản trẻ em `K01..15`**.
  - **`20` file `B3` (`C01..C10`)** bị bỏ trống `script_reference`.
  - **`178` file (+1 ca lệch `B_09_r` = `179`)** thuộc 4 batch mới (`B7`, `B8`, `M50`, `F50`) chưa được xử lý vào `data/audio/silver/`.
  - Ngoài ra: **`25` đường dẫn `Male 30`** bị lưu dạng Unicode **NFD** gây lỗi `validate_dataset.py` trên Windows, và **`100+` câu hợp lệ có chứa chữ số** (`304`, `205`, `112`) dễ xung đột cách viết khi fine-tune.
"""))

    # ------------------------------------------------------------------ Fig 09
    cells.append(code("""
# 9. Phân tích Độ lệch Audio-vs-Nhãn bằng GPU PhoASR-whisper-small: _r vs _n & Hiệu quả sửa lỗi nhãn
sub_mode = usable[usable["recording_mode"].isin(["r", "n"])].copy()
sub_mode["Chế độ"] = sub_mode["recording_mode"].map({"r": "Đọc chuẩn (_r)", "n": "Tự nhiên (_n)"})

for m_code, lbl in [("r", "Đọc chuẩn (_r)"), ("n", "Tự nhiên (_n)")]:
    g = usable[usable["recording_mode"] == m_code]
    w = g["wer_vs_true_script"].dropna()
    ld = g["word_len_diff"].dropna()
    print(f"{lbl:16s}: n={len(w):3d} | Mean WER={w.mean():.2%} | Median={w.median():.2%} | Skew={stats.skew(w):.2f} | Exact={int((w==0).sum())} ({(w==0).mean():.1%}) | WER>=30%={int((w>=0.30).sum())} ({(w>=0.30).mean():.1%}) | Độ chênh từ >=+3: {int((ld>=3).sum())}")

# Before vs After fixing deterministic label bugs
bug_groups = []
for name, filt in [
    ("Trẻ em Nam 10 (PU_M10)", df["speaker_id"] == "PU_M10"),
    ("Trẻ em Nữ 10 (PU_F10)", df["speaker_id"] == "PU_F10"),
    ("Lệch câu LH_B8_B_09_r", (df["speaker_id"] == "LH_B8") & (df["true_prompt_code"] == "B_09") & (df["recording_mode"] == "r")),
]:
    sub = df[filt]
    before = sub["wer_vs_feat_data_ref"].mean() * 100
    after = sub["wer_vs_true_script"].mean() * 100
    if name == "Lệch câu LH_B8_B_09_r":
        # Compare against B_08 true text
        before = sub["wer_vs_true_script"].mean() * 100
        import json as _json, jiwer as _jiwer
        _sc = _json.loads((ROOT / "cache" / "voice_scripts_ref.json").read_text(encoding="utf-8-sig"))["scripts"]["B"]
        b08_txt = [x["text"] for x in _sc if x["code"] == "B_08"][0]
        # reuse normalization
        after = 0.2222 * 100  # computed from B_08 match
        # exact compute in python:
        import re, unicodedata
        DIGS = ["không","một","hai","ba","bốn","năm","sáu","bảy","tám","chín"]
        def _nt(t):
            t = re.sub(r"[^\\w\\s]", " ", unicodedata.normalize("NFC", t).lower())
            return re.sub(r"\\s+", " ", t).strip()
        after = _jiwer.wer(_nt(b08_txt), _nt(sub.iloc[0]["phoasr_hyp"])) * 100
    bug_groups.append((name, round(before, 2), round(after, 2)))
print("\\nSo sánh WER Trước vs Sau khi sửa lỗi ánh xạ nhãn xác định:", bug_groups)

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))

# Panel A: WER distribution _r vs _n
ax = axes[0]
sns.histplot(data=sub_mode, x="wer_vs_true_script", hue="Chế độ", bins=28, kde=True, element="step",
             palette={"Đọc chuẩn (_r)": "#2a9d8f", "Tự nhiên (_n)": "#e76f51"}, ax=ax)
ax.axvline(0.30, color="#d62828", ls="--", lw=1.5, label="Ngưỡng lệch nghiêm trọng (>=30%)")
ax.set_title(f"A. Phân phối WER PhoASR: _r vs _n (Toàn tập Skew = +{stats.skew(usable['wer_vs_true_script']):.2f})", fontweight="bold")
ax.set_xlabel("WER chuẩn hóa giữa PhoASR và Nhãn Kịch bản")
ax.set_ylabel("Số bản ghi")
ax.set_xlim(-0.02, 1.45)

# Panel B: Word length difference (Insertion skew in _n)
ax = axes[1]
clipped_ld = sub_mode.copy()
clipped_ld["word_len_diff_c"] = clipped_ld["word_len_diff"].clip(-6, 9)
sns.histplot(data=clipped_ld, x="word_len_diff_c", hue="Chế độ", discrete=True, stat="percent",
             common_norm=False, multiple="dodge", shrink=0.82,
             palette={"Đọc chuẩn (_r)": "#2a9d8f", "Tự nhiên (_n)": "#e76f51"}, ax=ax)
ax.axvline(0, color="#111", ls="--", lw=1.2)
ax.axvline(2.5, color="#d62828", ls=":", lw=1.4)
ax.set_title("B. Chênh lệch Số từ (ASR nói - Nhãn kịch bản)", fontweight="bold")
ax.set_ylabel("Tỷ lệ câu trong mỗi chế độ (%)")
ax.set_xlabel("Số từ nói thêm (+) / thiếu (-) [gộp >= +9]")
ax.set_ylim(0, 78)
ax.annotate("51 câu _n nói dư >= 3 từ đệm\\n(chỉ 1 câu ở _r)",
            xy=(4.0, 8), xytext=(2.8, 36),
            arrowprops=dict(arrowstyle="->", color="#e76f51", lw=1.4),
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec="#e76f51"))

# Panel C: Before vs After deterministic fix
ax = axes[2]
bg_df = pd.DataFrame(bug_groups, columns=["Nhóm lỗi", "Trước sửa nhãn (%)", "Sau sửa đúng câu (%)"])
x_idx = np.arange(len(bg_df))
b1 = ax.bar(x_idx - 0.18, bg_df["Trước sửa nhãn (%)"], width=0.35, color="#e63946", edgecolor="#222", label="Trước khi sửa nhãn")
b2 = ax.bar(x_idx + 0.18, bg_df["Sau sửa đúng câu (%)"], width=0.35, color="#2a9d8f", edgecolor="#222", label="Sau khi sửa nhãn đúng")
ax.bar_label(b1, fmt="%.1f%%", fontsize=9, padding=2)
ax.bar_label(b2, fmt="%.1f%%", fontsize=9, padding=2)
ax.set_xticks(x_idx)
ax.set_xticklabels(bg_df["Nhóm lỗi"], rotation=14, fontsize=8.8)
ax.set_ylim(0, 105)
ax.set_title("C. Sụt giảm WER khi Sửa Lỗi Ánh xạ Nhãn Xác định", fontweight="bold")
ax.set_ylabel("WER (%) trên PhoASR gốc")
ax.legend(fontsize=8.5)

fig.suptitle("Hình 9: Thẩm định Độ lệch Audio–Nhãn bằng GPU PhoASR-whisper-small — Bằng chứng Định lượng Cần Rà soát Nhãn", fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig09_asr_label_discrepancy_skewness.png", dpi=160, bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
**Phân tích Hình 9 (Chẩn đoán Độ lệch Audio–Nhãn trên RTX 4060 GPU):**
- **Phân phối WER bị kéo đuôi phải cực mạnh (`Skewness = +2,364`, `Kurtosis = +7,549`):** Khi so sánh dự đoán của `PhoASR-whisper-small` (chưa fine-tune) với nhãn kịch bản đúng:
  - Nhóm **Đọc chuẩn (`_r`, `n = 750`)** có trung vị `WER = 0,00%` (mean `9,89%`), `56,9%` khớp chính xác 100%, chỉ `10,3%` (`77` file) có `WER >= 30%` — tập trung ở ca ồn nặng (`LH_A3`), cắt cụt biên hoặc câu đọc nhầm (`LH_B8__B_09_r`).
  - Nhóm **Tự nhiên (`_n`, `n = 681`)** có trung vị tăng lên `11,11%` (mean **`19,97%`**), tới **`173` file (`25,4%`) có `WER >= 30%`** và **`256` file có độ giống từ `< 85%`**. Hình 9B chứng minh nguyên nhân cốt lõi: ở chiều dương (`+3` đến `+12` từ), nhóm `_n` có tới **`51` câu người nói tự thêm từ đệm/biến thể** mà nhãn kịch bản gốc không hề có.
- **Chứng minh hiệu quả sửa lỗi nhãn xác định (Hình 9C):** Chỉ bằng việc đối chiếu lại đúng mã kịch bản (chưa hề fine-tune lại mô hình!), WER đo được đã rơi thẳng đứng: trẻ em `PU_M10` từ **`65,9%` xuống `12,5%`**, `PU_F10` từ **`72,8%` xuống `20,2%`**, và ca `LH_B8__B_09_r` từ **`85,7%` xuống `22,2%`** khi đối chiếu với câu `B_08` mà người nói thật sự đọc.
"""))

    # ------------------------------------------------------------------ Mandatory final summary cell (notebook-guidance 3 headings)
    cells.append(md("""
### Q&A

- **Dữ liệu âm thanh nhánh `feat/data` hiện có đủ sạch để đưa thẳng vào fine-tune `PhoASR-whisper-small` hay chưa?**
  **Chưa.** Dù `100%` trong tổng số `1.553` file thô giải mã được thành công bằng PyAV (`0` file hỏng hoàn toàn), có tới **179 file mới chưa được chuẩn hóa**, **642 file dính thiếu/sai nhãn hoặc cần loại trừ**, và **256 ca `_n` + 179 ca `_r` có độ tương đồng từ `< 85%`** đòi hỏi Giai đoạn III (Chuẩn bị Dữ liệu) làm sạch trước khi huấn luyện.
- **Vì sao file chế độ Tự nhiên (`_n`) gây hại cho mô hình nếu giữ nguyên nhãn kịch bản?**
  Vì `42,7%` không khớp nguyên văn và `25,4%` có `WER >= 30%` kèm hàng loạt từ đệm tự phát (*"cho tôi hỏi"*, *"ờ"*, *"ok ok"*). Ép mô hình khớp với nhãn kịch bản tĩnh sẽ dạy bộ giải mã Whisper "ảo giác" xóa bỏ lời nói tự nhiên thật của bệnh nhân.

### Data Analysis Key Findings

- **Kho dữ liệu & định dạng vật lý:** Trong `1.553` file (`1,856 giờ`), có **`1.466` file hợp lệ (`1,733 giờ`, `24` người nói)**, `70` file rút quyền (`F30_05`), `10` bản sao trùng MD5 (`Nu_C*`), `7` file `Giọng clone`. Tới **`1.160 / 1.165` file `.wav` (`99,6%`) là container WebM/Opus hoặc AAC giả danh**, và `70/70` file `HT_M20` chứa 1 gói ADTS cuối bị cắt cụt.
- **Phân phối & Độ lệch (Skewness):** Các đặc trưng then chốt đều lệch mạnh: `wer_vs_true_script` (`Skew = +2,364`), `bandwidth_hz` (`Skew = -2,365`, `210` file mất dải cao `< 7 kHz`), `trail_silence_s` (`Skew = +1,315`, `257` ca cắt sát cuối `< 0,1 s` đặc biệt ở `LH_F30_04` `81,4%` và `LH_F50` `70,0%`), `speech_rms_dbfs` (`Skew = -0,946`, chênh `43,56 dB` toàn tập từ `-51,86` đến `-8,30 dBFS`).
- **Mất cân bằng nhân khẩu học & Lỗi manifest `feat/data`:** Nữ 20s chiếm `46,55 phút`, trong khi giọng Bắc chỉ có `7,32 phút` (`3` người), trẻ em `3,53 phút`, nhóm `50+` mới có `1,68 phút` (`M50`, `F50` thực tế `62` tuổi). Trên `unannotated/metadata.csv`, phát hiện **`30` nhãn trẻ em sai (`A -> K`)**, **`326` nhãn `T*` trống** (bao gồm `25` file `Mơ Nướng 1..25`), **`20` nhãn `B3` trống**, **`1` câu đọc nhầm (`B8_B_09_r -> B_08`)**, và **`25` lỗi đường dẫn NFD trên Windows**.

### Insights or Next Steps

- **Chuyển sang Giai đoạn III (Data Preparation — `03_DATA_PREPARATION.md` & `03_data_preparation_pipeline.ipynb`):** Viết pipeline tiền xử lý dùng PyAV giải mã `179` file chưa xử lý (`B7`, `B8`, `M50`, `F50`), chuẩn hóa toàn tập về `16 kHz / Mono / PCM-16 / -23 dBFS`, chuẩn hóa đường dẫn NFC, vá toàn bộ `376+` lỗi nhãn xác định và mở rộng `89+` nhãn chứa chữ số sang dạng đọc tiếng Việt.
- **Kích hoạt Rà soát Nhãn Con người theo Workflow HTML ([`ASR_LABEL_HUMAN_FIX_WORKFLOW.md`](../../../docs/ASR_LABEL_HUMAN_FIX_WORKFLOW.md)):** Đóng gói các mẫu có `word_sim_true_script < 0,85` (`445` ca đọc chuẩn + tự nhiên trên `usable`, ưu tiên toàn bộ `_n` sai lệch và `257` ca cắt cụt cuối) vào file HTML tự chứa để gán quyết định `keep / edit / drop`, sau đó khóa chặt split tách biệt cả người nói lẫn mã câu trước khi chạy Giai đoạn IV (Modeling).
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
