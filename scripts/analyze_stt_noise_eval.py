"""Summarise a voice.eval_stt noise-robustness run for the Phase 6D report.

Usage:
    .venv/bin/python scripts/analyze_stt_noise_eval.py [CSV]

Defaults to the newest logs/phase6/noise_eval/reports/stt_eval_*.csv.
Writes <csv stem>_breakdowns.csv next to the input and prints the tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPORTS = Path("logs/phase6/noise_eval/reports")


def corpus_wer(g: pd.DataFrame) -> float:
    ref = g["ref_words"].sum()
    return g["word_errors"].sum() / ref if ref else float("nan")


def table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if not keys:
        return pd.DataFrame(
            {
                "wer": [corpus_wer(df)],
                "n": [len(df)],
                "wer_mean": [df["wer"].mean()],
                "exact": [(df["wer"] == 0).mean()],
                "num_mm": [df["number_mismatch"].sum()],
            }
        )
    g = df.groupby(keys, dropna=False)
    out = g.apply(corpus_wer, include_groups=False).rename("wer").to_frame()
    out["n"] = g.size()
    out["wer_mean"] = g["wer"].mean()
    out["exact"] = g.apply(lambda x: (x["wer"] == 0).mean(), include_groups=False)
    out["num_mm"] = g["number_mismatch"].sum()
    return out.reset_index()


def main() -> None:
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else max(REPORTS.glob("stt_eval_*.csv"), key=lambda p: p.stat().st_mtime)
    df = pd.read_csv(csv)
    df["snr_db"] = pd.to_numeric(df["snr_db"], errors="coerce")
    print(f"# {csv}  rows={len(df)}  clips={df['clip_id'].nunique()}  errors={df['error'].notna().sum()}")

    tabs = {
        "overall": table(df, []),
        "noise_x_snr": table(df, ["noise", "snr_db"]).sort_values(["noise", "snr_db"]),
        "noise_x_distance": table(df, ["noise", "distance_m"]).sort_values(["noise", "distance_m"]),
        "distance": table(df, ["distance_m"]),
        "take": table(df, ["take"]),
        "speaker": table(df, ["speaker"]),
        "take_x_noise": table(df, ["take", "noise"]).sort_values(["take", "noise"]),
        "speaker_x_noise": table(df, ["speaker", "noise"]).sort_values(["speaker", "noise"]),
        "intent": df.groupby("noise").agg(intent_acc=("intent_ok", "mean"), n=("intent_ok", "size")).reset_index(),
    }
    pd.set_option("display.width", 200)
    for name, t in tabs.items():
        print(f"\n## {name}\n{t.to_string(index=False)}")

    worst = df[df["error"].isna()].nlargest(15, "wer")[
        ["clip_id", "speaker", "take", "noise", "snr_db", "distance_m", "wer", "number_mismatch", "text_ref", "hyp"]
    ]
    print(f"\n## worst rows\n{worst.to_string(index=False)}")

    out = csv.with_name(csv.stem + "_breakdowns.csv")
    with out.open("w") as fh:
        for name, t in tabs.items():
            fh.write(f"### {name}\n")
            t.to_csv(fh, index=False)
            fh.write("\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
