"""So sánh đầu-cuối: STT cũ + PhoBERT vs STT mới (TDV/PhoASR-whisper-small-hospital-vi) + PhoBERT
trên cùng 1,440 mẫu âm thanh (40 clip ref_verified × 36 điều kiện SNR/khoảng cách/ồn, seed=0).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO = Path("/Users/quangmanh/Project/Data-Science-Major-Project")
sys.path.insert(0, str(REPO / "sim_vision" / "python"))

from voice import audio_sim, config as vcfg
from voice.eval_stt import Condition, condition_seed, corpus_wer, score as stt_score
from voice.stt_server import ClipStore, read_manifest
from nlu.eval_nlu import condition as snr_group, macro_f1, mcnemar_test, metrics, per_class, run as nlu_run
from nlu.nlu import Nlu

OUT_DIR = Path("/Users/quangmanh/.gemini/antigravity-cli/brain/18b3ec73-ad08-4bf7-9205-5e5366c98c7f/scratch/stt_bert_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NEW_STT_DIR = REPO / "models_finetuned" / "PhoASR-whisper-small-hospital-vi"
OLD_STT_CSV = REPO / "sim_vision" / "reports" / "stt_eval_20261021_224132.csv"
TEST_STT_CSV = REPO / "data" / "nlu" / "test_stt.csv"
TEST_REF_CSV = REPO / "data" / "nlu" / "test_ref.csv"


def transcribe_all(df: pd.DataFrame, batch_size: int = 16) -> list[str]:
    cache_csv = OUT_DIR / "new_stt_hyps.csv"
    if cache_csv.exists():
        cdf = pd.read_csv(cache_csv)
        if len(cdf) == len(df):
            print(f"Loaded {len(cdf)} cached new STT hypotheses from {cache_csv}")
            return cdf["hyp_new"].fillna("").tolist()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading new STT from {NEW_STT_DIR} on {device}...", flush=True)
    processor = WhisperProcessor.from_pretrained(str(NEW_STT_DIR))
    model = WhisperForConditionalGeneration.from_pretrained(str(NEW_STT_DIR)).to(device).eval()

    manifest = read_manifest(vcfg.manifest_path())
    store = ClipStore(manifest, vcfg.wav_dir(), vcfg.DATA_DIR / "noise")

    hyps: list[str] = [""] * len(df)
    t0 = time.perf_counter()
    n = len(df)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        audios = []
        for idx in range(start, end):
            row = df.iloc[idx]
            c = Condition(float(row["distance_m"]), float(row["snr_db"]), str(row["noise"]))
            cid = str(row["clip_id"])
            rng = np.random.default_rng(condition_seed(0, cid, c))
            audio, _ = audio_sim.render(store.speech(cid), c.distance_m, c.snr_db, c.noise, rng, store.noise_fn(cid))
            audios.append(audio)
        feats = processor(audios, sampling_rate=vcfg.SAMPLE_RATE, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats, language="vi", task="transcribe", num_beams=1)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        for j, txt in enumerate(texts):
            hyps[start + j] = txt.strip()
        if (end % 160 == 0) or end == n:
            el = time.perf_counter() - t0
            rate = end / max(el, 1e-6)
            eta = (n - end) / max(rate, 1e-6)
            print(f"  STT {end}/{n} ({end/n:.0%}) - {el:.1f}s elapsed, ETA {eta:.1f}s", flush=True)

    pd.DataFrame({"id": df["id"], "clip_id": df["clip_id"], "hyp_new": hyps}).to_csv(cache_csv, index=False)
    return hyps


def main() -> None:
    df = pd.read_csv(TEST_STT_CSV)
    old_eval = pd.read_csv(OLD_STT_CSV)
    old_ref_map = old_eval.drop_duplicates("clip_id").set_index("clip_id")["text_ref"].to_dict()
    df["text_ref"] = df["clip_id"].map(old_ref_map)
    df["hyp_old"] = df["text"].fillna("")

    # 1. Run new STT
    df["hyp_new"] = transcribe_all(df, batch_size=16)

    # 2. Score WER / CER for both old & new STT
    for tag, col in (("old", "hyp_old"), ("new", "hyp_new")):
        scores = [stt_score(r, h) for r, h in zip(df["text_ref"], df[col])]
        sdf = pd.DataFrame(scores)
        for k in ("wer", "cer", "word_errors", "ref_words", "char_errors", "ref_chars"):
            df[f"{tag}_{k}"] = sdf[k].to_numpy()

    def c_wer(g: pd.DataFrame, tag: str) -> float:
        return float(g[f"{tag}_word_errors"].sum() / g[f"{tag}_ref_words"].sum())

    def c_cer(g: pd.DataFrame, tag: str) -> float:
        return float(g[f"{tag}_char_errors"].sum() / g[f"{tag}_ref_chars"].sum())

    # 3. Run PhoBERT (v2, current models_finetuned/phobert-intent) & Rule on old STT, new STT, and test_ref
    print("Loading NLU engines (PhoBERT & Rule)...", flush=True)
    from nlu import config as ncfg
    from nlu.phobert_intent import PhoBertIntent
    from nlu.segment import segment

    bert_model = PhoBertIntent()
    nlu_bert = Nlu("phobert", bert_model, segment)
    nlu_rule = Nlu("rule")
    bert_thr = bert_model.threshold
    rule_thr = ncfg.CONF_THRESHOLD_DEFAULT

    for tag, col in (("old", "hyp_old"), ("new", "hyp_new")):
        rb = nlu_run(nlu_bert.understand, df[col].tolist(), bert_thr)
        rr = nlu_run(nlu_rule.understand, df[col].tolist(), rule_thr)
        for mode_name, r in (("bert", rb), ("rule", rr)):
            p = f"{tag}_{mode_name}"
            df[f"{p}_pred"] = r["pred"].to_numpy()
            df[f"{p}_conf"] = r["conf"].to_numpy()
            df[f"{p}_clarify"] = r["clarify"].to_numpy()
            df[f"{p}_ms"] = r["nlu_ms"].to_numpy()
            df[f"{p}_ok"] = df[f"{p}_pred"] == df["intent"]

    df.to_csv(OUT_DIR / "compare_full.csv", index=False)

    # Also evaluate current PhoBERT on test_ref.csv (95 rows)
    ref_df = pd.read_csv(TEST_REF_CSV)
    rb_ref = nlu_run(nlu_bert.understand, ref_df["text"].fillna("").tolist(), bert_thr)
    ref_df["phobert_pred"] = rb_ref["pred"].to_numpy()
    ref_df["phobert_conf"] = rb_ref["conf"].to_numpy()
    ref_df["phobert_clarify"] = rb_ref["clarify"].to_numpy()
    ref_df["phobert_ms"] = rb_ref["nlu_ms"].to_numpy()
    ref_df["phobert_ok"] = ref_df["phobert_pred"] == ref_df["intent"]

    # 4. Print comprehensive report
    lines = []
    lines.append("# So sánh: STT cũ + PhoBERT vs STT mới (`TDV/PhoASR-whisper-small-hospital-vi`) + PhoBERT")
    lines.append("")
    lines.append(f"- Tập test: **1,440 mẫu** (40 clip `ref_verified=True` × 36 điều kiện khoảng cách/SNR/ồn, cùng `seed=0`).")
    lines.append(f"- PhoBERT: `models_finetuned/phobert-intent` (v2, 2026-11-14, ngưỡng 0.6).")
    lines.append(f"- Trên `test_ref.csv` sạch ({len(ref_df)} câu): PhoBERT Acc = **{(ref_df['phobert_ok'].mean()):.1%}**, Macro-F1 = **{macro_f1(ref_df['intent'], ref_df['phobert_pred']):.3f}**.")
    lines.append("")

    # Overall table
    lines.append("## 1. Tổng hợp toàn tập (n = 1,440)")
    lines.append("")
    lines.append("| Pipeline | STT WER | STT CER | NLU Accuracy | NLU Macro-F1 [95% CI] | Recall `cap_cuu` (n=72) | Tỉ lệ clarify |")
    lines.append("| :-- | --: | --: | --: | :-- | --: | --: |")

    for label, stt_tag, mode in [
        ("STT cũ + PhoBERT", "old", "bert"),
        ("STT mới + PhoBERT", "new", "bert"),
        ("STT cũ + Luật", "old", "rule"),
        ("STT mới + Luật", "new", "rule"),
    ]:
        tmp = df.rename(columns={
            f"{stt_tag}_{mode}_pred": "m_pred",
            f"{stt_tag}_{mode}_clarify": "m_clarify",
            f"{stt_tag}_{mode}_ms": "m_ms",
        })
        m = metrics(tmp, "m", with_ci=True)
        lines.append(
            f"| **{label}** | {c_wer(df, stt_tag):.1%} | {c_cer(df, stt_tag):.1%} | "
            f"{m['accuracy']:.1%} | {m['macro_f1']:.3f} [{m['f1_lo']:.3f}, {m['f1_hi']:.3f}] | "
            f"{m['recall_cap_cuu']:.1%} ({int((df['intent']=='cap_cuu').sum())}) | {m['clarify_rate']:.1%} |"
        )
    lines.append("")

    mc_bert = mcnemar_test(df["old_bert_ok"].to_numpy(), df["new_bert_ok"].to_numpy())
    lines.append(f"**McNemar (STT cũ+BERT vs STT mới+BERT)**: cũ đúng / mới sai (`b`) = **{mc_bert['b']}**, cũ sai / mới đúng (`c`) = **{mc_bert['c']}**, `p = {mc_bert['p']:.3g}`.")
    lines.append("")

    # By SNR
    lines.append("## 2. Theo mức nhiễu (SNR)")
    lines.append("")
    lines.append("| SNR | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT | Recall `cap_cuu` cũ→mới | McNemar b/c, p |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    snr_s = snr_group(df)
    for k in ["sạch", "30 dB", "20 dB", "10 dB", "5 dB"]:
        g = df[snr_s == k]
        if len(g) == 0:
            continue
        cc = g[g["intent"] == "cap_cuu"]
        rc_old = (cc["old_bert_pred"] == "cap_cuu").mean()
        rc_new = (cc["new_bert_pred"] == "cap_cuu").mean()
        mc = mcnemar_test(g["old_bert_ok"].to_numpy(), g["new_bert_ok"].to_numpy())
        lines.append(
            f"| {k} | {len(g)} | {c_wer(g, 'old'):.1%} | {c_wer(g, 'new'):.1%} | "
            f"{g['old_bert_ok'].mean():.1%} | {g['new_bert_ok'].mean():.1%} | "
            f"{macro_f1(g['intent'], g['old_bert_pred']):.3f} | {macro_f1(g['intent'], g['new_bert_pred']):.3f} | "
            f"{rc_old:.1%} → {rc_new:.1%} | {mc['b']}/{mc['c']}, {mc['p']:.3g} |"
        )
    lines.append("")

    # By distance
    lines.append("## 3. Theo khoảng cách")
    lines.append("")
    lines.append("| Khoảng cách | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT | Recall `cap_cuu` cũ→mới |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: | --: | --: |")
    for d_val, g in df.groupby("distance_m"):
        cc = g[g["intent"] == "cap_cuu"]
        rc_old = (cc["old_bert_pred"] == "cap_cuu").mean()
        rc_new = (cc["new_bert_pred"] == "cap_cuu").mean()
        lines.append(
            f"| {d_val:g} m | {len(g)} | {c_wer(g, 'old'):.1%} | {c_wer(g, 'new'):.1%} | "
            f"{g['old_bert_ok'].mean():.1%} | {g['new_bert_ok'].mean():.1%} | "
            f"{macro_f1(g['intent'], g['old_bert_pred']):.3f} | {macro_f1(g['intent'], g['new_bert_pred']):.3f} | "
            f"{rc_old:.1%} → {rc_new:.1%} |"
        )
    lines.append("")

    # By noise type
    lines.append("## 4. Theo loại nhiễu")
    lines.append("")
    lines.append("| Loại ồn | n | WER cũ | WER mới | Acc cũ+BERT | Acc mới+BERT | F1 cũ+BERT | F1 mới+BERT |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: | --: |")
    for n_val, g in df.groupby("noise"):
        lines.append(
            f"| {n_val} | {len(g)} | {c_wer(g, 'old'):.1%} | {c_wer(g, 'new'):.1%} | "
            f"{g['old_bert_ok'].mean():.1%} | {g['new_bert_ok'].mean():.1%} | "
            f"{macro_f1(g['intent'], g['old_bert_pred']):.3f} | {macro_f1(g['intent'], g['new_bert_pred']):.3f} |"
        )
    lines.append("")

    # Per-class F1
    lines.append("## 5. F1 từng lớp (STT cũ+BERT vs STT mới+BERT)")
    lines.append("")
    lines.append("| Intent | n | F1 cũ+BERT | F1 mới+BERT | Chênh lệch |")
    lines.append("| :-- | --: | --: | --: | --: |")
    labels = sorted(set(df["intent"]))
    from sklearn.metrics import f1_score
    f1_old = f1_score(df["intent"], df["old_bert_pred"], average=None, labels=labels, zero_division=0)
    f1_new = f1_score(df["intent"], df["new_bert_pred"], average=None, labels=labels, zero_division=0)
    for lb, fo, fn in zip(labels, f1_old, f1_new):
        cnt = int((df["intent"] == lb).sum())
        lines.append(f"| {lb} | {cnt} | {fo:.3f} | {fn:.3f} | {fn - fo:+.3f} |")
    lines.append("")

    # Remaining errors breakdown
    both_wrong = df[~df["old_bert_ok"] & ~df["new_bert_ok"]]
    fixed = df[~df["old_bert_ok"] & df["new_bert_ok"]]
    regressed = df[df["old_bert_ok"] & ~df["new_bert_ok"]]
    lines.append("## 6. Phân tích ca thay đổi & lỗi còn lại")
    lines.append(f"- STT mới **cứu đúng** (cũ sai → mới đúng): **{len(fixed)}** câu")
    lines.append(f"- STT mới **làm hỏng** (cũ đúng → mới sai): **{len(regressed)}** câu")
    lines.append(f"- Cả hai cùng sai: **{len(both_wrong)}** câu")
    lines.append("")
    lines.append("### Top clip bị sai nhiều nhất trên STT mới + BERT:")
    err_new = df[~df["new_bert_ok"]].groupby(["clip_id", "intent", "text_ref"]).size().sort_values(ascending=False).head(8)
    for (cid, intent, tref), cnt in err_new.items():
        sub = df[(df["clip_id"] == cid) & (~df["new_bert_ok"])]
        top_pred = sub["new_bert_pred"].value_counts().index[0]
        ex_hyp = sub["hyp_new"].iloc[0]
        lines.append(f"- `{cid}` ({intent}, sai **{cnt}/36**): gốc *\"{tref}\"* → STT mới vd: *\"{ex_hyp}\"* → BERT đoán `{top_pred}`")
    lines.append("")

    report = "\n".join(lines)
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
