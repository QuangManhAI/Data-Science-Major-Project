"""Transcribe Gold Train/Val/Test with LoRA v2 ASR, package Colab NLU bundle, and benchmark 3 NLU baselines.

Generates:
  1. `data/nlu/gold_asr_v2_transcripts.csv` — Batched LoRA v2 ASR transcripts across
     Gold Train (clean_1m, babble_10dB_2m), Gold Val (clean_1m, babble_10dB_2m),
     and Gold Test (clean_1m, babble_20dB_1m, babble_10dB_2m, babble_5dB_3m).
  2. `data/nlu/nlu_colab_bundle.zip` — Self-contained bundle (<1 MB) for Colab PhoBERT v2 training.
  3. `data/audio/artifacts/evaluation/nlu_baselines_gold_v2_asr.json` — Metrics for:
       - Baseline 1: Rule-Based (`sim_vision/python/nlu/nlu.py::Nlu("rule")`)
       - Baseline 2: TF-IDF (1-2 gram) + Balanced Logistic Regression
       - Baseline 3: Existing G19 PhoBERT (`models_finetuned/phobert-intent/`)

Usage:
  .\\.venv\\Scripts\\python.exe src/data/nlu/benchmark_nlu_baselines.py
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

REPO = Path(__file__).resolve().parents[3]
SIM_PY = REPO / "sim_vision" / "python"
if str(SIM_PY) not in sys.path:
    sys.path.insert(0, str(SIM_PY))

from nlu import config as nlu_config  # noqa: E402
from nlu.nlu import Nlu  # noqa: E402
from nlu.phobert_intent import PhoBertIntent  # noqa: E402
from voice import audio_sim, config as voice_config  # noqa: E402
from voice.text_norm import normalize  # noqa: E402

GOLD_SPLITS = REPO / "data" / "audio" / "gold" / "splits"
MERGED_ASR_DIR = REPO / "models" / "PhoASR-whisper-small-hospital-merged"
SEED_CSV = REPO / "data" / "nlu" / "seed.csv"
OUT_TRANSCRIPTS_CSV = REPO / "data" / "nlu" / "gold_asr_v2_transcripts.csv"
OUT_BUNDLE_ZIP = REPO / "data" / "nlu" / "nlu_colab_bundle.zip"
OUT_METRICS_JSON = REPO / "data" / "audio" / "artifacts" / "evaluation" / "nlu_baselines_gold_v2_asr.json"


@dataclass(frozen=True)
class AcousticCond:
    name: str
    distance_m: float
    noise: str
    snr_db: float


COND_CLEAN = AcousticCond("clean_1m", 1.0, "none", 30.0)
COND_20DB = AcousticCond("babble_20dB_1m", 1.0, "babble", 20.0)
COND_10DB = AcousticCond("babble_10dB_2m", 2.0, "babble", 10.0)
COND_5DB = AcousticCond("babble_5dB_3m", 3.0, "babble", 5.0)

SPLIT_CONDS: dict[str, tuple[AcousticCond, ...]] = {
    "train": (COND_CLEAN, COND_10DB),
    "validation": (COND_CLEAN, COND_10DB),
    "test": (COND_CLEAN, COND_20DB, COND_10DB, COND_5DB),
}


def cond_seed(clip_id: str, cond: AcousticCond) -> int:
    return zlib.crc32(f"0:{clip_id}:{cond.distance_m}:{cond.snr_db}:{cond.noise}".encode())


def load_gold_split(split: str) -> list[dict]:
    meta = GOLD_SPLITS / split / "metadata.csv"
    rows = list(csv.DictReader(meta.open("r", encoding="utf-8", newline="")))
    for r in rows:
        y, sr = sf.read(str(REPO / r["audio_path"]), dtype="float32", always_2d=True)
        assert sr == voice_config.SAMPLE_RATE
        r["_audio"] = y.mean(axis=1).astype(np.float32)
    return rows


def render_split_condition(rows: list[dict], cond: AcousticCond) -> list[np.ndarray]:
    """Mix split-internal babble deterministically (zero cross-split speaker leakage)."""
    by_spk: dict[str, list[np.ndarray]] = {}
    for r in rows:
        by_spk.setdefault(r["physical_speaker_id"], []).append(r["_audio"])

    rendered: list[np.ndarray] = []
    for r in rows:
        rng = np.random.default_rng(cond_seed(r["sample_id"], cond))
        if cond.noise == "none":
            y_out, _ = audio_sim.render(r["_audio"], cond.distance_m, cond.snr_db, "none", rng)
            rendered.append(y_out)
            continue

        others = [a for spk, arrs in by_spk.items() if spk != r["physical_speaker_id"] for a in arrs]

        def noise_fn(_noise: str, n: int, local_rng: np.random.Generator) -> np.ndarray:
            k = min(int(local_rng.integers(audio_sim.BABBLE_MIN, audio_sim.BABBLE_MAX + 1)), len(others))
            picks = sorted(local_rng.choice(len(others), size=k, replace=False))
            return audio_sim.make_babble([others[i] for i in picks], n, local_rng)

        y_out, _ = audio_sim.render(r["_audio"], cond.distance_m, cond.snr_db, "babble", rng, noise_fn=noise_fn)
        rendered.append(y_out)
    return rendered


def transcribe_batches(
    model: AutoModelForSpeechSeq2Seq,
    processor: AutoProcessor,
    audios: list[np.ndarray],
    device: str,
    dtype: torch.dtype,
    batch_size: int = 16,
) -> list[str]:
    preds: list[str] = []
    for start in range(0, len(audios), batch_size):
        chunk = audios[start : start + batch_size]
        feats = processor(chunk, sampling_rate=16000, return_tensors="pt", padding="longest").input_features.to(
            device=device, dtype=dtype
        )
        with torch.inference_mode():
            ids = model.generate(feats, language="vi", task="transcribe", max_new_tokens=64, use_cache=True)
        preds.extend([t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)])
    return preds


def generate_or_load_transcripts(split_data: dict[str, list[dict]]) -> list[dict]:
    """Produce all Gold Train/Val/Test LoRA v2 ASR transcripts in batched FP16."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading merged LoRA v2 ASR from {MERGED_ASR_DIR} on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(str(MERGED_ASR_DIR), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(MERGED_ASR_DIR), local_files_only=True, dtype=dtype).to(device).eval()

    records: list[dict] = []
    for split, rows in split_data.items():
        for cond in SPLIT_CONDS[split]:
            print(f"  Transcribing {split:10s} [{cond.name:15s}] ({len(rows)} clips)...")
            audios = render_split_condition(rows, cond)
            hyps = transcribe_batches(model, processor, audios, device, dtype, batch_size=16)
            for r, hyp in zip(rows, hyps):
                records.append(
                    {
                        "split": split,
                        "condition": cond.name,
                        "sample_id": r["sample_id"],
                        "physical_speaker_id": r["physical_speaker_id"],
                        "recording_mode": r["recording_mode"],
                        "region": r["region"],
                        "intent": r["intent"],
                        "transcript_gt": r["transcript_final"],
                        "asr_hyp": hyp,
                    }
                )

    OUT_TRANSCRIPTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "condition",
        "sample_id",
        "physical_speaker_id",
        "recording_mode",
        "region",
        "intent",
        "transcript_gt",
        "asr_hyp",
    ]
    with OUT_TRANSCRIPTS_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    print(f"Saved {len(records)} transcript rows -> {OUT_TRANSCRIPTS_CSV}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def build_colab_bundle() -> None:
    """Package lightweight <1 MB ZIP for notebooks/06_phobert_nlu_hospital_colab_optuna.ipynb."""
    OUT_BUNDLE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack = [
        (SEED_CSV, "seed.csv"),
        (OUT_TRANSCRIPTS_CSV, "gold_asr_v2_transcripts.csv"),
        (SIM_PY / "voice" / "hospital_map.json", "hospital_map.json"),
        (SIM_PY / "nlu" / "asr_noise.py", "asr_noise.py"),
        (SIM_PY / "nlu" / "vi_numbers.py", "vi_numbers.py"),
        (REPO / "docs" / "kich_ban_thu_am.md", "kich_ban_thu_am.md"),
    ]
    with zipfile.ZipFile(OUT_BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_pack:
            if src.is_file():
                zf.write(src, arcname)
    print(f"Packaged Colab NLU bundle: {OUT_BUNDLE_ZIP} ({OUT_BUNDLE_ZIP.stat().st_size / 1024:.1f} KB)")


def eval_predictions(y_true: list[str], y_pred: list[str], labels_19: list[str]) -> dict:
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro19 = f1_score(y_true, y_pred, labels=labels_19, average="macro", zero_division=0) * 100.0
    weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    unk_rate = sum(p == "unknown" for p in y_pred) / max(len(y_pred), 1) * 100.0
    rep = classification_report(y_true, y_pred, labels=labels_19, output_dict=True, zero_division=0)
    per_intent_f1 = {k: round(rep[k]["f1-score"] * 100.0, 2) for k in labels_19}

    confused = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    top_err = [{"true": t, "pred": p, "count": cnt} for (t, p), cnt in confused.most_common(8)]
    return {
        "n": len(y_true),
        "accuracy_pct": round(acc, 2),
        "macro_f1_19_pct": round(macro19, 2),
        "weighted_f1_pct": round(weighted, 2),
        "unknown_rate_pct": round(unk_rate, 2),
        "per_intent_f1_pct": per_intent_f1,
        "top_confusions": top_err,
    }


def main() -> None:
    split_data = {s: load_gold_split(s) for s in ("train", "validation", "test")}
    records = generate_or_load_transcripts(split_data)
    build_colab_bundle()

    by_split_cond: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        by_split_cond.setdefault((rec["split"], rec["condition"]), []).append(rec)

    labels_19 = sorted({r["intent"] for r in split_data["train"]})
    assert len(labels_19) == 19

    # Baseline 2 training set (STRICTLY Train + seed.csv — 0 Val/Test leakage)
    seed_rows = list(csv.DictReader(SEED_CSV.open("r", encoding="utf-8", newline="")))
    train_texts, train_labels = [], []
    for sr in seed_rows:
        # Strip placeholders so TF-IDF sees realistic slot tokens from clean text
        txt = sr["text"].replace("{department}", "tim mạch").replace("{room}", "101").replace("{room_name}", "siêu âm")
        train_texts.append(normalize(txt))
        train_labels.append(sr["intent"])
    for cond_name in ("clean_1m", "babble_10dB_2m"):
        for r in by_split_cond[("train", cond_name)]:
            train_texts.append(normalize(r["asr_hyp"]))
            train_labels.append(r["intent"])
    # Also include exact clean GT of Gold Train once
    for r in split_data["train"]:
        train_texts.append(normalize(r["transcript_final"]))
        train_labels.append(r["intent"])

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X_tr = vec.fit_transform(train_texts)
    clf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr, train_labels)

    rule_nlu = Nlu("rule")
    phobert_device = "cuda" if torch.cuda.is_available() else "cpu"
    g19_phobert = PhoBertIntent(nlu_config.PHOBERT_FT_DIR, device=phobert_device)
    g19_nlu = Nlu("phobert", model=g19_phobert, segment=lambda s: s)

    eval_tiers = {
        "validation": [
            ("gt_clean", lambda r: r["transcript_gt"], by_split_cond[("validation", "clean_1m")]),
            ("asr_clean_1m", lambda r: r["asr_hyp"], by_split_cond[("validation", "clean_1m")]),
            ("asr_babble_10dB_2m", lambda r: r["asr_hyp"], by_split_cond[("validation", "babble_10dB_2m")]),
        ],
        "test": [
            ("gt_clean", lambda r: r["transcript_gt"], by_split_cond[("test", "clean_1m")]),
            ("asr_clean_1m", lambda r: r["asr_hyp"], by_split_cond[("test", "clean_1m")]),
            ("asr_babble_20dB_1m", lambda r: r["asr_hyp"], by_split_cond[("test", "babble_20dB_1m")]),
            ("asr_babble_10dB_2m", lambda r: r["asr_hyp"], by_split_cond[("test", "babble_10dB_2m")]),
            ("asr_babble_5dB_3m", lambda r: r["asr_hyp"], by_split_cond[("test", "babble_5dB_3m")]),
        ],
    }

    results: dict = {
        "asr_model": "models/PhoASR-whisper-small-hospital-merged (LoRA v2)",
        "segmentation_note_windows": "Windows offline eval has no Java/VnCoreNLP; G19 PhoBERT evaluated on normalized unsegmented text (Colab v2 uses RDRSegmenter).",
        "dataset_counts": {
            "seed_csv": len(seed_rows),
            "seed_intents": dict(Counter(r["intent"] for r in seed_rows)),
            "gold_train": dict(Counter(r["intent"] for r in split_data["train"])),
            "gold_validation": dict(Counter(r["intent"] for r in split_data["validation"])),
            "gold_test": dict(Counter(r["intent"] for r in split_data["test"])),
        },
        "baselines": {"rule": {}, "tfidf_logreg": {}, "phobert_g19": {}},
    }

    print("\n=== NLU BASELINE BENCHMARK SUMMARY (GOLD SPLITS + LORA V2 ASR) ===")
    for split, tier_list in eval_tiers.items():
        results["baselines"]["rule"][split] = {}
        results["baselines"]["tfidf_logreg"][split] = {}
        results["baselines"]["phobert_g19"][split] = {}
        print(f"\n[{split.upper()}]")
        for tier_name, text_fn, rows in tier_list:
            y_true = [r["intent"] for r in rows]
            texts = [text_fn(r) for r in rows]

            pred_rule = [rule_nlu.understand(t).intent for t in texts]

            X_te = vec.transform([normalize(t) for t in texts])
            probs = clf.predict_proba(X_te)
            pred_tfidf = [
                clf.classes_[int(np.argmax(p))] if float(np.max(p)) >= 0.35 else "unknown"
                for p in probs
            ]

            pred_g19 = []
            for t in texts:
                res = g19_nlu.understand(t)
                pred_g19.append(res.intent if res.intent_conf >= g19_phobert.threshold else "unknown")

            m_rule = eval_predictions(y_true, pred_rule, labels_19)
            m_tfidf = eval_predictions(y_true, pred_tfidf, labels_19)
            m_g19 = eval_predictions(y_true, pred_g19, labels_19)

            results["baselines"]["rule"][split][tier_name] = m_rule
            results["baselines"]["tfidf_logreg"][split][tier_name] = m_tfidf
            results["baselines"]["phobert_g19"][split][tier_name] = m_g19

            print(
                f"  {tier_name:19s} | "
                f"Rule: Acc={m_rule['accuracy_pct']:5.2f}% F1={m_rule['macro_f1_19_pct']:5.2f}% | "
                f"TFIDF: Acc={m_tfidf['accuracy_pct']:5.2f}% F1={m_tfidf['macro_f1_19_pct']:5.2f}% | "
                f"G19-PhoBERT: Acc={m_g19['accuracy_pct']:5.2f}% F1={m_g19['macro_f1_19_pct']:5.2f}%"
            )

    OUT_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved NLU baseline benchmark -> {OUT_METRICS_JSON}")


if __name__ == "__main__":
    main()
