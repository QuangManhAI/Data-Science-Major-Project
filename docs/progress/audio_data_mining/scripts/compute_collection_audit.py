"""Audits all 1,553 raw voice recordings on `feat/data` (read-only).

Combines:
  1. PyAV packet-tolerant audio decoding (detecting mislabelled WebM/Opus or AAC `.wav`
     files, truncated ADTS packets, exact PCM-MD5 duplicates, and missing processed WAVs).
  2. Acoustic signal profiling (duration, speech/lead/trail silence, boundary truncation,
     pre-norm speech RMS, peak, clipping, SNR, effective bandwidth, median F0).
  3. Cross-audit of Medallion silver/quarantine manifests (NFD-vs-NFC path bugs, missing batches
     B7/B8/M50/F50, wrong/blank script references, withdrawn/synthetic exclusions).
  4. Batched GPU `PhoASR-whisper-small` discrepancy scoring on RTX 4060 (`float16`).

Outputs (exclusively inside `docs/progress/audio_data_mining/cache/`):
  - `collection_phase_audit_1553.csv`
  - `collection_phase_summary_stats.json`
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import jiwer
import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ROOT = Path(__file__).resolve().parents[4]
RAW_ROOT = ROOT / "data" / "audio" / "bronze" / "real_voice"
PROC_ROOT = ROOT / "data" / "audio" / "silver" / "wav" / "real_voice"
STT_DATASETS = ROOT / "data" / "audio" / "silver" / "manifests"
QUARANTINE_EXCLUDED = ROOT / "data" / "audio" / "quarantine" / "excluded" / "metadata.csv"
MODEL_DIR = ROOT / "models" / "PhoASR-whisper-small"

OUT_DIR = Path(__file__).resolve().parents[1] / "cache"
SCRIPTS_PATH = OUT_DIR / "voice_scripts_ref.json"
OUT_CSV = OUT_DIR / "collection_phase_audit_1553.csv"
OUT_JSON = OUT_DIR / "collection_phase_summary_stats.json"

AUDIO_EXT = {".wav", ".m4a", ".aac", ".mp3", ".webm", ".flac", ".ogg"}
SR = 16000
TARGET_SPEECH_RMS = -23.0
PEAK_LIMIT = -1.0

SCRIPTS = json.loads(SCRIPTS_PATH.read_text(encoding="utf-8-sig"))["scripts"]
LOOKUP = {
    sk: {item["code"]: item for item in items}
    for sk, items in SCRIPTS.items()
}

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def num_to_words(n: int) -> str:
    if n < 10:
        return DIGITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        head = "mười" if tens == 1 else f"{DIGITS[tens]} mươi"
        tail = {
            0: "",
            1: " mốt" if tens > 1 else " một",
            4: " tư" if tens > 1 else " bốn",
            5: " lăm",
        }.get(unit, f" {DIGITS[unit]}")
        return head + tail
    if n < 1000:
        hund, rest = divmod(n, 100)
        if rest == 0:
            return f"{DIGITS[hund]} trăm"
        return f"{DIGITS[hund]} trăm " + (
            f"linh {DIGITS[rest]}" if rest < 10 else num_to_words(rest)
        )
    return " ".join(DIGITS[int(c)] for c in str(n))


def normalize_text(text: str) -> str:
    """Acoustic-fair Vietnamese normalizer (NFC, lower, digits->words, le->linh)."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"\d+", lambda m: f" {num_to_words(int(m.group()))} ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\blẻ\b", "linh", t)
    return re.sub(r"\s+", " ", t).strip()


def load_manifest_index() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load `feat/data` CSV rows keyed both by raw string and NFC-normalized raw_path."""
    exact_idx: dict[str, dict[str, Any]] = {}
    nfc_idx: dict[str, dict[str, Any]] = {}
    buckets = ("pending_review", "pending_transcripts", "excluded", "unannotated")
    for bucket in buckets:
        csv_path = QUARANTINE_EXCLUDED if bucket == "excluded" else STT_DATASETS / bucket / "metadata.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                raw_p = (row.get("raw_path") or "").strip()
                if not raw_p:
                    continue
                rec = dict(row)
                rec["_bucket"] = bucket
                exact_idx[raw_p] = rec
                nfc_idx[unicodedata.normalize("NFC", raw_p)] = rec
    return exact_idx, nfc_idx


EXACT_MAN, NFC_MAN = load_manifest_index()

PROC_SET = {
    unicodedata.normalize("NFC", p.relative_to(PROC_ROOT).as_posix())
    for p in PROC_ROOT.rglob("*.wav")
    if p.is_file()
}


def decode_pyav(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Decode any audio container to 16kHz mono int16 using packet-tolerant PyAV."""
    meta: dict[str, Any] = {
        "true_container": "unknown",
        "true_codec": "unknown",
        "src_sr": 0,
        "src_channels": 0,
        "corrupted_packets": 0,
        "decode_error": False,
    }
    pcm = np.zeros(0, dtype=np.int16)
    try:
        with av.open(str(path)) as container:
            meta["true_container"] = container.format.name
            if not container.streams.audio:
                meta["decode_error"] = True
                return meta, pcm
            stream = container.streams.audio[0]
            meta["true_codec"] = stream.codec_context.name or "unknown"
            meta["src_sr"] = int(stream.codec_context.sample_rate or stream.rate or 0)
            meta["src_channels"] = int(stream.codec_context.channels or 1)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
            chunks = []
            for packet in container.demux(stream):
                try:
                    for frame in packet.decode():
                        for rf in resampler.resample(frame):
                            arr = rf.to_ndarray()
                            chunks.append(arr.reshape(-1))
                except Exception:
                    meta["corrupted_packets"] += 1
            try:
                for rf in resampler.resample(None):
                    arr = rf.to_ndarray()
                    chunks.append(arr.reshape(-1))
            except Exception:
                pass
            if chunks:
                pcm = np.concatenate(chunks).astype(np.int16, copy=False)
            else:
                meta["decode_error"] = True
    except Exception:
        meta["decode_error"] = True
    return meta, pcm


def f0_track(x: np.ndarray, frames_start: np.ndarray) -> float:
    """Median F0 (Hz) over voiced speech frames via normalized autocorrelation (70-500 Hz)."""
    win = int(0.04 * SR)
    lo, hi = SR // 500, SR // 70
    vals = []
    if len(frames_start) == 0:
        return float("nan")
    step = max(1, len(frames_start) // 60)
    for start in frames_start[::step]:
        seg = x[start : start + win]
        if len(seg) < win:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[win - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.5:
            vals.append(SR / lag)
    return float(np.median(vals)) if vals else float("nan")


def measure_acoustics(pcm: np.ndarray) -> dict[str, Any]:
    """Compute acoustic metrics matching EDA definitions before any gain adjustment."""
    if len(pcm) < int(0.05 * SR):
        return {
            "duration_s": round(len(pcm) / SR, 3),
            "rms_dbfs": -120.0,
            "speech_rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "clip_ratio": 0.0,
            "snr_db": 0.0,
            "lead_silence_s": 0.0,
            "trail_silence_s": 0.0,
            "speech_duration_s": 0.0,
            "silence_ratio": 1.0,
            "is_start_truncated": True,
            "is_end_truncated": True,
            "needed_gain_db": 0.0,
            "bandwidth_hz": 0.0,
            "f0_median_hz": float("nan"),
        }
    x = pcm.astype(np.float32) / 32768.0
    dur = len(x) / SR
    hop, win = int(0.010 * SR), int(0.025 * SR)
    n = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx]
    db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-10)
    p10, p95 = np.percentile(db, 10), np.percentile(db, 95)
    speech = db > max(p95 - 25.0, p10 + 6.0)
    on = np.flatnonzero(speech)
    first, last = (int(on[0]), int(on[-1])) if len(on) else (0, n - 1)
    lead_sil = round(first * hop / SR, 3)
    trail_sil = round(max(0.0, dur - (last * hop + win) / SR), 3)
    speech_dur = round((last - first) * hop / SR + win / SR, 3)
    speech_rms = (
        float(10.0 * np.log10(np.mean(fr[speech] ** 2) + 1e-10))
        if speech.any()
        else -120.0
    )
    peak = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-10))
    rms_all = float(10.0 * np.log10(np.mean(x ** 2) + 1e-10))
    needed_gain = (
        0.0
        if peak < -45.0
        else round(min(TARGET_SPEECH_RMS - speech_rms, PEAK_LIMIT - peak), 2)
    )

    spec = np.abs(np.fft.rfft(x[: SR * 30])) ** 2
    k = len(spec) // 400
    if k > 0:
        bands = 10.0 * np.log10(spec[: k * 400].reshape(400, -1).mean(axis=1) + 1e-12)
        bw = float((np.flatnonzero(bands > bands.max() - 60.0).max() + 1) * (SR / 2.0) / 400.0)
    else:
        bw = 0.0

    return {
        "duration_s": round(dur, 3),
        "rms_dbfs": round(rms_all, 2),
        "speech_rms_dbfs": round(speech_rms, 2),
        "peak_dbfs": round(peak, 2),
        "clip_ratio": round(float(np.mean(np.abs(x) >= 0.999)), 5),
        "snr_db": round(float(p95 - p10), 2),
        "lead_silence_s": lead_sil,
        "trail_silence_s": trail_sil,
        "speech_duration_s": speech_dur,
        "silence_ratio": round(max(0.0, 1.0 - speech_dur / max(dur, 1e-6)), 3),
        "is_start_truncated": lead_sil < 0.10,
        "is_end_truncated": trail_sil < 0.10,
        "needed_gain_db": needed_gain,
        "bandwidth_hz": round(bw, 1),
        "f0_median_hz": round(f0_track(x, idx[speech, 0]), 1) if speech.any() else float("nan"),
    }


CODE_RE = re.compile(r"(?<![A-Z0-9])([ABTKNG])_?(\d{2})(?!\d)|(?<![A-Z0-9])(C)(\d{2})(?!\d)")


def parse_speaker_and_meta(path: Path) -> dict[str, Any]:
    rel = path.relative_to(RAW_ROOT).parts
    folder_group = "/".join(rel[:-1])
    stem = unicodedata.normalize("NFC", path.stem)

    base: dict[str, Any] = {
        "folder_group": folder_group,
        "collector": rel[0],
        "speaker_id": "",
        "declared_gender": "",
        "declared_age_group": "",
        "meta_real_age": np.nan,
        "age_mismatch": False,
        "region": "Chưa rõ",
        "province": "",
        "has_metadata_json": False,
        "true_script_set": "",
        "pool_status": "usable_processed",
    }

    if rel[0] == "Lê Hà":
        age_dir = rel[1]
        batch = rel[2]
        meta_file = RAW_ROOT / rel[0] / rel[1] / batch / "metadata.json"
        if meta_file.exists():
            m = json.loads(meta_file.read_text(encoding="utf-8"))
            s = m["subject"]
            base["has_metadata_json"] = True
            base["declared_gender"] = s.get("gender", "")
            base["meta_real_age"] = int(s["realAge"]) if "realAge" in s else np.nan
            base["region"] = s.get("region") or "Chưa rõ"
            base["province"] = s.get("province", "")
        if "20" in age_dir:
            base["declared_age_group"] = "20s"
        elif "30" in age_dir:
            base["declared_age_group"] = "30s"
        elif "50" in age_dir:
            base["declared_age_group"] = "50+"
        base["age_mismatch"] = ("50" in age_dir) and (base["meta_real_age"] == 62)

        sid_norm = "LH_M30" if "M30" in batch else f"LH_{batch}"
        base["speaker_id"] = sid_norm
        if batch.startswith("A"):
            base["true_script_set"] = "A"
        elif batch.startswith("B"):
            base["true_script_set"] = "B"
        elif "M30" in batch or batch.startswith("F30"):
            base["true_script_set"] = "T"
        elif batch in ("M50", "F50"):
            base["true_script_set"] = "N"

        if batch == "F30_05":
            base["pool_status"] = "withdrawn_subject"
        elif batch in ("B7", "B8", "M50", "F50"):
            base["pool_status"] = "usable_unprocessed"
        return base

    if rel[0] == "Female 30":
        return dict(
            base,
            collector="Khác (ẩn danh)",
            speaker_id="X_F30",
            declared_gender="Nữ",
            declared_age_group="30s",
            true_script_set="T",
        )
    if rel[0] == "Male 30":
        return dict(
            base,
            collector="Khác (ẩn danh)",
            speaker_id="X_M30",
            declared_gender="Nam",
            declared_age_group="30s",
            true_script_set="T",
        )
    if rel[0] == "Hoàng Tuấn":
        male = rel[1].startswith("Nam")
        return dict(
            base,
            speaker_id="HT_M20" if male else "HT_F20",
            declared_gender="Nam" if male else "Nữ",
            declared_age_group="20s",
            true_script_set="A" if male else "B",
            pool_status="usable_processed" if male else "duplicate_alias",
        )
    if rel[0] == "Phương Uyên":
        if rel[1] == "Giọng clone":
            return dict(
                base,
                speaker_id="PU_CLONE",
                declared_gender="Tổng hợp",
                declared_age_group="Clone",
                true_script_set="SYNTHETIC",
                pool_status="synthetic_clone",
            )
        if rel[1] == "Trẻ con":
            male = rel[2].startswith("Nam")
            return dict(
                base,
                speaker_id="PU_M10" if male else "PU_F10",
                declared_gender="Nam" if male else "Nữ",
                declared_age_group="Trẻ em (10)",
                true_script_set="K",
            )
        set_ch = "A" if stem.startswith("A_") else "B"
        return dict(
            base,
            speaker_id=f"PU_F20_{set_ch}",
            declared_gender="Nữ",
            declared_age_group="20s",
            true_script_set=set_ch,
        )
    raise ValueError(f"Unmapped folder structure: {path}")


def resolve_true_prompt(path: Path, spk: dict[str, Any]) -> dict[str, Any]:
    stem = unicodedata.normalize("NFC", path.stem)
    clean_stem = re.sub(r"\s*\(\d+\)$", "", stem)

    if spk["pool_status"] == "synthetic_clone":
        return {
            "recording_mode": "synthetic",
            "true_prompt_code": "",
            "true_script_text": "",
            "true_intent": "",
            "base_issue": "synthetic",
        }

    # Male 30 Mơ Nướng -> T01..T25
    if spk["speaker_id"] == "X_M30":
        m_num = re.search(r"(\d+)$", stem)
        idx = int(m_num.group(1)) if m_num else 1
        code = f"T{idx:02d}"
        item = LOOKUP["T"].get(code, {})
        return {
            "recording_mode": "u",
            "true_prompt_code": code,
            "true_script_text": item.get("text", ""),
            "true_intent": item.get("intent", ""),
            "base_issue": "blank_script_MoNuong_T",
        }

    mode_m = re.search(r"_([rn])(?:_[a-z-]+)?$", clean_stem)
    mode = mode_m.group(1) if mode_m else "u"
    matches = list(CODE_RE.finditer(clean_stem))
    if not matches:
        return {
            "recording_mode": mode,
            "true_prompt_code": "",
            "true_script_text": "",
            "true_intent": "",
            "base_issue": "unmapped_code",
        }

    m = matches[-1]
    if m.group(3):
        key, code = "COMMON", f"C{m.group(4)}"
    else:
        num = m.group(2)
        key = spk["true_script_set"]
        if key in ("A", "B"):
            code = f"{key}_{num}"
        else:
            code = f"{key}{num}"

    # Deterministic shifted prompt known in LH_B8__B_09_r -> reads B_08
    issue = "ok"
    if spk["speaker_id"] == "LH_B8" and code == "B_09" and mode == "r":
        issue = "shifted_B8_09r"
    elif "wrong-order" in clean_stem:
        issue = "wrong_order_clause"

    item = LOOKUP.get(key, {}).get(code, {})
    return {
        "recording_mode": mode,
        "true_prompt_code": code,
        "true_script_text": item.get("text", ""),
        "true_intent": item.get("intent", ""),
        "base_issue": issue,
    }


def process_one(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    rel_path = unicodedata.normalize("NFC", path.relative_to(ROOT).as_posix())
    sub_rel = unicodedata.normalize("NFC", path.relative_to(RAW_ROOT).as_posix())
    expected_proc_rel = str(Path(sub_rel).with_suffix(".wav").as_posix())
    # Special case in Giọng clone where .m4a became .m4a.wav
    has_proc = (
        expected_proc_rel in PROC_SET
        or f"{sub_rel}.wav" in PROC_SET
    )

    spk = parse_speaker_and_meta(path)
    pr = resolve_true_prompt(path, spk)

    pyav_meta, pcm = decode_pyav(path)
    ac = measure_acoustics(pcm)
    pcm_md5 = hashlib.md5(pcm.tobytes()).hexdigest() if len(pcm) > 0 else ""

    ext = path.suffix.lower()
    ext_mismatch = (ext == ".wav") and ("pcm" not in pyav_meta["true_codec"].lower())

    # Manifest lookup (check exact string vs NFC-only match)
    man_exact = EXACT_MAN.get(rel_path)
    man_nfc = NFC_MAN.get(rel_path)
    has_nfd_bug = (man_exact is None) and (man_nfc is not None)
    man_row = man_exact or man_nfc

    in_man = man_row is not None
    bucket = man_row["_bucket"] if man_row else "untracked_in_manifest"
    feat_ref = (man_row.get("script_reference") or "").strip() if man_row else ""

    # Determine precise manifest_label_issue
    issue = pr["base_issue"]
    if spk["pool_status"] == "withdrawn_subject":
        issue = "withdrawn"
    elif spk["pool_status"] == "synthetic_clone":
        issue = "synthetic"
    elif spk["pool_status"] == "duplicate_alias":
        issue = "duplicate_alias"
    elif spk["pool_status"] == "usable_unprocessed":
        if issue == "ok":
            issue = "missing_unprocessed_batch"
    elif in_man:
        if spk["speaker_id"] in ("PU_M10", "PU_F10") and pr["true_prompt_code"].startswith("K"):
            issue = "wrong_script_kid_A_vs_K"
        elif bucket == "unannotated" and not feat_ref:
            if pr["true_prompt_code"].startswith("T"):
                issue = "blank_script_T"
            elif pr["true_prompt_code"].startswith("C"):
                issue = "blank_script_B3_C"

    syl_cnt = len(pr["true_script_text"].split()) if pr["true_script_text"] else 0
    rate = round(syl_cnt / ac["speech_duration_s"], 3) if (syl_cnt > 0 and ac["speech_duration_s"] > 0.2) else np.nan

    row = {
        "rel_path": rel_path,
        "filename": unicodedata.normalize("NFC", path.name),
        "file_ext": ext,
        "file_size_kb": round(path.stat().st_size / 1024.0, 2),
        "has_processed_wav": has_proc,
        **spk,
        **pr,
        **pyav_meta,
        "extension_mismatch": ext_mismatch,
        "pcm_md5": pcm_md5,
        **ac,
        "in_feat_data_manifest": in_man,
        "feat_data_split_bucket": bucket,
        "has_nfd_path_bug": has_nfd_bug,
        "feat_data_script_ref": feat_ref,
        "manifest_label_issue": issue,
        "syllable_count": syl_cnt,
        "speaking_rate_syl_s": rate,
        "has_digit": bool(re.search(r"\d", pr["true_script_text"])),
    }
    return row, pcm


def run_batched_asr(waves: list[np.ndarray], batch_size: int = 16) -> list[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading PhoASR-whisper-small on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(MODEL_DIR), local_files_only=True, torch_dtype=dtype
    ).to(device)
    model.eval()

    hyps: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(waves), batch_size):
        batch = waves[i : i + batch_size]
        # Whisper expects float32 array in [-1, 1]
        arrs = [w[: SR * 30].astype(np.float32) / 32768.0 if len(w) > 0 else np.zeros(1600, np.float32) for w in batch]
        inputs = processor(
            arrs, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True
        )
        feats = inputs.input_features.to(device=device, dtype=dtype)
        attn = inputs.attention_mask.to(device=device)
        with torch.no_grad():
            ids = model.generate(
                input_features=feats,
                attention_mask=attn,
                language="vi",
                task="transcribe",
                num_beams=1,
                max_new_tokens=128,
            )
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        hyps.extend([t.strip() for t in texts])
        if (i // batch_size) % 20 == 0 or i + batch_size >= len(waves):
            print(f"  ASR inference: {min(i + batch_size, len(waves))}/{len(waves)} clips ({time.perf_counter() - t0:.1f}s)", flush=True)
    return hyps


def compute_wer_safe(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return float("nan")
    return round(float(jiwer.wer(r, h)), 4)


def compute_cer_safe(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return float("nan")
    return round(float(jiwer.cer(r, h)), 4)


def compute_word_sim(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    if not r and not h:
        return 1.0
    if not r:
        return float("nan")
    return round(float(difflib.SequenceMatcher(None, r, h).ratio()), 4)


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    arr = arr[arr >= 0]
    if len(arr) == 0 or arr.sum() == 0:
        return 0.0
    n = len(arr)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1.0) / n)


def main() -> None:
    t0 = time.perf_counter()
    files = sorted(
        p for p in RAW_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXT and not p.name.startswith(".")
    )
    print(f"Found {len(files)} raw audio files under {RAW_ROOT}")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_one, files))

    rows = [r for r, _ in results]
    waves = [w for _, w in results]
    print(f"PyAV decoding + signal metrics done in {time.perf_counter() - t0:.1f}s")

    # Duplicate PCM-MD5 detection across all 1,553 raw files
    md5_counts: dict[str, int] = {}
    for r in rows:
        m = r["pcm_md5"]
        if m:
            md5_counts[m] = md5_counts.get(m, 0) + 1
    for r in rows:
        r["is_exact_duplicate_audio"] = md5_counts.get(r["pcm_md5"], 0) > 1

    # Batched GPU PhoASR inference
    hyps = run_batched_asr(waves, batch_size=16)

    for r, hyp in zip(rows, hyps):
        r["phoasr_hyp"] = hyp
        r["wer_vs_feat_data_ref"] = compute_wer_safe(r["feat_data_script_ref"], hyp)
        r["wer_vs_true_script"] = compute_wer_safe(r["true_script_text"], hyp)
        r["cer_vs_true_script"] = compute_cer_safe(r["true_script_text"], hyp)
        r["word_sim_true_script"] = compute_word_sim(r["true_script_text"], hyp)
        ref_n = normalize_text(r["true_script_text"]).split()
        hyp_n = normalize_text(hyp).split()
        r["word_len_diff"] = (len(hyp_n) - len(ref_n)) if ref_n else np.nan

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # Compute skewness/kurtosis & summary statistics dictionary
    usable = df[df["pool_status"].isin(["usable_processed", "usable_unprocessed"])].copy()
    num_cols = [
        "duration_s", "speech_duration_s", "lead_silence_s", "trail_silence_s",
        "silence_ratio", "speech_rms_dbfs", "peak_dbfs", "needed_gain_db",
        "snr_db", "bandwidth_hz", "f0_median_hz", "speaking_rate_syl_s",
        "wer_vs_true_script", "word_sim_true_script",
    ]
    dist_stats = {}
    for col in num_cols:
        s = usable[col].dropna()
        if len(s) < 3:
            continue
        dist_stats[col] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std(ddof=1)), 3),
            "median": round(float(s.median()), 3),
            "q25": round(float(s.quantile(0.25)), 3),
            "q75": round(float(s.quantile(0.75)), 3),
            "min": round(float(s.min()), 3),
            "max": round(float(s.max()), 3),
            "skewness": round(float(scipy_stats.skew(s)), 3),
            "kurtosis": round(float(scipy_stats.kurtosis(s)), 3),
        }

    spk_dur = usable.groupby("speaker_id")["duration_s"].sum() / 60.0
    summary = {
        "total_raw_files": int(len(df)),
        "total_hours_raw": round(float(df["duration_s"].sum() / 3600.0), 3),
        "usable_raw_files": int(len(usable)),
        "usable_hours": round(float(usable["duration_s"].sum() / 3600.0), 3),
        "usable_speakers": int(usable["speaker_id"].nunique()),
        "speaker_duration_gini": round(gini_coefficient(spk_dur.values), 4),
        "pool_counts": df["pool_status"].value_counts().to_dict(),
        "extension_mismatch_count": int(df["extension_mismatch"].sum()),
        "corrupted_packets_files": int((df["corrupted_packets"] > 0).sum()),
        "corrupted_packets_total": int(df["corrupted_packets"].sum()),
        "decode_error_count": int(df["decode_error"].sum()),
        "nfd_path_bug_count": int(df["has_nfd_path_bug"].sum()),
        "manifest_label_issue_counts": df["manifest_label_issue"].value_counts().to_dict(),
        "start_truncated_usable": int(usable["is_start_truncated"].sum()),
        "end_truncated_usable": int(usable["is_end_truncated"].sum()),
        "clipped_usable": int((usable["clip_ratio"] > 0).sum()),
        "snr_under_30_usable": int((usable["snr_db"] < 30).sum()),
        "bw_under_7khz_usable": int((usable["bandwidth_hz"] < 7000).sum()),
        "distribution_stats_usable": dist_stats,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_CSV} ({len(df)} rows) & {OUT_JSON}")
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
