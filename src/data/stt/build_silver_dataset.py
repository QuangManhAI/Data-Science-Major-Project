"""Build the cleaned Silver audio dataset and unified manifests (CRISP-DM Phase III: C2-C6).

Reads the immutable Bronze real/synthetic recordings plus Phase II audit metadata and
`configs/voice_scripts.json`, applies a 5-step non-destructive DSP pipeline, writes pure
ASCII unaccented Vietnamese filenames under `data/audio/silver/wav/`, runs post-DSP GPU
`PhoASR-whisper-small` inference, repairs all 376+179 deterministic manifest labels, and
emits:
  - `data/audio/silver/manifests/silver_master_manifest.csv` (1,466 real-voice clips)
  - `data/audio/silver/manifests/silver_synthetic_manifest.csv` (7 synthetic clone clips)
  - `data/audio/artifacts/triage/gemini_relabel_benchmark_20.csv` (20-clip Gemini QA test set)
  - `docs/progress/audio_data_mining/cache/silver_cleaning_summary_stats.json`

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/build_silver_dataset.py
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import math
import re
import shutil
import time
import unicodedata
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy import stats as scipy_stats
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

REPO = Path(__file__).resolve().parents[3]
SCRIPTS_JSON = REPO / "configs" / "voice_scripts.json"
AUDIT_CSV = REPO / "docs" / "progress" / "audio_data_mining" / "cache" / "collection_phase_audit_1553.csv"
STATS_JSON = REPO / "docs" / "progress" / "audio_data_mining" / "cache" / "silver_cleaning_summary_stats.json"
MODEL_DIR = REPO / "models" / "PhoASR-whisper-small"

SILVER_DIR = REPO / "data" / "audio" / "silver"
WAV_REAL_DIR = SILVER_DIR / "wav" / "real_voice"
WAV_SYN_DIR = SILVER_DIR / "wav" / "synthetic_voice" / "giong_clone"
STAGING_REAL_DIR = SILVER_DIR / "_staging_wav_real"
STAGING_SYN_DIR = SILVER_DIR / "_staging_wav_syn"

MASTER_CSV = SILVER_DIR / "manifests" / "silver_master_manifest.csv"
SYN_CSV = SILVER_DIR / "manifests" / "silver_synthetic_manifest.csv"
GEMINI_BENCH_CSV = REPO / "data" / "audio" / "artifacts" / "triage" / "gemini_relabel_benchmark_20.csv"

SR = 16000
COLLAR_SEC = 0.22
TRIM_TRIGGER_SEC = 0.40
EDGE_CUT_THRESH_SEC = 0.10
EDGE_PAD_SEC = 0.20
TARGET_SPEECH_RMS_DBFS = -23.0
PEAK_CEILING_DBFS = -1.0
PEAK_CEILING_AMP = 10.0 ** (PEAK_CEILING_DBFS / 20.0)  # 0.891251
AGC_ZERO_FLOOR_THRESH_DBFS = -85.0
DITHER_FLOOR_DBFS = -65.0

# Canonical unaccented Vietnamese speaker mapping:
# speaker_id -> (speaker_slug, physical_speaker_id, true_age, gender_ascii, region_ascii)
SPEAKER_META: dict[str, tuple[str, str, int, str, str]] = {
    "HT_M20": ("Hoang_Tuan_Nam_20", "Hoang_Tuan_Nam_20", 20, "Nam", "unknown"),
    "LH_A": ("Le_Ha_Nam_20_A", "Le_Ha_Nam_20_A", 20, "Nam", "Nam"),
    "LH_A2": ("Le_Ha_Nam_18_A2", "Le_Ha_Nam_18_A2", 18, "Nam", "Nam"),
    "LH_A3": ("Le_Ha_Nam_20_A3", "Le_Ha_Nam_20_A3", 20, "Nam", "Trung"),
    "LH_A4": ("Le_Ha_Nam_20_A4", "Le_Ha_Nam_20_A4", 20, "Nam", "Nam"),
    "LH_M30": ("Le_Ha_Nam_30_M30", "Le_Ha_Nam_30_M30", 30, "Nam", "Nam"),
    "LH_M50": ("Le_Ha_Nam_50_M50", "Le_Ha_Nam_50_M50", 50, "Nam", "Bac"),
    "LH_B": ("Le_Ha_Nu_20_B", "Le_Ha_Nu_20_B", 20, "Nu", "Nam"),
    "LH_B1": ("Le_Ha_Nu_20_B1", "Le_Ha_Nu_20_B1", 20, "Nu", "Trung"),
    "LH_B2": ("Le_Ha_Nu_20_B2", "Le_Ha_Nu_20_B2", 20, "Nu", "Bac"),
    "LH_B3": ("Le_Ha_Nu_19_B3", "Le_Ha_Nu_19_B3", 19, "Nu", "Nam"),
    "LH_B7": ("Le_Ha_Nu_20_B7", "Le_Ha_Nu_20_B7", 20, "Nu", "Nam"),
    "LH_B8": ("Le_Ha_Nu_20_B8", "Le_Ha_Nu_20_B8", 20, "Nu", "Nam"),
    "LH_F30_01": ("Le_Ha_Nu_30_F30_01", "Le_Ha_Nu_30_F30_01", 30, "Nu", "Nam"),
    "LH_F30_02": ("Le_Ha_Nu_28_F30_02", "Le_Ha_Nu_28_F30_02", 28, "Nu", "Nam"),
    "LH_F30_03": ("Le_Ha_Nu_30_F30_03", "Le_Ha_Nu_30_F30_03", 30, "Nu", "Nam"),
    "LH_F30_04": ("Le_Ha_Nu_30_F30_04", "Le_Ha_Nu_30_F30_04", 30, "Nu", "Trung"),
    "LH_F50": ("Le_Ha_Nu_62_F50", "Le_Ha_Nu_62_F50", 62, "Nu", "Bac"),
    "PU_F20_A": ("Phuong_Uyen_Nu_20_LoA", "Phuong_Uyen_Nu_20", 20, "Nu", "unknown"),
    "PU_F20_B": ("Phuong_Uyen_Nu_20_LoB", "Phuong_Uyen_Nu_20", 20, "Nu", "unknown"),
    "PU_M10": ("Phuong_Uyen_Nam_10", "Phuong_Uyen_Nam_10", 10, "Nam", "unknown"),
    "PU_F10": ("Phuong_Uyen_Nu_10", "Phuong_Uyen_Nu_10", 10, "Nu", "unknown"),
    "X_F30": ("Khac_Nu_30_F30", "Khac_Nu_30_F30", 30, "Nu", "unknown"),
    "X_M30": ("Khac_Nam_30_M30", "Khac_Nam_30_M30", 30, "Nam", "unknown"),
}

SYNTHETIC_SLUG_MAP = {
    "TG - Train 1.wav": "Giong_Clone__TG_Train_1",
    "TG -Train 2.wav": "Giong_Clone__TG_Train_2",
    "TT.wav": "Giong_Clone__TT",
    "Trường Giang.m4a": "Giong_Clone__Truong_Giang_m4a",
    "Trường Giang.wav": "Giong_Clone__Truong_Giang_wav",
    "Trần Thành.m4a": "Giong_Clone__Tran_Thanh_m4a",
    "Trần Thành.wav": "Giong_Clone__Tran_Thanh_wav",
}

DIGIT_SPOKEN_MAP = {
    "304": "ba lẻ bốn",
    "205": "hai trăm linh năm",
    "112": "một trăm mười hai",
    "410": "bốn trăm mười",
}


def load_voice_scripts() -> dict[str, tuple[str, str, str]]:
    """Load canonical prompt scripts keyed by compact code (e.g. A01, B08, C04, K01, T08)."""
    raw = json.loads(SCRIPTS_JSON.read_text(encoding="utf-8"))
    by_code: dict[str, tuple[str, str, str]] = {}
    for grp, items in raw["scripts"].items():
        for it in items:
            compact = it["code"].replace("_", "")
            by_code[compact] = (grp, it["text"], it["intent"])
    return by_code


def normalize_eval_text(text: str) -> str:
    """Lowercase, strip punctuation, normalize spaces for fair WER/CER comparison."""
    s = unicodedata.normalize("NFC", text or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def expand_digits_spoken(text: str) -> str:
    """Expand standalone hospital room numbers to Vietnamese spoken forms for training text hygiene."""
    s = unicodedata.normalize("NFC", text or "").strip()
    for digits, spoken in DIGIT_SPOKEN_MAP.items():
        s = re.sub(rf"\b{digits}\b", spoken, s)
    return s


def decode_raw_pyav(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode any raw container/codec to 16 kHz mono float32 via PyAV packet-level fault tolerance."""
    meta = {
        "corrupted_packets": 0,
        "decode_error": False,
        "src_sr": 0,
        "src_channels": 0,
        "true_container": "unknown",
        "true_codec": "unknown",
    }
    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            meta["true_container"] = container.format.name
            if not container.streams.audio:
                meta["decode_error"] = True
                return np.zeros(0, dtype=np.float32), meta
            stream = container.streams.audio[0]
            meta["true_codec"] = stream.codec_context.name or "unknown"
            meta["src_sr"] = int(stream.codec_context.sample_rate or stream.rate or 0)
            meta["src_channels"] = int(stream.codec_context.channels or 1)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
            for packet in container.demux(stream):
                try:
                    for frame in packet.decode():
                        for rf in resampler.resample(frame):
                            chunks.append(rf.to_ndarray().reshape(-1))
                except Exception:
                    meta["corrupted_packets"] += 1
            try:
                for rf in resampler.resample(None):
                    chunks.append(rf.to_ndarray().reshape(-1))
            except Exception:
                pass
    except Exception:
        meta["decode_error"] = True
        return np.zeros(0, dtype=np.float32), meta

    if not chunks:
        meta["decode_error"] = True
        return np.zeros(0, dtype=np.float32), meta
    pcm16 = np.concatenate(chunks).astype(np.int16, copy=False)
    return pcm16.astype(np.float32) / 32768.0, meta


def compute_vad_bounds(x: np.ndarray) -> dict[str, Any]:
    """Compute adaptive frame-energy VAD bounds, speech mask, and acoustic stats."""
    dur = len(x) / SR
    if len(x) < int(0.05 * SR):
        return {
            "duration_s": round(dur, 3),
            "speech_duration_s": 0.0,
            "lead_silence_s": 0.0,
            "trail_silence_s": 0.0,
            "silence_ratio": 1.0,
            "rms_dbfs": -120.0,
            "speech_rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "clip_ratio": 0.0,
            "snr_db": 0.0,
            "noise_floor_p10_dbfs": -120.0,
            "first_sample": 0,
            "last_sample": len(x),
            "fr_db": np.array([-120.0], dtype=np.float32),
            "speech_frames": np.array([False]),
            "hop": int(0.010 * SR),
            "win": int(0.020 * SR),
        }

    hop = int(0.010 * SR)  # 160 samples = 10ms
    win = int(0.020 * SR)  # 320 samples = 20ms
    n_frames = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    fr = x[idx]
    fr_db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-10)
    p10 = float(np.percentile(fr_db, 10))
    p95 = float(np.percentile(fr_db, 95))

    thr_db = max(p10 + 12.0, min(p95 - 22.0, -42.0))
    mask = (fr_db > thr_db).copy()

    # Bridge gaps <= 250 ms (25 hops) and drop blips < 40 ms (4 hops)
    if mask.any():
        # Fill short false runs between true runs
        idx_true = np.flatnonzero(mask)
        for a, b in zip(idx_true[:-1], idx_true[1:]):
            if (b - a - 1) <= 25:
                mask[a : b + 1] = True
        # Drop isolated active runs shorter than 4 frames
        padded = np.concatenate([[False], mask, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            if (e - s) < 4:
                mask[s:e] = False

    if not mask.any():
        mask = fr_db > max(p95 - 25.0, p10 + 6.0)

    on = np.flatnonzero(mask)
    if len(on):
        first_fr, last_fr = int(on[0]), int(on[-1])
        first_sample = first_fr * hop
        last_sample = min(len(x), last_fr * hop + win)
        speech_rms = float(10.0 * np.log10(np.mean(fr[mask] ** 2) + 1e-10))
        speech_dur = (last_sample - first_sample) / SR
    else:
        first_sample, last_sample = 0, len(x)
        speech_rms = float(10.0 * np.log10(np.mean(x ** 2) + 1e-10))
        speech_dur = dur

    lead_sil = max(0.0, first_sample / SR)
    trail_sil = max(0.0, (len(x) - last_sample) / SR)
    rms_all = float(10.0 * np.log10(np.mean(x ** 2) + 1e-10))
    peak = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-10))
    clip_ratio = float(np.mean(np.abs(x) >= 0.999))

    return {
        "duration_s": round(dur, 3),
        "speech_duration_s": round(speech_dur, 3),
        "lead_silence_s": round(lead_sil, 3),
        "trail_silence_s": round(trail_sil, 3),
        "silence_ratio": round(max(0.0, 1.0 - speech_dur / max(dur, 1e-6)), 3),
        "rms_dbfs": round(rms_all, 2),
        "speech_rms_dbfs": round(speech_rms, 2),
        "peak_dbfs": round(peak, 2),
        "clip_ratio": round(clip_ratio, 5),
        "snr_db": round(float(p95 - p10), 2),
        "noise_floor_p10_dbfs": round(p10, 2),
        "first_sample": first_sample,
        "last_sample": last_sample,
        "fr_db": fr_db,
        "speech_frames": mask,
        "hop": hop,
        "win": win,
    }


def make_room_tone_pad(
    x: np.ndarray, fr_db: np.ndarray, target_samples: int, seed: int
) -> np.ndarray:
    """Synthesize smooth room-tone buffer from the clip's quietest frames (p05-p20) via OLA."""
    rng = np.random.default_rng(seed)
    hop = int(0.010 * SR)
    win = int(0.020 * SR)
    p05, p20 = np.percentile(fr_db, [5, 20])
    quiet_idx = np.flatnonzero((fr_db >= p05) & (fr_db <= p20))
    if len(quiet_idx) == 0:
        quiet_idx = np.flatnonzero(fr_db <= p20)

    floor_db = float(np.median(fr_db[quiet_idx])) if len(quiet_idx) else -120.0
    if floor_db < AGC_ZERO_FLOOR_THRESH_DBFS or len(quiet_idx) == 0:
        sigma = 10.0 ** (DITHER_FLOOR_DBFS / 20.0)
        pad = rng.normal(0.0, sigma, size=target_samples).astype(np.float32)
    else:
        n_hop = int(math.ceil(target_samples / hop)) + 2
        buf = np.zeros(n_hop * hop + win, dtype=np.float32)
        wsum = np.zeros_like(buf)
        hann = np.hanning(win).astype(np.float32)
        picks = rng.choice(quiet_idx, size=n_hop, replace=True)
        for i, q in enumerate(picks):
            s = int(q) * hop
            seg = x[s : s + win]
            if len(seg) < win:
                continue
            pos = i * hop
            buf[pos : pos + win] += seg * hann
            wsum[pos : pos + win] += hann
        nz = wsum > 1e-6
        buf[nz] /= wsum[nz]
        pad = buf[:target_samples]
    return pad.astype(np.float32)


def crossfade_concat(a: np.ndarray, b: np.ndarray, fade_samples: int = 160) -> np.ndarray:
    """Join two audio segments with a 10 ms raised-cosine crossfade to prevent spectral clicks."""
    f = min(fade_samples, len(a), len(b))
    if f <= 1:
        return np.concatenate([a, b])
    t = np.linspace(0.0, math.pi, f, dtype=np.float32)
    w_b = 0.5 * (1.0 - np.cos(t))
    w_a = 1.0 - w_b
    overlap = a[-f:] * w_a + b[:f] * w_b
    return np.concatenate([a[:-f], overlap, b[f:]])


def apply_5step_dsp(
    x_raw: np.ndarray, raw_metrics: dict[str, Any], seed_key: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Steps 2-5 of the C2-C4 Signal Processing pipeline to decoded float32 wave."""
    seed = zlib.crc32(seed_key.encode("utf-8"))
    y = x_raw.copy()
    collar = int(COLLAR_SEC * SR)
    pad_n = int(EDGE_PAD_SEC * SR)
    fade_n = int(0.010 * SR)

    lead_sil = raw_metrics["lead_silence_s"]
    trail_sil = raw_metrics["trail_silence_s"]
    first_s = raw_metrics["first_sample"]
    last_s = raw_metrics["last_sample"]
    snr_raw = raw_metrics["snr_db"]

    # Step 2: 0.22 s Collar VAD Silence Trimming (triggered only when > 0.40 s)
    trimmed_start = False
    trimmed_end = False
    start_cut = 0
    end_cut = len(y)
    if lead_sil > TRIM_TRIGGER_SEC:
        cand_start = max(0, first_s - collar)
        if cand_start > 0 and (end_cut - cand_start) >= int(0.50 * SR):
            start_cut = cand_start
            trimmed_start = True
    if trail_sil > TRIM_TRIGGER_SEC:
        cand_end = min(len(y), last_s + collar)
        if cand_end < len(y) and (cand_end - start_cut) >= int(0.50 * SR):
            end_cut = cand_end
            trimmed_end = True
    y = y[start_cut:end_cut].copy()
    if trimmed_start and len(y) > fade_n:
        y[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    if trimmed_end and len(y) > fade_n:
        y[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # Step 3: 0.20 s Ambient Edge Padding on < 0.10 s cut edges
    padded_start = False
    padded_end = False
    if lead_sil < EDGE_CUT_THRESH_SEC:
        pad_buf = make_room_tone_pad(x_raw, raw_metrics["fr_db"], pad_n + fade_n, seed ^ 0x1111)
        y = crossfade_concat(pad_buf, y, fade_samples=fade_n)
        padded_start = True
    if trail_sil < EDGE_CUT_THRESH_SEC:
        pad_buf = make_room_tone_pad(x_raw, raw_metrics["fr_db"], pad_n + fade_n, seed ^ 0x2222)
        y = crossfade_concat(y, pad_buf, fade_samples=fade_n)
        padded_end = True

    # Step 4: Gain-Capped -23.0 dBFS Speech RMS Normalization + -1.0 dBFS Peak Ceiling
    mid = compute_vad_bounds(y)
    g_max = 20.0 if snr_raw < 35.0 else 30.0
    if mid["speech_rms_dbfs"] > -95.0:
        gain_db = min(
            TARGET_SPEECH_RMS_DBFS - mid["speech_rms_dbfs"],
            PEAK_CEILING_DBFS - mid["peak_dbfs"],
            g_max,
        )
        # Guard against rare negative over-damping if peak was already soft-clipped
        y = y * (10.0 ** (gain_db / 20.0))
    else:
        gain_db = 0.0
    y = np.clip(y, -PEAK_CEILING_AMP, PEAK_CEILING_AMP)

    # Step 5: -65.0 dBFS Thermal Dither on AGC Zero-Floors (< -85 dBFS p10)
    post_gain = compute_vad_bounds(y)
    dither_applied = False
    if post_gain["noise_floor_p10_dbfs"] < AGC_ZERO_FLOOR_THRESH_DBFS:
        rng = np.random.default_rng(seed ^ 0x3333)
        sigma = 10.0 ** (DITHER_FLOOR_DBFS / 20.0)
        y = np.clip(y + rng.normal(0.0, sigma, size=len(y)).astype(np.float32), -PEAK_CEILING_AMP, PEAK_CEILING_AMP)
        dither_applied = True

    pcm16 = np.round(np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    y_q = pcm16.astype(np.float32) / 32768.0
    post_final = compute_vad_bounds(y_q)

    info = {
        "dsp_trimmed_start": int(trimmed_start),
        "dsp_trimmed_end": int(trimmed_end),
        "dsp_padded_start": int(padded_start),
        "dsp_padded_end": int(padded_end),
        "dsp_applied_gain_db": round(float(gain_db), 2),
        "dsp_gain_capped": int(abs(gain_db - g_max) < 0.05 and gain_db > 0),
        "dsp_agc_dither_applied": int(dither_applied),
        "post_duration_s": post_final["duration_s"],
        "post_speech_duration_s": post_final["speech_duration_s"],
        "post_lead_silence_s": post_final["lead_silence_s"],
        "post_trail_silence_s": post_final["trail_silence_s"],
        "post_silence_ratio": post_final["silence_ratio"],
        "post_speech_rms_dbfs": post_final["speech_rms_dbfs"],
        "post_peak_dbfs": post_final["peak_dbfs"],
        "post_clip_ratio": post_final["clip_ratio"],
        "post_snr_db": post_final["snr_db"],
        "post_noise_floor_p10_dbfs": post_final["noise_floor_p10_dbfs"],
    }
    return pcm16, info


def run_batched_asr(wav_paths: list[Path], batch_size: int = 16) -> list[str]:
    """Run offline GPU PhoASR-whisper-small inference across all Silver WAV paths."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading PhoASR-whisper-small on {device} ({dtype}) for {len(wav_paths)} Silver WAVs...")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(MODEL_DIR), local_files_only=True, torch_dtype=dtype
    ).to(device)
    model.eval()

    hyps: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(wav_paths), batch_size):
        batch_p = wav_paths[i : i + batch_size]
        arrs = []
        for p in batch_p:
            audio, sr = sf.read(str(p), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            arrs.append(audio[: SR * 30])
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
        if (i // batch_size) % 20 == 0 or i + batch_size >= len(wav_paths):
            print(
                f"  Post-DSP ASR: {min(i + batch_size, len(wav_paths))}/{len(wav_paths)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    return hyps


def compute_wer_cer_sim(ref: str, hyp: str) -> tuple[float, float, float]:
    r, h = normalize_eval_text(ref), normalize_eval_text(hyp)
    if not r:
        return float("nan"), float("nan"), float("nan")
    wer = round(float(jiwer.wer(r, h)), 4)
    cer = round(float(jiwer.cer(r, h)), 4)
    sim = round(float(difflib.SequenceMatcher(None, r.split(), h.split()).ratio()), 4)
    return wer, cer, sim


def compute_dist_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {}
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)), 4),
        "median": round(float(np.median(arr)), 4),
        "iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "skewness": round(float(scipy_stats.skew(arr)), 4),
        "kurtosis": round(float(scipy_stats.kurtosis(arr)), 4),
    }


def resolve_silver_identity(row: dict[str, str], scripts_by_code: dict[str, tuple[str, str, str]]) -> dict[str, Any]:
    """Resolve deterministic ASCII speaker_slug, prompt_code, mode, sample_id, and repaired script."""
    sid_old = row["speaker_id"]
    speaker_slug, phys_spk, true_age, gender_ascii, region_ascii = SPEAKER_META[sid_old]

    raw_fname = unicodedata.normalize("NFC", row["filename"])
    prompt_code = row["true_prompt_code"].replace("_", "").strip()
    mode = row["recording_mode"].strip()
    take_suffix = ""
    repair_flag = ""

    # Normalize unmarked mode 'u' for HT_M20 Nam_C01..10 and X_M30 Mo Nuong 1..25 -> read mode 'r'
    if mode == "u":
        mode = "r"

    # Special deterministic prompt/take repairs discovered in Phase II
    if sid_old == "LH_B8" and raw_fname == "B_B_09_r.wav":
        prompt_code = "B08"
        take_suffix = "_take2"
        repair_flag = "shifted_prompt_b09_to_b08"
    elif sid_old == "X_F30" and raw_fname == "F30_T08_n_wrong-order.m4a":
        prompt_code = "T08"
        take_suffix = "_take2"
        repair_flag = "wrong_clause_order"

    assert prompt_code in scripts_by_code, f"Unknown prompt_code={prompt_code} for {raw_fname}"
    prompt_group, script_ref, intent = scripts_by_code[prompt_code]
    assert speaker_slug.isascii() and prompt_code.isascii(), f"Non-ASCII token: {speaker_slug}, {prompt_code}"

    sample_id = f"{speaker_slug}__{prompt_code}_{mode}{take_suffix}"
    wav_rel = f"data/audio/silver/wav/real_voice/{speaker_slug}/{sample_id}.wav"

    return {
        "sample_id": sample_id,
        "speaker_slug": speaker_slug,
        "legacy_speaker_id": sid_old,
        "physical_speaker_id": phys_spk,
        "collector": row["collector"],
        "gender": gender_ascii,
        "true_age": true_age,
        "region": region_ascii,
        "prompt_code": prompt_code,
        "prompt_group": prompt_group,
        "recording_mode": mode,
        "intent": intent,
        "audio_path": wav_rel,
        "raw_path": unicodedata.normalize("NFC", row["rel_path"].replace("\\", "/")),
        "script_reference": script_ref,
        "transcript_spoken_draft": expand_digits_spoken(script_ref),
        "transcript_eval_canon": normalize_eval_text(script_ref),
        "has_digit": int(bool(re.search(r"\d", script_ref))),
        "repair_flag": repair_flag,
        "manifest_label_issue": row.get("manifest_label_issue", ""),
        "old_split_bucket": row.get("feat_data_split_bucket", "missing"),
        "raw_wer_audit": float(row["wer_vs_true_script"]) if row.get("wer_vs_true_script") else float("nan"),
        "raw_word_sim_audit": float(row["word_sim_true_script"]) if row.get("word_sim_true_script") else float("nan"),
        "raw_bandwidth_hz": float(row["bandwidth_hz"]) if row.get("bandwidth_hz") else 0.0,
        "raw_f0_median_hz": row.get("f0_median_hz", ""),
    }


def process_real_clip(task: tuple[dict[str, Any], Path]) -> dict[str, Any]:
    rec, out_wav = task
    raw_abs = REPO / rec["raw_path"]
    x_raw, pyav_meta = decode_raw_pyav(raw_abs)
    assert not pyav_meta["decode_error"] and len(x_raw) > 0, f"Decode failed: {rec['raw_path']}"
    raw_m = compute_vad_bounds(x_raw)
    pcm16, dsp_info = apply_5step_dsp(x_raw, raw_m, rec["sample_id"])

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), pcm16, SR, subtype="PCM_16")
    wav_md5 = hashlib.md5(out_wav.read_bytes()).hexdigest()

    return {
        **rec,
        "true_container": pyav_meta["true_container"],
        "true_codec": pyav_meta["true_codec"],
        "src_sr": pyav_meta["src_sr"],
        "corrupted_packets": pyav_meta["corrupted_packets"],
        "raw_duration_s": raw_m["duration_s"],
        "raw_speech_duration_s": raw_m["speech_duration_s"],
        "raw_lead_silence_s": raw_m["lead_silence_s"],
        "raw_trail_silence_s": raw_m["trail_silence_s"],
        "raw_silence_ratio": raw_m["silence_ratio"],
        "raw_speech_rms_dbfs": raw_m["speech_rms_dbfs"],
        "raw_peak_dbfs": raw_m["peak_dbfs"],
        "raw_clip_ratio": raw_m["clip_ratio"],
        "raw_snr_db": raw_m["snr_db"],
        "raw_noise_floor_p10_dbfs": raw_m["noise_floor_p10_dbfs"],
        **dsp_info,
        "wav_md5": wav_md5,
    }


def process_synthetic_clips(syn_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    STAGING_SYN_DIR.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for r in syn_rows:
        fname = unicodedata.normalize("NFC", r["filename"])
        slug = SYNTHETIC_SLUG_MAP[fname]
        raw_path = unicodedata.normalize("NFC", r["rel_path"].replace("\\", "/"))
        out_wav = STAGING_SYN_DIR / f"{slug}.wav"
        x_raw, pyav_meta = decode_raw_pyav(REPO / raw_path)
        assert not pyav_meta["decode_error"], f"Synthetic decode failed: {raw_path}"
        raw_m = compute_vad_bounds(x_raw)
        pcm16, dsp_info = apply_5step_dsp(x_raw, raw_m, slug)
        sf.write(str(out_wav), pcm16, SR, subtype="PCM_16")
        wav_md5 = hashlib.md5(out_wav.read_bytes()).hexdigest()
        out_rows.append({
            "sample_id": slug,
            "audio_path": f"data/audio/silver/wav/synthetic_voice/giong_clone/{slug}.wav",
            "raw_path": raw_path,
            "speaker_slug": "Giong_Clone",
            "allowed_split_policy": "train_augment_only_never_val_test",
            "wav_md5": wav_md5,
            "raw_duration_s": raw_m["duration_s"],
            "post_duration_s": dsp_info["post_duration_s"],
            "raw_speech_rms_dbfs": raw_m["speech_rms_dbfs"],
            "post_speech_rms_dbfs": dsp_info["post_speech_rms_dbfs"],
            "post_peak_dbfs": dsp_info["post_peak_dbfs"],
            "dsp_applied_gain_db": dsp_info["dsp_applied_gain_db"],
            "transcript_status": "synthetic_train_augment_only",
        })
    return out_rows


def build_gemini_benchmark_20(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 20 diverse bad-label / hard edge-case clips for Gemini model relabel benchmarking."""
    by_id = {r["sample_id"]: r for r in records}
    selected: list[tuple[str, str]] = []  # (sample_id, benchmark_category)
    used: set[str] = set()

    def pick(sample_id: str, cat: str) -> None:
        if sample_id in by_id and sample_id not in used:
            used.add(sample_id)
            selected.append((sample_id, cat))

    def pick_first(cond, cat: str, count: int = 1) -> None:
        cands = [r for r in records if r["sample_id"] not in used and cond(r)]
        cands.sort(key=lambda r: (r["word_sim_vs_script"], r["sample_id"]))
        for r in cands[:count]:
            pick(r["sample_id"], cat)

    # 1. Exact known structural/content corner cases
    pick("Le_Ha_Nu_20_B8__B08_r_take2", "shifted_prompt_b09_to_b08")
    pick("Khac_Nu_30_F30__T08_n_take2", "wrong_clause_order")
    pick("Le_Ha_Nam_20_A3__C06_n", "noisy_corridor_and_offscript")
    pick("Le_Ha_Nam_20_A3__C08_n", "noisy_corridor_heavy_error")
    # 2. Noisy corridor LH_A3 read/natural discrepancy
    pick_first(lambda r: r["legacy_speaker_id"] == "LH_A3" and r["word_sim_vs_script"] < 0.75, "noisy_corridor_lh_a3", 1)
    # 3. Natural speech paraphrases (_n) across diverse speakers
    pick_first(lambda r: r["recording_mode"] == "n" and r["speaker_slug"].startswith("Phuong_Uyen") and r["word_sim_vs_script"] < 0.70, "natural_paraphrase_pu", 2)
    pick_first(lambda r: r["recording_mode"] == "n" and r["speaker_slug"] == "Hoang_Tuan_Nam_20" and r["word_sim_vs_script"] < 0.75, "natural_paraphrase_ht", 1)
    pick_first(lambda r: r["recording_mode"] == "n" and r["speaker_slug"] == "Le_Ha_Nu_20_B" and r["word_sim_vs_script"] < 0.75, "natural_paraphrase_lh_b", 1)
    # 4. Severe end-cut clips (LH_F30_04 & LH_F50)
    pick_first(lambda r: r["legacy_speaker_id"] == "LH_F30_04" and r["dsp_padded_end"] == 1 and r["word_sim_vs_script"] < 0.85, "end_cut_edge_lh_f30_04", 2)
    pick_first(lambda r: r["legacy_speaker_id"] == "LH_F50" and r["dsp_padded_end"] == 1, "end_cut_and_senior_bac_f50", 1)
    # 5. Severe start-cut clips (LH_B3 / HT_M20)
    pick_first(lambda r: r["legacy_speaker_id"] == "LH_B3" and r["dsp_padded_start"] == 1 and r["word_sim_vs_script"] < 0.85, "start_cut_edge_lh_b3", 2)
    # 6. Repaired Kid K-prompts & Northern Age-50
    pick_first(lambda r: r["legacy_speaker_id"] == "PU_M10" and r["prompt_group"] == "K" and r["word_sim_vs_script"] < 0.90, "kid_repaired_k_script", 1)
    pick_first(lambda r: r["legacy_speaker_id"] == "PU_F10" and r["prompt_group"] == "K" and r["word_sim_vs_script"] < 0.90, "kid_repaired_k_script", 1)
    pick_first(lambda r: r["legacy_speaker_id"] == "LH_M50", "senior_northern_m50", 1)
    # 7. Digits spoken vs Arabic numerals
    pick_first(lambda r: r["has_digit"] == 1 and r["prompt_code"] in ("C04", "A07"), "digit_spoken_vs_arabic", 2)
    # Fill to exact 20 if any condition matched fewer
    if len(selected) < 20:
        pick_first(lambda r: r["auto_triage"] in ("needs_relabel", "suspect_corrupt"), "hard_discrepancy_extra", 20 - len(selected))

    assert len(selected) == 20, f"Expected 20 benchmark clips, got {len(selected)}"
    out = []
    for sid, cat in selected:
        r = by_id[sid]
        out.append({
            "sample_id": r["sample_id"],
            "benchmark_category": cat,
            "audio_path": r["audio_path"],
            "raw_path": r["raw_path"],
            "speaker_slug": r["speaker_slug"],
            "true_age": r["true_age"],
            "region": r["region"],
            "recording_mode": r["recording_mode"],
            "prompt_code": r["prompt_code"],
            "intent": r["intent"],
            "script_reference": r["script_reference"],
            "transcript_spoken_draft": r["transcript_spoken_draft"],
            "phoasr_prediction": r["phoasr_prediction"],
            "word_sim_vs_script": r["word_sim_vs_script"],
            "qa_flags": r["qa_flags"],
            "auto_triage": r["auto_triage"],
            "gemini_hydrogen_pred": "",
            "gemini_neon_pred": "",
            "gemini_carbon_pred": "",
            "human_gold_reference": "",
            "notes": "",
        })
    return out


def main() -> None:
    t0 = time.perf_counter()
    scripts_by_code = load_voice_scripts()
    audit_rows = list(csv.DictReader(AUDIT_CSV.open("r", encoding="utf-8")))
    usable_rows = [r for r in audit_rows if r["pool_status"].startswith("usable")]
    syn_rows = [r for r in audit_rows if r["pool_status"] == "synthetic_clone"]
    print(f"Audit rows loaded: usable={len(usable_rows)}, synthetic={len(syn_rows)}")

    resolved = [resolve_silver_identity(r, scripts_by_code) for r in usable_rows]
    ids = [r["sample_id"] for r in resolved]
    dups = [k for k, v in Counter(ids).items() if v > 1]
    assert not dups, f"Collision in deterministic sample_ids: {dups}"
    assert len(resolved) == 1466

    if STAGING_REAL_DIR.exists():
        shutil.rmtree(STAGING_REAL_DIR)
    if STAGING_SYN_DIR.exists():
        shutil.rmtree(STAGING_SYN_DIR)

    tasks = [
        (r, STAGING_REAL_DIR / r["speaker_slug"] / f"{r['sample_id']}.wav")
        for r in resolved
    ]
    print("Running 5-step DSP on 1,466 real-voice Bronze clips -> staging WAVs...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        processed_real = list(ex.map(process_real_clip, tasks))

    print("Running 5-step DSP on 7 synthetic clone clips...")
    processed_syn = process_synthetic_clips(syn_rows)

    # Verify cross-pool MD5 uniqueness before swapping directories
    real_md5s = Counter(r["wav_md5"] for r in processed_real)
    syn_md5s = {r["wav_md5"] for r in processed_syn}
    cross_dup = set(real_md5s) & syn_md5s
    assert not cross_dup, f"Cross-pool WAV MD5 collision: {cross_dup}"
    print(f"DSP complete in {time.perf_counter() - t0:.1f}s (unique real MD5s={len(real_md5s)})")

    # Atomically swap staging dirs into final Silver WAV dirs
    if WAV_REAL_DIR.exists():
        shutil.rmtree(WAV_REAL_DIR)
    STAGING_REAL_DIR.rename(WAV_REAL_DIR)
    if WAV_SYN_DIR.exists():
        shutil.rmtree(WAV_SYN_DIR)
    WAV_SYN_DIR.parent.mkdir(parents=True, exist_ok=True)
    STAGING_SYN_DIR.rename(WAV_SYN_DIR)

    # Run batched GPU PhoASR-whisper-small inference on final post-DSP WAVs
    final_wav_paths = [REPO / r["audio_path"] for r in processed_real]
    hyps = run_batched_asr(final_wav_paths, batch_size=16)

    for rec, hyp in zip(processed_real, hyps):
        wer, cer, sim = compute_wer_cer_sim(rec["transcript_eval_canon"], hyp)
        syl_cnt = len(rec["script_reference"].split())
        post_rate = round(syl_cnt / max(rec["post_speech_duration_s"], 0.1), 3)

        flags: list[str] = []
        if rec["repair_flag"]:
            flags.append(rec["repair_flag"])
        if rec["dsp_padded_start"]:
            flags.append("cut_start")
        if rec["dsp_padded_end"]:
            flags.append("cut_end")
        if rec["raw_snr_db"] < 30.0:
            flags.append("noisy_lt30db")
        if rec["raw_clip_ratio"] > 0.001:
            flags.append("clipped_gt0.1pct")
        if rec["dsp_agc_dither_applied"]:
            flags.append("agc_zero_floor_dithered")
        if rec["dsp_gain_capped"]:
            flags.append("gain_capped_20db")
        if post_rate > 6.5 or post_rate < 1.3:
            flags.append("speed_outlier")
        if rec["recording_mode"] == "n":
            flags.append("natural_mode")
        if rec["has_digit"]:
            flags.append("has_digit")
        if rec["post_duration_s"] < 0.60:
            flags.append("too_short_lt0.6s")
        if rec["corrupted_packets"] > 0:
            flags.append(f"adts_rescued_{rec['corrupted_packets']}pkt")

        if (
            rec["post_duration_s"] < 0.60
            or rec["raw_snr_db"] < 15.0
            or rec["raw_clip_ratio"] > 0.01
            or (np.isfinite(sim) and sim < 0.20 and rec["post_speech_duration_s"] < 0.85)
        ):
            triage = "suspect_corrupt"
        elif (
            (np.isfinite(sim) and sim < 0.85)
            or bool(rec["repair_flag"])
            or ("speed_outlier" in flags)
        ):
            triage = "needs_relabel"
        else:
            triage = "likely_clean"

        rec["phoasr_prediction"] = hyp
        rec["wer_vs_script"] = wer
        rec["cer_vs_script"] = cer
        rec["word_sim_vs_script"] = sim
        rec["post_speaking_rate_syl_s"] = post_rate
        rec["qa_flags"] = "|".join(flags)
        rec["auto_triage"] = triage
        rec["transcript_final"] = ""
        rec["verification_status"] = "pending_review"
        rec["human_verified"] = 0
        rec["reviewer_notes"] = ""
        rec["verification_timestamp"] = ""

    # Sort deterministically by speaker_slug, sample_id
    processed_real.sort(key=lambda r: (r["speaker_slug"], r["sample_id"]))
    processed_syn.sort(key=lambda r: r["sample_id"])

    MASTER_CSV.parent.mkdir(parents=True, exist_ok=True)
    real_fields = list(processed_real[0].keys())
    with MASTER_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=real_fields)
        w.writeheader()
        w.writerows(processed_real)

    syn_fields = list(processed_syn[0].keys())
    with SYN_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=syn_fields)
        w.writeheader()
        w.writerows(processed_syn)

    bench_rows = build_gemini_benchmark_20(processed_real)
    GEMINI_BENCH_CSV.parent.mkdir(parents=True, exist_ok=True)
    with GEMINI_BENCH_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    summary = {
        "total_real_silver": len(processed_real),
        "total_synthetic_silver": len(processed_syn),
        "distinct_speaker_slugs": len({r["speaker_slug"] for r in processed_real}),
        "distinct_physical_speakers": len({r["physical_speaker_id"] for r in processed_real}),
        "dsp_counts": {
            "trimmed_start": sum(r["dsp_trimmed_start"] for r in processed_real),
            "trimmed_end": sum(r["dsp_trimmed_end"] for r in processed_real),
            "padded_start": sum(r["dsp_padded_start"] for r in processed_real),
            "padded_end": sum(r["dsp_padded_end"] for r in processed_real),
            "gain_capped_20db": sum(r["dsp_gain_capped"] for r in processed_real),
            "agc_dither_applied": sum(r["dsp_agc_dither_applied"] for r in processed_real),
            "adts_rescued_files": sum(1 for r in processed_real if r["corrupted_packets"] > 0),
        },
        "triage_counts": dict(Counter(r["auto_triage"] for r in processed_real)),
        "before_after_metrics": {
            "duration_s": {
                "before": compute_dist_summary([r["raw_duration_s"] for r in processed_real]),
                "after": compute_dist_summary([r["post_duration_s"] for r in processed_real]),
            },
            "silence_ratio": {
                "before": compute_dist_summary([r["raw_silence_ratio"] for r in processed_real]),
                "after": compute_dist_summary([r["post_silence_ratio"] for r in processed_real]),
            },
            "lead_silence_s": {
                "before": compute_dist_summary([r["raw_lead_silence_s"] for r in processed_real]),
                "after": compute_dist_summary([r["post_lead_silence_s"] for r in processed_real]),
            },
            "trail_silence_s": {
                "before": compute_dist_summary([r["raw_trail_silence_s"] for r in processed_real]),
                "after": compute_dist_summary([r["post_trail_silence_s"] for r in processed_real]),
            },
            "speech_rms_dbfs": {
                "before": compute_dist_summary([r["raw_speech_rms_dbfs"] for r in processed_real]),
                "after": compute_dist_summary([r["post_speech_rms_dbfs"] for r in processed_real]),
            },
            "peak_dbfs": {
                "before": compute_dist_summary([r["raw_peak_dbfs"] for r in processed_real]),
                "after": compute_dist_summary([r["post_peak_dbfs"] for r in processed_real]),
            },
            "noise_floor_p10_dbfs": {
                "before": compute_dist_summary([r["raw_noise_floor_p10_dbfs"] for r in processed_real]),
                "after": compute_dist_summary([r["post_noise_floor_p10_dbfs"] for r in processed_real]),
            },
            "wer_vs_script": {
                "audit_pre_dsp": compute_dist_summary([r["raw_wer_audit"] for r in processed_real]),
                "post_dsp": compute_dist_summary([r["wer_vs_script"] for r in processed_real]),
            },
            "word_sim_vs_script": {
                "audit_pre_dsp": compute_dist_summary([r["raw_word_sim_audit"] for r in processed_real]),
                "post_dsp": compute_dist_summary([r["word_sim_vs_script"] for r in processed_real]),
            },
        },
    }
    STATS_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SILVER CLEANING COMPLETE ===")
    print("Wrote:", MASTER_CSV.relative_to(REPO))
    print("Wrote:", SYN_CSV.relative_to(REPO))
    print("Wrote:", GEMINI_BENCH_CSV.relative_to(REPO))
    print("Triage:", summary["triage_counts"])
    print("DSP counts:", summary["dsp_counts"])


if __name__ == "__main__":
    main()
