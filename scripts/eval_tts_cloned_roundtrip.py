#!/usr/bin/env python3
"""Phase 6C: round-trip STT eval of the 125 cloned OmniVoice WAVs.

For every ``data/processed/voice_cloning/**/cloned_samples/VC_0N.wav``
the clip is resampled 24 kHz -> 16 kHz, transcribed with the project
baseline STT (``models/PhoASR-whisper-small``, same model as the 6B
eval), and scored against the canonical announcement text for that
VC index via ``voice.eval_stt.score``.

Outputs ``logs/phase6/tts_eval/roundtrip_rows.csv`` and
``roundtrip_summary.json``.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soxr

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_DIR = REPO_ROOT / "sim_vision" / "python"
sys.path.insert(0, str(PY_DIR))

from voice import eval_stt, text_norm  # noqa: E402
from voice.transcriber import PhoWhisperTranscriber  # noqa: E402

CLONE_ROOT = REPO_ROOT / "data" / "processed" / "voice_cloning"
OUT_DIR = REPO_ROOT / "logs" / "phase6" / "tts_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical announcement texts (tts/static_audio.py ANNOUNCEMENTS, Path A).
REF_BY_VC = {
    "VC_01": "Xin chào, tôi là robot hỗ trợ tại bệnh viện.",
    "VC_02": "Bạn vui lòng đi thẳng đến cuối hành lang.",
    "VC_03": "Khoa Nội nằm ở tầng hai, phòng 205.",
    "VC_04": "Bạn cần tôi hỗ trợ tìm phòng khám nào?",
    "VC_05": "Cảm ơn bạn đã sử dụng dịch vụ hỗ trợ của chúng tôi.",
}

STT_SR = 16000
STT_MODEL_ID = str(REPO_ROOT / "models" / "PhoASR-whisper-small")


def load_mono_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        width = w.getsampwidth()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {width*8}-bit")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def main() -> None:
    wavs = sorted(CLONE_ROOT.rglob("VC_0*.wav"))
    print(f"found {len(wavs)} cloned wavs", flush=True)

    t0 = time.time()
    tr = PhoWhisperTranscriber(model_id=STT_MODEL_ID, device="auto", beams=1)
    print(f"model loaded {STT_MODEL_ID} in {time.time()-t0:.1f}s", flush=True)

    rows = []
    for i, wav in enumerate(wavs, 1):
        clip = wav.stem  # VC_01..VC_05
        profile = wav.parent.parent  # dir containing cloned_samples/
        ref = REF_BY_VC.get(clip)
        audio, sr = load_mono_float(wav)
        if sr != STT_SR:
            audio = soxr.resample(audio, sr, STT_SR)
        t = time.time()
        try:
            hyp = tr.transcribe(audio, STT_SR, clip_id=f"{profile.name}/{clip}")
        except Exception as e:  # noqa: BLE001
            hyp = ""
            err = repr(e)
        else:
            err = ""
        dur = time.time() - t
        m = eval_stt.score(ref, hyp) if ref else {}
        rows.append(
            {
                "path": str(wav.relative_to(REPO_ROOT)),
                "speaker_group": str(profile.relative_to(CLONE_ROOT)),
                "clip": clip,
                "ref": ref or "",
                "hyp": hyp,
                "wer": m.get("wer", ""),
                "cer": m.get("cer", ""),
                "word_errors": m.get("word_errors", ""),
                "ref_words": m.get("ref_words", ""),
                "char_errors": m.get("char_errors", ""),
                "ref_chars": m.get("ref_chars", ""),
                "number_mismatch": (
                    text_norm.has_number_mismatch(ref, hyp) if ref else ""
                ),
                "infer_time_s": round(dur, 3),
                "error": err,
            }
        )
        if i % 10 == 0 or i == len(wavs):
            print(f"{i}/{len(wavs)} ({time.time()-t0:.0f}s)", flush=True)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "roundtrip_rows.csv", index=False)

    good = df[df["error"] == ""].copy()
    good["wer"] = pd.to_numeric(good["wer"])
    good["cer"] = pd.to_numeric(good["cer"])
    good["clip_id"] = good["clip"]
    summary = {
        "n_wavs": len(df),
        "n_transcribed": int((df["hyp"] != "").sum()),
        "n_errors": int((df["error"] != "").sum()),
        "stt_model": STT_MODEL_ID,
        "corpus_wer": float(eval_stt.corpus_wer(good)),
        "mean_wer": float(good["wer"].mean()),
        "median_wer": float(good["wer"].median()),
        "mean_cer": float(good["cer"].median() * 0 + good["cer"].mean()),
        "wer_ci95": list(eval_stt.bootstrap_ci(good)),
        "exact_match_frac": float((good["wer"] == 0).mean()),
        "number_mismatch_files": good[good["number_mismatch"] == True][  # noqa: E712
            "path"
        ].tolist(),
        "per_clip": {
            clip: {
                "n": int((good["clip"] == clip).sum()),
                "corpus_wer": float(eval_stt.corpus_wer(good[good["clip"] == clip])),
                "mean_wer": float(good.loc[good["clip"] == clip, "wer"].mean()),
            }
            for clip in sorted(REF_BY_VC)
        },
        "per_speaker": {
            spk: {
                "n": int((good["speaker_group"] == spk).sum()),
                "corpus_wer": float(
                    eval_stt.corpus_wer(good[good["speaker_group"] == spk])
                ),
                "mean_wer": float(
                    good.loc[good["speaker_group"] == spk, "wer"].mean()
                ),
            }
            for spk in sorted(good["speaker_group"].unique())
        },
        "worst_files": (
            good.nlargest(10, "wer")[["path", "clip", "wer", "hyp"]].to_dict("records")
        ),
    }
    (OUT_DIR / "roundtrip_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_speaker", "worst_files")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
