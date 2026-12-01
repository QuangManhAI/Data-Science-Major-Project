#!/usr/bin/env python3
"""OmniVoice zero-shot voice-cloning pipeline for Ariadne raw-voice dataset.
Run: /opt/homebrew/anaconda3/bin/python3 scripts/voice_cloning/run_pipeline.py [--scan-only]
Resumable: skips speakers/sentences already produced. Logs to reports/voice_cloning/pipeline.log
"""
import os, sys, json, csv, hashlib, subprocess, logging, time, re
from pathlib import Path

REPO = Path("/Users/pickapu/Documents/PyCharmMiscProject/Data-Science-Major-Project")
RAW = REPO / "data/raw/real_voice"
OUT = REPO / "data/processed/voice_cloning"
MANI = OUT / "manifests/voice_cloning_manifest.csv"
INV = OUT / "manifests/raw_voice_inventory.csv"
LOGDIR = REPO / "reports/voice_cloning"
EXCLUDE_DIRS = {"Open_Datasets", "Giọng clone"}  # external corpus / synthetic
TARGET_SR = 24000  # g-omnivoice output rate per model card
SENTENCES = [
    "Xin chào, tôi là robot hỗ trợ tại bệnh viện.",
    "Bạn vui lòng đi thẳng đến cuối hành lang.",
    "Khoa Nội nằm ở tầng hai, phòng 205.",
    "Bạn cần tôi hỗ trợ tìm phòng khám nào?",
    "Cảm ơn bạn đã sử dụng dịch vụ hỗ trợ của chúng tôi.",
]
AUDIO_EXT = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aac", ".opus"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGDIR / "pipeline.log"), logging.StreamHandler()],
)
log = logging.getLogger("vc")


def ffprobe(p: Path):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(p)],
            capture_output=True, text=True, timeout=30)
        j = json.loads(r.stdout or "{}")
        st = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), {})
        return {
            "dur": float(j.get("format", {}).get("duration") or st.get("duration") or 0),
            "sr": int(st.get("sample_rate") or 0),
            "ch": int(st.get("channels") or 0),
            "codec": st.get("codec_name", "?"),
        }
    except Exception:
        return None


def decode_pcm(p: Path, sr=16000):
    r = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        return None
    import numpy as np
    return np.frombuffer(r.stdout, dtype=np.float32), sr


def speech_stats(x, sr):
    import numpy as np
    if x is None or len(x) < sr:
        return {"dur": 0, "speech_ratio": 0, "rms": 0, "clipped": True}
    w = sr // 10
    n = len(x) // w
    fr = x[: n * w].reshape(n, w)
    rms = np.sqrt((fr ** 2).mean(1))
    speech = rms > max(0.01, rms.max() * 0.1)
    return {"dur": len(x) / sr, "speech_ratio": float(speech.mean()),
            "rms": float(np.sqrt((x ** 2).mean())), "clipped": bool((np.abs(x) > 0.99).mean() > 0.001)}


def is_speaker_dir(d: Path):
    return any(f.suffix.lower() in AUDIO_EXT for f in d.iterdir() if f.is_file())


def scan_speakers():
    speakers = []
    for root, dirs, files in os.walk(RAW):
        rel = Path(root).relative_to(RAW)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            dirs[:] = []
            continue
        d = Path(root)
        af = [f for f in files if Path(f).suffix.lower() in AUDIO_EXT]
        if af:
            speakers.append((rel, d, af))
        dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
    return sorted(speakers, key=lambda t: str(t[0]))


def write_inv_row(w, rel, f, info, size):
    w.writerow({"relative_path": str(rel / f), "filename": f, "parent_folder": str(rel),
                "file_extension": Path(f).suffix, "file_size_bytes": size,
                "duration_seconds": round(info["dur"], 3) if info else "",
                "sample_rate": info["sr"] if info else "", "channels": info["ch"] if info else "",
                "codec": info["codec"] if info else "", "readable": bool(info and info["dur"] > 0)})


def select_reference(files_info):
    """files_info: [(path, dur, speech_ratio, rms, clipped)]. Return best (path, offset, dur) plan."""
    cands = [f for f in files_info if f[1] >= 3.0 and not f[4]]
    pool = cands or files_info
    if not pool:
        return None
    def score(t):
        dur = min(t[1], 10.0)
        dur_pen = abs(dur - 6.0) * 0.05
        return t[2] - dur_pen + min(t[3], 0.2)
    return max(pool, key=score)


def export_reference(src: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    orig = dst_dir / "reference_original.wav"
    sel = dst_dir / "reference_selected.wav"
    if not orig.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", str(src), "-ac", "1", "-ar", str(TARGET_SR),
                        str(orig)], timeout=120)
    # trim silence, cap 10s -> selected
    subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", str(orig),
                    "-af", "silenceremove=start_periods=1:start_threshold=-35dB:start_silence=0.15,"
                           "areverse,silenceremove=start_periods=1:start_threshold=-35dB:start_silence=0.15,areverse,"
                           "atrim=0:10,loudnorm=I=-20:TP=-2:LRA=11",
                    str(sel)], timeout=120)
    info = ffprobe(sel)
    return orig if orig.exists() else None, sel if sel.exists() and info and info["dur"] >= 1 else None, info


def main():
    LOGDIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    speakers = scan_speakers()
    log.info("speaker dirs: %d", len(speakers))

    # --- inventory ---
    new_inv = not INV.exists()
    with open(INV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["relative_path", "filename", "parent_folder",
                                           "file_extension", "file_size_bytes", "duration_seconds",
                                           "sample_rate", "channels", "codec", "readable"])
        if new_inv:
            w.writeheader()
        inv_rows = []
        for rel, d, af in speakers:
            for f in af:
                info = ffprobe(d / f)
                write_inv_row(w, rel, f, info, (d / f).stat().st_size)
                inv_rows.append((d / f, info))
        fh.flush()
    log.info("inventory written: %d files", len(inv_rows))

    if "--scan-only" in sys.argv:
        return

    # --- model ---
    import torch, soundfile as sf
    from omnivoice import OmniVoice
    log.info("loading g-omnivoice on cpu ...")
    model = OmniVoice.from_pretrained("g-group-ai-lab/g-omnivoice", device_map="cpu",
                                      dtype=torch.float32)
    log.info("model loaded")

    new_mani = not MANI.exists()
    mfh = open(MANI, "a", newline="")
    mw = csv.DictWriter(mfh, fieldnames=["speaker_id", "age_group", "gender", "source_dir",
                                       "reference_audio", "sentence_id", "input_text",
                                       "output_path", "output_duration_s", "output_sample_rate",
                                       "model", "status", "error"])
    if new_mani:
        mw.writeheader()

    done_keys = set()
    if not new_mani:
        with open(MANI) as fh:
            for r in csv.DictReader(fh):
                if r["status"] == "ok":
                    done_keys.add((r["speaker_id"], r["sentence_id"]))

    for rel, d, af in speakers:
        sid = "_".join(rel.parts)
        sdir = OUT / rel
        sdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        # gather file stats
        fis = []
        for f in af:
            info = ffprobe(d / f)
            pcm = decode_pcm(d / f)  # decode gives ground-truth duration (some opus/webm lack header dur)
            st = speech_stats(*pcm) if pcm else None
            if st is None or st["dur"] < 1.0:
                continue
            dur = info["dur"] if info and info["dur"] >= 1.0 else st["dur"]
            fis.append((d / f, dur, st["speech_ratio"], st["rms"], st["clipped"]))
        if not fis:
            log.warning("[%s] no readable audio -> pending_review", sid)
            (sdir / "metadata.json").write_text(json.dumps(
                {"speaker_id": sid, "status": "pending_review", "reason": "no readable audio"}, ensure_ascii=False, indent=2))
            continue
        best = select_reference(fis)
        ref_dir = sdir / "reference"
        sel = ref_dir / "reference_selected.wav"
        if not sel.exists():
            ro, rs, sinfo = export_reference(best[0], ref_dir)
            if not rs:
                log.warning("[%s] reference export failed -> pending_review", sid)
                (sdir / "metadata.json").write_text(json.dumps(
                    {"speaker_id": sid, "status": "pending_review",
                     "reason": "reference export failed"}, ensure_ascii=False, indent=2))
                continue
        else:
            sinfo = ffprobe(sel)
            ro = ref_dir / "reference_original.wav"
        log.info("[%s] ref=%s sel_dur=%.2fs", sid, best[0].name, sinfo["dur"])

        cdir = sdir / "cloned_samples"
        cdir.mkdir(exist_ok=True)
        ok = fail = 0
        for i, text in enumerate(SENTENCES, 1):
            key = (sid, f"VC_{i:02d}")
            op = cdir / f"VC_{i:02d}.wav"
            if key in done_keys and op.exists():
                ok += 1
                continue
            try:
                audio = model.generate(text=text, language="vi", ref_audio=str(sel))
                sf.write(str(op), audio[0], TARGET_SR)
                oi = ffprobe(op)
                mw.writerow({"speaker_id": sid, "age_group": rel.parent.name if len(rel.parts) > 1 else rel.parts[0],
                             "gender": "", "source_dir": str(d), "reference_audio": str(sel.relative_to(REPO)),
                             "sentence_id": f"VC_{i:02d}", "input_text": text,
                             "output_path": str(op.relative_to(REPO)),
                             "output_duration_s": round(oi["dur"], 3) if oi else "",
                             "output_sample_rate": TARGET_SR, "model": "g-group-ai-lab/g-omnivoice",
                             "status": "ok", "error": ""})
                mfh.flush()
                ok += 1
            except Exception as e:
                mw.writerow({"speaker_id": sid, "age_group": rel.parent.name if len(rel.parts) > 1 else rel.parts[0],
                             "gender": "", "source_dir": str(d), "reference_audio": str(sel.relative_to(REPO)),
                             "sentence_id": f"VC_{i:02d}", "input_text": text, "output_path": "",
                             "output_duration_s": "", "output_sample_rate": "",
                             "model": "g-group-ai-lab/g-omnivoice", "status": "failed",
                             "error": str(e)[:300]})
                mfh.flush()
                fail += 1
                log.error("[%s] VC_%02d failed: %s", sid, i, e)
        status = "completed" if ok == 5 else ("partial" if ok else "failed")
        meta = {"speaker_id": sid,
                "age_group": rel.parent.name if len(rel.parts) > 1 else rel.parts[0],
                "source_directory": str(d.relative_to(REPO)),
                "reference_audio": {"source_file": best[0].name,
                                    "selected_file": str(sel.relative_to(REPO)),
                                    "duration_seconds": round(sinfo["dur"], 3),
                                    "sample_rate": sinfo["sr"], "channels": sinfo["ch"],
                                    "preprocessing": ["mono_conversion", "resample_24k",
                                                      "silence_trim", "atrim_10s", "loudnorm_-20LUFS"]},
                "model": {"name": "g-group-ai-lab/g-omnivoice", "method": "zero-shot-voice-cloning",
                          "runtime": "omnivoice 0.2.1", "device": "cpu"},
                "generation": {"sentences_total": 5, "sentences_successful": ok, "sentences_failed": fail},
                "status": status,
                "elapsed_s": round(time.time() - t0, 1)}
        (sdir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        # evaluation.json — technical QC only; perceptual metrics pending manual eval
        dec_ok = sum(1 for f in cdir.glob("VC_*.wav") if (ffprobe(f) or {}).get("dur", 0) > 0)
        (sdir / "evaluation.json").write_text(json.dumps(
            {"outputs_decode_ok": dec_ok, "outputs_expected": 5,
             "similarity_mos": "pending_manual_evaluation",
             "intelligibility": "pending_manual_evaluation"}, indent=2))
        log.info("[%s] done ok=%d fail=%d (%.0fs)", sid, ok, fail, time.time() - t0)

    mfh.close()
    log.info("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
