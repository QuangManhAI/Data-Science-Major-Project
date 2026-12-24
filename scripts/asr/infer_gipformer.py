"""Quick standalone CLI inference test for Gipformer-1.5-Hospital v2 (sherpa-onnx).

Examples:
    .venv/Scripts/python.exe scripts/asr/infer_gipformer.py --limit 5 --nlu rule
    .venv/Scripts/python.exe scripts/asr/infer_gipformer.py --audio path/to/sample.wav --nlu phobert
    .venv/Scripts/python.exe scripts/asr/infer_gipformer.py --audio data/processed/wav --limit 10 --fp32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "sim_vision" / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from voice import config  # noqa: E402
from voice.gipformer_transcriber import GipformerTranscriber  # noqa: E402

AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".aac", ".ogg", ".flac", ".webm"}


def load_audio_16k(path: Path, target_sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 (PyAV first, soundfile fallback)."""
    try:
        import av

        container = av.open(str(path))
        if container.streams.audio:
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
            chunks = []
            for packet in container.demux(stream):
                try:
                    for frame in packet.decode():
                        for rf in resampler.resample(frame):
                            chunks.append(rf.to_ndarray())
                except Exception:
                    continue
            if chunks:
                return np.concatenate(chunks, axis=1)[0].astype(np.float32)
    except Exception:
        pass

    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        import scipy.signal

        n_out = int(len(mono) * float(target_sr) / sr)
        mono = scipy.signal.resample(mono, n_out).astype(np.float32)
    return mono


def collect_files(target: Path, limit: int) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        return files[:limit] if limit > 0 else files
    raise FileNotFoundError(f"Audio path not found: {target}")


def load_nlu_helper(mode: str, device: str):
    if mode == "none":
        return None
    from nlu.nlu import Nlu

    if mode == "rule":
        return Nlu("rule")
    from nlu.phobert_intent import PhoBertIntent
    from nlu.segment import segment

    dev = "cpu" if device == "cpu" else "auto"
    return Nlu("phobert", PhoBertIntent(device=dev), segment)


def main() -> int:
    p = argparse.ArgumentParser(description="Test Gipformer-1.5-Hospital v2 inference (+ optional NLU)")
    p.add_argument(
        "--audio",
        type=Path,
        default=config.wav_dir(),
        help="Audio file or directory (default: data/processed/wav)",
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=config.GIPFORMER_MODEL_DIR,
        help="Gipformer ONNX model directory",
    )
    p.add_argument("--fp32", action="store_true", help="Use FP32 ONNX instead of INT8")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for sherpa-onnx")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution provider (default: cpu)")
    p.add_argument("--beams", type=int, default=4, help="modified_beam_search max_active_paths")
    p.add_argument("--limit", type=int, default=5, help="Max files when --audio is a directory (0 = all)")
    p.add_argument("--nlu", choices=["none", "rule", "phobert"], default="rule", help="Optional downstream NLU")
    args = p.parse_args()

    files = collect_files(args.audio, args.limit)
    if not files:
        print(f"No audio files found at {args.audio}", file=sys.stderr)
        return 1

    quant = not args.fp32
    print(
        f"Loading Gipformer ({'INT8' if quant else 'FP32'}, provider={args.device}, "
        f"threads={args.threads}, beams={args.beams}) from {args.model_dir} ..."
    )
    t_load = time.perf_counter()
    tr = GipformerTranscriber(
        model_dir=args.model_dir,
        quantized=quant,
        num_threads=args.threads,
        max_active_paths=args.beams,
        provider=args.device,
        lowercase=True,
    )
    print(f"Loaded in {(time.perf_counter() - t_load) * 1000:.0f} ms | disk={tr.disk_size_mb():.2f} MiB")

    nlu = load_nlu_helper(args.nlu, args.device)
    if nlu is not None:
        print(f"Downstream NLU: {args.nlu}")

    lats: list[float] = []
    tot_audio = 0.0
    print("-" * 80)
    for fp in files:
        audio = load_audio_16k(fp)
        dur_s = audio.size / config.SAMPLE_RATE
        t0 = time.perf_counter()
        text = tr.transcribe(audio, config.SAMPLE_RATE, fp.stem)
        ms = (time.perf_counter() - t0) * 1000.0
        lats.append(ms)
        tot_audio += dur_s
        line = f"[{fp.name}] ({dur_s:.2f}s | {ms:.1f} ms | RTF {ms / 1000 / max(dur_s, 1e-6):.3f}) -> {text!r}"
        if nlu is not None:
            res = nlu.understand(text)
            line += f" | intent={res.intent} ({res.intent_conf:.2f}, {res.source}) slots={res.slots}"
        print(line)

    if len(lats) > 1:
        p50 = float(np.percentile(lats, 50))
        avg_rtf = (sum(lats) / 1000.0) / max(tot_audio, 1e-6)
        print("-" * 80)
        print(f"Done {len(lats)} clips ({tot_audio:.2f}s audio) | P50={p50:.1f} ms | Avg RTF={avg_rtf:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
