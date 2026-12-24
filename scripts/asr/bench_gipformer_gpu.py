"""Benchmark `Gipformer-1.5-Hospital v2` (FP32 & INT8 ONNX) on RTX 4060 GPU vs. CPU.

Evaluates `batch=1` on deterministic `test/clean_1m` (N=265) and `test/babble_10dB_2m` (N=265)
waveforms using `eval_gipformer_gold_4cond` helpers, measures actual GPU VRAM via `nvidia-smi`
while sessions are active, and runs a paired 50-clip CPU (`--threads 4`) check in the same
process state to report direct GPU speedup.

Usage:
  .\\.venv\\Scripts\\python.exe -u scripts/asr/bench_gipformer_gpu.py
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jiwer
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
SIM_PY = REPO / "sim_vision" / "python"
for p in (str(SCRIPTS_DIR), str(SIM_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_gipformer_gold_4cond import (  # noqa: E402
    ALL_CONDITIONS,
    load_hf_gold_splits,
    render_clip_audio,
)
from voice import config as voice_config  # noqa: E402
from voice.gipformer_transcriber import GipformerTranscriber  # noqa: E402
from voice.text_norm import normalize  # noqa: E402


def query_vram_mb(pid: int) -> tuple[float | None, float | None]:
    """Return `(pid_vram_mb, gpu_used_mb)` queried from `nvidia-smi`."""
    pid_mb = None
    gpu_mb = None
    try:
        out_apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out_apps.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                try:
                    pid_mb = float(parts[1])
                except ValueError:
                    pass
        out_gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        first = out_gpu.strip().splitlines()[0].strip()
        if first.replace(".", "", 1).isdigit():
            gpu_mb = float(first)
    except Exception:
        pass
    return pid_mb, gpu_mb


def run_condition(tr: GipformerTranscriber, clips: list[dict], wavs: list[np.ndarray]) -> dict:
    lats: list[float] = []
    w_err = 0
    w_ref = 0
    c_err = 0
    c_ref = 0
    em = 0
    tot_dur = sum(c["duration_s"] for c in clips)

    for clip, wav in zip(clips, wavs):
        t0 = time.perf_counter()
        hyp = tr.transcribe(wav, voice_config.SAMPLE_RATE, clip["sample_id"])
        lats.append((time.perf_counter() - t0) * 1000.0)

        ref_n = normalize(clip["transcript_final"])
        hyp_n = normalize(hyp)
        wr = jiwer.process_words(ref_n, hyp_n)
        cr = jiwer.process_characters(ref_n, hyp_n)
        w_err += wr.substitutions + wr.deletions + wr.insertions
        w_ref += len(ref_n.split())
        c_err += cr.substitutions + cr.deletions + cr.insertions
        c_ref += len(ref_n)
        if ref_n == hyp_n:
            em += 1

    n = len(clips)
    return {
        "n": n,
        "wer_pct": round(100.0 * w_err / max(w_ref, 1), 2),
        "cer_pct": round(100.0 * c_err / max(c_ref, 1), 2),
        "exact_match_pct": round(100.0 * em / max(n, 1), 2),
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "mean_latency_ms": round(float(np.mean(lats)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "avg_rtf": round((sum(lats) / 1000.0) / max(tot_dur, 1e-6), 4),
    }


def main() -> None:
    model_dir = REPO / "models" / "gipformer15-hospital-v2"
    out_path = REPO / "experiments" / "results" / "gipformer_gpu_benchmark.json"
    pid = os.getpid()

    _, test_clips = load_hf_gold_splits(
        "TDV/robo-helper-hospital-vi-asr",
        REPO / "data" / "external" / "gold_asr_hf_cache",
    )
    cond_clean = ALL_CONDITIONS[0]  # clean_1m
    cond_noisy = ALL_CONDITIONS[2]  # babble_10dB_2m

    print("Pre-rendering deterministic Test clean_1m (265) & babble_10dB_2m (265)...", flush=True)
    rendered = {
        cond_clean.name: [render_clip_audio(c, test_clips, cond_clean) for c in test_clips],
        cond_noisy.name: [render_clip_audio(c, test_clips, cond_noisy) for c in test_clips],
    }

    _, base_gpu_mb = query_vram_mb(pid)
    gpu_name = "NVIDIA GeForce RTX 4060 Laptop GPU"
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
        ).strip().splitlines()[0]
    except Exception:
        pass

    results: dict[str, dict] = {}
    clips_50 = test_clips[:50]
    wavs_50_clean = rendered[cond_clean.name][:50]

    for key, quant, n_eval in [
        ("gipformer15_hospital_v2_fp32_gpu", False, len(test_clips)),
        ("gipformer15_hospital_v2_int8_gpu", True, 50),
    ]:
        eval_clips = test_clips if n_eval == len(test_clips) else clips_50
        eval_clean = rendered[cond_clean.name] if n_eval == len(test_clips) else wavs_50_clean
        print(f"\n=== Benchmarking [{key}] (batch=1, provider=cuda, N={n_eval}) ===", flush=True)
        t0 = time.perf_counter()
        tr = GipformerTranscriber(
            model_dir=model_dir,
            quantized=quant,
            num_threads=4,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            provider="cuda",
        )
        load_s = round(time.perf_counter() - t0, 2)
        for w in eval_clean[:3]:
            tr.transcribe(w, voice_config.SAMPLE_RATE)
        pid_vram_mb, active_gpu_mb = query_vram_mb(pid)

        res_clean = run_condition(tr, eval_clips, eval_clean)
        res_noisy = (
            run_condition(tr, eval_clips, rendered[cond_noisy.name])
            if n_eval == len(test_clips)
            else None
        )
        pid_vram_end, active_gpu_end = query_vram_mb(pid)
        peak_pid_vram = max([x for x in (pid_vram_mb, pid_vram_end) if x is not None], default=None)
        peak_delta = max(
            [
                round(max(x - (base_gpu_mb or 0.0), 0.0), 1)
                for x in (active_gpu_mb, active_gpu_end)
                if x is not None
            ],
            default=None,
        )

        entry: dict = {
            "provider": "cuda",
            "quantized": quant,
            "int8_gpu_n": n_eval if quant else None,
            "disk_size_mb": tr.disk_size_mb(),
            "load_s": load_s,
            "pid_vram_mb": peak_pid_vram,
            "gpu_used_delta_mb": peak_delta,
            "clean_1m": res_clean,
        }
        if res_noisy is not None:
            entry["babble_10dB_2m"] = res_noisy
        results[key] = entry

        print(
            f"  [clean_1m N={n_eval:3d}] WER={res_clean['wer_pct']:5.2f}% | EM={res_clean['exact_match_pct']:5.2f}% | "
            f"P50={res_clean['p50_latency_ms']:5.1f}ms | P95={res_clean['p95_latency_ms']:5.1f}ms | RTF={res_clean['avg_rtf']:.4f}",
            flush=True,
        )
        if res_noisy is not None:
            print(
                f"  [10dB_2m  N={n_eval:3d}] WER={res_noisy['wer_pct']:5.2f}% | EM={res_noisy['exact_match_pct']:5.2f}% | "
                f"P50={res_noisy['p50_latency_ms']:5.1f}ms | P95={res_noisy['p95_latency_ms']:5.1f}ms | RTF={res_noisy['avg_rtf']:.4f}",
                flush=True,
            )
        print(f"  VRAM pid={peak_pid_vram} MB | gpu_delta={peak_delta} MB | load={load_s}s", flush=True)
        del tr
        gc.collect()

    # Paired 50-clip CPU baseline on same host state for direct GPU speedup ratio
    paired_cpu: dict[str, dict] = {}
    wavs_50 = wavs_50_clean
    for key, quant in [
        ("gipformer15_hospital_v2_fp32_cpu50", False),
        ("gipformer15_hospital_v2_int8_cpu50", True),
    ]:
        tr = GipformerTranscriber(
            model_dir=model_dir,
            quantized=quant,
            num_threads=4,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            provider="cpu",
        )
        paired_cpu[key] = run_condition(tr, clips_50, wavs_50)
        print(
            f"  [paired cpu N=50 | {key}] P50={paired_cpu[key]['p50_latency_ms']:.1f}ms | RTF={paired_cpu[key]['avg_rtf']:.4f}",
            flush=True,
        )
        del tr
        gc.collect()

    payload = {
        "gpu_name": gpu_name,
        "sherpa_onnx_wheel": "2.0.4+cuda12.cudnn9",
        "batch_size": 1,
        "base_gpu_memory_used_mb": base_gpu_mb,
        "gpu_results": results,
        "paired_cpu_50_clean_1m": paired_cpu,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved GPU benchmark JSON: {out_path}", flush=True)


if __name__ == "__main__":
    main()
