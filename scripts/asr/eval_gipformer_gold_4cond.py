"""Benchmark Gipformer (`1.5`, `v3-ZAC2026`, `Hospital-v2`) vs. PhoASR LoRA v2 on Gold 4-cond splits.

Evaluates on exact speaker-disjoint Gold splits (`TDV/robo-helper-hospital-vi-asr`):
  - Validation (N=255): `clean_1m`, `babble_10dB_2m` -> Composite Val WER = 0.5*Clean + 0.5*Noisy
  - Test       (N=265): `clean_1m`, `babble_20dB_1m`, `babble_10dB_2m`, `babble_5dB_3m`

Computes:
  - ASR WER, CER, Exact Match (`voice.text_norm.normalize`)
  - Breakdown by mode (`_r`/`_n`), region (`Nam`/`Trung`/`Bac`), speaker, and child (`Phuong_Uyen_Nu_10`)
  - E2E Cascade (`STT -> NLU [Rule & PhoBERT] -> Policy`) including `cap_cuu` recall
  - Edge Deployment metrics (`P50`/`mean`/`P95` latency, `RTF`, disk MB, CUDA peak VRAM MB)

Defers `torch` and `PhoBertIntent` loading until after all CPU `sherpa-onnx` ASR passes
finish so low-RAM hosts do not pagefile-thrash during ONNX evaluation.

Usage:
  .\\.venv\\Scripts\\python.exe scripts/asr/eval_gipformer_gold_4cond.py --threads 4 --only-ft --batch-size 16
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
SIM_PY = REPO / "sim_vision" / "python"
if str(SIM_PY) not in sys.path:
    sys.path.insert(0, str(SIM_PY))

from voice import audio_sim, config as voice_config  # noqa: E402
from voice.gipformer_transcriber import GipformerTranscriber, build_hospital_hotwords  # noqa: E402
from voice.text_norm import normalize  # noqa: E402


@dataclass(frozen=True)
class EvalCondition:
    name: str
    distance_m: float
    noise: str
    snr_db: float


ALL_CONDITIONS: tuple[EvalCondition, ...] = (
    EvalCondition("clean_1m", 1.0, "none", 30.0),
    EvalCondition("babble_20dB_1m", 1.0, "babble", 20.0),
    EvalCondition("babble_10dB_2m", 2.0, "babble", 10.0),
    EvalCondition("babble_5dB_3m", 3.0, "babble", 5.0),
)
VAL_CONDITIONS: tuple[EvalCondition, ...] = (
    ALL_CONDITIONS[0],  # clean_1m
    ALL_CONDITIONS[2],  # babble_10dB_2m
)


def condition_seed(clip_id: str, cond: EvalCondition) -> int:
    return zlib.crc32(f"0:{clip_id}:{cond.distance_m}:{cond.snr_db}:{cond.noise}".encode())


def load_hf_gold_splits(dataset_id: str, cache_dir: Path) -> tuple[list[dict], list[dict]]:
    """Load Validation (255) & Test (265) from HF dataset and assert 0 speaker overlap."""
    from datasets import load_dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id)

    train_spks = set(ds["train"]["physical_speaker_id"])
    val_spks = set(ds["validation"]["physical_speaker_id"])
    test_spks = set(ds["test"]["physical_speaker_id"])
    assert not (train_spks & val_spks), f"Speaker leak train/val: {train_spks & val_spks}"
    assert not (train_spks & test_spks), f"Speaker leak train/test: {train_spks & test_spks}"
    assert not (val_spks & test_spks), f"Speaker leak val/test: {val_spks & test_spks}"
    print(
        f"Verified 0 speaker overlap: train={len(train_spks)} spk ({len(ds['train'])}), "
        f"val={len(val_spks)} spk ({len(ds['validation'])}), "
        f"test={len(test_spks)} spk ({len(ds['test'])})",
        flush=True,
    )

    def decode_split(split_name: str) -> list[dict]:
        rows: list[dict] = []
        for r in ds[split_name]:
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            if sr != voice_config.SAMPLE_RATE:
                raise ValueError(f"{r['sample_id']}: expected {voice_config.SAMPLE_RATE} Hz, got {sr}")
            mono = wav.mean(axis=1).astype(np.float32)
            rows.append(
                {
                    "sample_id": r["sample_id"],
                    "speaker_id": r["physical_speaker_id"],
                    "transcript_final": r["transcript_final"],
                    "recording_mode": r.get("recording_mode", "unknown"),
                    "region": r.get("region", "unknown"),
                    "intent_gt": r.get("intent", "unknown"),
                    "human_verified": str(r.get("human_verified", "0")),
                    "audio": mono,
                    "duration_s": float(mono.size / voice_config.SAMPLE_RATE),
                }
            )
        return rows

    return decode_split("validation"), decode_split("test")


def render_clip_audio(clip: dict, pool: list[dict], cond: EvalCondition) -> np.ndarray:
    """Deterministic distance/babble mixing identical to eval_e2e_stt_nlu_hospital.py."""
    rng = np.random.default_rng(condition_seed(clip["sample_id"], cond))
    if cond.noise == "none":
        rendered, _ = audio_sim.render(clip["audio"], cond.distance_m, cond.snr_db, "none", rng)
        return rendered

    others = [c["audio"] for c in pool if c["speaker_id"] != clip["speaker_id"]]
    if not others:
        others = [c["audio"] for c in pool if c["sample_id"] != clip["sample_id"]]

    def noise_fn(noise: str, n: int, local_rng: np.random.Generator) -> np.ndarray:
        k = min(int(local_rng.integers(audio_sim.BABBLE_MIN, audio_sim.BABBLE_MAX + 1)), len(others))
        picks = sorted(local_rng.choice(len(others), size=k, replace=False))
        return audio_sim.make_babble([others[i] for i in picks], n, local_rng)

    rendered, _ = audio_sim.render(
        clip["audio"],
        cond.distance_m,
        cond.snr_db,
        cond.noise,
        rng,
        noise_fn=noise_fn,
    )
    return rendered


def dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def compute_asr_slice_metrics(records: list[dict]) -> dict:
    w_err = sum(r["word_errs"] for r in records)
    w_ref = sum(r["ref_words"] for r in records)
    c_err = sum(r["char_errs"] for r in records)
    c_ref = sum(r["ref_chars"] for r in records)
    em = sum(1 for r in records if r["exact_match"])
    n = len(records)
    return {
        "n": n,
        "wer_pct": round(100.0 * w_err / max(w_ref, 1), 2),
        "cer_pct": round(100.0 * c_err / max(c_ref, 1), 2),
        "exact_match_pct": round(100.0 * em / max(n, 1), 2),
    }


def evaluate_nlu_cascade(
    records: list[dict],
    nlu_rule,
    nlu_phobert,
    rule_cache: dict[str, tuple[str, str, str | None]],
    phobert_cache: dict[str, tuple[str, str, str | None]],
    policy_mod,
    nlu_cfg_mod,
) -> dict:
    def run_cached(nlu_obj, cache: dict, text: str) -> tuple[str, str, str | None]:
        key = text.strip()
        if key not in cache:
            res = nlu_obj.understand(key)
            pol = policy_mod.decide(res, 0, None, nlu_cfg_mod.CONF_THRESHOLD_DEFAULT)
            cache[key] = (res.intent, pol.action, pol.target)
        return cache[key]

    out: dict = {}
    for label, nlu_obj, cache in [
        ("e2e_rule", nlu_rule, rule_cache),
        ("e2e_phobert", nlu_phobert, phobert_cache),
    ]:
        if nlu_obj is None:
            continue
        n = len(records)
        intent_vs_gt_meta = 0
        intent_vs_gt_nlu = 0
        policy_vs_gt_nlu = 0
        cap_cuu_total = 0
        cap_cuu_hits = 0

        for r in records:
            gt_meta_intent = r["intent_gt"]
            gt_i, gt_a, gt_tgt = run_cached(nlu_obj, cache, r["transcript_final"])
            pr_i, pr_a, pr_tgt = run_cached(nlu_obj, cache, r["hyp_raw"])
            if pr_i == gt_meta_intent:
                intent_vs_gt_meta += 1
            if pr_i == gt_i:
                intent_vs_gt_nlu += 1
            if (pr_a, pr_tgt) == (gt_a, gt_tgt):
                policy_vs_gt_nlu += 1
            if gt_meta_intent == "cap_cuu":
                cap_cuu_total += 1
                if pr_i == "cap_cuu":
                    cap_cuu_hits += 1

        out[label] = {
            "intent_vs_gt_meta_pct": round(100.0 * intent_vs_gt_meta / max(n, 1), 2),
            "intent_vs_transcript_nlu_pct": round(100.0 * intent_vs_gt_nlu / max(n, 1), 2),
            "policy_vs_transcript_nlu_pct": round(100.0 * policy_vs_gt_nlu / max(n, 1), 2),
            "cap_cuu_recall_pct": round(100.0 * cap_cuu_hits / max(cap_cuu_total, 1), 2),
            "cap_cuu_hits": cap_cuu_hits,
            "cap_cuu_total": cap_cuu_total,
        }
    return out


def run_asr_for_model(
    model_key: str,
    model_spec: dict,
    rendered_val: dict[str, list[np.ndarray]],
    rendered_test: dict[str, list[np.ndarray]],
    val_clips: list[dict],
    test_clips: list[dict],
    batch_size: int,
    pred_rows_out: list[dict],
) -> tuple[dict, dict[str, dict[str, list[dict]]]]:
    """Run Phase-1 ASR transcription & subgroup metrics; return summary + raw records per split/condition."""
    print(f"\n================ Evaluating ASR [{model_key}] ================", flush=True)
    is_cuda = False
    torch_mod = None
    if model_spec["family"] == "gipformer":
        transcriber = GipformerTranscriber(
            model_dir=model_spec["model_dir"],
            quantized=model_spec["quantized"],
            num_threads=model_spec.get("num_threads", 4),
            decoding_method="modified_beam_search",
            max_active_paths=model_spec.get("beam", 4),
            hotwords_file=model_spec.get("hotwords_file"),
            hotwords_score=model_spec.get("hotwords_score", 2.5),
        )
        disk_mb = transcriber.disk_size_mb()
        vram_peak_mb = 0.0
    else:
        import torch as torch_mod  # deferred so CPU sherpa-onnx never competes with torch memory
        from voice.transcriber import PhoWhisperTranscriber

        transcriber = PhoWhisperTranscriber(
            model_id=str(model_spec["model_dir"]),
            device="auto",
            beams=1,
        )
        is_cuda = transcriber.device == "cuda"
        disk_mb = dir_size_mb(Path(model_spec["model_dir"]))
        if is_cuda:
            torch_mod.cuda.reset_peak_memory_stats()
        vram_peak_mb = 0.0

    raw_recs: dict[str, dict[str, list[dict]]] = {"validation": {}, "test": {}}

    def eval_split(
        split_key: str,
        log_tag: str,
        clips: list[dict],
        conds: tuple[EvalCondition, ...],
        audio_map: dict[str, list[np.ndarray]],
    ) -> dict:
        cond_summary: dict[str, dict] = {}
        for cond in conds:
            recs: list[dict] = []
            lat_ms: list[float] = []
            total_audio_s = sum(c["duration_s"] for c in clips)
            wavs = audio_map[cond.name]

            hyps_all: list[str] = []
            if model_spec["family"] == "gipformer" and batch_size > 1:
                for start in range(0, len(clips), batch_size):
                    chunk_w = wavs[start : start + batch_size]
                    t0 = time.perf_counter()
                    chunk_h = transcriber.transcribe_batch(chunk_w, voice_config.SAMPLE_RATE)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    per_clip_ms = dt_ms / max(len(chunk_w), 1)
                    hyps_all.extend(chunk_h)
                    lat_ms.extend([per_clip_ms] * len(chunk_w))
            else:
                for clip, wav in zip(clips, wavs):
                    t0 = time.perf_counter()
                    hyp = transcriber.transcribe(wav, voice_config.SAMPLE_RATE, clip["sample_id"])
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    hyps_all.append(hyp)
                    lat_ms.append(dt_ms)

            for clip, hyp, dt_ms in zip(clips, hyps_all, lat_ms):
                ref_norm = normalize(clip["transcript_final"])
                hyp_norm = normalize(hyp)
                w = jiwer.process_words(ref_norm, hyp_norm)
                c = jiwer.process_characters(ref_norm, hyp_norm)
                w_errs = w.substitutions + w.deletions + w.insertions
                c_errs = c.substitutions + c.deletions + c.insertions
                rec = {
                    "sample_id": clip["sample_id"],
                    "speaker_id": clip["speaker_id"],
                    "recording_mode": clip["recording_mode"],
                    "region": clip["region"],
                    "intent_gt": clip["intent_gt"],
                    "transcript_final": clip["transcript_final"],
                    "hyp_raw": hyp,
                    "ref_norm": ref_norm,
                    "hyp_norm": hyp_norm,
                    "word_errs": w_errs,
                    "ref_words": len(ref_norm.split()),
                    "char_errs": c_errs,
                    "ref_chars": len(ref_norm),
                    "exact_match": ref_norm == hyp_norm,
                    "latency_ms": dt_ms,
                }
                recs.append(rec)

                if split_key == "test":
                    pred_rows_out.append(
                        {
                            "model": model_key,
                            "condition": cond.name,
                            "sample_id": clip["sample_id"],
                            "speaker_id": clip["speaker_id"],
                            "recording_mode": clip["recording_mode"],
                            "region": clip["region"],
                            "intent_gt": clip["intent_gt"],
                            "ref_norm": ref_norm,
                            "hyp_norm": hyp_norm,
                            "wer": round(w_errs / max(rec["ref_words"], 1), 4),
                            "exact_match": int(rec["exact_match"]),
                            "latency_ms": round(dt_ms, 2),
                        }
                    )

            overall = compute_asr_slice_metrics(recs)
            by_mode = {
                m_key: compute_asr_slice_metrics([r for r in recs if r["recording_mode"] == m_key])
                for m_key in sorted({r["recording_mode"] for r in recs})
            }
            by_region = {
                reg: compute_asr_slice_metrics([r for r in recs if r["region"] == reg])
                for reg in sorted({r["region"] for r in recs})
            }
            by_speaker = {
                spk: compute_asr_slice_metrics([r for r in recs if r["speaker_id"] == spk])
                for spk in sorted({r["speaker_id"] for r in recs})
            }

            total_infer_s = sum(lat_ms) / 1000.0
            cond_res = {
                **overall,
                "p50_latency_ms": round(float(np.percentile(lat_ms, 50)), 2),
                "mean_latency_ms": round(float(np.mean(lat_ms)), 2),
                "p95_latency_ms": round(float(np.percentile(lat_ms, 95)), 2),
                "avg_rtf": round(total_infer_s / max(total_audio_s, 1e-6), 4),
                "by_mode": by_mode,
                "by_region": by_region,
                "by_speaker": by_speaker,
            }
            cond_summary[cond.name] = cond_res
            raw_recs[split_key][cond.name] = recs
            print(
                f"  [{log_tag:4s}/{cond.name:15s}] WER={cond_res['wer_pct']:5.2f}% | CER={cond_res['cer_pct']:4.2f}% | "
                f"EM={cond_res['exact_match_pct']:5.2f}% | P50={cond_res['p50_latency_ms']:6.1f}ms | RTF={cond_res['avg_rtf']:.4f}",
                flush=True,
            )
        return cond_summary

    val_res = eval_split("validation", "val", val_clips, VAL_CONDITIONS, rendered_val)
    test_res = eval_split("test", "test", test_clips, ALL_CONDITIONS, rendered_test)
    composite_val = round(0.5 * (val_res["clean_1m"]["wer_pct"] + val_res["babble_10dB_2m"]["wer_pct"]), 2)

    if is_cuda and torch_mod is not None:
        vram_peak_mb = round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 2)

    del transcriber
    gc.collect()
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()

    return (
        {
            "family": model_spec["family"],
            "description": model_spec["description"],
            "disk_size_mb": disk_mb,
            "vram_peak_mb": vram_peak_mb,
            "composite_val_wer_pct": composite_val,
            "validation": val_res,
            "test": test_res,
        },
        raw_recs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gipformer vs PhoASR v2 4-condition benchmark")
    parser.add_argument("--dataset-id", default="TDV/robo-helper-hospital-vi-asr")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--skip-phoasr", action="store_true")
    parser.add_argument(
        "--ft-dir",
        type=Path,
        default=REPO / "models" / "gipformer15-hospital-v2",
    )
    parser.add_argument("--include-ft", action="store_true")
    parser.add_argument("--only-ft", action="store_true")
    parser.add_argument(
        "--ft-models",
        default="fp32_plain,fp32_hw,int8_plain",
        help="Comma-separated subset of: fp32_plain, fp32_hw, int8_plain",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "experiments" / "results" / "gipformer_stage_a_benchmark.json",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO / "experiments" / "results" / "gipformer_stage_a_predictions.csv",
    )
    args = parser.parse_args()

    val_clips, test_clips = load_hf_gold_splits(
        args.dataset_id, REPO / "data" / "external" / "gold_asr_hf_cache"
    )

    print("Pre-rendering deterministic Val (255x2) & Test (265x4) waveforms...", flush=True)
    rendered_val = {
        cond.name: [render_clip_audio(c, val_clips, cond) for c in val_clips]
        for cond in VAL_CONDITIONS
    }
    rendered_test = {
        cond.name: [render_clip_audio(c, test_clips, cond) for c in test_clips]
        for cond in ALL_CONDITIONS
    }

    hotwords_path = build_hospital_hotwords()
    print(f"Hospital hotwords ({len(hotwords_path.read_text(encoding='utf-8').splitlines())} phrases): {hotwords_path}", flush=True)

    gip_specs: list[tuple[str, dict]] = []
    pho_specs: list[tuple[str, dict]] = []

    if not args.only_ft:
        gip_specs.extend(
            [
                (
                    "gipformer15_base_fp32",
                    {
                        "family": "gipformer",
                        "description": "g-group-ai-lab/gipformer1.5-68M-rnnt FP32 ONNX (CPU modified_beam_search beam=4)",
                        "model_dir": REPO / "models" / "gipformer1.5-68M-rnnt",
                        "quantized": False,
                        "num_threads": args.threads,
                        "beam": 4,
                    },
                ),
                (
                    "gipformer15_base_int8",
                    {
                        "family": "gipformer",
                        "description": "g-group-ai-lab/gipformer1.5-68M-rnnt INT8 ONNX (CPU modified_beam_search beam=4)",
                        "model_dir": REPO / "models" / "gipformer1.5-68M-rnnt",
                        "quantized": True,
                        "num_threads": args.threads,
                        "beam": 4,
                    },
                ),
                (
                    "gipformer_v3_zac2026_plain",
                    {
                        "family": "gipformer",
                        "description": "UnternAI/gipformer-v3-vi-zac2026 FP32 ONNX (Plain beam=4)",
                        "model_dir": REPO / "models" / "gipformer-v3-vi-zac2026",
                        "quantized": False,
                        "num_threads": args.threads,
                        "beam": 4,
                    },
                ),
                (
                    "gipformer_v3_zac2026_hotwords",
                    {
                        "family": "gipformer",
                        "description": "UnternAI/gipformer-v3-vi-zac2026 FP32 ONNX (+20 Hospital Hotwords, beam=12, score=2.5)",
                        "model_dir": REPO / "models" / "gipformer-v3-vi-zac2026",
                        "quantized": False,
                        "num_threads": args.threads,
                        "beam": 12,
                        "hotwords_file": hotwords_path,
                        "hotwords_score": 2.5,
                    },
                ),
            ]
        )
        if not args.skip_phoasr:
            pho_specs.append(
                (
                    "phoasr_lora_v2_merged",
                    {
                        "family": "phoasr",
                        "description": "TDV/PhoASR-whisper-small-hospital-vi Merged LoRA v2 (RTX 4060 CUDA FP16, beams=1)",
                        "model_dir": REPO / "models" / "PhoASR-whisper-small-hospital-merged",
                    },
                )
            )

    if args.only_ft or (args.include_ft and args.ft_dir.exists()):
        if not (args.ft_dir / "encoder.onnx").exists():
            raise FileNotFoundError(f"Fine-tuned ONNX directory incomplete: {args.ft_dir}")
        ft_catalog = {
            "fp32_plain": (
                "gipformer15_hospital_v2_fp32_plain",
                {
                    "family": "gipformer",
                    "description": "Gipformer-1.5-Hospital v2 FP32 ONNX (Plain beam=4, CPU)",
                    "model_dir": args.ft_dir,
                    "quantized": False,
                    "num_threads": args.threads,
                    "beam": 4,
                },
            ),
            "fp32_hw": (
                "gipformer15_hospital_v2_fp32_hw",
                {
                    "family": "gipformer",
                    "description": "Gipformer-1.5-Hospital v2 FP32 ONNX (+20 Hospital Hotwords, beam=12, score=2.5, CPU)",
                    "model_dir": args.ft_dir,
                    "quantized": False,
                    "num_threads": args.threads,
                    "beam": 12,
                    "hotwords_file": hotwords_path,
                    "hotwords_score": 2.5,
                },
            ),
            "int8_plain": (
                "gipformer15_hospital_v2_int8_plain",
                {
                    "family": "gipformer",
                    "description": "Gipformer-1.5-Hospital v2 INT8 ONNX (Plain beam=4, CPU)",
                    "model_dir": args.ft_dir,
                    "quantized": True,
                    "num_threads": args.threads,
                    "beam": 4,
                },
            ),
        }
        for short_key in [x.strip() for x in args.ft_models.split(",") if x.strip()]:
            if short_key not in ft_catalog:
                raise ValueError(f"Unknown --ft-models entry '{short_key}'; valid: {sorted(ft_catalog)}")
            gip_specs.append(ft_catalog[short_key])

    # Phase 1: Run CPU Gipformer models first (zero torch RAM overhead), then GPU PhoASR if requested
    results: dict[str, dict] = {}
    all_raw_recs: dict[str, dict[str, dict[str, list[dict]]]] = {}
    pred_rows: list[dict] = []

    for key, spec in gip_specs + pho_specs:
        summary, raw_recs = run_asr_for_model(
            key, spec, rendered_val, rendered_test, val_clips, test_clips, args.batch_size, pred_rows
        )
        results[key] = summary
        all_raw_recs[key] = raw_recs

    # Drop waveform buffers before loading PyTorch + PhoBERT so total RAM stays low
    n_val, n_test = len(val_clips), len(test_clips)
    del rendered_val, rendered_test, val_clips, test_clips
    gc.collect()

    # Phase 2: Evaluate Rule + PhoBERT NLU Cascade over stored predictions
    print("\n================ Phase 2: E2E Rule & PhoBERT NLU + Policy ================", flush=True)
    import torch
    from nlu import config as nlu_cfg_mod, policy as policy_mod
    from nlu.nlu import Nlu
    from nlu.phobert_intent import PhoBertIntent
    from nlu.segment import segment

    nlu_rule = Nlu("rule")
    nlu_phobert: Nlu | None = None
    try:
        pb_model = PhoBertIntent()
        nlu_phobert = Nlu("phobert", model=pb_model, segment=segment)
        print("Loaded PhoBertIntent + segmenter successfully.", flush=True)
    except Exception as exc:
        print(f"WARNING: PhoBertIntent unavailable ({exc}); continuing with Rule NLU only.", flush=True)

    rule_cache: dict = {}
    phobert_cache: dict = {}
    for model_key, model_res in results.items():
        print(f"  [E2E/{model_key}]", flush=True)
        for split_key in ("validation", "test"):
            for cond_name, recs in all_raw_recs[model_key][split_key].items():
                e2e = evaluate_nlu_cascade(
                    recs, nlu_rule, nlu_phobert, rule_cache, phobert_cache, policy_mod, nlu_cfg_mod
                )
                model_res[split_key][cond_name].update(e2e)
                if split_key == "test":
                    r_int = e2e["e2e_rule"]["intent_vs_gt_meta_pct"]
                    p_int = e2e["e2e_phobert"]["intent_vs_gt_meta_pct"] if "e2e_phobert" in e2e else 0.0
                    p_cc = e2e["e2e_phobert"]["cap_cuu_recall_pct"] if "e2e_phobert" in e2e else 0.0
                    print(
                        f"    test/{cond_name:15s} | RuleInt={r_int:5.2f}% | PhoBERTInt={p_int:5.2f}% (CC={p_cc:5.1f}%)",
                        flush=True,
                    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_id": args.dataset_id,
        "cpu_threads": args.threads,
        "decode_batch_size": args.batch_size,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_val": n_val,
        "n_test": n_test,
        "hotwords": hotwords_path.read_text(encoding="utf-8").splitlines(),
        "models": results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "model", "condition", "sample_id", "speaker_id", "recording_mode",
            "region", "intent_gt", "ref_norm", "hyp_norm", "wer", "exact_match", "latency_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pred_rows)

    print(f"\nSaved JSON: {args.out_json}", flush=True)
    print(f"Saved CSV : {args.out_csv} ({len(pred_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
