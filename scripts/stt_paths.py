"""Centralized, repository-root-relative paths for the STT data pipeline.

Used by scripts/convert_audio.py, scripts/evaluate_asr.py and scripts/test_asr.py.
Importable because scripts/ is on sys.path when those scripts run directly.

Layout (Medallion):
  raw originals : data/audio/bronze/real_voice/<Drive hierarchy>
  annotations   : data/audio/gold/annotations.json (canonical ground truth)
  processed wavs: data/audio/silver/wav/real_voice/<mirrored hierarchy>
  manifests     : data/audio/silver/manifests/
  eval outputs  : data/audio/artifacts/evaluation/{predictions,metrics,error_analysis}/
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AUDIO_ROOT = ROOT / "data" / "audio"
RAW_DIR = AUDIO_ROOT / "bronze" / "real_voice"
ANNOTATIONS_FILE = AUDIO_ROOT / "gold" / "annotations.json"
ANNOTATIONS_CSV = AUDIO_ROOT / "gold" / "annotations.csv"

PROCESSED_WAV_DIR = AUDIO_ROOT / "silver" / "wav" / "real_voice"
MANIFESTS_DIR = AUDIO_ROOT / "silver" / "manifests"
EVAL_DIR = AUDIO_ROOT / "artifacts" / "evaluation"
PREDICTIONS_DIR = EVAL_DIR / "predictions"
METRICS_DIR = EVAL_DIR / "metrics"
ERROR_ANALYSIS_DIR = EVAL_DIR / "error_analysis"

AUDIO_SUFFIXES = (".m4a", ".wav", ".mp3", ".flac", ".ogg")

# Canonical source folders for benchmark file_ids when the same filename
# exists in multiple Drive folders (e.g. child re-recordings in "Trẻ con").
BENCHMARK_SOURCE_DIRS = (
    "Hoàng Tuấn/Nam 20 tuổi",
    "Phương Uyên/Nữ 20 tuổi",
)
