"""Hằng số Mục 2.1 (bản Python). Đường dẫn đọc từ biến môi trường nếu có."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]

DATA_DIR: Path = Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data")))
# Dữ liệu thật nằm ở data/raw/real_voice (người dùng chọn 2026-10-21, khác Mục 2.4).
RAW_SUBDIR: str = "raw/real_voice"
SCRIPT_MD: Path = REPO_ROOT / "docs" / "kich_ban_thu_am.md"

STT_WS_HOST: str = "127.0.0.1"
STT_WS_PORT: int = 8766
STT_WS_URL: str = f"ws://{STT_WS_HOST}:{STT_WS_PORT}"
# Mặc định: PhoASR-whisper-small đã merge LoRA hospital (models/PhoASR-whisper-small-hospital-merged),
# sau đó tới bản fine-tune cũ (models/finetuned/phoasr_small_hospital_best),
# thiếu cả hai ➔ lùi về bản gốc models/PhoASR-whisper-small.
_STT_MERGED_DIR: Path = REPO_ROOT / "models" / "PhoASR-whisper-small-hospital-merged"
_STT_FT_DIR: Path = REPO_ROOT / "models" / "finetuned" / "phoasr_small_hospital_best"
_STT_BASE_DIR: Path = REPO_ROOT / "models" / "PhoASR-whisper-small"
_GIPFORMER_FT_DIR: Path = REPO_ROOT / "models" / "gipformer15-hospital-v2"


def resolve_stt_model_id(env_override: str | None = None) -> str:
    """Resolve STT model path/ID: env STT_MODEL_ID > merged LoRA > legacy finetuned > base."""
    override = env_override if env_override is not None else os.environ.get("STT_MODEL_ID")
    if override:
        return override
    for candidate in (_STT_MERGED_DIR, _STT_FT_DIR, _STT_BASE_DIR):
        if (candidate / "model.safetensors").is_file():
            return str(candidate)
    return str(_STT_BASE_DIR)


def resolve_gipformer_model_dir(env_override: str | None = None) -> Path:
    """Resolve Gipformer ONNX model dir: env GIPFORMER_MODEL_DIR > repo INT8/FP32 dir."""
    override = env_override if env_override is not None else os.environ.get("GIPFORMER_MODEL_DIR")
    if override:
        return Path(override)
    return _GIPFORMER_FT_DIR


STT_MODEL_ID: str = resolve_stt_model_id()
GIPFORMER_MODEL_DIR: Path = resolve_gipformer_model_dir()
STT_ENGINE_DEFAULT: str = os.environ.get(
    "STT_ENGINE",
    "gipformer" if (_GIPFORMER_FT_DIR / "encoder.int8.onnx").is_file() else "phoasr",
)
SAMPLE_RATE: int = 16000

TALK_TRIGGER_DIST: float = 2.0
TURN_DURATION_S: float = 0.6
STT_TIMEOUT_S: float = 10.0
NPC_COOLDOWN_S: float = 8.0
MAX_TURNS: int = 1
SUBTITLE_S: float = 4.0
REF_DIST_M: float = 1.0
DEFAULT_SNR_DB: float = 20.0


def processed_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / "processed"


def manifest_path(data_dir: Path | None = None) -> Path:
    return processed_dir(data_dir) / "manifest.csv"


def wav_dir(data_dir: Path | None = None) -> Path:
    return processed_dir(data_dir) / "wav"
