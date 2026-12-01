"""Hằng số Mục 2.1 (G21) phần TTS. Không import torch/transformers: chạy được trong venv riêng `.venv-tts`."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[3])))
VIENEU_DIR: Path = PROJECT_ROOT / "models" / "Vie-neu-v3-turbo"
VIENEU_ONNX_SUBDIR: str = "onnx_update"            # fp32 (int8 cần CPU có VNNI, Apple Silicon không có)
MOSS_CODEC_DIR: Path = PROJECT_ROOT / "models" / "MOSS-Audio-Tokenizer-Nano"
MOSS_CODEC_ONNX_DIR: Path = PROJECT_ROOT / "models" / "MOSS-Audio-Tokenizer-Nano-ONNX"
MOSS_CODEC_ONNX_REPO: str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"   # tên repo SDK tìm trong cache HF
TTS_CACHE_DIR: Path = Path(os.environ.get("TTS_CACHE_DIR", str(PROJECT_ROOT / "data" / "tts_cache")))
REPORTS_DIR: Path = PROJECT_ROOT / "sim_vision" / "reports"

TTS_WS_HOST: str = "127.0.0.1"
TTS_WS_PORT: int = 8767
TTS_WS_URL: str = f"ws://{TTS_WS_HOST}:{TTS_WS_PORT}"
TTS_TIMEOUT_S: float = 8.0
OUT_SAMPLE_RATE: int = 24000
MAX_TEXT_CHARS: int = 300
TARGET_RMS_DBFS: float = -20.0
PAD_S: float = 0.1
QUEUE_MAX: int = 4

# Giọng robot: TẠM chọn "Ngọc Huyền" (nữ, Bắc, giọng đọc tự nhiên) chờ người dùng nghe reports/voices/ (U4).
ROBOT_VOICE: str = os.environ.get("ROBOT_VOICE", "Ngọc Huyền")
# Đổi model / cách hậu xử lý ➔ đổi chuỗi này để cache cũ không bị dùng lại.
MODEL_VERSION: str = "vieneu-3.8.3/v3turbo/onnx_update-fp32/pp1"

# Hybrid TTS (OmniVoice): dataset giọng nhân bản — CHỈ ĐỌC, không ghi/xoá.
VOICE_CLONING_DIR: Path = Path(os.environ.get("VOICE_CLONING_DIR",
                                             str(PROJECT_ROOT / "data" / "processed" / "voice_cloning")))
# Loa nhân bản mặc định cho Path B; rỗng ➔ registry tự chọn (bỏ qua nhóm cần review M30/M50/F30_03).
TTS_DEFAULT_SPEAKER: str = os.environ.get("TTS_DEFAULT_SPEAKER", "")
OMNIVOICE_MODEL_VERSION: str = "g-omnivoice-0.2.1/zero-shot/pp1"
OMNIVOICE_MODEL_ID: str = "g-group-ai-lab/g-omnivoice"
# Path B chậm (~18-22s/request đo trên Apple Silicon) trong khi client timeout TTS_TIMEOUT_S.
# Ngân sách tối đa cho nhánh OmniVoice trước khi rơi xuống VieNeu — phải < TTS_TIMEOUT_S
# để fallback còn thời gian trả lời trong deadline client. Tăng biến này nếu nới deadline.
OMNIVOICE_TIMEOUT_S: float = float(os.environ.get("OMNIVOICE_TIMEOUT_S", str(TTS_TIMEOUT_S - 2.0)))

# Hybrid server (Path A + Path B): cổng riêng để chạy song song tts_server VieNeu (:8767) làm fallback.
HYBRID_TTS_WS_PORT: int = int(os.environ.get("HYBRID_TTS_WS_PORT", "8768"))
VIENEU_FALLBACK_URL: str = os.environ.get("VIENEU_FALLBACK_URL", TTS_WS_URL)
