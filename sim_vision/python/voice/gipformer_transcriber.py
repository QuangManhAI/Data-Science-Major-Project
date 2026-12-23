"""Sherpa-ONNX Zipformer RNN-T wrapper (`GipformerTranscriber`) compatible with `PhoWhisperTranscriber`."""

from __future__ import annotations

import json
import os
import sys
import sysconfig
from pathlib import Path

_CUDA_DLL_HANDLES: list[object] = []


def _register_windows_cuda_dlls() -> None:
    """Expose bundled PyTorch CUDA 12 / cuDNN 9 DLLs to ORT on Windows."""
    if os.name != "nt":
        return
    candidates = [Path(p) / "torch" / "lib" for p in sys.path if p]
    for key in ("platlib", "purelib"):
        val = sysconfig.get_paths().get(key)
        if val:
            candidates.append(Path(val) / "torch" / "lib")
    seen: set[Path] = set()
    for lib_dir in candidates:
        resolved = lib_dir.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        if hasattr(os, "add_dll_directory"):
            _CUDA_DLL_HANDLES.append(os.add_dll_directory(str(resolved)))
        cur_path = os.environ.get("PATH", "")
        if str(resolved) not in cur_path:
            os.environ["PATH"] = f"{resolved}{os.pathsep}{cur_path}"

import numpy as np

from voice import config
from voice.transcriber import check_audio

# Curated core hospital navigation & registration phrases (>= 2 syllables) supplementing hospital_map.json
CORE_HOSPITAL_TERMS: tuple[str, ...] = (
    "cấp cứu",
    "tim mạch",
    "tai mũi họng",
    "da liễu",
    "cơ xương khớp",
    "nội tổng quát",
    "răng hàm mặt",
    "khoa nhi",
    "khoa sản",
    "bảo hiểm y tế",
    "đăng ký khám",
    "quầy thu ngân",
    "chụp cộng hưởng từ",
    "nhà thuốc",
    "thang máy",
    "nhà vệ sinh",
    "tiếp đón",
    "xét nghiệm",
    "xe lăn",
    "robot",
)


def build_hospital_hotwords(
    hospital_map_path: Path | None = None,
    out_path: Path | None = None,
    max_hotwords: int = 20,
    uppercase: bool = True,
) -> Path:
    """Build a hospital hotwords file (`<= max_hotwords`, `>= 2` syllables) matching Gipformer BPE casing."""
    if hospital_map_path is None:
        hospital_map_path = Path(__file__).resolve().parent / "hospital_map.json"
    if out_path is None:
        out_path = config.REPO_ROOT / "data" / "external" / "gipformer_hospital_hotwords.txt"

    phrases: list[str] = []
    seen: set[str] = set()

    def add_phrase(raw: str) -> None:
        cleaned = " ".join(raw.strip().lower().split())
        if len(cleaned.split()) < 2 or cleaned in seen:
            return
        seen.add(cleaned)
        phrases.append(cleaned.upper() if uppercase else cleaned)

    # Seed curated high-value hospital terms first, then supplement from hospital_map.json
    for term in CORE_HOSPITAL_TERMS:
        add_phrase(term)

    if hospital_map_path.is_file():
        hmap = json.loads(hospital_map_path.read_text(encoding="utf-8"))
        for dept in hmap.get("departments", []):
            add_phrase(dept.get("name", ""))
            for alias in dept.get("aliases", []):
                add_phrase(alias)
        for fac in hmap.get("facilities", []):
            add_phrase(fac.get("name", ""))
            for alias in fac.get("aliases", []):
                add_phrase(alias)

    selected = phrases[:max_hotwords]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return out_path


class GipformerTranscriber:
    """Zipformer RNN-T ASR via `sherpa_onnx.OfflineRecognizer.from_transducer` (CPU ONNX)."""

    def __init__(
        self,
        model_dir: str | Path,
        quantized: bool = False,
        num_threads: int = 8,
        decoding_method: str = "modified_beam_search",
        max_active_paths: int = 4,
        hotwords_file: str | Path | None = None,
        hotwords_score: float = 2.5,
        blank_penalty: float = 0.0,
        provider: str = "cpu",
        lowercase: bool = False,
    ) -> None:
        if provider == "cuda":
            _register_windows_cuda_dlls()
        import sherpa_onnx

        self.model_dir = Path(model_dir)
        self.quantized = quantized
        self.num_threads = num_threads
        self.decoding_method = decoding_method
        self.max_active_paths = max_active_paths
        self.hotwords_score = hotwords_score
        self.device = provider
        self.lowercase = lowercase

        suffix = ".int8.onnx" if quantized else ".onnx"
        encoder = self.model_dir / f"encoder{suffix}"
        decoder = self.model_dir / f"decoder{suffix}"
        joiner = self.model_dir / f"joiner{suffix}"
        tokens = self.model_dir / "tokens.txt"
        bpe_vocab = self.model_dir / "bpe.vocab"

        for req in (encoder, decoder, joiner, tokens):
            if not req.is_file():
                raise FileNotFoundError(f"Missing Gipformer ONNX/token file: {req}")

        kwargs: dict = {
            "encoder": str(encoder),
            "decoder": str(decoder),
            "joiner": str(joiner),
            "tokens": str(tokens),
            "num_threads": num_threads,
            "sample_rate": config.SAMPLE_RATE,
            "feature_dim": 80,
            "decoding_method": decoding_method,
            "max_active_paths": max_active_paths,
            "blank_penalty": blank_penalty,
            "provider": provider,
        }
        if hotwords_file:
            hw_path = Path(hotwords_file)
            if not hw_path.is_file():
                raise FileNotFoundError(f"Missing hotwords file: {hw_path}")
            if not bpe_vocab.is_file():
                raise FileNotFoundError(
                    f"bpe.vocab is required for sherpa-onnx BPE hotword biasing: {bpe_vocab}"
                )
            kwargs["hotwords_file"] = str(hw_path)
            kwargs["hotwords_score"] = hotwords_score
            kwargs["modeling_unit"] = "bpe"
            kwargs["bpe_vocab"] = str(bpe_vocab)

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
        # Warm up ORT session once on 1 s of silence for consistent latency measurement
        self.transcribe(np.zeros(config.SAMPLE_RATE, dtype=np.float32), config.SAMPLE_RATE)

    def disk_size_mb(self) -> float:
        suffix = ".int8.onnx" if self.quantized else ".onnx"
        files = [
            self.model_dir / f"encoder{suffix}",
            self.model_dir / f"decoder{suffix}",
            self.model_dir / f"joiner{suffix}",
            self.model_dir / "tokens.txt",
        ]
        if (self.model_dir / "bpe.vocab").is_file():
            files.append(self.model_dir / "bpe.vocab")
        total = sum(f.stat().st_size for f in files if f.is_file())
        return round(total / (1024 * 1024), 2)

    def transcribe(self, audio: np.ndarray, sr: int, clip_id: str | None = None) -> str:
        audio = check_audio(audio, sr)
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        self.recognizer.decode_streams([stream])
        text = stream.result.text.strip()
        return text.lower() if self.lowercase else text

    def transcribe_batch(self, audios: list[np.ndarray], sr: int) -> list[str]:
        """Batch-decode a list of 16 kHz waveforms through `sherpa-onnx`."""
        streams = []
        for audio in audios:
            clean_wav = check_audio(audio, sr)
            st = self.recognizer.create_stream()
            st.accept_waveform(sr, clean_wav)
            streams.append(st)
        self.recognizer.decode_streams(streams)
        return [st.result.text.strip().lower() if self.lowercase else st.result.text.strip() for st in streams]
