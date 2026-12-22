"""PhoBERT đã fine-tune (G19 / v3.1) ➔ xác suất intent (G20). Ưu tiên ONNX INT8 CPU (không nạp torch)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

from nlu import config

log = logging.getLogger("nlu.phobert")


def load_threshold(model_dir: Path = config.PHOBERT_FT_DIR) -> float:
    path = model_dir / "threshold.json"
    if not path.is_file():
        return config.CONF_THRESHOLD_DEFAULT
    return float(json.loads(path.read_text(encoding="utf-8"))["conf_threshold"])


def load_temperature(model_dir: Path = config.PHOBERT_FT_DIR) -> float:
    path = model_dir / "threshold.json"
    if not path.is_file():
        return 1.0
    return float(json.loads(path.read_text(encoding="utf-8")).get("temperature", 1.0))


def _find_onnx_model(model_dir: Path) -> Path | None:
    for rel in ("model.int8.onnx", "onnx/model.int8.onnx", "model.onnx"):
        candidate = model_dir / rel
        if candidate.is_file():
            return candidate
    return None


class PhoBertIntent:
    def __init__(self, model_dir: Path = config.PHOBERT_FT_DIR, device: str = "auto") -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        label_map = json.loads((model_dir / "label_map.json").read_text(encoding="utf-8"))
        self.labels: list[str] = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
        if tuple(self.labels) != config.INTENTS:
            raise ValueError(f"{model_dir}/label_map.json khác tập intent Mục 2.2")
        self.threshold: float = load_threshold(model_dir)
        self.temperature: float = max(load_temperature(model_dir), 1e-6)
        onnx_path = _find_onnx_model(model_dir)
        if onnx_path is not None and device in ("auto", "cpu"):
            import onnxruntime as ort
            from transformers import PhobertTokenizer

            self.tokenizer = PhobertTokenizer.from_pretrained(model_dir, local_files_only=True)
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_names: set[str] = {inp.name for inp in self.session.get_inputs()}
            self.backend = "onnx"
            self.device = "cpu"
            self.model = None
            self._torch = None
        else:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

            if device == "auto":
                if torch.backends.mps.is_available():
                    device = "mps"
                elif torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"
            self._torch = torch
            self.device = torch.device(device)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
            self.model.to(self.device).eval()
            self.session = None
            self._input_names = set()
            self.backend = "torch"

        log.info(
            "PhoBertIntent loaded backend=%s dir=%s threshold=%.2f temperature=%.4f",
            self.backend,
            model_dir.name,
            self.threshold,
            self.temperature,
        )
        self.predict("xin chào")                                # khởi động (lần đầu trên MPS/ORT chậm)

    def predict(self, text_seg: str) -> list[tuple[str, float]]:
        if self.backend == "onnx":
            enc = self.tokenizer([text_seg], max_length=config.MAX_SEQ_LEN, truncation=True, return_tensors="np")
            feed = {k: np.asarray(v, dtype=np.int64) for k, v in enc.items() if k in self._input_names}
            logits = self.session.run(None, feed)[0][0].astype(np.float64) / self.temperature
            shifted = logits - np.max(logits)
            exp_v = np.exp(shifted)
            probs = (exp_v / np.sum(exp_v)).tolist()
            return sorted(zip(self.labels, probs), key=lambda kv: -kv[1])

        with self._torch.inference_mode():
            enc = self.tokenizer([text_seg], max_length=config.MAX_SEQ_LEN, truncation=True, return_tensors="pt")
            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            ).logits
            probs = self._torch.softmax(logits.float() / self.temperature, dim=-1)[0].cpu().tolist()
            return sorted(zip(self.labels, probs), key=lambda kv: -kv[1])
