"""Tải model nhận diện người vào models/identity/ (kiểm chứng SHA-256, tải nguyên tử). Chạy: python -m identity.download_models"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from identity.models import MODEL_DIR, OSNET, SFACE, YUNET

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
_HF = "https://huggingface.co/kaiyangzhou/osnet/resolve/main"
_MSMT = "msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
FILES = {
    YUNET: f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    OSNET["x0_25"]: f"{_HF}/osnet_x0_25_{_MSMT}",
}

OPTIONAL = {SFACE: f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"}

SHA256: dict[Path, str] = {
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    OSNET["x0_25"]: "cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18",
    SFACE: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_atomic(url: str, dst: Path, expected_sha256: str | None = None) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        if expected_sha256 is not None:
            actual = _sha256(tmp)
            if actual != expected_sha256:
                raise ValueError(
                    f"SHA-256 không khớp cho {dst.name}: mong đợi {expected_sha256}, thực tế {actual}"
                )
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    files = dict(FILES)
    if "--sface" in sys.argv[1:]:
        files.update(OPTIONAL)
    for path, url in files.items():
        expected = SHA256.get(path)
        if path.exists() and path.stat().st_size > 100_000:
            if expected is None or _sha256(path) == expected:
                print(f"có sẵn  {path.name}")
                continue
            print(f"hỏng    {path.name} (SHA-256 sai, tải lại)")
        print(f"tải     {path.name}")
        _download_atomic(url, path, expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
