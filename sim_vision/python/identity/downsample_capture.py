"""Thu nhỏ capture supersampling (capture_identity.gd --ss N) về 640×480 bằng INTER_AREA (trung bình hộp N×N), tại chỗ.

    python -m identity.downsample_capture <capture_dir> [--w 640]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2


def main() -> int:
    d = Path(sys.argv[1])
    w = int(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 640
    n = 0
    for f in sorted(d.glob("*.png")):
        im = cv2.imread(str(f))
        if im.shape[1] != w:
            cv2.imwrite(str(f), cv2.resize(im, (w, im.shape[0] * w // im.shape[1]), interpolation=cv2.INTER_AREA))
            n += 1
    print(f"thu nhỏ {n} ảnh ➔ {w}px ngang")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
