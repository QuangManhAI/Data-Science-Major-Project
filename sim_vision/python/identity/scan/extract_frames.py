"""Tách frame nét từ video quay vòng quanh đầu ➔ ảnh cho photogrammetry (Object Capture).

Đọc luồng (cv2.VideoCapture, tự xoay theo metadata) ➔ không ghi hết frame ra đĩa (video 4K: ~20 MB/frame PNG).
Mỗi cửa sổ `--win` frame liên tiếp giữ 1 frame nét nhất (phương sai Laplacian vùng giữa ảnh, đo trên bản thu nhỏ
≤ 1080 px cạnh dài cho nhanh), bỏ frame nhòe hẳn (< `--min-rel` × trung vị độ nét).

    python extract_frames.py <video> <thư_mục_ra> [--win 10] [--min-rel 0.35] [--upscale 1.0]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def sharpness(img: np.ndarray) -> float:
    h, w = img.shape[:2]
    s = min(1.0, 1080.0 / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    c = cv2.cvtColor(img[h // 6: h * 5 // 6, w // 6: w * 5 // 6], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(c, cv2.CV_64F).var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--win", type=int, default=10)
    ap.add_argument("--min-rel", type=float, default=0.35)
    ap.add_argument("--upscale", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    picks: list[tuple[int, float, Path]] = []              # (chỉ số frame, độ nét, file) — 1 frame / cửa sổ, ghi ngay (RAM)
    best = None
    size = None

    def flush(b):
        idx, s, img = b
        if a.upscale != 1.0:
            img = cv2.resize(img, None, fx=a.upscale, fy=a.upscale, interpolation=cv2.INTER_LANCZOS4)
        f = out / f"f{idx:05d}.jpg"
        cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        picks.append((idx, s, f))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        s = sharpness(img)
        size = img.shape[:2]
        if best is None or s > best[1]:
            best = (i, s, img)
        i += 1
        if i % a.win == 0:
            flush(best)
            best = None
    if best is not None:
        flush(best)
    med = float(np.median([p[1] for p in picks]))
    kept = 0
    for idx, s, f in picks:
        if s < a.min_rel * med:
            f.unlink()
            continue
        kept += 1
    h, w = size
    print(f"{i} frame {w}x{h} ➔ giữ {kept} (trung vị độ nét cửa sổ {med:.0f}) ➔ {out}")


if __name__ == "__main__":
    main()
