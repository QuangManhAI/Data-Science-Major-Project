"""Khắc màng lấp (khe tay–thân, giữa hai chân) khỏi bản quét thân Object Capture bằng bóng người trong frame video.

Nguyên lý visual hull: điểm THẬT trên người chiếu vào frame nào cũng rơi trong bóng người (kể cả khi bị che khuất).
Object Capture lấp khe hẹp thành mặt liền ➔ đỉnh của màng đó chiếu ra NỀN ở các góc nhìn thấy khe ➔ xoá.
Mặt nạ người: person_masks (Apple Vision, chạy trên máy). Pose: posed.json (cùng session với lưới, cam➔world, nhìn −Z).
Tiêu cự + tâm ảnh: tối ưu cho bóng lưới chiếu trùng bóng người nhất (hai chiều, trên 60 frame).

    python -m identity.scan.carve_body <scan_dir>   (có posed.json, posed_obj/, frames/, masks/)
Ra: <scan_dir>/carve.npz (frac: tỉ lệ frame mỗi đỉnh posed_obj/mesh.obj ra nền), <scan_dir>/carve_check.png.
Xoá thật ở scan_body --carve: chỉ trong vùng khe tay–thân / giữa hai chân (bộ xương Rocketbox) ➔ không khoét nhầm chỗ
người nhúc nhích lúc quay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from identity.make_npc_heads_tu import read_obj

DS = 4               # mặt nạ thu nhỏ khi tối ưu camera
TOL_PX = 6           # nới bóng người (px ảnh gốc) bù sai lệch pose / viền mặt nạ
MIN_BG = 3           # đỉnh ra nền ở ≥ chừng này frame
MIN_FRAC = 0.12      # ... và ≥ tỉ lệ này trong các frame thấy nó (trong khung ảnh)


def quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(P, R, t, f, cx, cy):
    """R, t: cam➔world. Camera nhìn −Z, y lên ➔ ảnh (x phải, y xuống)."""
    pc = (P - t) @ R
    z = -pc[:, 2]
    return np.c_[f * pc[:, 0] / z + cx, -f * pc[:, 1] / z + cy], z


def components(f: np.ndarray) -> np.ndarray:
    """Nhãn thành phần liên thông theo đỉnh chung của từng tam giác."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = f.max() + 1
    rows = np.repeat(np.arange(len(f)), 3)
    m = coo_matrix((np.ones(len(rows)), (rows, f.ravel())), shape=(len(f), n)).tocsr()
    _, lab = connected_components(m @ m.T, directed=False)
    return lab


def main() -> int:
    D = Path(sys.argv[1])
    v, vt, f, ft = read_obj(D / "posed_obj" / "mesh.obj")
    files = sorted((D / "frames").glob("*.jpg"))
    poses = {r["id"]: r for r in json.loads((D / "posed.json").read_text())["poses"]}
    cams, masks = [], []
    for i, fp in enumerate(files):
        if i not in poses:
            continue
        m = cv2.imread(str(D / "masks" / (fp.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None or (m >= 128).sum() < 1000:
            continue
        cams.append((quat(poses[i]["q"]), np.array(poses[i]["t"])))
        masks.append(m >= 128)
    H, W = masks[0].shape
    print(f"{len(cams)}/{len(files)} frame có pose, ảnh {W}x{H}")

    # ---- tiêu cự + tâm: lưới nằm gọn trong bóng người (khoảng cách ra ngoài bóng, ảnh thu nhỏ)
    sub = v[np.random.default_rng(0).choice(len(v), 3000, replace=False)]
    dts = [cv2.distanceTransform((~cv2.resize(m.astype(np.uint8), (W // DS, H // DS)).astype(bool)).astype(np.uint8),
                                 cv2.DIST_L2, 3) for m in masks]
    ks = np.linspace(0, len(cams) - 1, 60).astype(int)

    msk = [np.argwhere(cv2.resize(m.astype(np.uint8), (W // DS, H // DS)) > 0) for m in masks]
    rng = np.random.default_rng(1)
    msk = [q[rng.choice(len(q), min(len(q), 1500), replace=False)] for q in msk]

    def cost(p):
        """Hai chiều: lưới ra ngoài bóng + bóng không được lưới phủ (khoảng cách, px ảnh thu nhỏ)."""
        acc = 0.0
        for k in ks:
            uv, z = project(sub, *cams[k], p[0], p[1], p[2])
            q = (uv / DS).astype(int)
            ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < W // DS) & (q[:, 1] >= 0) & (q[:, 1] < H // DS)
            d = np.full(len(sub), 5.0)
            d[ok] = dts[k][q[ok, 1], q[ok, 0]]
            cover = np.zeros((H // DS, W // DS), np.uint8)
            cover[q[ok, 1], q[ok, 0]] = 1
            cover = cv2.dilate(cover, np.ones((5, 5), np.uint8))
            dc = cv2.distanceTransform(1 - cover, cv2.DIST_L2, 3)[msk[k][:, 0], msk[k][:, 1]]
            acc += float(np.mean(np.minimum(d, 20.0))) + float(np.mean(np.minimum(dc, 20.0)))
        return acc / len(ks)

    best = min(([fx, W / 2, H / 2] for fx in np.linspace(0.6 * H, 1.2 * H, 13)), key=cost)
    sol = minimize(cost, best, method="Nelder-Mead", options={"xatol": 0.5, "fatol": 1e-4, "maxiter": 400})
    fpx, cx, cy = sol.x
    print(f"camera: f={fpx:.0f}px tâm ({cx:.0f}, {cy:.0f}), lệch bóng trung bình {sol.fun * DS / 2:.2f}px")

    # ---- tỉ lệ frame mỗi đỉnh chiếu ra nền (ngoài bóng người nới TOL_PX). Không xoá ở đây: người đứng ~2 phút vẫn
    # nhúc nhích (lưng áo rộng lệch bóng ở mọi frame) ➔ scan_body chỉ khắc trong vùng khe theo bộ xương (--carve).
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL_PX + 1, 2 * TOL_PX + 1))
    n_in = np.zeros(len(v), int)
    n_bg = np.zeros(len(v), int)
    for (R, t), m in zip(cams, masks):
        md = cv2.dilate(m.astype(np.uint8), ker).astype(bool)
        uv, z = project(v, R, t, fpx, cx, cy)
        q = np.round(uv).astype(int)
        ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        n_in += ok
        n_bg[ok] += ~md[q[ok, 1], q[ok, 0]]
    frac = n_bg / np.maximum(n_in, 1)
    np.savez(D / "carve.npz", frac=frac, n_bg=n_bg, n_in=n_in, cam=[fpx, cx, cy])
    web = (n_bg >= MIN_BG) & (frac >= MIN_FRAC)
    print(f"{web.sum()}/{len(v)} đỉnh ra nền ở ≥{MIN_FRAC:.0%} frame (≥{MIN_BG})")
    out = D / "carve.npz"

    # ảnh kiểm: 4 frame, đỉnh ra nền (đỏ) / trong bóng (xanh) chồng lên ảnh
    valid_idx = [i for i, fp in enumerate(files)
                 if i in poses and (cv2.imread(str(D / "masks" / (fp.stem + ".png")), cv2.IMREAD_GRAYSCALE) >= 128).sum() >= 1000]
    imgs = []
    for k in np.linspace(0, len(cams) - 1, 4).astype(int):
        idx = valid_idx[k]
        im = cv2.imread(str(files[idx]))
        uv, z = project(v, *cams[k], fpx, cx, cy)
        for (x, y), w_ in zip(uv[::4].astype(int), web[::4]):
            cv2.circle(im, (x, y), 2, (0, 0, 255) if w_ else (0, 200, 0), -1)
        imgs.append(cv2.resize(im, (W * 480 // H, 480)))
    cv2.imwrite(str(D / "carve_check.png"), np.hstack(imgs))
    print(f"➔ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
