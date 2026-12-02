"""Dựng lại bề mặt thân quét từ KHỐI ĐẶC để tách tay khỏi hông / hai chân khỏi nhau (Object Capture lấp khe hẹp thành
một khối liền ➔ xoá / ép / vá trên lưới cũ đều để lại lỗ).

1. Lưới (đã căn theo Rocketbox, đã cắt cổ + bịt mép cắt) ➔ khối voxel đặc: đếm số lần tia cắt mặt theo 3 trục, đa số.
2. Gọt voxel trong vùng khe (giữa tay & thân / đùi dưới nách, giữa hai chân; không gần bàn tay) mà chiếu ra NỀN ở
   nhiều frame (bóng người Apple Vision, cùng pose Object Capture) ➔ khe thật mở ra, sườn áo / mặt trong tay kín.
3. Giữ khối liền lớn nhất, lấp hốc, làm mượt nhẹ ➔ marching cubes ➔ lưới kín mới.
4. UV mượn từ lưới cũ: mỗi đỉnh mới lấy UV tại điểm gần nhất trên lưới cũ (bỏ tam giác màng ➔ sườn áo mới lấy màu áo
   thật, không lấy màu khói của màng). Tam giác vắt qua mép đảo UV ➔ cả ba đỉnh tính UV theo cùng một tam giác cũ.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from identity.scan.scan_to_tu import closest_bary

VOXEL_M = 0.007


def solid_parity(v: np.ndarray, f: np.ndarray, lo: np.ndarray, dims: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Trong / ngoài theo số lần tia song song trục `axis` cắt lưới (chẵn / lẻ), từng voxel."""
    a, b = [k for k in range(3) if k != axis]
    P = (v - lo) / h - 0.5 + np.array([1e-4, 2e-4, 3e-4])               # lệch nhẹ ➔ tia không trúng đúng đỉnh / cạnh
    T = P[f]
    cnt = np.zeros((dims[a], dims[b], dims[axis] + 1), np.int32)
    lo_a = np.ceil(T[:, :, a].min(1)).astype(int)
    lo_b = np.ceil(T[:, :, b].min(1)).astype(int)
    for da in range(4):
        for db in range(4):
            ia, ib = lo_a + da, lo_b + db
            x0, y0 = T[:, 0, a], T[:, 0, b]
            e1a, e1b = T[:, 1, a] - x0, T[:, 1, b] - y0
            e2a, e2b = T[:, 2, a] - x0, T[:, 2, b] - y0
            den = e1a * e2b - e2a * e1b
            pa, pb = ia - x0, ib - y0
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (pa * e2b - e2a * pb) / den
                t = (e1a * pb - pa * e1b) / den
            ok = (np.abs(den) > 1e-12) & (s >= 0) & (t >= 0) & (s + t <= 1)
            ok &= (ia >= 0) & (ia < dims[a]) & (ib >= 0) & (ib < dims[b])
            z = T[:, 0, axis] + s * (T[:, 1, axis] - T[:, 0, axis]) + t * (T[:, 2, axis] - T[:, 0, axis])
            k = np.clip(np.ceil(z).astype(int), 0, dims[axis])
            np.add.at(cnt, (ia[ok], ib[ok], k[ok]), 1)
    inside = (np.cumsum(cnt, axis=2)[:, :, :dims[axis]] % 2) == 1
    order = np.argsort([a, b, axis])
    return np.transpose(inside, order)


def voxelize(v: np.ndarray, f: np.ndarray, h: float = VOXEL_M):
    lo = v.min(0) - 3 * h
    dims = np.ceil((v.max(0) + 3 * h - lo) / h).astype(int)
    votes = sum(solid_parity(v, f, lo, dims, h, ax).astype(np.uint8) for ax in range(3))
    return votes >= 2, lo


def closest_on_mesh(P: np.ndarray, v: np.ndarray, f: np.ndarray, k: int = 12, chunk: int = 200_000):
    """Tam giác + toạ độ trọng tâm của điểm gần nhất trên lưới (ứng viên: k tam giác có tâm gần nhất)."""
    tree = cKDTree(v[f].mean(1))
    tri = np.zeros(len(P), int)
    bar = np.zeros((len(P), 3))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk]
        _, cand = tree.query(p, k=k)
        best = np.full(len(p), np.inf)
        for j in range(k):
            t = cand[:, j]
            bb, d2 = closest_bary(p, v[f[t, 0]], v[f[t, 1]], v[f[t, 2]])
            better = d2 < best
            best[better] = d2[better]
            tri[s:s + chunk][better] = t[better]
            bar[s:s + chunk][better] = bb[better]
    return tri, bar


def plane_bary(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Toạ độ trọng tâm (không kẹp) của hình chiếu p lên mặt phẳng tam giác."""
    e1, e2, d = b - a, c - a, p - a
    d00, d01, d11 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    d20, d21 = (d * e1).sum(1), (d * e2).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-20, 1e-20, d00 * d11 - d01 * d01)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - bv - bw, bv, bw], 1)



def taubin(V: np.ndarray, F: np.ndarray, iters: int = 12, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Làm trơn Taubin (λ|μ xen kẽ): xoá vân bậc thang của marching cubes mà không co thể tích như Laplacian thường."""
    import scipy.sparse as sp
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)[:, None]
    V = V.copy()
    for _ in range(iters):
        for k in (lam, mu):
            V = V + k * (A @ V / deg - V)
    return V

def remesh(v, f, ft, vt, cap_f, carve_fn, src_ok, cut_y, h: float = VOXEL_M):
    """v, f: lưới đã căn + cắt cổ; cap_f: tam giác bịt mép cắt (chỉ để voxel hoá); carve_fn(P) ➔ mask voxel cần gọt;
    src_ok: mask tam giác lưới cũ được dùng làm nguồn UV (bỏ màng); cut_y(P) ➔ độ cao mặt cắt cổ. Trả (v2, vt2, f2, ft2)."""
    solid, lo = voxelize(v, np.vstack([f, cap_f]), h)
    n0 = int(solid.sum())
    idx = np.argwhere(solid)
    centers = lo + (idx + 0.5) * h
    gone = carve_fn(centers)
    solid[tuple(idx[gone].T)] = False
    lab, n = ndimage.label(solid)
    if n > 1:
        solid = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    solid = ndimage.binary_fill_holes(solid)
    print(f"khối đặc: {n0} voxel {h * 1000:.0f} mm ➔ gọt khe {int(gone.sum())} ➔ còn {int(solid.sum())}")
    vol = ndimage.gaussian_filter(solid.astype(np.float32), 0.8)
    vol = np.pad(vol, 1)
    V, F, _, _ = marching_cubes(vol, 0.5, spacing=(h, h, h))
    V = V - h + lo + 0.5 * h
    # hướng mặt ra ngoài (pháp tuyến tam giác cùng chiều gradient giảm của khối)
    n_tri = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.mean((n_tri * (V[F].mean(1) - V.mean(0))).sum(1)) < 0:
        F = F[:, [0, 2, 1]]
    V = taubin(V, F)                                                    # xoá vân bậc thang voxel (không co khối)
    F = F[~(V[F][:, :, 1] > cut_y(V[F])).any(1)]                          # mở lại mép cổ (đầu quét nối vào đây)
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]

    # ---- UV từ lưới cũ
    fs, fts = f[src_ok], ft[src_ok]
    tri, bar = closest_on_mesh(V, v, fs)
    uv_v = (vt[fts[tri]] * bar[:, :, None]).sum(1)
    vt2 = [uv_v]
    ft2 = F.copy()
    # tam giác mới vắt qua mép đảo UV (cạnh UV dài bất thường so với cạnh 3D): tính UV cả ba góc theo CÙNG một tam giác
    # cũ ➔ chọn tam giác (của 1 trong 3 đỉnh) mà ba góc nằm sâu trong nó nhất; vẫn lòi xa ra ngoài (rơi vào rìa atlas ➔
    # chấm lạ màu) ➔ cả tam giác lấy một màu (UV của đỉnh tham chiếu).
    e3 = np.linalg.norm(V[F] - V[F[:, [1, 2, 0]]], axis=2).max(1)
    euv = np.linalg.norm(uv_v[F] - uv_v[F[:, [1, 2, 0]]], axis=2).max(1)
    a3 = np.linalg.norm(np.cross(v[fs[:, 1]] - v[fs[:, 0]], v[fs[:, 2]] - v[fs[:, 0]]), axis=1)
    u1, u2 = vt[fts[:, 1]] - vt[fts[:, 0]], vt[fts[:, 2]] - vt[fts[:, 0]]
    auv = np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])
    scale = np.sqrt(auv / np.maximum(a3, 1e-12))[tri[F[:, 0]]]          # đơn vị UV / m quanh đó
    bad = euv > 4 * e3 * scale + 1e-4
    n_flat = 0
    if bad.any():
        Fb = F[bad]
        best_s = np.full(len(Fb), -np.inf)
        best_uv = np.zeros((len(Fb), 3, 2))
        for r in range(3):
            t0 = tri[Fb[:, r]]
            a_, b_, c_ = v[fs[t0, 0]], v[fs[t0, 1]], v[fs[t0, 2]]
            bbs = [plane_bary(V[Fb[:, k]], a_, b_, c_) for k in range(3)]
            score = np.min([bb.min(1) for bb in bbs], axis=0)
            uvs = np.stack([(vt[fts[t0]] * bb[:, :, None]).sum(1) for bb in bbs], 1)
            better = score > best_s
            best_s[better] = score[better]
            best_uv[better] = uvs[better]
        flat = best_s < -0.3
        n_flat = int(flat.sum())
        best_uv[flat] = uv_v[Fb[flat, 0]][:, None, :]
        base = len(uv_v)
        nb = len(Fb)
        vt2.append(best_uv.transpose(1, 0, 2).reshape(-1, 2))
        ft2[bad] = np.c_[base + np.arange(nb), base + nb + np.arange(nb), base + 2 * nb + np.arange(nb)]
    print(f"lưới mới: {len(V)} đỉnh, {len(F)} tam giác; {int(bad.sum())} tam giác vắt mép đảo UV ({n_flat} tô một màu)")
    return V, np.vstack(vt2), F, ft2
