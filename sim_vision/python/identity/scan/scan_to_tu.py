"""Bản quét điện thoại (Object Capture, topology tuỳ ý) ➔ đầu 3D định dạng FaceScape TU-Model (26317 đỉnh, cùng UV)
để dùng lại nguyên pipeline make_npc_heads_tu (mắt, cổ, gắn Godot).

1. Render mặt thẳng bản quét ➔ 68 landmark (face_alignment) ➔ toạ độ 3D qua bộ đệm vị trí.
2. Similarity Procrustes (landmark trong 17–67) ➔ đưa bản quét về hệ mm của TU.
3. Non-rigid ICP: khuôn = trung bình 10 lưới TU; năng lượng = điểm gần nhất (lọc khoảng cách + pháp tuyến)
   + giữ Laplacian khuôn (độ cứng giảm dần) + landmark.
4. Texture: mỗi texel UV TU ➔ điểm 3D trên lưới đã khớp ➔ điểm gần nhất trên bản quét ➔ màu texture quét.

    python -m identity.scan.scan_to_tu <scan_dir có mesh.obj + tex.png> <thư_mục_ra> [--retexture]
Ra: 1_neutral.obj, 1_neutral.jpg (giống TU-Model/<id>/models_reg), views.png, landmarks.png.
Lưu ý: khuôn + landmark lấy từ FaceScape (phi thương mại) ➔ đầu ra cũng chỉ dùng nghiên cứu.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from identity.make_npc_heads_tu import FS, MAPPING, read_obj

TEX = 4096          # = texture TU-Model gốc (make_npc_heads_tu thu về 2048 cho Godot, như TU)


# ---------------------------------------------------------------- render (trực giao, z-buffer, bộ đệm vị trí)
def rasterize(xy: np.ndarray, z: np.ndarray, f: np.ndarray, size: int):
    """Trả (face_id, w0, w1, w2) từng pixel (-1 = nền). xy: toạ độ pixel đỉnh, z: độ sâu (lớn = gần)."""
    fid = np.full((size, size), -1, np.int32)
    zb = np.full((size, size), -np.inf)
    bary = np.zeros((size, size, 3))
    P = xy[f]
    d = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    for t in np.nonzero(np.abs(d) > 1e-12)[0]:
        tri = P[t]
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w1 = ((gx - tri[0, 0]) * (tri[2, 1] - tri[0, 1]) - (tri[2, 0] - tri[0, 0]) * (gy - tri[0, 1])) / d[t]
        w2 = ((tri[1, 0] - tri[0, 0]) * (gy - tri[0, 1]) - (gx - tri[0, 0]) * (tri[1, 1] - tri[0, 1])) / d[t]
        w0 = 1 - w1 - w2
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        zz = w0 * z[f[t, 0]] + w1 * z[f[t, 1]] + w2 * z[f[t, 2]] if z is not None else np.zeros_like(w0)
        yy, xx = (gy[m] - 0.5).astype(int), (gx[m] - 0.5).astype(int)
        upd = zz[m] > zb[yy, xx] if z is not None else np.ones(len(yy), bool)
        yy, xx = yy[upd], xx[upd]
        zb[yy, xx] = zz[m][upd]
        fid[yy, xx] = t
        bary[yy, xx] = np.stack([w0[m][upd], w1[m][upd], w2[m][upd]], 1)
    return fid, bary


def view(v, f, vt, ft, tex, R, size, center, scale):
    p = (v - center) @ R.T
    xy = np.c_[p[:, 0] * scale + size / 2, -p[:, 1] * scale + size / 2]
    fid, bary = rasterize(xy, p[:, 2], f, size)
    img = np.full((size, size, 3), 40, np.uint8)
    pos = np.full((size, size, 3), np.nan)
    m = fid >= 0
    b = bary[m][..., None]
    pos[m] = (v[f[fid[m]]] * b).sum(1)
    if tex is not None:
        uv = (vt[ft[fid[m]]] * b).sum(1)
        th, tw = tex.shape[:2]
        img[m] = tex[np.clip(((1 - uv[:, 1]) * (th - 1)).astype(int), 0, th - 1),
                     np.clip((uv[:, 0] * (tw - 1)).astype(int), 0, tw - 1)]
    else:                                                               # tô bóng theo pháp tuyến (xem hình học)
        n = vertex_normals(v, f) @ R.T
        nn = (n[f[fid[m]]] * b).sum(1)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        shade = np.clip(0.25 + 0.75 * (nn @ np.array([0.3, 0.4, 0.87])), 0, 1)
        img[m] = (shade[:, None] * 220).astype(np.uint8)
    return img, pos


def rot_y(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- landmark 3D trên bản quét
def scan_landmarks(v, f, vt, ft, tex, dbg: Path):
    import face_alignment
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=False)
    size = 1024
    center = v.mean(0)
    best = None
    cands = []

    def tries():                                                        # quét 360° (mặt bản quét có thể quay hướng bất kỳ)
        yield from range(0, 360, 30)                                    # rồi tinh chỉnh ±20° quanh góc tốt nhất
        if best is not None:
            yield from (best[2] + d for d in (-20, -10, 10, 20))

    for yaw in tries():
        R = rot_y(yaw)
        p = (v - center) @ R.T
        scale = 0.9 * size / (p[:, :2].max(0) - p[:, :2].min(0)).max()
        img, pos = view(v, f, vt, ft, tex, R, size, center, scale)
        preds = fa.get_landmarks(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not preds:
            continue
        lm = max(preds, key=lambda q: np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        eyes = (lm[36:42].mean(0) + lm[42:48].mean(0)) / 2
        eye_d = float(np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0)))
        asym = abs(lm[30, 0] - eyes[0]) / max(eye_d, 1.0)
        # Chỉ chọn mặt chính diện thực sự (khoảng cách hai mắt rộng, tránh nhận nhầm lỗ tai nhìn nghiêng!)
        cands.append((asym, eye_d, yaw, lm, img, pos))
        max_ed = max(c[1] for c in cands)
        front_cands = [c for c in cands if c[1] >= 0.72 * max_ed]
        best = min(front_cands, key=lambda c: c[0])
    if best is None:
        raise RuntimeError("không thấy mặt trên ảnh render bản quét")
    asym, _, yaw, lm, img, pos = best
    ij = np.clip(np.round(lm).astype(int), 0, size - 1)
    p3 = pos[ij[:, 1], ij[:, 0]]
    for (x, y) in ij:
        cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    cv2.imwrite(str(dbg / "landmarks.png"), img)
    print(f"landmark: góc render {yaw}°, lệch mũi {asym:.3f}, thiếu độ sâu {int(np.isnan(p3[:, 0]).sum())}/68")
    return p3


def similarity(src, dst):
    """s, R, t sao cho s R src + t ≈ dst (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, md - s * R @ ms


# ---------------------------------------------------------------- non-rigid ICP
def sample_surface(v, f, vt, ft, n):
    fa = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    rng = np.random.default_rng(0)
    t = rng.choice(len(f), n, p=fa / fa.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[..., None]
    pts = (v[f[t]] * w).sum(1)
    uv = (vt[ft[t]] * w).sum(1)
    fn = np.cross(v[f[t, 1]] - v[f[t, 0]], v[f[t, 2]] - v[f[t, 0]])
    return pts, uv, fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)


def laplacian(n, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return sp.eye(n) - sp.diags(1.0 / np.maximum(deg, 1)) @ A


def nicp(V0, F, lm_idx, lm_pos, spts, snrm, brow_y=60.0):
    n = len(V0)
    L = laplacian(n, F).tocsr()
    # Tăng độ cứng cục bộ ở chỏm tóc (y > brow_y + 16) và sau gáy (z < -45) để không kéo nhọn/lõm mái tóc hay lồi cục sau cổ,
    # trong khi giữ nguyên độ mềm cho toàn bộ vùng mặt để khớp sát danh tính.
    hair_w = np.clip((V0[:, 1] - (brow_y + 14.0)) / 20.0, 0.0, 1.0)
    nape_w = np.clip((-42.0 - V0[:, 2]) / 24.0, 0.0, 1.0) * np.clip((-55.0 - V0[:, 1]) / 30.0, 0.0, 1.0)
    soft_region = np.maximum(hair_w, nape_w)
    stiff = 1.0 + 6.0 * soft_region
    W_stiff = sp.diags(stiff)
    LtL = (L.T @ W_stiff @ L).tocsc()
    delta = W_stiff @ (L @ V0)
    tree = cKDTree(spts)
    X = V0.copy()
    sign = 1.0
    nv = vertex_normals(X, F)
    _, j = tree.query(X)
    if np.median((nv * snrm[j]).sum(1)) < 0:                          # hướng pháp tuyến bản quét ngược khuôn
        sign = -1.0
    lm_mask = np.zeros(n)
    lm_mask[lm_idx] = 1.0
    P = np.zeros_like(V0)
    P[lm_idx] = lm_pos
    sched = [(30.0, 60, 25), (15.0, 30, 20), (7.0, 15, 15), (3.5, 8, 10), (1.8, 5, 6), (0.9, 3, 4), (0.5, 2, 3)]
    for alpha, beta, dmax in sched:
        for it in range(4):
            nv = vertex_normals(X, F)
            d, j = tree.query(X)
            ok = (d < dmax) & ((nv * snrm[j] * sign).sum(1) > 0.3)
            w = ok.astype(float) * (1.0 - 0.88 * soft_region)
            A = (sp.diags(w + beta * lm_mask) + alpha ** 2 * LtL).tocsc()
            B = w[:, None] * spts[j] + beta * lm_mask[:, None] * P + alpha ** 2 * (L.T @ delta)
            solve = splu(A)
            X = np.stack([solve.solve(B[:, k]) for k in range(3)], 1)
        d, _ = tree.query(X)
        print(f"  α={alpha:5.1f} β={beta:3.0f}: khớp {ok.mean() * 100:5.1f}% đỉnh, khoảng cách trung vị {np.median(d):.2f} mm, "
              f"p95 {np.percentile(d, 95):.2f} mm")
    return X


# ---------------------------------------------------------------- texture chuyển sang UV TU
def closest_bary(p, a, b, c):
    """Điểm gần nhất trên tam giác (a, b, c) cho từng p (Ericson, Real-Time Collision Detection 5.1.5) ➔ (u, v, w), d²."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-20, 1e-20, va + vb + vc)
    v = vb / den
    w = vc / den
    bary = np.stack([1 - v - w, v, w], 1)                             # mặc định: bên trong
    def put(mask, bb):
        bary[mask] = bb[mask]
    one = np.ones_like(d1)
    zero = np.zeros_like(d1)
    # vùng cạnh / đỉnh (thứ tự ngược ưu tiên: điều kiện sau ghi đè điều kiện trước giống if-return của Ericson)
    sbc = (d4 - d3) + (d5 - d6)
    tbc = np.clip((d4 - d3) / np.where(np.abs(sbc) < 1e-20, 1e-20, sbc), 0, 1)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([zero, 1 - tbc, tbc], 1))
    tac = np.clip(d2 / np.where(np.abs(d2 - d6) < 1e-20, 1e-20, d2 - d6), 0, 1)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - tac, zero, tac], 1))
    put((d6 >= 0) & (d5 <= d6), np.stack([zero, zero, one], 1))
    tab = np.clip(d1 / np.where(np.abs(d1 - d3) < 1e-20, 1e-20, d1 - d3), 0, 1)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - tab, tab, zero], 1))
    put((d3 >= 0) & (d4 <= d3), np.stack([zero, one, zero], 1))
    put((d1 <= 0) & (d2 <= 0), np.stack([one, zero, zero], 1))
    q = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    return bary, ((p - q) ** 2).sum(1)


def bilinear(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
            + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)


def transfer_texture(X, F, vt, ft, sv, sf, svt, sft, stex, size=TEX, k=8, chunk=500_000):
    """Mỗi texel UV TU ➔ điểm 3D trên lưới đã khớp ➔ điểm gần nhất ĐÚNG trên tam giác bản quét (k ứng viên theo trọng tâm)
    ➔ uv bản quét theo toạ độ trọng tâm ➔ nội suy song tuyến texture quét (giữ hết độ phân giải texture 8K)."""
    uvxy = np.c_[vt[:, 0] * size, (1 - vt[:, 1]) * size]
    fid, bary = rasterize(uvxy, None, ft, size)
    m = fid >= 0
    p3 = (X[F[fid[m]]] * bary[m][..., None]).sum(1)
    tree = cKDTree(sv[sf].mean(1))
    th, tw = stex.shape[:2]
    col = np.zeros((len(p3), 3), np.float32)
    A, B, C = sv[sf[:, 0]], sv[sf[:, 1]], sv[sf[:, 2]]
    for s0 in range(0, len(p3), chunk):
        p = p3[s0:s0 + chunk]
        _, cand = tree.query(p, k=k)
        best_d = np.full(len(p), np.inf)
        best_t = np.zeros(len(p), int)
        best_b = np.zeros((len(p), 3))
        for j in range(k):
            t = cand[:, j]
            bb, d2 = closest_bary(p, A[t], B[t], C[t])
            upd = d2 < best_d
            best_d[upd], best_t[upd], best_b[upd] = d2[upd], t[upd], bb[upd]
        uv = (svt[sft[best_t]] * best_b[..., None]).sum(1)
        col[s0:s0 + chunk] = bilinear(stex, uv[:, 0] * (tw - 1),
                                      (1 - uv[:, 1]) * (th - 1))
    out = np.zeros((size, size, 3), np.uint8)
    out[m] = np.clip(col, 0, 255).astype(np.uint8)
    hole = (~m).astype(np.uint8)
    out = cv2.inpaint(out, cv2.dilate(hole, np.ones((3, 3), np.uint8)) & hole, 5, cv2.INPAINT_TELEA)  # đệm mép đảo UV
    print(f"texture: {m.mean() * 100:.1f}% texel trong đảo UV (chiếu đúng tam giác, texture quét {tw}x{th})")
    return out


def write_obj(path: Path, v, vt, fv, ft):
    with open(path, "w") as fh:
        fh.write("mtllib 1_neutral.obj.mtl\nusemtl m\n")
        fh.writelines(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in v)
        fh.writelines(f"vt {a:.6f} {b:.6f}\n" for a, b in vt)
        for (a, b, c), (x, y, z) in zip(fv + 1, ft + 1):
            fh.write(f"f {a}/{x} {b}/{y} {c}/{z}\n")
    path.with_suffix(".obj.mtl").write_text("newmtl m\nmap_Kd 1_neutral.jpg\n")


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sv, svt, sf, sft = read_obj(src / "mesh.obj")
    stex = cv2.imread(str(src / "tex.png"))
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]
    tus = [read_obj(FS / "TU-Model" / str(pid) / "models_reg" / "1_neutral.obj") for pid in sorted(set(MAPPING.values()))]
    V0 = np.mean([t[0] for t in tus], axis=0)
    _, tvt, tf, tft = tus[0]

    if "--retexture" in sys.argv and (out / "1_neutral.obj").exists():      # đã khớp ➔ chỉ chuyển lại texture
        T = np.load(out / "scan_to_tu.npz")
        sv = (float(T["s"]) * (T["R"] @ sv.T)).T + T["t"]
        X = read_obj(out / "1_neutral.obj")[0]
        cv2.imwrite(str(out / "1_neutral.jpg"), transfer_texture(X, tf, tvt, tft, sv, sf, svt, sft, stex),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        print("➔", out / "1_neutral.jpg")
        return 0
    p3 = scan_landmarks(sv, sf, svt, sft, stex, out)
    inner = np.array([k for k in range(17, 68) if not np.isnan(p3[k, 0])])
    s, R, t = similarity(p3[inner], V0[lm10[inner]])
    sv = (s * (R @ sv.T)).T + t                                         # bản quét ➔ hệ mm TU
    np.savez(out / "scan_to_tu.npz", s=s, R=R, t=t)                    # project_frames.py cần để về lại hệ pose camera
    res = np.linalg.norm((s * (R @ p3[inner].T)).T + t - V0[lm10[inner]], axis=1)
    print(f"Procrustes: scale {s:.1f} mm/đơn vị, sai số landmark trung bình {res.mean():.1f} mm")
    # Chỉ lấy mẫu trên phần đầu/cổ nằm gần khung TU (tránh bản quét unmasked có áo/thân dưới chiếm hết 6M điểm mẫu)
    bb_lo, bb_hi = V0.min(0) - 60.0, V0.max(0) + 60.0
    tri_c = sv[sf].mean(1)
    keep_f = np.all((tri_c >= bb_lo) & (tri_c <= bb_hi), axis=1)
    sf_h, sft_h = (sf[keep_f], sft[keep_f]) if keep_f.sum() >= 500 else (sf, sft)
    spts, suv, snrm = sample_surface(sv, sf_h, svt, sft_h, 6_000_000)       # ~0.3 mm/mẫu: đủ dày cho texel 4096²
    lm_pos = (s * (R @ p3[inner].T)).T + t
    brow_y = float(V0[lm10[[19, 24]], 1].mean())
    X = nicp(V0, tf, lm10[inner], lm_pos, spts, snrm, brow_y=brow_y)

    tex = transfer_texture(X, tf, tvt, tft, sv, sf_h, svt, sft_h, stex)
    write_obj(out / "1_neutral.obj", X, tvt, tf, tft)
    cv2.imwrite(str(out / "1_neutral.jpg"), tex, [cv2.IMWRITE_JPEG_QUALITY, 95])
    rows = []
    for vv, ff, vvt, fft, tx in ((X, tf, tvt, tft, tex), (X, tf, tvt, tft, None), (sv, sf, svt, sft, stex)):
        imgs = []
        for yaw in (0, 45, 90, 180):
            R2 = rot_y(yaw)
            imgs.append(view(vv, ff, vvt, fft, tx, R2, 400, X.mean(0), 400 * 0.9 / 320.0)[0])
        rows.append(np.hstack(imgs))
    cv2.imwrite(str(out / "views.png"), np.vstack(rows))                # hàng: TU có texture / TU hình học / bản quét gốc
    print("➔", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
