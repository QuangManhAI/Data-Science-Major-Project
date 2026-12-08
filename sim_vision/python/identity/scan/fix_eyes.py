"""Mắt thật cho đầu TU-topology từ bản quét điện thoại.

Khuôn TU có khe mí (bản quét FaceScape không bắt được nhãn cầu) ➔ sau khi khớp, vùng mắt là các nếp gấp vào trong; texture
theo điểm gần nhất ở đó lấy nhầm lòng trắng / phản sáng ➔ mắt trắng xanh không tròng. Sửa:
1. Vùng mắt = đa giác 6 landmark mí (nới EYE_OUT lần quanh tâm); trọng số w = 1 trong lõi (EYE_CORE), giảm mượt ra ngoài.
2. Hình học: đỉnh vùng mắt (phía trước) ➔ z = mặt quét nhìn thẳng (tia song song trục z tại cùng x, y) ➔ hết nếp gấp.
3. Texture: texel vùng mắt ➔ (x, y) ➔ uv bản quét nhìn thẳng tại đó ➔ màu texture quét (nội suy song tuyến), pha theo w.
Bản quét texture có thể khác bản quét hình học (vd mặt 4K + đầu 1080p): căn cứng (ICP tương tự, vùng mặt) vào lưới.

    python -m identity.scan.fix_eyes <tu_dir> <scan_obj_dir> <scan_tu_dir> [<tex_scan_obj_dir> <tex_scan_tu_dir>]
scan_tu_dir chứa scan_to_tu.npz (phép đưa bản quét về hệ mm TU). Ghi đè <tu_dir>/1_neutral.{obj,jpg} (bản cũ ➔ *_preeye).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from identity.make_npc_heads_tu import FS, read_obj
from identity.scan.scan_to_tu import bilinear, rasterize, similarity, write_obj

EYE_CORE = 1.25          # lõi mắt (w = 1): đa giác mí nới chừng này
EYE_OUT = 1.9            # ngoài chừng này w = 0
MM_PX = 0.08             # độ phân giải bản đồ nhìn thẳng (mm / pixel)


def load_scan(obj_dir: Path, tu_dir: Path):
    v, vt, f, ft = read_obj(obj_dir / "mesh.obj")
    T = np.load(tu_dir / "scan_to_tu.npz")
    v = (float(T["s"]) * (T["R"] @ v.T)).T + T["t"]
    return v, vt, f, ft, cv2.imread(str(obj_dir / "tex.png"))


def eye_weight(xy: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """w ∈ [0, 1] theo mức nới nhỏ nhất của đa giác mí chứa điểm (lõi EYE_CORE ➔ 1, EYE_OUT ➔ 0)."""
    w = np.zeros(len(xy))
    scales = np.linspace(EYE_CORE, EYE_OUT, 14)
    for ring in rings:
        c = ring.mean(0)
        for s in scales[::-1]:                                       # lớn ➔ nhỏ: ghi đè dần bằng giá trị lớn hơn
            inside = MplPath(c + (ring - c) * s).contains_points(xy)
            t = np.clip((EYE_OUT - s) / (EYE_OUT - EYE_CORE), 0, 1)
            w[inside] = np.maximum(w[inside], t * t * (3 - 2 * t))
    return w


def front_maps(v, f, vt, ft, box):
    """Bản đồ nhìn thẳng (trục −z ➔ người xem ở +z) trong khung box = (x0, y0, x1, y1) mm: z và uv mặt trước nhất."""
    x0, y0, x1, y1 = box
    W, H = int((x1 - x0) / MM_PX), int((y1 - y0) / MM_PX)
    cen = v[f].mean(1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    keep = ((cen[:, 0] > x0 - 5) & (cen[:, 0] < x1 + 5) & (cen[:, 1] > y0 - 5) & (cen[:, 1] < y1 + 5)
            & (fn[:, 2] > 0))
    if (fn[keep, 2] > 0).mean() < 0.5:                                 # pháp tuyến bản quét ngược chiều
        keep = ((cen[:, 0] > x0 - 5) & (cen[:, 0] < x1 + 5) & (cen[:, 1] > y0 - 5) & (cen[:, 1] < y1 + 5))
    fs, fts = f[keep], ft[keep]
    xy = np.c_[(v[:, 0] - x0) / MM_PX, (y1 - v[:, 1]) / MM_PX]
    size = max(W, H)
    fid, bary = rasterize(xy, v[:, 2], fs, size)
    fid, bary = fid[:H, :W], bary[:H, :W]
    m = fid >= 0
    zmap = np.full((H, W), np.nan)
    uvmap = np.full((H, W, 2), np.nan)
    b = bary[m][..., None]
    zmap[m] = (v[fs[fid[m]]][:, :, 2] * bary[m]).sum(1)
    uvmap[m] = (vt[fts[fid[m]]] * b).sum(1)
    return zmap, uvmap, (x0, y1, W, H)


def lookup(maps_meta, arr, xy):
    x0, y1, W, H = maps_meta
    px = np.clip(((xy[:, 0] - x0) / MM_PX).astype(int), 0, W - 1)
    py = np.clip(((y1 - xy[:, 1]) / MM_PX).astype(int), 0, H - 1)
    return arr[py, px]


def boundary_loops(fv, ft):
    """Vòng biên (cạnh chỉ thuộc 1 tam giác), giữ chiều theo tam giác sở hữu; kèm uv index của mỗi đỉnh trên vòng."""
    count, owner = {}, {}
    for tv, tt in zip(fv, ft):
        for i in range(3):
            a, b = int(tv[i]), int(tv[(i + 1) % 3])
            count[(min(a, b), max(a, b))] = count.get((min(a, b), max(a, b)), 0) + 1
            owner[(a, b)] = (int(tt[i]), int(tt[(i + 1) % 3]))
    nxt = {a: b for (a, b) in owner if count[(min(a, b), max(a, b))] == 1}
    loops, seen = [], set()
    for a0 in nxt:
        if a0 in seen:
            continue
        loop, a = [], a0
        while a not in seen and a in nxt:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        loops.append(loop)
    return loops, nxt, owner


def free_uv_squares(vt, ft, n, res=512):
    """n ô vuông trống lớn nhất (không đè tam giác UV nào) trong atlas ➔ [(u0, v0, cạnh)] theo toạ độ uv."""
    occ = np.zeros((res, res), np.uint8)
    pts = np.c_[vt[:, 0] * res, (1 - vt[:, 1]) * res].astype(np.int32)
    for t in ft:
        cv2.fillConvexPoly(occ, pts[t], 1)
    occ = cv2.dilate(occ, np.ones((5, 5), np.uint8))
    occ[[0, -1], :] = 1
    occ[:, [0, -1]] = 1
    out = []
    for _ in range(n):
        dist = cv2.distanceTransform((1 - occ).astype(np.uint8), cv2.DIST_C, 3)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        r = max(int(dist[y, x]) - 1, 1)
        out.append(((x - r) / res, 1 - (y + r) / res, 2 * r / res))
        occ[max(0, y - r - 2):min(res, y + r + 3), max(0, x - r - 2):min(res, x + r + 3)] = 1
    return out


def patch_eye_holes(X, vt, F, ft, lm10, zfun, rings=2):
    """Vá lỗ mắt của khuôn TU: mỗi lỗ (vòng biên gần tâm mí) ➔ `rings` vòng đỉnh co dần về tâm + đỉnh tâm; z = mặt quét
    nhìn thẳng (zfun(xy)); uv = ô vuông trống riêng trong atlas (affine theo x, y của khung lỗ) ➔ không đè uv da quanh mắt.
    Đỉnh vòng biên có uv riêng trong ô đó (đường nối ở mép mí: cả hai phía đều tô màu nhìn thẳng nên liền màu)."""
    squares = free_uv_squares(vt, ft, 2)
    loops, nxt, owner = boundary_loops(F, ft)
    v2t = {}
    for tv, tt in zip(F, ft):
        for a, b in zip(tv, tt):
            v2t.setdefault(int(a), int(b))
    X, vt = list(X), list(vt)
    F, ft = [list(t) for t in F], [list(t) for t in ft]
    n_patched = 0
    for ei, ring in enumerate((lm10[36:42], lm10[42:48])):
        c = np.mean([X[i] for i in ring], 0)
        cand = [L for L in loops if 6 <= len(L) <= 400]
        loop = min(cand, key=lambda L: np.linalg.norm(np.mean([X[i] for i in L], 0)[:2] - c[:2]))
        P = np.array([X[i] for i in loop])
        if np.linalg.norm(P.mean(0)[:2] - c[:2]) > 8.0:                    # mm: không có lỗ ở mắt này
            continue
        u0, v0, side = squares[ei]
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        sc = side / (hi - lo).max()
        coef = np.array([[sc, 0], [0, sc], [u0 - lo[0] * sc, v0 - lo[1] * sc]])   # (x, y, 1) ➔ uv trong ô
        cen = P.mean(0)
        prev_v = list(loop)
        prev_t = []
        for a in loop:
            prev_t.append(len(vt))
            vt.append(np.r_[X[a][:2], 1.0] @ coef)
        for k in range(1, rings + 1):
            f_ = k / (rings + 1)
            cur_v, cur_t = [], []
            for a in loop:
                q = X[a] + (cen - X[a]) * f_
                q = np.array(q, float)
                z = zfun(q[None, :2])[0]
                if not np.isnan(z):
                    q[2] = z
                cur_v.append(len(X))
                X.append(q)
                cur_t.append(len(vt))
                vt.append(np.r_[q[:2], 1.0] @ coef)
            L = len(loop)
            for i in range(L):
                j = (i + 1) % L                                         # cạnh biên loop[i] ➔ loop[j] (chiều tam giác cũ)
                F += [[prev_v[j], prev_v[i], cur_v[i]], [prev_v[j], cur_v[i], cur_v[j]]]
                ft += [[prev_t[j], prev_t[i], cur_t[i]], [prev_t[j], cur_t[i], cur_t[j]]]
            prev_v, prev_t = cur_v, cur_t
        q = np.array(cen, float)
        z = zfun(q[None, :2])[0]
        if not np.isnan(z):
            q[2] = z
        cv_, ct_ = len(X), len(vt)
        X.append(q)
        vt.append(np.r_[q[:2], 1.0] @ coef)
        L = len(loop)
        for i in range(L):
            j = (i + 1) % L
            F.append([prev_v[j], prev_v[i], cv_])
            ft.append([prev_t[j], prev_t[i], ct_])
        n_patched += 1
    return np.asarray(X), np.asarray(vt), np.asarray(F), np.asarray(ft), n_patched


def main() -> int:
    tu = Path(sys.argv[1])
    gv, gvt, gf, gft, _ = load_scan(Path(sys.argv[2]), Path(sys.argv[3]))
    if len(sys.argv) >= 6:
        tv, tvt_, tf_, tft_, ttex = load_scan(Path(sys.argv[4]), Path(sys.argv[5]))
    else:
        tv, tvt_, tf_, tft_, ttex = gv, gvt, gf, gft, cv2.imread(str(Path(sys.argv[2]) / "tex.png"))
    # bản trước khi vá: tạo lần đầu; làm mới nếu scan_to_tu / merge_scans vừa ghi lại 1_neutral.* (chạy lại pipeline).
    # fix_eyes ghi 1_neutral.* SAU bản sao ➔ chạy fix_eyes lần nữa (không có bước khớp ở giữa) vẫn đọc bản chưa vá.
    marker = tu / ".eyes_fixed"
    for nm in ("1_neutral.obj", "1_neutral.jpg"):
        bak = tu / nm.replace("1_neutral", "1_neutral_preeye")
        cur = tu / nm
        fresh = not marker.exists() or cur.stat().st_mtime > marker.stat().st_mtime
        if not bak.exists() or fresh:
            shutil.copy(cur, bak)
    X, vt, F, ft = read_obj(tu / "1_neutral_preeye.obj")
    tex = cv2.imread(str(tu / "1_neutral_preeye.jpg"))
    S = tex.shape[0]
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]
    rings = [X[lm10[36:42], :2], X[lm10[42:48], :2]]
    eye_z = X[lm10[36:48], 2].mean()

    # bản quét texture ➔ căn cứng vào bản quét hình học quanh mặt (cùng người, khác lần dựng)
    if tv is not gv:
        nose = X[lm10[30]]
        src = tv[np.linalg.norm(tv - nose, axis=1) < 70]
        tree = cKDTree(gv)
        A = np.eye(3)
        s_, t_ = 1.0, np.zeros(3)
        cur = src.copy()
        for _ in range(30):
            d, j = tree.query(cur)
            ok = d < np.percentile(d, 80)
            s_, A, t_ = similarity(src[ok], gv[j[ok]])
            cur = (s_ * (A @ src.T)).T + t_
        tv = (s_ * (A @ tv.T)).T + t_
        print(f"căn bản quét texture: scale {s_:.3f}, dịch {np.linalg.norm(t_):.1f} mm, lệch trung vị {np.median(d[ok]):.2f} mm")

    allring = np.vstack(rings)
    c = allring.mean(0)
    half = (allring.max(0) - allring.min(0)) / 2 * EYE_OUT + 4
    box = (c[0] - half[0], c[1] - half[1] * 3, c[0] + half[0], c[1] + half[1] * 3)
    gz, _, gmeta = front_maps(gv, gf, gvt, gft, box)
    _, tuv, tmeta = front_maps(tv, tf_, tvt_, tft_, box)

    # 0. vá lỗ mắt (khuôn TU hở ở khe mí)
    zfun = lambda xy: lookup(gmeta, gz, xy)
    n0 = len(X)
    X, vt, F, ft, npatch = patch_eye_holes(X, vt, F, ft, lm10, zfun)
    print(f"vá {npatch} lỗ mắt: +{len(X) - n0} đỉnh")
    # 1. hình học
    w = eye_weight(X[:, :2], rings) * (X[:, 2] > eye_z - 15.0)
    sel = np.nonzero(w > 0)[0]
    zs = lookup(gmeta, gz, X[sel, :2])
    ok = ~np.isnan(zs)
    X2 = X.copy()
    X2[sel[ok], 2] = X[sel[ok], 2] * (1 - w[sel[ok]]) + zs[ok] * w[sel[ok]]
    dz = np.abs(X2[:, 2] - X[:, 2])
    print(f"hình học: {len(sel)} đỉnh vùng mắt, dời z trung bình {dz[sel].mean():.2f} mm, tối đa {dz.max():.1f} mm")

    # 2. texture: texel trên tam giác có đỉnh trong vùng mắt
    tri = np.nonzero((w[F] > 0).any(1))[0]
    uvxy = np.c_[vt[:, 0] * S, (1 - vt[:, 1]) * S]
    fid, bary = rasterize(uvxy, None, ft[tri], S)
    m = fid >= 0
    b = bary[m][..., None]
    p3 = (X2[F[tri][fid[m]]] * b).sum(1)
    wt = (w[F[tri][fid[m]]] * bary[m]).sum(1)
    uv = lookup(tmeta, tuv, p3[:, :2])
    good = ~np.isnan(uv[:, 0])
    th, tw = ttex.shape[:2]
    col = bilinear(ttex, uv[good, 0] * (tw - 1), (1 - uv[good, 1]) * (th - 1))
    ys, xs = np.nonzero(m)
    ys, xs, wt = ys[good], xs[good], wt[good]
    out = tex.astype(np.float32)
    out[ys, xs] = out[ys, xs] * (1 - wt[:, None]) + col * wt[:, None]
    print(f"texture: {len(ys)} texel vùng mắt lấy màu nhìn thẳng (texture quét {tw}x{th})")
    write_obj(tu / "1_neutral.obj", X2, vt, F, ft)
    cv2.imwrite(str(tu / "1_neutral.jpg"), np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    marker.touch()                                                      # mốc thời gian: 1_neutral.* hiện là bản đã vá
    return 0


if __name__ == "__main__":
    sys.exit(main())
