"""Đóng kín vách sườn áo / mặt trong tay & ống quần khi khắc màng Object Capture (giao khối SDF lưới quét ∩ Visual Hull)
và tách trọng số xương theo thành phần giải phẫu độc lập để tay không kéo lẹm thân áo.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from identity.scan.carve_body import components, project, quat
from identity.scan.fix_eyes import free_uv_squares
from identity.scan.scan_to_tu import rasterize, vertex_normals

VOXEL_M = 0.0045     # kích thước voxel lưới SDF (4.5 mm)
VH_THR = 0.11        # ngưỡng tỉ lệ frame ra nền trong khe (khe thật ~0.25–0.45; áo rộng nhúc nhích ~0.06–0.10)


def _part_of_bone(name: str) -> str:
    if any(k in name for k in ("UpperArm", "Forearm", "Hand", "Finger")):
        return "armL" if " L " in name else "armR"
    if any(k in name for k in ("Thigh", "Calf", "Foot", "Toe")):
        return "legL" if " L " in name else "legR"
    return "torso"


def clip_mesh_by_scalar(v: np.ndarray, vt: np.ndarray, f: np.ndarray, ft: np.ndarray, phi: np.ndarray):
    """Giữ phần lưới có phi <= 0; cắt mượt các tam giác vắt qua phi = 0 bằng nội suy tuyến tính trên cạnh.
    Trả (new_v, new_vt, kept_f, kept_ft, bnd_v_to_uv) trong đó bnd_v_to_uv ánh xạ chỉ số đỉnh biên mới -> uv gốc."""
    new_v = list(v)
    new_vt = list(vt)
    edge_v: dict[tuple[int, int], int] = {}
    edge_vt: dict[tuple[int, int, int, int], int] = {}

    def split_edge(vi0: int, vi1: int, ti0: int, ti1: int) -> tuple[int, int]:
        kv = (min(vi0, vi1), max(vi0, vi1))
        if kv not in edge_v:
            p0, p1 = float(phi[vi0]), float(phi[vi1])
            t_ = float(np.clip(p0 / (p0 - p1 + 1e-12), 0.0, 1.0))
            edge_v[kv] = len(new_v)
            new_v.append(v[vi0] * (1.0 - t_) + v[vi1] * t_)
        kvt = (vi0, vi1, ti0, ti1)
        if kvt not in edge_vt:
            p0, p1 = float(phi[vi0]), float(phi[vi1])
            t_ = float(np.clip(p0 / (p0 - p1 + 1e-12), 0.0, 1.0))
            edge_vt[kvt] = len(new_vt)
            new_vt.append(vt[ti0] * (1.0 - t_) + vt[ti1] * t_)
        return edge_v[kv], edge_vt[kvt]

    n_orig = len(v)
    kept_f, kept_ft = [], []
    for tv, tt in zip(f, ft):
        ins = [phi[tv[0]] <= 0.0, phi[tv[1]] <= 0.0, phi[tv[2]] <= 0.0]
        cnt = int(ins[0]) + int(ins[1]) + int(ins[2])
        if cnt == 3:
            kept_f.append([int(tv[0]), int(tv[1]), int(tv[2])])
            kept_ft.append([int(tt[0]), int(tt[1]), int(tt[2])])
        elif cnt == 1:
            k = ins.index(True)
            v0, v1, v2 = int(tv[k]), int(tv[(k + 1) % 3]), int(tv[(k + 2) % 3])
            t0, t1, t2 = int(tt[k]), int(tt[(k + 1) % 3]), int(tt[(k + 2) % 3])
            va, ta = split_edge(v0, v1, t0, t1)
            vb, tb = split_edge(v0, v2, t0, t2)
            kept_f.append([v0, va, vb])
            kept_ft.append([t0, ta, tb])
        elif cnt == 2:
            k = ins.index(False)
            v0, v1, v2 = int(tv[k]), int(tv[(k + 1) % 3]), int(tv[(k + 2) % 3])
            t0, t1, t2 = int(tt[k]), int(tt[(k + 1) % 3]), int(tt[(k + 2) % 3])
            va, ta = split_edge(v0, v1, t0, t1)
            vb, tb = split_edge(v0, v2, t0, t2)
            kept_f.append([va, v1, v2])
            kept_ft.append([ta, t1, t2])
            kept_f.append([va, v2, vb])
            kept_ft.append([ta, t2, tb])

    nv_arr = np.asarray(new_v)
    nvt_arr = np.asarray(new_vt)
    kf_arr = np.asarray(kept_f, dtype=int)
    kft_arr = np.asarray(kept_ft, dtype=int)
    bnd_v_to_uv: dict[int, np.ndarray] = {}
    for tv, tt in zip(kf_arr, kft_arr):
        for vi, ti in zip(tv, tt):
            if vi >= n_orig:
                bnd_v_to_uv[int(vi)] = nvt_arr[ti]
    return nv_arr, nvt_arr, kf_arr, kft_arr, bnd_v_to_uv


def _mesh_sdf_grid(v: np.ndarray, f: np.ndarray, lo: np.ndarray, hi: np.ndarray, dx: float):
    """Trường khoảng cách có dấu (SDF, < 0 bên trong) cho lưới kín M_OC bằng chẵn-lẻ tia +Z + EDT."""
    xs = np.arange(lo[0], hi[0] + dx, dx)
    ys = np.arange(lo[1], hi[1] + dx, dx)
    zs = np.arange(lo[2], hi[2] + dx, dx)
    nx, ny, nz = len(xs), len(ys), len(zs)

    P = v[f]
    P = P[P[:, :, 1].min(1) <= hi[1] + dx]
    gx0 = np.maximum(np.ceil((P[:, :, 0].min(1) - lo[0]) / dx).astype(int), 0)
    gx1 = np.minimum(np.floor((P[:, :, 0].max(1) - lo[0]) / dx).astype(int), nx - 1)
    gy0 = np.maximum(np.ceil((P[:, :, 1].min(1) - lo[1]) / dx).astype(int), 0)
    gy1 = np.minimum(np.floor((P[:, :, 1].max(1) - lo[1]) / dx).astype(int), ny - 1)
    det = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])

    z_hits = [[[] for _ in range(ny)] for _ in range(nx)]
    for ti in np.nonzero((np.abs(det) > 1e-12) & (gx1 >= gx0) & (gy1 >= gy0))[0]:
        t, d_ = P[ti], det[ti]
        for ix in range(gx0[ti], gx1[ti] + 1):
            px = lo[0] + ix * dx + 1.37e-5
            for iy in range(gy0[ti], gy1[ti] + 1):
                py = lo[1] + iy * dx + 2.91e-5
                w1 = ((px - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (py - t[0, 1])) / d_
                w2 = ((t[1, 0] - t[0, 0]) * (py - t[0, 1]) - (px - t[0, 0]) * (t[1, 1] - t[0, 1])) / d_
                w0 = 1.0 - w1 - w2
                if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
                    z_hits[ix][iy].append(w0 * t[0, 2] + w1 * t[1, 2] + w2 * t[2, 2])

    inside = np.zeros((nx, ny, nz), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            hz = z_hits[ix][iy]
            if len(hz) >= 2:
                hz.sort()
                inside[ix, iy, :] = (np.searchsorted(hz, zs) % 2) == 1
    sdf = (distance_transform_edt(~inside) - distance_transform_edt(inside)) * dx
    return xs, ys, zs, inside, sdf


def reconstruct_carved_body(
    v: np.ndarray,
    vt: np.ndarray,
    f: np.ndarray,
    ft: np.ndarray,
    tex: np.ndarray,
    v_raw: np.ndarray,
    carve_path: Path,
    rv: np.ndarray,
    rs: np.ndarray,
    rbones: np.ndarray,
    rw: np.ndarray,
    bone_names: list[str],
    clean_zone_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Khắc màng tay–thân và giữa hai chân bằng giao khối SDF(M_OC) ∩ VisualHull, đóng kín vách sườn áo + mặt trong tay/quần
    và nội suy điều hoà màu vải/da từ đúng biên tiếp giáp. Trả (v, vt, f, ft, tex, seam_verts)."""
    scan_dir = carve_path.parent
    idx_s = np.linspace(0, len(v_raw) - 1, min(500, len(v_raw))).astype(int)
    M_al2raw, _, _, _ = np.linalg.lstsq(np.c_[v[idx_s], np.ones(len(idx_s))], v_raw[idx_s], rcond=None)

    dom_part = np.array([_part_of_bone(bone_names[b]) for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])
    ok_rb = rs != 2
    arm_pts = rv[ok_rb & np.isin(dom_part, ("armL", "armR"))]
    trees_rb = {
        "arm": cKDTree(arm_pts),
        "torso": cKDTree(rv[ok_rb & (dom_part == "torso")]),
        "legL": cKDTree(rv[ok_rb & (dom_part == "legL")]),
        "legR": cKDTree(rv[ok_rb & (dom_part == "legR")]),
    }
    armpit_y = float(np.percentile(arm_pts[:, 1], 97) - 0.14)

    lo = np.array([v[:, 0].min() - 0.02, -0.02, v[:, 2].min() - 0.02])
    hi = np.array([v[:, 0].max() + 0.02, armpit_y + 0.06, v[:, 2].max() + 0.02])
    xs, ys, zs, inside_oc, sdf_oc = _mesh_sdf_grid(v, f, lo, hi, VOXEL_M)

    cand_mask = sdf_oc <= 0.015
    ixs, iys, izs = np.nonzero(cand_mask)
    pts_cand = np.c_[lo[0] + ixs * VOXEL_M, lo[1] + iys * VOXEL_M, lo[2] + izs * VOXEL_M]
    d_arm, j_arm = trees_rb["arm"].query(pts_cand)
    d_tor, j_tor = trees_rb["torso"].query(pts_cand)
    # chỉ gọt phía sườn HƯỚNG VỀ cánh tay (khe thật nằm giữa tay & thân): điểm lệch khỏi thân theo hướng tay. Lưng / bụng
    # áo rộng lệch bóng do người nhúc nhích lúc quay ➔ hướng lệch ra sau / trước, vuông góc với hướng tay ➔ không gọt.
    tor_pts = rv[ok_rb & (dom_part == "torso")]
    to_p = pts_cand - tor_pts[j_tor]
    to_a = arm_pts[j_arm] - tor_pts[j_tor]
    cos_side = (to_p * to_a).sum(1) / (np.linalg.norm(to_p, axis=1) * np.linalg.norm(to_a, axis=1) + 1e-9)
    w_side = np.clip((cos_side - 0.25) / 0.3, 0, 1)
    d_legL = trees_rb["legL"].query(pts_cand)[0]
    d_legR = trees_rb["legR"].query(pts_cand)[0]
    d_body = np.minimum(d_tor, np.minimum(d_legL, d_legR))

    in_arm_zone = (d_arm < 0.13) & (d_body < 0.14) & (pts_cand[:, 1] < armpit_y) & (w_side > 0)
    in_leg_zone = (d_legL < 0.11) & (d_legR < 0.11)
    in_zone = in_arm_zone | in_leg_zone

    cz = np.load(carve_path)
    fpx, cx, cy = cz["cam"]
    files = sorted((scan_dir / "frames").glob("*.jpg"))
    poses = {r["id"]: r for r in json.loads((scan_dir / "posed.json").read_text())["poses"]}
    cams, masks_dil = [], []
    ker_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for i, fp in enumerate(files):
        if i not in poses:
            continue
        m = cv2.imread(str(scan_dir / "masks" / (fp.stem + ".png")), cv2.IMREAD_GRAYSCALE) >= 128
        cams.append((quat(poses[i]["q"]), np.array(poses[i]["t"])))
        masks_dil.append(cv2.dilate(m.astype(np.uint8), ker_d).astype(bool))
    H_im, W_im = masks_dil[0].shape

    pts_z = pts_cand[in_zone]
    pts_z_raw = np.c_[pts_z, np.ones(len(pts_z))] @ M_al2raw
    n_in = np.zeros(len(pts_z), np.int32)
    n_bg = np.zeros(len(pts_z), np.int32)
    for (R, t), md in zip(cams, masks_dil):
        uv, z = project(pts_z_raw, R, t, fpx, cx, cy)
        q = np.round(uv).astype(int)
        ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < W_im) & (q[:, 1] >= 0) & (q[:, 1] < H_im)
        n_in += ok
        n_bg[ok] += ~md[q[ok, 1], q[ok, 0]]
    bg_frac = n_bg / np.maximum(n_in, 1)

    vh_grid = np.full(sdf_oc.shape, -1.0, dtype=np.float32)
    vh_vals = (bg_frac - VH_THR) / VH_THR
    vh_vals[n_bg < 5] = -1.0
    w_arm = (np.clip((0.13 - d_arm[in_zone]) / 0.03, 0, 1)
             * np.clip((0.14 - d_body[in_zone]) / 0.03, 0, 1)
             * np.clip((armpit_y - pts_z[:, 1]) / 0.04, 0, 1)
             * w_side[in_zone])
    w_leg = np.clip((0.11 - d_legL[in_zone]) / 0.03, 0, 1) * np.clip((0.11 - d_legR[in_zone]) / 0.03, 0, 1)
    w_z = np.maximum(w_arm, w_leg)
    vh_grid[ixs[in_zone], iys[in_zone], izs[in_zone]] = -1.0 * (1.0 - w_z) + vh_vals * w_z
    vh_inside = gaussian_filter(vh_grid, sigma=1.2) <= 0.0
    sdf_vh = gaussian_filter((distance_transform_edt(~vh_inside) - distance_transform_edt(vh_inside)) * VOXEL_M, sigma=0.9)

    interp_vh = RegularGridInterpolator((xs, ys, zs), sdf_vh, bounds_error=False, fill_value=-1.0)
    interp_oc = RegularGridInterpolator((xs, ys, zs), sdf_oc, bounds_error=False, fill_value=1.0)

    # Tô lại texel nhạt màu nền trên lưới gốc quanh khe (tránh đụng chữ in trước ngực |x|<0.09, y>1.22)
    dv = {k: trees_rb[k].query(v)[0] for k in ("arm", "torso", "legL", "legR")}
    z_legs = (dv["legL"] < 0.12) & (dv["legR"] < 0.12)
    z_arm_low = (dv["arm"] < 0.13) & (np.minimum(dv["torso"], np.minimum(dv["legL"], dv["legR"])) < 0.14) & (v[:, 1] < 1.22) & (np.abs(v[:, 0]) > 0.09)
    # dải giữa hai đùi (x giữa hai ống chân Rocketbox, dưới đáy quần, trên bàn chân) ➔ màu "da" ở đây là gạch sàn
    legL_pts, legR_pts = rv[ok_rb & (dom_part == "legL")], rv[ok_rb & (dom_part == "legR")]
    crotch_y = float(min(np.percentile(legL_pts[:, 1], 93), np.percentile(legR_pts[:, 1], 93)))
    xa, xb = sorted([float(np.median(legL_pts[:, 0])), float(np.median(legR_pts[:, 0]))])
    z_between = (v[:, 0] > xa) & (v[:, 0] < xb) & (v[:, 1] < crotch_y) & (v[:, 1] > 0.15)
    print(f"dải giữa hai đùi: x {xa:.3f}..{xb:.3f}, y 0.15..{crotch_y:.3f} ({z_between.sum()} đỉnh)")
    tex_clean = clean_zone_fn(tex.copy(), vt, f, ft, z_legs | z_arm_low | z_between, z_between)

    # Cắt mượt M_OC theo sdf_vh <= 0
    phi_v = interp_vh(v)
    new_v, new_vt, kept_f, kept_ft, bnd_v_to_uv = clip_mesh_by_scalar(v, vt, f, ft, phi_v)

    # Trích mặt vách đóng kín từ sdf_vh = 0 nằm bên trong M_OC
    mc_v, mc_f, _, _ = marching_cubes(sdf_vh, level=0.0, spacing=(VOXEL_M, VOXEL_M, VOXEL_M))
    mc_v += lo
    fn = np.cross(mc_v[mc_f[:, 1]] - mc_v[mc_f[:, 0]], mc_v[mc_f[:, 2]] - mc_v[mc_f[:, 0]])
    cen = mc_v[mc_f].mean(1)
    eps = 0.002
    grad_vh = np.c_[
        interp_vh(cen + [eps, 0, 0]) - interp_vh(cen - [eps, 0, 0]),
        interp_vh(cen + [0, eps, 0]) - interp_vh(cen - [0, eps, 0]),
        interp_vh(cen + [0, 0, eps]) - interp_vh(cen - [0, 0, eps]),
    ]
    flip = (fn * grad_vh).sum(1) < 0
    mc_f[flip] = mc_f[flip][:, [0, 2, 1]]

    oc_at_mc = interp_oc(mc_v)
    keep_mc = (oc_at_mc[mc_f] <= VOXEL_M * 0.7).all(1) & (oc_at_mc[mc_f] < 0.0).any(1)
    mc_f = mc_f[keep_mc]
    if len(mc_f) == 0:
        return new_v, new_vt, kept_f, kept_ft, tex_clean, np.array([], dtype=int)

    lab_c = components(mc_f)
    mc_f = mc_f[np.bincount(lab_c)[lab_c] >= 30]
    used_mc = np.unique(mc_f)
    remap_mc = -np.ones(len(mc_v), int)
    remap_mc[used_mc] = np.arange(len(used_mc))
    cap_v = mc_v[used_mc].copy()
    cap_f = remap_mc[mc_f]

    # Hàn biên vách đóng vào biên M_OC đã cắt + làm trơn Laplacian phần trong vách
    cnt_e: dict[tuple[int, int], int] = {}
    for a, b, c in cap_f:
        for u, w in ((a, b), (b, c), (c, a)):
            k = (min(int(u), int(w)), max(int(u), int(w)))
            cnt_e[k] = cnt_e.get(k, 0) + 1
    is_cap_bnd = np.zeros(len(cap_v), dtype=bool)
    for (a, b), c in cnt_e.items():
        if c == 1:
            is_cap_bnd[a] = True
            is_cap_bnd[b] = True

    bnd_clip_verts = np.array(sorted(bnd_v_to_uv.keys()), dtype=int)
    tree_bnd = cKDTree(new_v[bnd_clip_verts])
    cap_bnd_idx = np.nonzero(is_cap_bnd)[0]
    d_snap, j_snap = tree_bnd.query(cap_v[cap_bnd_idx])
    cap_weld_target: dict[int, int] = {}
    for ci, ds, jb in zip(cap_bnd_idx, d_snap, j_snap):
        if ds < 0.015:
            target_vi = int(bnd_clip_verts[jb])
            cap_v[ci] = new_v[target_vi]
            cap_weld_target[int(ci)] = target_vi

    edges_c = np.vstack([cap_f[:, [0, 1]], cap_f[:, [1, 2]], cap_f[:, [2, 0]]])
    edges_c = np.vstack([edges_c, edges_c[:, ::-1]])
    A_c = sp.coo_matrix((np.ones(len(edges_c)), (edges_c[:, 0], edges_c[:, 1])), shape=(len(cap_v), len(cap_v))).tocsr()
    A_c.data[:] = 1.0
    deg_c = np.maximum(np.asarray(A_c.sum(1)).ravel(), 1.0)
    interior = ~is_cap_bnd
    for _ in range(6):
        avg = (A_c @ cap_v) / deg_c[:, None]
        cap_v[interior] = 0.45 * cap_v[interior] + 0.55 * avg[interior]

    # Nội suy màu điều hoà (3D Laplace) trực tiếp trên đỉnh vách từ đúng màu vải/da tại biên hàn M_OC ➔ không lệch sáng!
    S_tex = tex_clean.shape[0]
    L_col = (sp.diags(deg_c) - A_c).tolil()
    rhs_col = np.zeros((len(cap_v), 3), dtype=np.float64)
    has_seed = np.zeros(len(cap_v), dtype=bool)
    for ci, tvi in cap_weld_target.items():
        if tvi in bnd_v_to_uv:
            uv_o = bnd_v_to_uv[tvi]
            col = tex_clean[
                int(np.clip((1.0 - uv_o[1]) * (S_tex - 1), 0, S_tex - 1)),
                int(np.clip(uv_o[0] * (S_tex - 1), 0, S_tex - 1)),
            ].astype(np.float64)
            L_col[ci, :] = 0.0
            L_col[ci, ci] = 1.0
            rhs_col[ci] = col
            has_seed[ci] = True
    # Phòng đỉnh biên rời chưa có seed: neo vào đỉnh có seed gần nhất
    if (~has_seed & is_cap_bnd).any() and has_seed.any():
        seeded_idx = np.nonzero(has_seed)[0]
        _, js = cKDTree(cap_v[seeded_idx]).query(cap_v[~has_seed & is_cap_bnd])
        for ci, j_ in zip(np.nonzero(~has_seed & is_cap_bnd)[0], js):
            L_col[ci, :] = 0.0
            L_col[ci, ci] = 1.0
            rhs_col[ci] = rhs_col[seeded_idx[j_]]
    cap_vert_bgr = np.clip(spsolve(L_col.tocsr(), rhs_col), 0.0, 255.0)

    # Tách vách theo hướng pháp tuyến X (vách sườn áo nx>0 / mặt trong tay nx<0...) ➔ chiếu phẳng (z, y) không biến dạng UV!
    vn_cap = vertex_normals(cap_v, cap_f)
    tri_side = vn_cap[cap_f].mean(1)[:, 0] >= 0.0
    lab_cap = components(cap_f)
    patch_ids = lab_cap * 2 + tri_side.astype(int)
    uniq_patches = [p for p in np.unique(patch_ids) if (patch_ids == p).sum() >= 5]
    squares = free_uv_squares(vt, ft, len(uniq_patches) + 2, res=512)

    cap_ft = np.zeros_like(cap_f)
    extra_vt: list[np.ndarray] = []
    rng = np.random.default_rng(42)

    for sq_i, pid in enumerate(uniq_patches):
        pmask = patch_ids == pid
        pf = cap_f[pmask]
        pv_ids = np.unique(pf)
        pts_p = cap_v[pv_ids]
        # Toạ độ phẳng (z, y) chuẩn hoá gọn trong ô vuông trống của atlas
        u0, v0, side = squares[sq_i]
        pad = 6.0 / S_tex
        u0 += pad
        v0 += pad
        side -= 2.0 * pad
        z_lo, z_hi = pts_p[:, 2].min(), pts_p[:, 2].max()
        y_lo, y_hi = pts_p[:, 1].min(), pts_p[:, 1].max()
        span_z = max(z_hi - z_lo, 1e-4)
        span_y = max(y_hi - y_lo, 1e-4)
        p_uv = np.c_[
            u0 + ((pts_p[:, 2] - z_lo) / span_z) * side,
            v0 + ((pts_p[:, 1] - y_lo) / span_y) * side,
        ]
        vt_base = len(new_vt) + len(extra_vt)
        extra_vt.extend(p_uv)
        loc_map = {int(g): i for i, g in enumerate(pv_ids)}
        pf_loc = np.vectorize(loc_map.get)(pf)
        cap_ft[pmask] = pf_loc + vt_base

        # Rasterize màu nội suy điều hoà + nhiễu hạt vải/da nhẹ (±2.5 RGB) vào ô UV
        uvxy = np.c_[p_uv[:, 0] * S_tex, (1.0 - p_uv[:, 1]) * S_tex]
        px0 = max(int(np.floor(u0 * S_tex)) - 6, 0)
        px1 = min(int(np.ceil((u0 + side) * S_tex)) + 6, S_tex)
        py0 = max(int(np.floor((1.0 - (v0 + side)) * S_tex)) - 6, 0)
        py1 = min(int(np.ceil((1.0 - v0) * S_tex)) + 6, S_tex)
        sub_sz = max(px1 - px0, py1 - py0)
        fid_s, bary_s = rasterize(uvxy - [px0, py0], None, pf_loc, sub_sz)
        fid_s = fid_s[: py1 - py0, : px1 - px0]
        bary_s = bary_s[: py1 - py0, : px1 - px0]
        cov = fid_s >= 0
        if not cov.any():
            continue
        cols_p = cap_vert_bgr[pv_ids]
        patch_img = np.zeros((py1 - py0, px1 - px0, 3), dtype=np.float32)
        grain = cv2.GaussianBlur(rng.normal(0.0, 2.2, patch_img.shape).astype(np.float32), (3, 3), 0.7)
        patch_img[cov] = (cols_p[pf_loc[fid_s[cov]]] * bary_s[cov][..., None]).sum(1) + grain[cov]
        # Đệm viền đảo UV 5px để mipmap không lấy màu đen nền atlas
        dil = cv2.dilate(cov.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        rim = dil & ~cov
        if rim.any():
            num = cv2.blur(patch_img * cov[..., None], (11, 11))
            den = cv2.blur(cov.astype(np.float32), (11, 11))
            ok_r = rim & (den > 0.01)
            patch_img[ok_r] = num[ok_r] / den[ok_r, None]
        sub_tex = tex_clean[py0:py1, px0:px1]
        sub_tex[dil] = np.clip(patch_img[dil], 0, 255).astype(np.uint8)

    # Gộp chỉ số đỉnh (hàn cứng đỉnh biên cap_v vào new_v)
    cap_v_map = np.zeros(len(cap_v), dtype=int)
    final_v = list(new_v)
    for ci in range(len(cap_v)):
        if ci in cap_weld_target:
            cap_v_map[ci] = cap_weld_target[ci]
        else:
            cap_v_map[ci] = len(final_v)
            final_v.append(cap_v[ci])
    final_v_arr = np.asarray(final_v)
    final_vt_arr = np.vstack([new_vt, np.asarray(extra_vt)]) if extra_vt else new_vt
    keep_cap_tris = np.array([ p in set(uniq_patches) for p in patch_ids ])
    final_f_arr = np.vstack([kept_f, cap_v_map[cap_f[keep_cap_tris]]])
    final_ft_arr = np.vstack([kept_ft, cap_ft[keep_cap_tris]])

    lab_all = components(final_f_arr)
    big = np.bincount(lab_all)[lab_all] >= 200
    print(f"CSG đóng vách: {len(final_v_arr)} đỉnh, {big.sum()} tam giác ({len(uniq_patches)} mảng vách sườn/tay/chân)")
    return final_v_arr, final_vt_arr, final_f_arr[big], final_ft_arr[big], tex_clean, bnd_clip_verts


def smooth_seam_normals(v: np.ndarray, f: np.ndarray, seam_verts: np.ndarray, radius: float = 0.012, iters: int = 2) -> np.ndarray:
    """Làm mượt pháp tuyến quanh đường hàn vách (bán kính 1.2 cm) để ánh sáng chuyển tiếp C1 không gợn."""
    nrm = vertex_normals(v, f)
    if len(seam_verts) == 0:
        return nrm
    valid_seam = seam_verts[seam_verts < len(v)]
    if len(valid_seam) == 0:
        return nrm
    d_seam = cKDTree(v[valid_seam]).query(v)[0]
    band = np.nonzero(d_seam < radius)[0]
    if len(band) == 0:
        return nrm
    tree = cKDTree(v[band])
    pairs = tree.query_pairs(r=0.007, output_type="ndarray")
    if len(pairs) == 0:
        return nrm
    e = np.vstack([pairs, pairs[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(band), len(band))).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    w = np.clip(1.0 - d_seam[band] / radius, 0.0, 1.0)[:, None]
    cur = nrm[band].copy()
    for _ in range(iters):
        avg = (A @ cur) / deg[:, None]
        cur = cur * (1.0 - 0.5 * w) + avg * (0.5 * w)
        cur /= np.linalg.norm(cur, axis=1, keepdims=True) + 1e-12
    nrm[band] = cur
    return nrm


def part_isolated_skin_weights(
    v: np.ndarray,
    f: np.ndarray,
    rv: np.ndarray,
    rs: np.ndarray,
    rbones: np.ndarray,
    rw: np.ndarray,
    bone_names: list[str],
    k_nn: int = 8,
):
    """Tính trọng số skin tách biệt theo thành phần liên thông dưới nách / dưới đũng quần:
    - Cánh tay trái / phải (dưới nách) chỉ bám xương tay tương ứng ➔ vung tay khi đi không kéo lẹm sườn áo / hông quần.
    - Thân áo & quần không bao giờ nhận trọng số xương cánh tay / bàn tay.
    - Hai ống quần dưới đũng chỉ bám xương chân tương ứng."""
    dom = np.array([_part_of_bone(bone_names[b]) for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])
    ok_rb = rs != 2
    arm_pts = rv[ok_rb & np.isin(dom, ("armL", "armR"))]
    armpit_split_y = float(np.percentile(arm_pts[:, 1], 97) - 0.16)   # ~1.28 m (ngang nách, trên khe tay–áo)
    crotch_split_y = float(rv[ok_rb & np.isin(dom, ("legL", "legR")), 1].max() - 0.18)  # ~0.70 m

    # Phân loại đỉnh dưới nách bằng liên thông đồ thị tam giác (tách tuyệt đối thân áo và hai tay!)
    sub_arm_mask = np.all(v[f][:, :, 1] < armpit_split_y, axis=1)
    v_role = np.full(len(v), "trunk", dtype=object)
    if sub_arm_mask.any():
        sub_f = f[sub_arm_mask]
        lab = components(sub_f)
        for cid in range(int(lab.max()) + 1):
            verts_c = np.unique(sub_f[lab == cid])
            pts_c = v[verts_c]
            # Thân chính chứa khối lớn nhất gần trục x = 0; nhánh tay nằm lệch hẳn sang |x| > 0.17 và không chạm sàn
            if pts_c[:, 1].min() > 0.55 and np.abs(pts_c[:, 0].mean()) > 0.16:
                v_role[verts_c] = "armL" if pts_c[:, 0].mean() > 0 else "armR"

    # Phân loại hai ống quần dưới đũng
    sub_leg_mask = np.all(v[f][:, :, 1] < crotch_split_y, axis=1) & np.all(v_role[f] == "trunk", axis=1)
    if sub_leg_mask.any():
        sub_fl = f[sub_leg_mask]
        lab_l = components(sub_fl)
        for cid in range(int(lab_l.max()) + 1):
            verts_c = np.unique(sub_fl[lab_l == cid])
            if len(verts_c) < 30:
                continue
            v_role[verts_c] = "legL" if v[verts_c, 0].mean() > 0 else "legR"

    # Xây KD-tree theo từng nhóm nguồn Rocketbox hợp lệ
    pools = {
        "trunk": ok_rb & np.isin(dom, ("torso", "legL", "legR")),
        "armL": ok_rb & (dom == "armL"),
        "armR": ok_rb & (dom == "armR"),
        "legL": ok_rb & (dom == "legL"),
        "legR": ok_rb & (dom == "legR"),
        "upper": ok_rb,  # trên vai / cổ (y >= armpit_split_y): cho phép pha mượt vai–thân
    }
    # Đỉnh trên armpit_split_y nhưng ở đầu vai/bắp tay ngoài (|x| < 0.16 vẫn là ngực/lưng -> trunk)
    high = v[:, 1] >= armpit_split_y - 0.02
    v_role[high & (np.abs(v[:, 0]) > 0.15)] = "upper"
    v_role[high & (np.abs(v[:, 0]) <= 0.15)] = "trunk"

    nb = len(bone_names)
    acc = np.zeros((len(v), nb), dtype=np.float64)
    med_d = []
    for role, mask_src in pools.items():
        sel = np.nonzero(v_role == role)[0]
        if len(sel) == 0 or not mask_src.any():
            continue
        src_idx = np.nonzero(mask_src)[0]
        d, j = cKDTree(rv[src_idx]).query(v[sel], k=min(k_nn, len(src_idx)))
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        med_d.append(np.median(d[:, 0]))
        j_glob = src_idx[j]
        wnn = 1.0 / (d + 1e-3) ** 2
        for k in range(j_glob.shape[1]):
            for q in range(4):
                b_ids = rbones[j_glob[:, k], q]
                # Chặn tuyệt đối xương tay khỏi nhóm trunk / leg
                w_val = wnn[:, k] * rw[j_glob[:, k], q]
                if role in ("trunk", "legL", "legR"):
                    is_arm_b = np.array([_part_of_bone(bone_names[b]).startswith("arm") for b in b_ids])
                    w_val = np.where(is_arm_b, 0.0, w_val)
                np.add.at(acc, (sel, b_ids), w_val)

    # Làm mượt nhẹ trọng số qua biên chuyển tiếp vai (armpit_split_y ± 4 cm) để nách áo không gấp khúc khi vung tay
    shoulder_band = np.nonzero((v[:, 1] > armpit_split_y - 0.04) & (v[:, 1] < armpit_split_y + 0.05) & (np.abs(v[:, 0]) > 0.14))[0]
    if len(shoulder_band) > 0:
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.vstack([edges, edges[:, ::-1]])
        A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))).tocsr()
        A.data[:] = 1.0
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
        for _ in range(3):
            avg = (A @ acc) / deg[:, None]
            acc[shoulder_band] = 0.5 * acc[shoulder_band] + 0.5 * avg[shoulder_band]

    return acc, float(np.median(med_d)) if med_d else 0.0
