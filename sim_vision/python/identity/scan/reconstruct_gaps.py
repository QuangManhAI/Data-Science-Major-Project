"""Đóng kín vách sườn áo / mặt trong tay & ống quần khi khắc màng Object Capture (giao khối SDF lưới quét ∩ Visual Hull),
cắt sạch cầu nối sàn dưới hai bàn chân, và tính trọng số skin + bind pose FK khớp đúng trục tay/chân thật của bản quét.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import (
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
    iterate_structure,
)
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from identity.scan.carve_body import components, project, quat
from identity.scan.fix_eyes import free_uv_squares
from identity.scan.scan_to_tu import rasterize, vertex_normals

VOXEL_M = 0.0045     # kích thước voxel lưới SDF (4.5 mm) — giữ nguyên 95% lưới gốc & UV 8K sắc nét (không remesh toàn thân)
VH_THR = 0.10        # ngưỡng tỉ lệ frame ra nền trong khe (khe thật ~0.25–0.45; áo rộng nhúc nhích ~0.06–0.09)
LEG_SLAB_M = 0.030   # bề rộng khe cắt dứt điểm giữa hai ống quần & hai bàn chân xuống tận mặt sàn


def _part_of_bone(name: str) -> str:
    if any(k in name for k in ("UpperArm", "Forearm", "Hand", "Finger")):
        return "armL" if " L " in name else "armR"
    if any(k in name for k in ("Thigh", "Calf", "Foot", "Toe")):
        return "legL" if " L " in name else "legR"
    return "torso"


def _smoothstep(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray:
    t = np.clip((np.asarray(x) - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def split_edges(v: np.ndarray, vt: np.ndarray, f: np.ndarray, ft: np.ndarray, region_f: np.ndarray):
    """Chia nhỏ tam giác lớn vắt ngang khe hẹp (1 ➔ 4, không tạo đỉnh chữ T) trước khi cắt mức phi = 0."""
    mark = set()
    for tv in f[region_f]:
        for a, b in ((tv[0], tv[1]), (tv[1], tv[2]), (tv[2], tv[0])):
            mark.add((min(int(a), int(b)), max(int(a), int(b))))
    nv, nvt = list(v), list(vt)
    mid_v: dict[tuple[int, int], int] = {}
    mid_t: dict[tuple[int, int], int] = {}

    def mv(a: int, b: int) -> int:
        k = (min(a, b), max(a, b))
        if k not in mid_v:
            mid_v[k] = len(nv)
            nv.append((v[a] + v[b]) * 0.5)
        return mid_v[k]

    def mt(a: int, b: int) -> int:
        k = (min(a, b), max(a, b))
        if k not in mid_t:
            mid_t[k] = len(nvt)
            nvt.append((vt[a] + vt[b]) * 0.5)
        return mid_t[k]

    of, oft = [], []
    for tv, tt in zip(f, ft):
        tv_l = [int(x) for x in tv]
        tt_l = [int(x) for x in tt]
        sp_ = [(min(tv_l[i], tv_l[(i + 1) % 3]), max(tv_l[i], tv_l[(i + 1) % 3])) in mark for i in range(3)]
        n = sum(sp_)
        if n == 0:
            of.append(tv_l)
            oft.append(tt_l)
        elif n == 3:
            m = [mv(tv_l[i], tv_l[(i + 1) % 3]) for i in range(3)]
            u = [mt(tt_l[i], tt_l[(i + 1) % 3]) for i in range(3)]
            of += [[tv_l[0], m[0], m[2]], [m[0], tv_l[1], m[1]], [m[2], m[1], tv_l[2]], [m[0], m[1], m[2]]]
            oft += [[tt_l[0], u[0], u[2]], [u[0], tt_l[1], u[1]], [u[2], u[1], tt_l[2]], [u[0], u[1], u[2]]]
        elif n == 1:
            i = sp_.index(True)
            a, b, c = tv_l[i], tv_l[(i + 1) % 3], tv_l[(i + 2) % 3]
            ta, tb, tc = tt_l[i], tt_l[(i + 1) % 3], tt_l[(i + 2) % 3]
            m, u = mv(a, b), mt(ta, tb)
            of += [[a, m, c], [m, b, c]]
            oft += [[ta, u, tc], [u, tb, tc]]
        else:
            i = sp_.index(False)
            a, b, c = tv_l[i], tv_l[(i + 1) % 3], tv_l[(i + 2) % 3]
            ta, tb, tc = tt_l[i], tt_l[(i + 1) % 3], tt_l[(i + 2) % 3]
            m1, u1 = mv(b, c), mt(tb, tc)
            m2, u2 = mv(c, a), mt(tc, ta)
            of += [[a, b, m1], [a, m1, m2], [m2, m1, c]]
            oft += [[ta, tb, u1], [ta, u1, u2], [u2, u1, tc]]
    return np.asarray(nv), np.asarray(nvt), np.asarray(of, int), np.asarray(oft, int)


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


def trim_floor_rim(v: np.ndarray, vt: np.ndarray, f: np.ndarray, ft: np.ndarray, tex: np.ndarray):
    """Bỏ vành gạch sàn trắng/xám dính quanh rìa bàn chân sát đất (y < 0.024 m, màu sáng ít bão hoà, pháp tuyến hướng lên)."""
    H, W = tex.shape[:2]
    cen = v[f].mean(1)
    uv_c = vt[ft].mean(1)
    px = np.clip((uv_c[:, 0] * (W - 1)).astype(int), 0, W - 1)
    py = np.clip(((1.0 - uv_c[:, 1]) * (H - 1)).astype(int), 0, H - 1)
    bgr = tex[py, px]
    hsv = cv2.cvtColor(bgr[None, :, :], cv2.COLOR_BGR2HSV)[0].astype(int)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    # Gạch sàn trắng/xám hoặc vành bóng tối dẹt quanh bàn chân: rất thấp, pháp tuyến thẳng đứng hướng lên/xuống
    is_floor_tile = (cen[:, 1] < 0.024) & (hsv[:, 1] < 35) & (hsv[:, 2] > 135) & (np.abs(fn[:, 1]) > 0.35)
    is_dark_rim = (cen[:, 1] < 0.020) & (hsv[:, 1] < 55) & (hsv[:, 2] < 105) & (np.abs(fn[:, 1]) > 0.52)
    # Hoặc nhô thấp sát/dưới mặt phẳng sàn y < 0.006 m
    below_floor = (v[f][:, :, 1].max(1) < 0.006)
    drop = is_floor_tile | is_dark_rim | below_floor
    f_out, ft_out = f[~drop], ft[~drop]
    if len(f_out) > 0:
        lab = components(f_out)
        big = np.bincount(lab)[lab] >= 150
        f_out, ft_out = f_out[big], ft_out[big]
    print(f"gọt viền gạch sàn quanh bàn chân: bỏ {int(drop.sum())} tam giác")
    return f_out, ft_out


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
    """Khắc màng tay–thân và giữa hai chân bằng giao khối SDF(M_OC) ∩ VisualHull (giữ nguyên lưới gốc & UV 8K sắc nét),
    cắt dứt điểm khe giữa hai ống quần/bàn chân xuống tận y = -0.05 m để không kéo vệt ngang dưới sàn khi bước đi."""
    scan_dir = carve_path.parent
    idx_s = np.linspace(0, len(v_raw) - 1, min(500, len(v_raw))).astype(int)
    M_al2raw, _, _, _ = np.linalg.lstsq(np.c_[v[idx_s], np.ones(len(idx_s))], v_raw[idx_s], rcond=None)

    dom_part = np.array([_part_of_bone(bone_names[b]) for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])
    ok_rb = rs != 2
    arm_pts = rv[ok_rb & np.isin(dom_part, ("armL", "armR"))]
    tor_pts = rv[ok_rb & (dom_part == "torso")]
    legL_pts = rv[ok_rb & (dom_part == "legL")]
    legR_pts = rv[ok_rb & (dom_part == "legR")]
    trees_rb = {
        "arm": cKDTree(arm_pts),
        "torso": cKDTree(tor_pts),
        "legL": cKDTree(legL_pts),
        "legR": cKDTree(legR_pts),
    }
    armpit_y = float(np.percentile(arm_pts[:, 1], 97) - 0.14)  # ~1.30 m
    crotch_y = float(min(np.percentile(legL_pts[:, 1], 97), np.percentile(legR_pts[:, 1], 97)))  # ~0.77 m (ngay dưới háng)

    # Tìm mặt phẳng x phân cách chính xác giữa tâm bàn chân trái & phải của bản quét gốc (trước khi chia lưới)
    feet_l = v[(v[:, 1] < 0.25) & (v[:, 0] > 0.02)]
    feet_r = v[(v[:, 1] < 0.25) & (v[:, 0] < -0.02)]
    leg_mid_x = 0.5 * (float(np.median(feet_l[:, 0])) + float(np.median(feet_r[:, 0]))) if (len(feet_l) > 20 and len(feet_r) > 20) else 0.0

    lo = np.array([v[:, 0].min() - 0.02, -0.03, v[:, 2].min() - 0.02])
    hi = np.array([v[:, 0].max() + 0.02, armpit_y + 0.06, v[:, 2].max() + 0.02])
    xs, ys, zs, inside_oc, sdf_oc = _mesh_sdf_grid(v, f, lo, hi, VOXEL_M)

    cand_mask = sdf_oc <= 0.015
    ixs, iys, izs = np.nonzero(cand_mask)
    pts_cand = np.c_[lo[0] + ixs * VOXEL_M, lo[1] + iys * VOXEL_M, lo[2] + izs * VOXEL_M]
    d_arm = trees_rb["arm"].query(pts_cand)[0]
    d_tor = trees_rb["torso"].query(pts_cand)[0]
    d_legL = trees_rb["legL"].query(pts_cand)[0]
    d_legR = trees_rb["legR"].query(pts_cand)[0]
    d_body = np.minimum(d_tor, np.minimum(d_legL, d_legR))
    w_lat = np.clip((np.abs(pts_cand[:, 0] - leg_mid_x) - 0.105) / 0.03, 0.0, 1.0)

    # Không dùng cos_side theo cánh tay RB (tay RB nằm lùi ra sau so với tay thật của Huy làm sót cầu nối cổ tay–đùi phía trước!)
    in_arm_zone = (d_arm < 0.24) & (d_body < 0.36) & (pts_cand[:, 1] < armpit_y) & (w_lat > 0.0)
    # Khe cắt dứt điểm giữa hai chân: chạy XUYÊN QUA SÀN (y >= -0.03 m) lên sát vòm đũng quần (hình V) ➔ không tạo bệ ngang!
    crotch_v_t = np.clip((crotch_y - pts_cand[:, 1]) / 0.06, 0.25, 1.0)
    slab_leg = ((np.abs(pts_cand[:, 0] - leg_mid_x) < LEG_SLAB_M * 0.5 * crotch_v_t)
                & (pts_cand[:, 1] < crotch_y - 0.015))
    in_leg_zone = ((d_legL < 0.12) & (d_legR < 0.12)) | slab_leg
    in_zone = in_arm_zone | in_leg_zone

    cz = np.load(carve_path)
    fpx, cx, cy = cz["cam"]
    files = sorted((scan_dir / "frames").glob("*.jpg"))
    poses = {r["id"]: r for r in json.loads((scan_dir / "posed.json").read_text())["poses"]}
    cams, masks_dil = [], []
    ker_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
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
    w_arm = (np.clip((0.24 - d_arm[in_zone]) / 0.04, 0, 1)
             * np.clip((0.36 - d_body[in_zone]) / 0.05, 0, 1)
             * np.clip((armpit_y - pts_z[:, 1]) / 0.04, 0, 1)
             * w_lat[in_zone])
    w_leg = np.clip((0.12 - d_legL[in_zone]) / 0.03, 0, 1) * np.clip((0.12 - d_legR[in_zone]) / 0.03, 0, 1)
    w_z = np.maximum(w_arm, w_leg)
    sl = slab_leg[in_zone]
    vh_vals[sl] = 1.5
    w_z[sl] = 1.0
    # Với điểm thật sự ra nền (vh_vals > 0) trong vùng cánh tay/khe, không để -1*(1-w_z) khoá lại màng ngoài bàn tay
    grid_vals = np.where((vh_vals > 0.0) & (w_z > 0.15), vh_vals * w_z, -1.0 * (1.0 - w_z) + vh_vals * w_z)
    vh_grid[ixs[in_zone], iys[in_zone], izs[in_zone]] = grid_vals
    vh_inside = gaussian_filter(vh_grid, sigma=1.1) <= 0.0

    # Bỏ màng mỏng sót lại ở vùng khe chân & vùng dưới bàn tay–hông (không khoét vào bắp tay trên ở y >= 1.06 m)
    zone_3d = np.zeros(sdf_oc.shape, bool)
    zone_3d[ixs[in_zone], iys[in_zone], izs[in_zone]] = True
    solid = inside_oc & vh_inside
    ball = iterate_structure(generate_binary_structure(3, 1), 2)
    thin = solid & ~binary_opening(solid, structure=ball) & zone_3d
    iy_grid_3d = lo[1] + np.arange(sdf_oc.shape[1])[None, :, None] * VOXEL_M
    thin &= (iy_grid_3d < 1.06)
    vh_inside[thin] = False
    # Đảm bảo khe phân cách hai chân ở sát đất (y < crotch_y - 0.02) luôn mở thông suốt sau khi làm mượt!
    ix_grid = lo[0] + np.arange(sdf_oc.shape[0])[:, None, None] * VOXEL_M
    iy_grid = lo[1] + np.arange(sdf_oc.shape[1])[None, :, None] * VOXEL_M
    hard_leg_gap = (np.abs(ix_grid - leg_mid_x) < 0.009) & (iy_grid < crotch_y - 0.02)
    vh_inside &= ~hard_leg_gap

    sdf_vh = gaussian_filter((distance_transform_edt(~vh_inside) - distance_transform_edt(vh_inside)) * VOXEL_M, sigma=0.8)
    # Kẹp cứng sdf_vh > 0 tại tâm khe hai chân để marching cubes không bao giờ bắc cầu qua khe ở mặt sàn
    sdf_vh = np.where(hard_leg_gap, np.maximum(sdf_vh, VOXEL_M * 1.2), sdf_vh)

    interp_vh = RegularGridInterpolator((xs, ys, zs), sdf_vh, bounds_error=False, fill_value=-1.0)
    interp_oc = RegularGridInterpolator((xs, ys, zs), sdf_oc, bounds_error=False, fill_value=1.0)

    # Tô sạch texel màu nền / màu gạch sàn trên lưới gốc quanh khe TRƯỚC KHI lấy mẫu màu hàn vách!
    dv = {k: trees_rb[k].query(v)[0] for k in ("arm", "torso", "legL", "legR")}
    z_legs = (dv["legL"] < 0.13) & (dv["legR"] < 0.13)
    z_arm_low = ((dv["arm"] < 0.15) & (np.minimum(dv["torso"], np.minimum(dv["legL"], dv["legR"])) < 0.24)
                 & (v[:, 1] < 1.28) & (np.abs(v[:, 0] - leg_mid_x) > 0.11))
    xa, xb = leg_mid_x - 0.13, leg_mid_x + 0.13
    z_between = (v[:, 0] > xa) & (v[:, 0] < xb) & (v[:, 1] < crotch_y) & (v[:, 1] > 0.06)
    z_shoulder = (v[:, 1] > 1.38) & (v[:, 1] < 1.54) & (np.abs(v[:, 0] - leg_mid_x) > 0.09)
    pants_floor_zone = (np.abs(v[:, 0] - leg_mid_x) < 0.185) & (v[:, 1] < 0.88) & (v[:, 1] > 0.01) & (dv["arm"] > 0.09)
    z_arms_skin = ((dv["arm"] < 0.12)
                   & (dv["arm"] < np.minimum(dv["torso"], np.minimum(dv["legL"], dv["legR"])))
                   & (np.abs(v[:, 0] - leg_mid_x) > 0.195) & (v[:, 1] > 0.62) & (v[:, 1] < 1.15))
    tex_clean = clean_zone_fn(tex.copy(), vt, f, ft, z_legs | z_arm_low | z_between | z_shoulder | pants_floor_zone, z_between | pants_floor_zone, z_arms_skin)

    # Gọt viền gạch sàn quanh rìa bàn chân trước khi cắt ghép
    f, ft = trim_floor_rim(v, vt, f, ft, tex_clean)

    # Chia nhỏ tam giác dài vắt ngang qua khe hẹp trước khi cắt mức phi = 0
    for _ in range(3):
        P = v[f]
        probe = np.concatenate([P.mean(1, keepdims=True), (P + P[:, [1, 2, 0]]) * 0.5], 1)
        hid = (interp_vh(probe.reshape(-1, 3)).reshape(-1, 4) > 0.0).any(1)
        long_e = np.linalg.norm(P - P[:, [1, 2, 0]], axis=2).max(1) > 0.007
        reg = hid & long_e
        if not reg.any():
            break
        v, vt, f, ft = split_edges(v, vt, f, ft, reg)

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
    keep_mc = (oc_at_mc[mc_f] <= VOXEL_M * 0.7).all(1) & (oc_at_mc[mc_f] < 0.0).any(1) & (mc_v[mc_f][:, :, 1].min(1) >= 0.002)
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

    # Nội suy màu điều hoà (3D Laplace) trực tiếp trên đỉnh vách, lọc bỏ các hạt seed lạc màu sáng gạch sàn ở ống quần!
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
            # Ở vùng ống quần & hông (y < 0.90, |x - leg_mid_x| < 0.185): chặn tuyệt đối seed sáng màu sàn/da (> 72)
            if cap_v[ci, 1] < 0.90 and abs(cap_v[ci, 0] - leg_mid_x) < 0.185 and col.max() > 72.0:
                continue
            # Ở vùng cả hai cánh tay / bàn tay dưới nách (|x - leg_mid_x| > 0.195, y < 1.15): chặn seed tối/bóng áo quần lẹm vào da
            if abs(cap_v[ci, 0] - leg_mid_x) > 0.195 and cap_v[ci, 1] < 1.15 and col.max() < 88.0:
                continue
            L_col[ci, :] = 0.0
            L_col[ci, ci] = 1.0
            rhs_col[ci] = col
            has_seed[ci] = True
    if (~has_seed & is_cap_bnd).any() and has_seed.any():
        seeded_idx = np.nonzero(has_seed)[0]
        skin_seed_mask = has_seed & (rhs_col.max(1) >= 88.0) & (np.abs(cap_v[:, 0] - leg_mid_x) > 0.195) & (cap_v[:, 1] < 1.15)
        arm_skin_col = np.median(rhs_col[skin_seed_mask], axis=0) if skin_seed_mask.any() else np.array([80.0, 95.0, 130.0])
        skin_seeded_idx = np.nonzero(skin_seed_mask)[0]
        cloth_leg_mask = has_seed & (rhs_col.max(1) <= 72.0) & (cap_v[:, 1] < 0.90) & (np.abs(cap_v[:, 0] - leg_mid_x) < 0.185)
        leg_cloth_col = np.median(rhs_col[cloth_leg_mask], axis=0) if cloth_leg_mask.any() else np.array([25.0, 25.0, 28.0])
        cloth_leg_idx = np.nonzero(cloth_leg_mask)[0]
        tree_all = cKDTree(cap_v[seeded_idx])
        tree_skin = cKDTree(cap_v[skin_seeded_idx]) if len(skin_seeded_idx) > 0 else None
        tree_leg = cKDTree(cap_v[cloth_leg_idx]) if len(cloth_leg_idx) > 0 else None
        for ci in np.nonzero(~has_seed & is_cap_bnd)[0]:
            is_arm_bare = abs(cap_v[ci, 0] - leg_mid_x) > 0.195 and cap_v[ci, 1] < 1.15
            is_leg_cap = abs(cap_v[ci, 0] - leg_mid_x) < 0.185 and cap_v[ci, 1] < 0.90
            L_col[ci, :] = 0.0
            L_col[ci, ci] = 1.0
            if is_arm_bare and tree_skin is not None:
                ds_k, jk = tree_skin.query(cap_v[ci])
                rhs_col[ci] = rhs_col[skin_seeded_idx[jk]] if ds_k < 0.08 else arm_skin_col
            elif is_arm_bare:
                rhs_col[ci] = arm_skin_col
            elif is_leg_cap and tree_leg is not None:
                _, jl = tree_leg.query(cap_v[ci])
                rhs_col[ci] = rhs_col[cloth_leg_idx[jl]]
            elif is_leg_cap:
                rhs_col[ci] = leg_cloth_col
            else:
                _, j_ = tree_all.query(cap_v[ci])
                rhs_col[ci] = rhs_col[seeded_idx[j_]]
            has_seed[ci] = True
    # Đảm bảo mọi thành phần vách đều có ít nhất 1 seed (tránh spsolve ra [0, 0, 0] đen kịt),
    # và cô lập màu giữa vách quần, tay trần và tay áo (không rò màu qua biên hông / cổ tay áo)!
    d_arm_cap = trees_rb["arm"].query(cap_v)[0]
    d_tor_cap = trees_rb["torso"].query(cap_v)[0]
    d_lL_cap = trees_rb["legL"].query(cap_v)[0]
    d_lR_cap = trees_rb["legR"].query(cap_v)[0]
    d_leg_cap = np.minimum(d_lL_cap, d_lR_cap)
    trouser_cap = (cap_v[:, 1] < 0.88) & (np.abs(cap_v[:, 0] - leg_mid_x) < 0.195) & (d_leg_cap < d_arm_cap + 0.025)
    arm_bare_cap = (cap_v[:, 1] < 1.15) & (np.abs(cap_v[:, 0] - leg_mid_x) > 0.195) & (d_arm_cap < np.minimum(d_tor_cap, d_leg_cap) + 0.02)

    cloth_seeds_all = has_seed & (rhs_col.max(1) <= 72.0) & trouser_cap
    trouser_med = np.median(rhs_col[cloth_seeds_all], axis=0) if cloth_seeds_all.any() else np.array([25.0, 25.0, 28.0])
    skin_seeds_all = has_seed & (rhs_col.max(1) >= 88.0) & arm_bare_cap
    arm_bare_med = np.median(rhs_col[skin_seeds_all], axis=0) if skin_seeds_all.any() else np.array([85.0, 100.0, 135.0])

    for ci in np.nonzero(trouser_cap & (cap_v[:, 1] >= 0.80))[0]:
        if has_seed[ci] and rhs_col[ci].max() <= 72.0:
            continue
        L_col[ci, :] = 0.0
        L_col[ci, ci] = 1.0
        rhs_col[ci] = trouser_med
        has_seed[ci] = True
    for ci in np.nonzero(arm_bare_cap & (cap_v[:, 1] >= 1.11))[0]:
        if has_seed[ci] and rhs_col[ci].max() >= 88.0:
            continue
        L_col[ci, :] = 0.0
        L_col[ci, ci] = 1.0
        rhs_col[ci] = arm_bare_med
        has_seed[ci] = True

    lab_v = np.zeros(len(cap_v), dtype=int)
    lab_f_v = components(cap_f)
    for fi, lv in enumerate(lab_f_v):
        lab_v[cap_f[fi]] = lv
    for lv in np.unique(lab_v):
        comp_v = np.nonzero(lab_v == lv)[0]
        if not has_seed[comp_v].any() and has_seed.any():
            ci = int(comp_v[0])
            L_col[ci, :] = 0.0
            L_col[ci, ci] = 1.0
            if trouser_cap[ci]:
                rhs_col[ci] = trouser_med
            elif arm_bare_cap[ci]:
                rhs_col[ci] = arm_bare_med
            else:
                seeded_idx = np.nonzero(has_seed)[0]
                _, j_ = cKDTree(cap_v[seeded_idx]).query(cap_v[ci])
                rhs_col[ci] = rhs_col[seeded_idx[j_]]
            has_seed[ci] = True
    cap_vert_bgr = np.clip(spsolve(L_col.tocsr(), rhs_col), 0.0, 255.0)
    cap_vert_bgr[trouser_cap] = np.minimum(cap_vert_bgr[trouser_cap], np.minimum(np.maximum(trouser_med * 1.15, 35.0), 48.0))
    cap_vert_bgr[arm_bare_cap] = np.maximum(cap_vert_bgr[arm_bare_cap], arm_bare_med * 0.88)

    # Đóng gói UV phẳng (z, y) tách RIÊNG theo từng vùng giải phẫu (0:torso, 1:armL, 2:armR, 3:legL, 4:legR) + hướng pháp tuyến X
    # để vách tay & vách quần không bao giờ chồng đè lên cùng một ô UV!
    vn_cap = vertex_normals(cap_v, cap_f)
    tri_side = vn_cap[cap_f].mean(1)[:, 0] >= 0.0
    cen_cap = cap_v[cap_f].mean(1)
    d_c_arm = trees_rb["arm"].query(cen_cap)[0]
    d_c_tor = trees_rb["torso"].query(cen_cap)[0]
    d_c_lL = trees_rb["legL"].query(cen_cap)[0]
    d_c_lR = trees_rb["legR"].query(cen_cap)[0]
    part_cap = np.zeros(len(cap_f), dtype=int)
    is_arm_f = (d_c_arm < np.minimum(d_c_tor, np.minimum(d_c_lL, d_c_lR)) + 0.02) & (np.abs(cen_cap[:, 0] - leg_mid_x) > 0.195) & (cen_cap[:, 1] < 1.18)
    is_lL_f = (~is_arm_f) & (d_c_lL < d_c_tor) & (d_c_lL <= d_c_lR) & (cen_cap[:, 1] < 0.88)
    is_lR_f = (~is_arm_f) & (~is_lL_f) & (d_c_lR < d_c_tor) & (cen_cap[:, 1] < 0.88)
    part_cap[is_arm_f & (cen_cap[:, 0] >= leg_mid_x)] = 1
    part_cap[is_arm_f & (cen_cap[:, 0] < leg_mid_x)] = 2
    part_cap[is_lL_f] = 3
    part_cap[is_lR_f] = 4
    lab_cap = components(cap_f)
    patch_ids = lab_cap * 10 + part_cap * 2 + tri_side.astype(int)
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
        grain = cv2.GaussianBlur(rng.normal(0.0, 2.0, patch_img.shape).astype(np.float32), (3, 3), 0.7)
        patch_img[cov] = (cols_p[pf_loc[fid_s[cov]]] * bary_s[cov][..., None]).sum(1) + grain[cov]
        dil = cv2.dilate(cov.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        rim = dil & ~cov
        if rim.any():
            num = cv2.blur(patch_img * cov[..., None], (11, 11))
            den = cv2.blur(cov.astype(np.float32), (11, 11))
            ok_r = rim & (den > 0.01)
            patch_img[ok_r] = num[ok_r] / den[ok_r, None]
        sub_tex = tex_clean[py0:py1, px0:px1]
        sub_tex[dil] = np.clip(patch_img[dil], 0, 255).astype(np.uint8)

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
    keep_cap_tris = np.array([p in set(uniq_patches) for p in patch_ids])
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


def _rot_vec_to_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ma trận xoay 3×3 góc nhỏ nhất đưa vector đơn vị a ➔ b."""
    ua = a / (np.linalg.norm(a) + 1e-12)
    ub = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(ua, ub)
    s = np.linalg.norm(v)
    c = float(np.dot(ua, ub))
    if s < 1e-8:
        return np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def _seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Khoảng cách từ mỗi điểm P tới đoạn thẳng [a, b] và tham số t ∈ [0, 1] dọc đoạn."""
    ab = b - a
    L2 = float(np.dot(ab, ab)) + 1e-12
    t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(P - proj, axis=1), t


def anatomical_rig_and_weights(
    v: np.ndarray,
    f: np.ndarray,
    skel_xform: np.ndarray,
    bone_names: list[str],
    bone_poses_skel: list[np.ndarray],
):
    """Dựng trọng số skin theo hình trụ giải phẫu của CHÍNH bản quét + căn chỉnh Bind Pose FK cho các chuỗi xương tay/chân:
    1. Chỉ dùng 18 xương chính (loại bỏ toàn bộ 30 xương ngón tay/ngón chân nhỏ gây xoắn bàn tay & gấu quần).
    2. Tách tuyệt đối thân áo, hai cánh tay (dưới nách), và hai ống quần (dưới đũng xuống tận mặt sàn) bằng liên thông đồ thị.
    3. Tay áo thun rộng (y = 1.13..1.45 m, |x| > 0.14 m) bám theo xương bắp tay (UpperArm) ➔ vung tay áo đi theo tự nhiên, không gãy bắp tay.
    4. Căn hướng chuỗi xương FK (UpperArm➔Forearm➔Hand, Thigh➔Calf➔Foot) đi đúng qua tâm ống tay/ống chân thật của Huy (liền khớp 0.0 mm).
    Trả (acc_weights, custom_world_poses)."""
    S = skel_xform
    Sinv = np.linalg.inv(S)
    bidx = {nm: i for i, nm in enumerate(bone_names)}
    w_poses = [S @ bp for bp in bone_poses_skel]
    bpos = {nm: w_poses[i][:3, 3].copy() for i, nm in enumerate(bone_names)}

    # ---- 1. Phân tách vùng giải phẫu bằng liên thông đồ thị tam giác (tự dò độ cao dưới tay áo để tách sạch 2 cánh tay!)
    crotch_y = float(min(bpos["Bip01 L Thigh"][1], bpos["Bip01 R Thigh"][1]) - 0.18)       # ~0.71 m (ngay dưới đũng quần)
    leg_mid_x = 0.5 * float(bpos["Bip01 L Thigh"][0] + bpos["Bip01 R Thigh"][0])           # trục giữa xương chậu (x ≈ 0.00 m)

    v_role = np.full(len(v), "trunk", dtype=object)
    armpit_y = 1.16
    best_L, best_R, best_y = [], [], 1.16
    for y_try in np.linspace(1.24, 0.96, 15):
        sub_arm = np.all(v[f][:, :, 1] < y_try, axis=1)
        if not sub_arm.any():
            continue
        sf = f[sub_arm]
        lab = components(sf)
        found_L, found_R = [], []
        for cid in range(int(lab.max()) + 1):
            vc = np.unique(sf[lab == cid])
            pc = v[vc]
            if len(vc) >= 40 and pc[:, 1].min() > 0.50 and np.abs(pc[:, 0].mean() - leg_mid_x) > 0.17:
                if pc[:, 0].mean() > leg_mid_x:
                    found_L.extend(vc)
                else:
                    found_R.extend(vc)
        if len(found_L) >= 80 and not best_L:
            best_L = found_L
        if len(found_R) >= 80 and not best_R:
            best_R = found_R
        if len(found_L) >= 80 and len(found_R) >= 80:
            best_L, best_R, best_y = found_L, found_R, float(y_try)
            break
    if best_L:
        v_role[best_L] = "armL"
    if best_R:
        v_role[best_R] = "armR"
    armpit_y = best_y

    # Hai ống quần dưới khe đũng (cắt đồ thị ở crotch_y - 0.08 ≈ 0.63 m, nằm gọn dưới vòm đũng đã mở 0.70 m!)
    leg_split_y = crotch_y - 0.08
    sub_leg = np.all(v[f][:, :, 1] < leg_split_y, axis=1) & np.all(v_role[f] == "trunk", axis=1)
    if sub_leg.any():
        sfl = f[sub_leg]
        lab_l = components(sfl)
        for cid in range(int(lab_l.max()) + 1):
            vc = np.unique(sfl[lab_l == cid])
            if len(vc) < 20:
                continue
            v_role[vc] = "legL" if v[vc, 0].mean() > leg_mid_x else "legR"
    rem_low = (v[:, 1] < crotch_y) & (v_role == "trunk")
    v_role[rem_low] = np.where(v[rem_low, 0] >= leg_mid_x, "legL", "legR")
    print(f"phân vùng giải phẫu (y_tay={armpit_y:.2f}m): trunk={(v_role=='trunk').sum()}, "
          f"armL={(v_role=='armL').sum()}, armR={(v_role=='armR').sum()}, "
          f"legL={(v_role=='legL').sum()}, legR={(v_role=='legR').sum()}")

    # ---- 2. Đo tâm giải phẫu thật của tay & chân Huy để căn hướng Bind Pose FK hài hoà (pha 0.55 tránh vặn nách áo ở idle!)
    def scan_center_at(mask: np.ndarray, y_target: float, band: float = 0.035, fallback: np.ndarray | None = None) -> np.ndarray:
        m = mask & (np.abs(v[:, 1] - y_target) < band)
        if m.sum() >= 12:
            return np.array([np.median(v[m, 0]), y_target, np.median(v[m, 2])])
        return fallback.copy() if fallback is not None else np.zeros(3)

    retargeted_w = [M.copy() for M in w_poses]
    joint_huy: dict[str, np.ndarray] = dict(bpos)

    for side, role in (("L", "armL"), ("R", "armR")):
        bu = f"Bip01 {side} UpperArm"
        bf = f"Bip01 {side} Forearm"
        bh = f"Bip01 {side} Hand"
        p_sh = bpos[bu]
        p_el_rb = bpos[bf]
        p_wr_rb = bpos[bh]
        side_mask = (v_role == role) | ((v_role == "trunk") & (v[:, 1] >= armpit_y - 0.03)
                                        & ((v[:, 0] > leg_mid_x + 0.17) if side == "L" else (v[:, 0] < leg_mid_x - 0.17)))
        c_el = 0.65 * p_el_rb + 0.35 * scan_center_at(side_mask, p_el_rb[1], 0.035, p_el_rb)
        c_wr = 0.65 * p_wr_rb + 0.35 * scan_center_at(v_role == role, p_wr_rb[1], 0.035, p_wr_rb)

        R_u = _rot_vec_to_vec(p_el_rb - p_sh, c_el - p_sh)
        p_el_new = p_sh + R_u @ (p_el_rb - p_sh)
        retargeted_w[bidx[bu]][:3, :3] = R_u @ w_poses[bidx[bu]][:3, :3]
        retargeted_w[bidx[bu]][:3, 3] = p_sh

        v_fore_rb = R_u @ (p_wr_rb - p_el_rb)
        R_f = _rot_vec_to_vec(v_fore_rb, c_wr - p_el_new)
        p_wr_new = p_el_new + R_f @ v_fore_rb
        retargeted_w[bidx[bf]][:3, :3] = R_f @ R_u @ w_poses[bidx[bf]][:3, :3]
        retargeted_w[bidx[bf]][:3, 3] = p_el_new

        retargeted_w[bidx[bh]][:3, :3] = R_f @ R_u @ w_poses[bidx[bh]][:3, :3]
        retargeted_w[bidx[bh]][:3, 3] = p_wr_new

        joint_huy[bu], joint_huy[bf], joint_huy[bh] = p_sh, p_el_new, p_wr_new
        print(f"FK tay {side}: khuỷu RB {p_el_rb.round(3)} ➔ Huy {p_el_new.round(3)}, cổ tay RB {p_wr_rb.round(3)} ➔ Huy {p_wr_new.round(3)}")

    # Căn FK hai chân: giữ nguyên khớp háng p_Thigh (liền 100% với Pelvis), xoay nhẹ Thigh/Calf (hệ số 0.75 theo Z để khử thế
    # chân phải chùng gối của idle_0 mà không bẻ ngang ống quần rộng!)
    for side, role in (("L", "legL"), ("R", "legR")):
        bt = f"Bip01 {side} Thigh"
        bc = f"Bip01 {side} Calf"
        bft = f"Bip01 {side} Foot"
        p_hp = bpos[bt]
        p_kn_rb = bpos[bc]
        p_an_rb = bpos[bft]
        c_kn = scan_center_at(v_role == role, p_kn_rb[1], 0.04, p_kn_rb)
        c_an = scan_center_at(v_role == role, p_an_rb[1] + 0.04, 0.04, p_an_rb)
        c_an[1] = p_an_rb[1]
        # Giữ độ mở ngang X vừa phải (pha 50% với RB để háng không dạng quá rộng), khớp chính xác mặt phẳng trước-sau Z!
        c_kn[0] = 0.5 * p_kn_rb[0] + 0.5 * c_kn[0]
        c_an[0] = 0.5 * p_an_rb[0] + 0.5 * c_an[0]

        R_t = _rot_vec_to_vec(p_kn_rb - p_hp, c_kn - p_hp)
        p_kn_new = p_hp + R_t @ (p_kn_rb - p_hp)
        retargeted_w[bidx[bt]][:3, :3] = R_t @ w_poses[bidx[bt]][:3, :3]
        retargeted_w[bidx[bt]][:3, 3] = p_hp

        v_calf_rb = R_t @ (p_an_rb - p_kn_rb)
        R_c = _rot_vec_to_vec(v_calf_rb, c_an - p_kn_new)
        p_an_new = p_kn_new + R_c @ v_calf_rb
        retargeted_w[bidx[bc]][:3, :3] = R_c @ R_t @ w_poses[bidx[bc]][:3, :3]
        retargeted_w[bidx[bc]][:3, 3] = p_kn_new

        retargeted_w[bidx[bft]][:3, :3] = R_c @ R_t @ w_poses[bidx[bft]][:3, :3]
        retargeted_w[bidx[bft]][:3, 3] = p_an_new

        joint_huy[bt], joint_huy[bc], joint_huy[bft] = p_hp, p_kn_new, p_an_new
        print(f"FK chân {side}: gối RB {p_kn_rb.round(3)} ➔ Huy {p_kn_new.round(3)}, cổ chân RB {p_an_rb.round(3)} ➔ Huy {p_an_new.round(3)}")

    retargeted_skel = [Sinv @ M for M in retargeted_w]

    # ---- 3. Tính trọng số skin sạch theo phân vùng giải phẫu + tay áo đi theo UpperArm!
    nb = len(bone_names)
    acc = np.zeros((len(v), nb), dtype=np.float64)

    # 3a. Hai cánh tay trần (armL, armR): nội suy dọc đoạn UpperArm ➔ Forearm ➔ Hand (0% xương ngón tay, 0% xương thân/chân!)
    for side, role in (("L", "armL"), ("R", "armR")):
        sel = np.nonzero(v_role == role)[0]
        if len(sel) == 0:
            continue
        pts = v[sel]
        p_el = joint_huy[f"Bip01 {side} Forearm"]
        p_wr = joint_huy[f"Bip01 {side} Hand"]
        y = pts[:, 1]
        w_hand = 1.0 - _smoothstep(p_wr[1] - 0.035, p_wr[1] + 0.045, y)
        w_up = _smoothstep(p_el[1] - 0.065, p_el[1] + 0.055, y) * (1.0 - w_hand)
        w_fore = np.maximum(0.0, 1.0 - w_hand - w_up)
        acc[sel, bidx[f"Bip01 {side} UpperArm"]] = w_up
        acc[sel, bidx[f"Bip01 {side} Forearm"]] = w_fore
        acc[sel, bidx[f"Bip01 {side} Hand"]] = w_hand

    # 3b. Hai ống quần + bàn chân (legL, legR): phân bố mượt theo độ cao khớp gối & cổ chân (cả ống quần rộng đi đều, không gấp khúc!)
    for side, role in (("L", "legL"), ("R", "legR")):
        sel = np.nonzero(v_role == role)[0]
        if len(sel) == 0:
            continue
        pts = v[sel]
        y = pts[:, 1]
        y_kn = joint_huy[f"Bip01 {side} Calf"][1]
        y_an = joint_huy[f"Bip01 {side} Foot"][1]
        w_foot = 1.0 - _smoothstep(y_an - 0.03, y_an + 0.06, y)
        w_thigh = _smoothstep(y_kn - 0.09, y_kn + 0.09, y) * (1.0 - w_foot)
        w_calf = np.maximum(0.0, 1.0 - w_foot - w_thigh)
        # Vùng gần đũng (y > crotch_y - 0.08): giữ trục giữa bám Pelvis để không lồi đũng khi 2 chân bước ngược chiều
        lat_leg = _smoothstep(0.025, 0.070, np.abs(pts[:, 0] - leg_mid_x))
        w_pel = _smoothstep(crotch_y - 0.08, crotch_y + 0.04, y) * (0.65 - 0.35 * lat_leg)
        scale_rem = 1.0 - w_pel
        acc[sel, bidx[f"Bip01 {side} Foot"]] = w_foot * scale_rem
        acc[sel, bidx[f"Bip01 {side} Calf"]] = w_calf * scale_rem
        acc[sel, bidx[f"Bip01 {side} Thigh"]] = w_thigh * scale_rem
        acc[sel, bidx["Bip01 Pelvis"]] = w_pel

    # 3c. Thân áo + hông quần + TAY ÁO THUN (trunk):
    # - Dọc trục giữa: Pelvis (hông) ➔ Spine ➔ Spine1 ➔ Spine2 ➔ Neck.
    # - Vùng hông quần dưới thắt lưng (crotch_y .. 0.94 m): pha mượt giữa Pelvis và Thigh trái/phải ở hai bên hông (giữ tâm đũng theo Pelvis).
    # - QUAN TRỌNG: Chỉ vùng tay áo ngoài sườn ngực mới bám Clavicle/UpperArm để không kéo rách sườn áo khi vung tay!
    sel_t = np.nonzero(v_role == "trunk")[0]
    if len(sel_t) > 0:
        pts = v[sel_t]
        x, y = pts[:, 0], pts[:, 1]
        y_pel = bpos["Bip01 Pelvis"][1]     # ~0.90
        y_sp0 = bpos["Bip01 Spine"][1]      # ~1.02
        y_sp1 = bpos["Bip01 Spine1"][1]     # ~1.17
        y_sp2 = bpos["Bip01 Spine2"][1]     # ~1.32
        y_nck = bpos["Bip01 Neck"][1]       # ~1.52

        # Phân bố dọc cột sống bằng hàm Gaussian mềm quanh từng đốt sống
        spine_bones = [
            ("Bip01 Pelvis", y_pel - 0.04, 0.11),
            ("Bip01 Spine", y_sp0, 0.10),
            ("Bip01 Spine1", y_sp1, 0.10),
            ("Bip01 Spine2", y_sp2, 0.12),
            ("Bip01 Neck", y_nck, 0.08),
        ]
        sw = np.zeros((len(sel_t), len(spine_bones)), dtype=np.float64)
        for k, (_, yc, sig) in enumerate(spine_bones):
            sw[:, k] = np.exp(-0.5 * ((y - yc) / sig) ** 2)
        sw[y < y_pel - 0.04, 0] = 1.0
        sw /= sw.sum(1, keepdims=True) + 1e-12
        for k, (bnm, _, _) in enumerate(spine_bones):
            acc[sel_t, bidx[bnm]] = sw[:, k]

        # Pha đùi trái/phải ở phần hông quần trên đũng (giảm gần tâm giữa x=leg_mid_x để không kéo phồng bụng dưới/háng lúc bước!)
        lat_hip = _smoothstep(0.030, 0.085, np.abs(x - leg_mid_x))
        hip_band = (1.0 - _smoothstep(0.84, 0.96, y)) * _smoothstep(crotch_y - 0.03, crotch_y + 0.04, y) * 0.50 * lat_hip
        l_frac = _smoothstep(-0.04, 0.04, x - leg_mid_x)
        acc[sel_t] *= (1.0 - hip_band)[:, None]
        acc[sel_t, bidx["Bip01 L Thigh"]] += hip_band * l_frac
        acc[sel_t, bidx["Bip01 R Thigh"]] += hip_band * (1.0 - l_frac)

        # Pha TAY ÁO NGẮN & BẮP TAY TRÊN: giữ x_inner = 0.160 dưới vai để toàn bộ bắp tay (|x| >= 0.182) xoay đồng khối theo UpperArm, không bị bóp dẹt!
        sleeve_top = 1.0 - _smoothstep(1.45, 1.52, y)
        sleeve_bot = _smoothstep(armpit_y - 0.08, armpit_y + 0.02, y)
        sleeve_h = sleeve_bot * sleeve_top
        x_inner = np.where(y < 1.24, 0.160, 0.160 - 0.025 * _smoothstep(1.24, 1.38, y))
        x_span = np.where(y < 1.24, 0.022, 0.065)
        dist_out_L = (x - (leg_mid_x + x_inner)) / x_span
        dist_out_R = ((leg_mid_x - x_inner) - x) / x_span
        for side, u_out in (("L", dist_out_L), ("R", dist_out_R)):
            w_slv = _smoothstep(0.0, 1.0, u_out) * sleeve_h
            if not (w_slv > 0).any():
                continue
            p_el = joint_huy[f"Bip01 {side} Forearm"]
            p_wr = joint_huy[f"Bip01 {side} Hand"]
            # CÙNG công thức phân bố dọc cánh tay như mục 3a ➔ tại y = armpit_y (1.06 m) hai bên cho trọng số GIỐNG HỆT NHAU!
            w_hand_s = 1.0 - _smoothstep(p_wr[1] - 0.035, p_wr[1] + 0.045, y)
            w_up_s = _smoothstep(p_el[1] - 0.065, p_el[1] + 0.055, y) * (1.0 - w_hand_s)
            w_fore_s = np.maximum(0.0, 1.0 - w_hand_s - w_up_s)
            # Đệm xương đòn (Clavicle) ở vùng đầu vai trong (y > 1.32 m)
            w_clav = _smoothstep(1.30, 1.40, y) * (1.0 - _smoothstep(0.6, 1.4, u_out)) * w_slv * 0.35
            w_arm_rem = np.maximum(0.0, w_slv - w_clav)
            acc[sel_t] *= (1.0 - w_slv)[:, None]
            acc[sel_t, bidx[f"Bip01 {side} Clavicle"]] += w_clav
            acc[sel_t, bidx[f"Bip01 {side} UpperArm"]] += w_arm_rem * w_up_s
            acc[sel_t, bidx[f"Bip01 {side} Forearm"]] += w_arm_rem * w_fore_s
            acc[sel_t, bidx[f"Bip01 {side} Hand"]] += w_arm_rem * w_hand_s

    # ---- 4. Khuếch tán mượt Laplacian trên đồ thị lưới (chỉ khuếch tán nội bộ hoặc qua vai/háng đã nối liền ➔ vải uốn tự nhiên!)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)[:, None]
    for _ in range(8):
        acc = 0.55 * acc + 0.45 * ((A @ acc) / deg)

    acc /= acc.sum(1, keepdims=True) + 1e-12
    return acc, retargeted_skel
