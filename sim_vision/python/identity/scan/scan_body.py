"""Thân quét điện thoại (Object Capture, tượng đứng yên) ➔ thân có skin theo bộ xương Rocketbox của một NPC (Godot).

1. Hướng: y lên (Object Capture theo trọng lực; kiểm bằng trục dài nhất), mặt nhìn +Z (68 landmark trên ảnh render vùng
   đầu ➔ hướng mũi), chân chạm sàn, tỉ lệ sao cho giữa hai mắt = giữa hai xương mắt Rocketbox (+ EYE_FRONT_M mặt da mí).
2. Căn khớp ICP đầu quét 3D (npc_heads_scan) trực tiếp lên đầu/cổ thân quét trước khi cắt ➔ giữ đúng tỉ lệ đầu thật và
   tính hệ số khớp màu da cổ + mặt phẳng cắt cổ nghiêng giải phẫu (dưới cằm, trên cổ áo).
3. Khắc màng tay–thân & giữa hai chân bằng giao khối SDF(M_OC) ∩ Visual Hull (reconstruct_gaps.py): đóng kín vách sườn áo
   và mặt trong cánh tay / ống quần, không làm lẹm hay thủng thân áo.
4. Trọng số skin tách theo thành phần giải phẫu độc lập (tay không kéo thân áo) + đồng bộ trọng số xương cổ–đầu tại biên.

    python -m identity.scan.scan_body <scan_obj_dir> <rb_pose.json> <npc> [--cut 0.14] [--carve <scan_dir>/carve.npz]
Ra: sim_vision/godot/assets/textures/npc_bodies_scan/<npc>.{json,png} (.gitignore), <scan_obj_dir>/../body_check.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from identity.make_npc_heads_tu import read_obj
from identity.models import PROJECT_ROOT
from identity.scan.reconstruct_gaps import (
    anatomical_rig_and_weights,
    clip_mesh_by_scalar,
    reconstruct_carved_body,
    smooth_seam_normals,
)
from identity.scan.scan_to_tu import rot_y, scan_landmarks, similarity, vertex_normals, view

OUT = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_bodies_scan"
HEADS_SCAN = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_heads_scan"
K_NN = 8
EYE_FRONT_M = 0.014   # mặt da mí mắt nằm trước tâm nhãn cầu Rocketbox (khớp NpcFace.FACE3D_EYE_FRONT_M)


def xf12(a) -> np.ndarray:
    """12 số (basis cột x, y, z + origin, như export_rb_pose._xf) ➔ ma trận 4×4."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a[0:3], a[3:6], a[6:9], a[9:12]
    return m


def to12(m: np.ndarray) -> list[float]:
    return [*m[:3, 0], *m[:3, 1], *m[:3, 2], *m[:3, 3]]


def part_of(name: str) -> str:
    if any(k in name for k in ("UpperArm", "Forearm", "Hand", "Finger")):
        return "arm"
    if any(k in name for k in ("Thigh", "Calf", "Foot", "Toe")):
        return "legL" if " L " in name else "legR"
    return "torso"


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def clean_zone_texture(tex, vt, f, ft, zone, floor_zone=None, arm_skin_zone=None):
    """Mặt trong thật của khe (trong ống quần, dưới nách) bị Object Capture tô màu NỀN (trắng / xám nhạt) ➔ texel của
    tam giác trong vùng khe mà nhạt, ít màu, không phải da ➔ tô lại bằng màu vải quanh đó (chuẩn hoá tích chập nhiều cỡ)."""
    from identity.scan.scan_to_tu import rasterize
    H, W = tex.shape[:2]
    uvxy = np.c_[vt[:, 0] * W, (1 - vt[:, 1]) * H]
    fid, _ = rasterize(uvxy, None, ft, W)
    covered = fid >= 0
    z_tris = zone[f].any(1)
    zf = np.zeros(len(f) + 1, bool)
    zf[:-1] = z_tris
    inz = covered & zf[fid]
    if z_tris.any():
        z_uvs = uvxy[np.unique(ft[z_tris])]
        zx = np.clip(np.round(z_uvs[:, 0]).astype(int), 0, W - 1)
        zy = np.clip(np.round(z_uvs[:, 1]).astype(int), 0, H - 1)
        for dx_ in (-1, 0, 1):
            for dy_ in (-1, 0, 1):
                inz[np.clip(zy + dy_, 0, H - 1), np.clip(zx + dx_, 0, W - 1)] = True
    hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    skin = (h <= 25) & (sat >= 38) & (val >= 75)
    bad = inz & (sat < 45) & (val > 95) & ~skin
    if floor_zone is not None:                                          # giữa hai đùi/ống quần: không thể có da ➔ cam/be/sáng = gạch sàn
        f_tris = floor_zone[f].any(1)
        ff = np.zeros(len(f) + 1, bool)
        ff[:-1] = f_tris
        in_fl = covered & ff[fid]
        if f_tris.any():
            f_uvs = uvxy[np.unique(ft[f_tris])]
            fx_ = np.clip(np.round(f_uvs[:, 0]).astype(int), 0, W - 1)
            fy_ = np.clip(np.round(f_uvs[:, 1]).astype(int), 0, H - 1)
            for dx_ in (-1, 0, 1):
                for dy_ in (-1, 0, 1):
                    in_fl[np.clip(fy_ + dy_, 0, H - 1), np.clip(fx_ + dx_, 0, W - 1)] = True
        bad |= in_fl & (((h < 25) & (val > 68)) | ((sat < 60) & (val > 78)))
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (covered | inz)
    bad_arm = np.zeros((H, W), bool)
    if arm_skin_zone is not None:
        a_tris = arm_skin_zone[f].any(1)
        af = np.zeros(len(f) + 1, bool)
        af[:-1] = a_tris
        in_af = covered & af[fid]
        if a_tris.any():
            # Đảm bảo cả texel ở rìa/đỉnh tam giác mảnh (nằm giữa tâm pixel) cũng được quét sạch
            a_uvs = uvxy[np.unique(ft[a_tris])]
            ax_ = np.clip(np.round(a_uvs[:, 0]).astype(int), 0, W - 1)
            ay_ = np.clip(np.round(a_uvs[:, 1]).astype(int), 0, H - 1)
            for dx_ in (-1, 0, 1):
                for dy_ in (-1, 0, 1):
                    in_af[np.clip(ay_ + dy_, 0, H - 1), np.clip(ax_ + dx_, 0, W - 1)] = True
        bad_arm = in_af & ((val < 88) | ((sat < 42) & ~skin))
        af_gutter = cv2.dilate(in_af.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        bad_arm = cv2.dilate(bad_arm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (in_af | (~covered & af_gutter))
    good = covered & ~bad & ~bad_arm
    good_cloth = good & ~skin
    out = tex.astype(np.float32)
    acc = np.zeros_like(out)
    filled = np.zeros((H, W), bool)
    cloth_src = good_cloth if good_cloth.any() else good
    for k in (9, 25, 65, 161, 401):
        num = cv2.blur(out * cloth_src[..., None], (k, k))
        den = cv2.blur(cloth_src.astype(np.float32), (k, k))
        ok = bad & ~filled & (den > 0.05)
        acc[ok] = num[ok] / den[ok, None]
        filled |= ok
    rem_cloth = bad & ~filled
    if rem_cloth.any() and cloth_src.any():
        in_cloth = cloth_src & zf[fid]
        acc[rem_cloth] = np.median(out[in_cloth if in_cloth.any() else cloth_src], axis=0)
        filled |= rem_cloth
    out[filled] = acc[filled]
    if bad_arm.any():
        good_skin = good & skin
        acc_a = np.zeros_like(out)
        filled_a = np.zeros((H, W), bool)
        for k in (9, 25, 65, 161, 401):
            num = cv2.blur(out * good_skin[..., None], (k, k))
            den = cv2.blur(good_skin.astype(np.float32), (k, k))
            ok = bad_arm & ~filled_a & (den > 0.05)
            acc_a[ok] = num[ok] / den[ok, None]
            filled_a |= ok
        rem_arm = bad_arm & ~filled_a
        if rem_arm.any() and good_skin.any():
            af_skin = good_skin & af[fid]
            med_col = np.median(out[af_skin if af_skin.any() else good_skin], axis=0)
            acc_a[rem_arm] = med_col
            filled_a |= rem_arm
        out[filled_a] = acc_a[filled_a]
        print(f"texture cẳng tay: tô lại {filled_a.sum()} texel lem tối bằng màu da")
    print(f"texture khe: tô lại {filled.sum()} texel nhạt màu nền ({filled.sum() / max(inz.sum(), 1):.0%} vùng khe)")
    return np.clip(out, 0, 255).astype(np.uint8)


def _sample_skin_srgb(v: np.ndarray, vt: np.ndarray, f: np.ndarray, ft: np.ndarray, tex: np.ndarray,
                      y_lo: np.ndarray, y_hi: np.ndarray, uv_flipped: bool = False, z_min: float = -0.02) -> np.ndarray | None:
    """Lấy trung vị RGB (0..255) của da vùng cổ (trước + hai bên) để khớp sáng giữa đầu 3D và cổ thân quét."""
    cen = v[f].mean(1)
    ym_lo = y_lo[f].mean(1)
    ym_hi = y_hi[f].mean(1)
    sel = (cen[:, 1] >= ym_lo) & (cen[:, 1] <= ym_hi) & (cen[:, 2] > z_min)
    if not sel.any():
        return None
    H, W = tex.shape[:2]
    uv_c = vt[ft[sel]].mean(1)
    px = np.clip((uv_c[:, 0] * (W - 1)).astype(int), 0, W - 1)
    py = np.clip(((uv_c[:, 1] if uv_flipped else (1.0 - uv_c[:, 1])) * (H - 1)).astype(int), 0, H - 1)
    bgr = tex[py, px]
    hsv = cv2.cvtColor(bgr[None, :, :], cv2.COLOR_BGR2HSV)[0]
    ok = (hsv[:, 2] > 75) & (hsv[:, 1] > 35) & (hsv[:, 0] < 25)
    pts = bgr[ok] if ok.sum() >= 20 else bgr
    return np.median(pts, axis=0)[::-1]  # BGR -> RGB


def _register_head_scan(npc: str, v_body: np.ndarray, vt_b: np.ndarray, f_b: np.ndarray, ft_b: np.ndarray,
                        tex_b: np.ndarray, p3_body: np.ndarray, y_cut_0: float, y_cut_slope: float, neck_z0: float):
    """Căn khớp ICP đầu quét (npc_heads_scan/<npc>.json) vào đầu/cổ thân quét trước khi cắt đầu.
    Trả dict metadata cho Godot hoặc None nếu chưa có đầu quét."""
    hj_path = HEADS_SCAN / f"{npc}.json"
    ht_path = HEADS_SCAN / f"{npc}.png"
    if not (hj_path.exists() and ht_path.exists()):
        return None
    hj = json.loads(hj_path.read_text(encoding="utf-8"))
    hv = np.asarray(hj["vertices"], dtype=np.float64).reshape(-1, 3)
    huv = np.asarray(hj["uvs"], dtype=np.float64).reshape(-1, 2)
    hf = np.asarray(hj["indices"], dtype=int).reshape(-1, 3)[:, [0, 2, 1]]
    hnw = np.asarray(hj.get("neck_w", [0.0] * len(hv)), dtype=np.float64)
    htex = cv2.imread(str(ht_path))

    eye_l_b, eye_r_b = p3_body[36:42].mean(0), p3_body[42:48].mean(0)
    s0 = float(np.linalg.norm(eye_l_b - eye_r_b))
    mid0 = (eye_l_b + eye_r_b) * 0.5
    hv_init = hv * s0 + mid0

    face_sel = (hnw == 0.0) & (hv_init[:, 1] < mid0[1] + 0.05) & (hv_init[:, 1] > mid0[1] - 0.14)
    src_pts = hv[face_sel]
    cur_pts = hv_init[face_sel].copy()
    vb_top = v_body[v_body[:, 1] > y_cut_0 - 0.02]
    tree_b = cKDTree(vb_top)
    s_icp, R_icp, t_icp = s0, np.eye(3), mid0
    d_last = np.zeros(len(src_pts))
    ok_last = np.ones(len(src_pts), dtype=bool)
    for _ in range(30):
        d_last, j = tree_b.query(cur_pts)
        ok_last = d_last < np.percentile(d_last, 75)
        s_icp, R_icp, t_icp = similarity(src_pts[ok_last], vb_top[j[ok_last]])
        cur_pts = (s_icp * (R_icp @ src_pts.T)).T + t_icp

    # Giữ đầu đứng thẳng tự nhiên quanh tâm cổ, và dời tâm cổ đầu khớp gần tâm cổ thân để không nhô cằm thành cổ rùa
    hv_raw_icp = (s_icp * (R_icp @ hv.T)).T + t_icp
    hn_slice = hv_raw_icp[np.abs(hv_raw_icp[:, 1] - y_cut_0) < 0.022]
    neck_piv_world = hn_slice.mean(0) if len(hn_slice) >= 12 else (s_icp * (R_icp @ np.array([0.0, -1.8, -0.5])) + t_icp)
    neck_piv_local = (R_icp.T @ (neck_piv_world - t_icp)) / max(s_icp, 1e-6)
    fwd_h = R_icp @ np.array([0.0, 0.0, 1.0])
    yaw_h = float(np.clip(np.arctan2(fwd_h[0], fwd_h[2]) * 0.25, -0.04, 0.04))
    pitch_h = float(np.clip(np.arcsin(np.clip(-fwd_h[1], -1.0, 1.0)) * 0.15, -0.03, 0.03))
    cy_, sy_ = np.cos(yaw_h), np.sin(yaw_h)
    cp_, sp_ = np.cos(pitch_h), np.sin(pitch_h)
    R_upright = np.array([[cy_, 0.0, sy_], [0.0, 1.0, 0.0], [-sy_, 0.0, cy_]]) @ np.array([[1.0, 0.0, 0.0], [0.0, cp_, -sp_], [0.0, sp_, cp_]])
    t_upright = neck_piv_world - s_icp * (R_upright @ neck_piv_local)

    hv_up = (s_icp * (R_upright @ hv.T)).T + t_upright
    hn_up = hv_up[np.abs(hv_up[:, 1] - y_cut_0) < 0.022]
    if len(hn_up) >= 12:
        h_zmid = 0.5 * (float(np.percentile(hn_up[:, 2], 5)) + float(np.percentile(hn_up[:, 2], 95)))
        t_upright[2] += float(np.clip(neck_z0 - h_zmid, -0.022, 0.012))

    M_head = np.eye(4)
    M_head[:3, :3] = R_upright * s_icp
    M_head[:3, 3] = t_upright

    # Khớp sáng tuyến tính da vùng cổ giữa đầu 3D và cổ thân quét
    hv_w = (s_icp * (R_upright @ hv.T)).T + t_upright
    yc_b = y_cut_0 + y_cut_slope * (v_body[:, 2] - neck_z0)
    yc_h = y_cut_0 + y_cut_slope * (hv_w[:, 2] - neck_z0)
    rgb_b = _sample_skin_srgb(v_body, vt_b, f_b, ft_b, tex_b, yc_b - 0.025, yc_b, uv_flipped=False, z_min=neck_z0 - 0.02)
    rgb_h = _sample_skin_srgb(hv_w, huv, hf, hf, htex, yc_h - 0.012, yc_h + 0.015, uv_flipped=True, z_min=neck_z0 - 0.02)
    ratio = [1.0, 1.0, 1.0]
    if rgb_b is not None and rgb_h is not None:
        lin_b = (np.clip(rgb_b, 1.0, 255.0) / 255.0) ** 2.2
        lin_h = (np.clip(rgb_h, 1.0, 255.0) / 255.0) ** 2.2
        ratio = np.clip(lin_b / np.maximum(lin_h, 1e-3), 0.80, 1.12).round(4).tolist()

    print(f"ICP đầu➔thân: scale {s_icp * 1000:.2f} mm (gốc {s0 * 1000:.2f} mm), sai số trung vị "
          f"{np.median(d_last[ok_last]) * 1000:.2f} mm, tỉ lệ màu da cổ {ratio}")
    return {"head_xf": np.round(to12(M_head), 6).tolist(), "neck_color_ratio": ratio}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("rb", type=Path)
    ap.add_argument("npc")
    ap.add_argument("--cut", type=float, default=0.14, help="độ sâu cắt cổ dự phòng dưới mắt (m) khi không dùng mốc cằm")
    ap.add_argument("--carve", type=Path, help="carve.npz (carve_body): khắc màng + đóng vách Visual Hull")
    a = ap.parse_args()

    v_raw, vt, f, ft = read_obj(a.scan / "mesh.obj")
    v = v_raw.copy()
    tex = cv2.imread(str(a.scan / "tex.png"))
    rb = json.loads(a.rb.read_text())
    rv = np.array(rb["verts"])
    rs = np.array(rb["surface"])
    rbones = np.array(rb["bones"])
    rw = np.array(rb["weights"])
    eyes_rb = np.array(rb["eyes"])

    # ---- 1. hướng + tỉ lệ (căn mặt da mí vào eyes_rb + EYE_FRONT_M để trục cổ trùng xương cổ Rocketbox)
    c = v - v.mean(0)
    _, evec = np.linalg.eigh(np.cov(c.T))
    up = evec[:, -1] * np.sign(evec[1, -1])
    print(f"trục dài nhất: {up.round(3)} (lệch y {np.degrees(np.arccos(abs(up[1]))):.1f}°)")
    # Object Capture đã căn sẵn trục +Y theo trọng lực IMU; chỉ xoay PCA nếu lưới gốc bị nghiêng rõ (> 5°), tránh lệch giả do mũi giày/bàn tay
    if abs(up[1]) < 0.996:
        axis = np.cross(up, [0, 1, 0])
        ang = np.arccos(np.clip(up[1], -1, 1))
        nax = np.linalg.norm(axis)
        if nax > 1e-8:
            axis /= nax
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            Rup = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            v = v @ Rup.T
    y0, y1 = np.percentile(v[:, 1], 0.1), v[:, 1].max()
    lm_cache = a.scan.parent / f"landmarks_{len(v)}.npy"
    if lm_cache.exists():
        p3 = np.load(lm_cache)
    else:
        head = v[:, 1] > y1 - 0.16 * (y1 - y0)
        hf = np.all(head[f], axis=1)
        remap = -np.ones(len(v), int)
        remap[np.nonzero(head)[0]] = np.arange(head.sum())
        p3 = scan_landmarks(v[head], remap[f[hf]], vt, ft[hf], tex, a.scan.parent)
        np.save(lm_cache, p3)
    eye_l, eye_r = p3[36:42].mean(0), p3[42:48].mean(0)
    e_mid = (eye_l + eye_r) / 2
    side = eye_r - eye_l
    side[1] = 0
    fwd = np.cross(side, [0, 1, 0])
    fwd /= np.linalg.norm(fwd)
    if np.dot(p3[30] - e_mid, fwd) < 0:
        fwd = -fwd
    yaw = np.arctan2(fwd[0], fwd[2])
    Ry = rot_y(-np.degrees(yaw))
    v = v @ Ry.T
    p3 = p3 @ Ry.T
    e_mid = Ry @ e_mid
    s = (eyes_rb[1] - 0.0) / (e_mid[1] - y0)
    # Căn X và Z theo trục cột thân (ngực–eo–cổ) vào trung điểm Pelvis–Neck Rocketbox để ngực, vai, cổ cân xứng quanh trục xương sống
    chin_x0 = float(p3[8, 0])
    tor_col = (v[:, 1] > y0 + 0.65 * (y1 - y0)) & (v[:, 1] < y0 + 0.88 * (y1 - y0)) & (np.abs(v[:, 0] - chin_x0) < 0.14)
    if tor_col.any():
        cx_body = float(0.5 * (np.percentile(v[tor_col, 0], 5) + np.percentile(v[tor_col, 0], 95)))
        cz_body = float(0.5 * (np.percentile(v[tor_col, 2], 5) + np.percentile(v[tor_col, 2], 95)))
    else:
        cx_body, cz_body = float(e_mid[0]), float(e_mid[2])
    pel_bi = rb["bone_names"].index("Bip01 Pelvis") if "Bip01 Pelvis" in rb["bone_names"] else 0
    nck_bi = rb["bone_names"].index("Bip01 Neck") if "Bip01 Neck" in rb["bone_names"] else pel_bi
    pel_w = (xf12(rb["skel_xform"]) @ xf12(rb["bone_pose"][pel_bi]))[:3, 3]
    nck_w = (xf12(rb["skel_xform"]) @ xf12(rb["bone_pose"][nck_bi]))[:3, 3]
    target_anchor = np.array([0.5 * (pel_w[0] + nck_w[0]), 0.0, 0.5 * (pel_w[2] + nck_w[2])])
    v = (v - [cx_body, y0, cz_body]) * s + target_anchor
    p3 = (p3 - [cx_body, y0, cz_body]) * s + target_anchor
    print(f"tỉ lệ {s:.3f}, cao {v[:, 1].max():.2f} m (Rocketbox {rv[:, 1].max():.2f} m), mắt ➔ {eyes_rb.round(3)}")

    # ---- 2. căn khớp ICP đầu 3D + cắt cổ ở chân cổ (ngay trên cổ áo) để dáng cổ thẳng tự nhiên từ HeadScan
    chin_y = float(p3[8, 1]) if not np.isnan(p3[8, 1]) else float(eyes_rb[1] - a.cut + 0.02)
    y_cut_0 = chin_y - 0.044       # hạ đường cắt xuống sát chân cổ trên cổ áo ~1.5–2 cm
    y_cut_slope = -0.14            # nghiêng vừa phải theo cổ áo, không nhô gáy quá cao gây khấc sau
    neck_band = ((v[:, 1] > y_cut_0 - 0.015) & (v[:, 1] < y_cut_0 + 0.015)
                 & (np.abs(v[:, 0] - float(p3[8, 0])) < 0.075))
    neck_cx = float(0.5 * (np.percentile(v[neck_band, 0], 5) + np.percentile(v[neck_band, 0], 95))) if len(v[neck_band]) >= 12 else float(eyes_rb[0])
    neck_z0 = float(0.5 * (np.percentile(v[neck_band, 2], 5) + np.percentile(v[neck_band, 2], 95))) if len(v[neck_band]) >= 12 else float(nck_w[2])

    head_meta = _register_head_scan(a.npc, v, vt, f, ft, tex, p3, y_cut_0, y_cut_slope, neck_z0)

    # ---- 2b. khắc màng & đóng kín vách Visual Hull (nếu có carve.npz) TRƯỚC khi cắt cổ để v_raw khớp 1-1 với v!
    seam_verts = np.array([], dtype=int)
    if a.carve is not None:
        v, vt, f, ft, tex, seam_verts = reconstruct_carved_body(
            v, vt, f, ft, tex, v_raw, a.carve, rv, rs, rbones, rw, rb["bone_names"], clean_zone_texture
        )

    # Cắt phẳng nghiêng mượt phần đầu của thân quét tại y <= y_cut(z)
    n_f_pre = len(f)
    phi_neck = v[:, 1] - (y_cut_0 + y_cut_slope * (v[:, 2] - neck_z0))
    v, vt, f, ft, _ = clip_mesh_by_scalar(v, vt, f, ft, phi_neck)
    print(f"cắt cổ nghiêng (y0={y_cut_0:.3f}m, slope={y_cut_slope:.2f}): {len(f)}/{n_f_pre} tam giác")

    # Mẫu bề mặt cổ thật của BodyScan ngay dưới đường cắt để Godot uốn khít chân cổ Face3D
    yc_v = y_cut_0 + y_cut_slope * (v[:, 2] - neck_z0)
    neck_surf_mask = (v[:, 1] >= yc_v - 0.032) & (v[:, 1] <= yc_v + 0.002) & (np.abs(v[:, 0] - neck_cx) < 0.095)
    neck_pts = v[neck_surf_mask]
    if len(neck_pts) > 900:
        neck_pts = neck_pts[np.linspace(0, len(neck_pts) - 1, 900).astype(int)]

    # ---- 3. trọng số skin giải phẫu + Bind Pose FK khớp trục tay/chân thật + đồng bộ xương (Head, Neck) tại cổ
    S = xf12(rb["skel_xform"])
    bone_poses_skel = [xf12(bp) for bp in rb["bone_pose"]]
    acc, retargeted_skel = anatomical_rig_and_weights(v, f, S, rb["bone_names"], bone_poses_skel)
    head_bi = rb["bone_names"].index("Bip01 Head") if "Bip01 Head" in rb["bone_names"] else -1
    neck_bi = rb["bone_names"].index("Bip01 Neck") if "Bip01 Neck" in rb["bone_names"] else -1
    if head_bi >= 0 and neck_bi >= 0:
        yc_cur = y_cut_0 + y_cut_slope * (v[:, 2] - neck_z0)
        blend_in = _smoothstep(yc_cur - 0.045, yc_cur - 0.022, v[:, 1])
        w_head = _smoothstep(yc_cur - 0.030, yc_cur + 0.015, v[:, 1])
        sel_n = blend_in > 0.0
        if sel_n.any():
            acc_norm = acc[sel_n] / (acc[sel_n].sum(1, keepdims=True) + 1e-12)
            target_hn = np.zeros_like(acc_norm)
            target_hn[:, head_bi] = w_head[sel_n]
            target_hn[:, neck_bi] = 1.0 - w_head[sel_n]
            b_ = blend_in[sel_n, None]
            acc[sel_n] = acc_norm * (1.0 - b_) + target_hn * b_

    top = np.argsort(-acc, axis=1)[:, :4]
    tw = np.take_along_axis(acc, top, 1)
    tw /= tw.sum(1, keepdims=True) + 1e-12
    used_b = np.unique(top[tw > 0])
    bmap = -np.ones(len(rb["bone_names"]), int)
    bmap[used_b] = np.arange(len(used_b))
    print(f"skin: {len(used_b)} xương chính dùng (đã khử xương ngón tay/chân & khớp trục FK)")

    # ---- 4. xuất (không gian skeleton; bind = nghịch đảo pose FK đã căn theo chi thật)
    Sinv = np.linalg.inv(S)
    vs = (np.c_[v, np.ones(len(v))] @ Sinv.T)[:, :3]
    nrm_w = smooth_seam_normals(v, f, seam_verts)
    nrm = nrm_w @ Sinv[:3, :3].T
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    key: dict[tuple[int, int], int] = {}
    pos, uvs, nn, bo, we, idx = [], [], [], [], [], []
    for tv, tt in zip(f, ft):
        for vi, ti in zip(tv, tt):
            kk = (int(vi), int(ti))
            if kk not in key:
                key[kk] = len(pos)
                pos.append(vs[vi])
                nn.append(nrm[vi])
                uvs.append((vt[ti, 0], 1.0 - vt[ti, 1]))
                bo.append(np.maximum(bmap[top[vi]], 0))
                we.append(tw[vi])
            idx.append(key[kk])
    tri = np.asarray(idx).reshape(-1, 3)[:, [0, 2, 1]]
    names = [rb["bone_names"][b] for b in used_b]
    binds = [to12(np.linalg.inv(retargeted_skel[b])) for b in used_b]

    neck_seam_info = {
        "y_cut_0": round(y_cut_0, 5),
        "y_cut_slope": round(y_cut_slope, 5),
        "neck_cx": round(neck_cx, 5),
        "neck_z0": round(neck_z0, 5),
        "skel_xform": np.round(rb["skel_xform"], 6).tolist(),
        "head_bind": np.round(to12(np.linalg.inv(xf12(rb["bone_pose"][head_bi]))), 6).tolist() if head_bi >= 0 else [],
        "neck_bind": np.round(to12(np.linalg.inv(xf12(rb["bone_pose"][neck_bi]))), 6).tolist() if neck_bi >= 0 else [],
        "head_pose": np.round(rb["bone_pose"][head_bi], 6).tolist() if head_bi >= 0 else [],
        "neck_pts": np.round(neck_pts, 4).ravel().tolist(),
    }
    if head_meta is not None:
        neck_seam_info.update(head_meta)

    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "npc": a.npc,
        "bone_names": names,
        "binds": np.round(binds, 6).tolist(),
        "neck_seam": neck_seam_info,
        "vertices": np.asarray(pos, np.float32).round(5).ravel().tolist(),
        "normals": np.asarray(nn, np.float32).round(4).ravel().tolist(),
        "uvs": np.asarray(uvs, np.float32).round(6).ravel().tolist(),
        "bones": np.asarray(bo, np.int32).ravel().tolist(),
        "weights": np.asarray(we, np.float32).round(4).ravel().tolist(),
        "indices": tri.ravel().tolist(),
    }
    (OUT / f"{a.npc}.json").write_text(json.dumps(data), encoding="utf-8")
    cv2.imwrite(str(OUT / f"{a.npc}.png"), tex)
    print(f"➔ {OUT / a.npc}.json: {len(pos)} đỉnh, {len(tri)} tam giác")

    imgs = []
    for yawv in (0, 45, 90):
        R2 = rot_y(yawv)
        img, _ = view(v, f, vt, ft, tex, R2, 600, np.array([0, 0.9, 0]), 600 / 2.0)
        p = (rv - [0, 0.9, 0]) @ R2.T
        for q in p[::4]:
            cv2.circle(img, (int(q[0] * 300 + 300), int(-q[1] * 300 + 300)), 1, (0, 0, 255), -1)
        imgs.append(img)
    cv2.imwrite(str(a.scan.parent / "body_check.png"), np.hstack(imgs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
