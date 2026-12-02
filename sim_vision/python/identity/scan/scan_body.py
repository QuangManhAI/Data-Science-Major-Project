"""Thân quét điện thoại (Object Capture, tượng đứng yên) ➔ thân có skin theo bộ xương Rocketbox của một NPC (Godot).

1. Hướng: y lên (Object Capture theo trọng lực; kiểm bằng trục dài nhất), mặt nhìn +Z (68 landmark trên ảnh render vùng
   đầu ➔ hướng mũi), chân chạm sàn, tỉ lệ sao cho giữa hai mắt = giữa hai xương mắt Rocketbox (đầu quét nét gắn theo xương
   mắt ➔ khớp cổ thân quét).
2. Cắt đầu thân quét (quay từ xa ➔ mặt mờ) dưới cằm: đầu quét riêng (npc_heads_scan) thay vào.
3. Trọng số skin: k đỉnh Rocketbox gần nhất (cùng tư thế đứng, tools/export_rb_pose.gd), nghịch đảo bình phương khoảng cách,
   giữ 4 xương lớn nhất. Bind = nghịch đảo global pose xương lúc xuất ➔ tư thế đứng = hình quét nguyên vẹn.

    python -m identity.scan.scan_body <scan_obj_dir> <rb_pose.json> <npc> [--cut 0.15] [--carve <scan_dir>/carve.npz]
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
from identity.scan.scan_to_tu import rot_y, scan_landmarks, vertex_normals, view

OUT = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_bodies_scan"
K_NN = 8


def xf12(a) -> np.ndarray:
    """12 số (basis cột x, y, z + origin, như export_rb_pose._xf) ➔ ma trận 4×4."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a[0:3], a[3:6], a[6:9], a[9:12]
    return m


def to12(m: np.ndarray) -> list[float]:
    return [*m[:3, 0], *m[:3, 1], *m[:3, 2], *m[:3, 3]]


ZONE_M = 0.10        # khe: cách bề mặt Rocketbox của CẢ hai phía (tay & thân/đùi, hoặc chân trái & phải) < chừng này
WEB_FRAC = 0.06      # ... và ra nền ở ≥ tỉ lệ frame này (≥ 3 frame), carve_body


def part_of(name: str) -> str:
    if any(k in name for k in ("UpperArm", "Forearm", "Hand", "Finger")):
        return "arm"
    if any(k in name for k in ("Thigh", "Calf", "Foot", "Toe")):
        return "legL" if " L " in name else "legR"
    return "torso"


def part_rb(rbones, rw, names) -> np.ndarray:
    return np.array([part_of(names[b]) for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])


def mesh_part_arm(v, f, d_arm, d_body, band_m: float = 0.04) -> np.ndarray:
    """0 thân / 1 tay / 2 ranh giới, theo khoảng cách trắc địa (Dijkstra trên cạnh lưới) tới hạt giống chắc chắn:
    tay = sát xương tay Rocketbox và xa thân; thân = ngược lại. Ranh giới: chênh hai khoảng cách < band_m."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-6
    G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    used = np.zeros(len(v), bool)
    used[f.ravel()] = True
    seed_arm = np.nonzero(used & (d_arm < 0.02) & (d_body > 0.07))[0]
    seed_body = np.nonzero(used & (d_body < 0.03) & (d_arm > 0.10))[0]
    ga = dijkstra(G, directed=False, indices=seed_arm, min_only=True)
    gb = dijkstra(G, directed=False, indices=seed_body, min_only=True)
    out = np.where(ga < gb, 1, 0)
    out[np.abs(ga - gb) < band_m] = 2
    out[~np.isfinite(np.minimum(ga, gb))] = 2
    return out


def boundary_loops(f: np.ndarray) -> list[list[int]]:
    """Vòng biên (cạnh có hướng chỉ thuộc một tam giác). Đi theo CẠNH (mỗi cạnh dùng một lần) ➔ chịu được đỉnh thắt
    (một đỉnh nằm trên hai mép lỗ)."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    have = set(map(tuple, e.tolist()))
    out_e: dict[int, list[int]] = {}
    for a_, b_ in e.tolist():
        if (b_, a_) not in have:
            out_e.setdefault(a_, []).append(b_)
    loops = []
    for start in list(out_e):
        while out_e.get(start):
            loop, cur = [start], out_e[start].pop()
            while cur != start and out_e.get(cur) and len(loop) < 100000:
                loop.append(cur)
                cur = out_e[cur].pop()
            if cur == start and len(loop) >= 3:
                loops.append(loop)
    return loops


def load_views(scan_dir: Path, n: int = 90, tol_px: int = 6):
    """Pose + bóng người (nới tol_px) của n frame rải đều, camera từ carve.npz (carve_body)."""
    from identity.scan.carve_body import quat
    cz = np.load(scan_dir / "carve.npz")
    files = sorted((scan_dir / "frames").glob("*.jpg"))
    poses = {r["id"]: r for r in json.loads((scan_dir / "posed.json").read_text())["poses"]}
    ids = [i for i in range(len(files)) if i in poses]
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    views = []
    for i in np.asarray(ids)[np.linspace(0, len(ids) - 1, n).astype(int)]:
        m = cv2.imread(str(scan_dir / "masks" / (files[i].stem + ".png")), cv2.IMREAD_GRAYSCALE) >= 128
        views.append((quat(poses[i]["q"]), np.array(poses[i]["t"]), cv2.dilate(m.astype(np.uint8), ker).astype(bool)))
    return views, cz["cam"], cz


def out_frac(p_oc, views, cam):
    """Tỉ lệ frame (trong khung ảnh) mà điểm (hệ Object Capture) chiếu ra ngoài bóng người."""
    from identity.scan.carve_body import project
    n_in = np.zeros(len(p_oc))
    n_bg = np.zeros(len(p_oc))
    for R, t, m in views:
        uv, z = project(p_oc, R, t, *cam)
        q = np.round(uv).astype(int)
        H, W = m.shape
        ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        n_in += ok
        n_bg[ok] += ~m[q[ok, 1], q[ok, 0]]
    return n_bg / np.maximum(n_in, 1), n_bg


def gap_zones(P, rv, rs, rbones, rw, names):
    """Vùng khe theo bộ xương Rocketbox (đã căn): (khe tay–thân dưới nách, khe giữa hai chân, vùng tô lại màu). Bỏ quanh
    bàn tay 2.5 cm (tay cử động khi quay ➔ bóng lệch ➔ không gọt chính bàn tay)."""
    dom = part_rb(rbones, rw, names)
    hand = np.array(["Hand" in names[b] or "Finger" in names[b] for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])
    ok = rs != 2
    d = {k: cKDTree(rv[ok & (dom == k)]).query(P)[0] for k in ("arm", "torso", "legL", "legR")}
    d_hand = cKDTree(rv[ok & hand]).query(P)[0]
    body = np.minimum(d["torso"], np.minimum(d["legL"], d["legR"]))
    legs = np.minimum(d["legL"], d["legR"])
    armpit = np.percentile(rv[ok & (dom == "arm"), 1], 97) - 0.12
    gap_any = (d["arm"] < ZONE_M) & (body < ZONE_M) & (P[:, 1] < armpit)
    gap_arm = gap_any & (d_hand > 0.025)                                 # gọt được màng quanh tay, chừa chính bàn tay
    gap_leg = (d["legL"] < ZONE_M) & (d["legR"] < ZONE_M)
    wrist = np.percentile(rv[ok & hand, 1], 99) + 0.08                  # tô màu quanh bàn tay: chỉ dưới cổ tay (không đụng chữ in ngực)
    # tô màu giữa hai chân: ống quần rộng ➔ mặt trong cách chân Rocketbox bên kia > ZONE_M ➔ lấy cả dải giữa trục hai chân
    xl, xr = rv[ok & (dom == "legL"), 0].mean(), rv[ok & (dom == "legR"), 0].mean()
    crotch = np.percentile(rv[ok & ((dom == "legL") | (dom == "legR")), 1], 95)
    between = (P[:, 0] > min(xl, xr)) & (P[:, 0] < max(xl, xr)) & (P[:, 1] < crotch)
    near_hand = gap_any & (P[:, 1] < wrist) & (P[:, 1] > crotch)       # vạt áo cạnh bàn tay (không lấn xuống mặt trước đùi)
    return gap_arm, gap_leg, gap_leg | near_hand, between & (P[:, 1] > 0.15)


def separate_limbs(v, vt, f, ft, to_oc, scan_dir, rv, rs, rbones, rw, names, cut_y):
    """Tách tay khỏi hông / hai chân khỏi nhau: dựng lại bề mặt từ khối đặc đã gọt khe (identity/scan/remesh_body)."""
    from identity.scan.remesh_body import remesh
    views, cam, cz = load_views(scan_dir)
    ga, gl, _, _ = gap_zones(v, rv, rs, rbones, rw, names)
    web_v = (ga | gl) & (cz["n_bg"] >= 3) & (cz["frac"] >= WEB_FRAC)
    src_ok = ~web_v[f].any(1)                                           # nguồn UV: bỏ tam giác màng (màu khói)
    # bịt mép cắt cổ (chỉ để voxel hoá)
    vc, caps = [v], []
    for lp in boundary_loops(f):
        if np.mean(v[lp, 1] - cut_y(v[lp])) > -0.03:                   # mép cắt cổ
            vc.append(v[lp].mean(0, keepdims=True))
            ring = np.r_[lp, lp[0]]
            caps.append(np.c_[np.full(len(lp), len(np.vstack(vc)) - 1), ring[1:], ring[:-1]])
    v_cap = np.vstack(vc)
    cap_f = np.vstack(caps) if caps else np.zeros((0, 3), int)

    def carve_fn(P):
        a_, l_, _, _ = gap_zones(P, rv, rs, rbones, rw, names)
        z = a_ | l_
        out = np.zeros(len(P), bool)
        fr, nb = out_frac(to_oc(P[z]), views, cam)
        thr = np.where(l_[z] & ~a_[z], WEB_FRAC, 2 * WEB_FRAC)            # khe chân: ngưỡng thấp hơn (hai ống quần sát nhau)
        out[np.nonzero(z)[0]] = (fr >= thr) & (nb >= 3)
        return out

    V, VT, F, FT = remesh(v_cap, f, ft, vt, cap_f, carve_fn, src_ok, cut_y)
    _, _, tex_zone, legs_band = gap_zones(V, rv, rs, rbones, rw, names)
    return V, VT, F, FT, tex_zone, legs_band


def fix_zone_vertex_colors(v, vt, f, ft, tex, zone, legs_band=None):
    """Đỉnh trong vùng khe mà màu (texture tại UV của nó) là trắng nền / xám khói ➔ trỏ UV về đỉnh vải màu bình thường
    gần nhất; tam giác có đỉnh như vậy ➔ cả tam giác dùng UV đó (một màu vải). Bắt được cả chỗ tô theo texel bỏ sót
    (tam giác mới trỏ vào texel ngoài vùng)."""
    H, W = tex.shape[:2]
    uv_of = np.zeros((len(v), 2))
    uv_of[f.ravel()] = vt[ft.ravel()]
    px = tex[np.clip(((1 - uv_of[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv_of[:, 0] * W).astype(int), 0, W - 1)]
    hsv = cv2.cvtColor(px[None].astype(np.uint8), cv2.COLOR_BGR2HSV)[0].astype(int)
    skin = (hsv[:, 0] <= 25) & (hsv[:, 1] >= 45) & (hsv[:, 2] >= 90)
    grey = (hsv[:, 2] > 75) & ~skin
    bad = zone & grey & (hsv[:, 1] < 25)                                # khe tay–thân: chỉ xám hẳn (vải rêu chỗ sáng ít màu)
    if legs_band is not None:                                           # giữa hai chân (mặt trong ống quần rộng): trắng nền
        from identity.scan.scan_to_tu import vertex_normals
        legs_band = legs_band & (np.abs(vertex_normals(v, f)[:, 2]) < 0.9)   # không đụng mặt trước / sau đũng quần
        bad |= legs_band & grey & (hsv[:, 1] < 45)
        zone = zone | legs_band
    used = np.zeros(len(v), bool)
    used[f.ravel()] = True
    good = np.nonzero(used & ~bad & ~skin & zone)[0]                    # màu vải trong chính vùng khe (ống quần / sườn áo)
    if len(good) < 50:
        good = np.nonzero(used & ~bad & ~skin)[0]
    if not bad.any() or len(good) == 0:
        return vt, ft
    _, j = cKDTree(v[good]).query(v[bad])
    new_uv = np.zeros((len(v), 2))
    new_uv[bad] = uv_of[good[j]]
    hit = bad[f].any(1)
    src_v = np.where(bad[f], f, -1).max(1)[hit]                         # một đỉnh "xấu" của tam giác ➔ màu vải gần nó
    base = len(vt)
    vt2 = np.vstack([vt, new_uv[src_v]])
    ft2 = ft.copy()
    ft2[hit] = (base + np.arange(hit.sum()))[:, None]
    print(f"màu khe: {bad.sum()} đỉnh trắng / xám ➔ {hit.sum()} tam giác lấy màu vải gần nhất")
    return vt2, ft2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("rb", type=Path)
    ap.add_argument("npc")
    ap.add_argument("--cut", type=float, default=0.13, help="mặt cắt cổ phía TRƯỚC: mắt − cut (m), ngay dưới cằm")
    ap.add_argument("--cut-back", type=float, default=0.05, help="mặt cắt cổ phía SAU (gáy): mắt − cut_back (m)")
    ap.add_argument("--carve", type=Path, help="carve.npz (carve_body): khắc màng lấp khe tay–thân / giữa hai chân")
    a = ap.parse_args()
    v, vt, f, ft = read_obj(a.scan / "mesh.obj")
    tex = cv2.imread(str(a.scan / "tex.png"))
    rb = json.loads(a.rb.read_text())
    rv = np.array(rb["verts"])
    rs = np.array(rb["surface"])
    rbones = np.array(rb["bones"])
    rw = np.array(rb["weights"])
    eyes_rb = np.array(rb["eyes"])

    # ---- 1. hướng + tỉ lệ
    c = v - v.mean(0)
    ev, evec = np.linalg.eigh(np.cov(c.T))
    up = evec[:, -1] * np.sign(evec[1, -1])
    print(f"trục dài nhất: {up.round(3)} (lệch y {np.degrees(np.arccos(abs(up[1]))):.1f}°)")
    if abs(up[1]) < 0.95:                                               # không thẳng đứng ➔ xoay trục dài về y
        axis = np.cross(up, [0, 1, 0])
        ang = np.arccos(np.clip(up[1], -1, 1))
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rup = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        v = v @ Rup.T
    else:
        Rup = np.eye(3)
    y0, y1 = np.percentile(v[:, 1], 0.1), v[:, 1].max()
    head = v[:, 1] > y1 - 0.16 * (y1 - y0)
    hf = np.all(head[f], axis=1)
    remap = -np.ones(len(v), int)
    remap[np.nonzero(head)[0]] = np.arange(head.sum())
    p3 = scan_landmarks(v[head], remap[f[hf]], vt, ft[hf], tex, a.scan.parent)
    eye_l, eye_r = p3[36:42].mean(0), p3[42:48].mean(0)                  # 36–41: mắt bên phải ảnh = mắt trái người
    e_mid = (eye_l + eye_r) / 2
    side = eye_r - eye_l
    side[1] = 0
    fwd = np.cross(side, [0, 1, 0])
    fwd /= np.linalg.norm(fwd)
    if np.dot(p3[30] - e_mid, fwd) < 0:
        fwd = -fwd
    yaw = np.arctan2(fwd[0], fwd[2])                                    # xoay quanh y để fwd ➔ +Z
    Ry = rot_y(-np.degrees(yaw))
    v = v @ Ry.T
    e_mid = Ry @ e_mid
    s = (eyes_rb[1] - 0.0) / (e_mid[1] - y0)
    v = (v - [e_mid[0], y0, e_mid[2]]) * s + [eyes_rb[0], 0.0, eyes_rb[2]]
    Rall = Ry @ Rup
    C0 = np.array([e_mid[0], y0, e_mid[2]])
    T0 = np.array([eyes_rb[0], 0.0, eyes_rb[2]])

    def to_oc(p):                                                       # hệ đã căn ➔ hệ Object Capture (pose frame)
        return ((p - T0) / s + C0) @ Rall
    print(f"tỉ lệ {s:.3f}, cao {v[:, 1].max():.2f} m (Rocketbox {rv[:, 1].max():.2f} m), mắt ➔ {eyes_rb.round(3)}")

    # ---- 2. cắt đầu
    # mặt cắt cổ NGHIÊNG theo đường hàm: trước thấp (dưới cằm), sau cao (dưới chân tóc gáy) ➔ thân giữ gần trọn cổ thật,
    # đầu quét chỉ chạm xuống mép đó (không phải đùn cổ dài ➔ sọc texture). Godot nối theo đúng mép này.
    def cut_y(P):
        t = np.clip((eyes_rb[2] - P[..., 2]) / 0.14, 0.0, 1.0)          # 0 ở mặt (z mắt) ➔ 1 ở gáy (sau 14 cm)
        return eyes_rb[1] - a.cut + (a.cut - a.cut_back) * t

    keep = np.all(v[f][:, :, 1] < cut_y(v[f]), axis=1)
    f, ft = f[keep], ft[keep]
    print(f"cắt đầu: giữ {keep.sum()}/{len(keep)} tam giác")

    # ---- 2b. tách tay / chân: dựng lại bề mặt từ khối đặc, gọt khe ra nền ở nhiều frame (carve_body) trong vùng khe
    if a.carve is not None:
        v, vt, f, ft, zone, legs_band = separate_limbs(v, vt, f, ft, to_oc, a.carve.parent, rv, rs, rbones, rw, rb["bone_names"],
                                            cut_y)
        vt, ft = fix_zone_vertex_colors(v, vt, f, ft, tex, zone, legs_band)   # (tô texel bằng lọc khối ➔ vệt ô vuông: bỏ)

    # ---- 3. trọng số skin
    # Tay buông sát hông ➔ vạt áo / ống quần cạnh bàn tay gần xương tay nhất ➔ tay đung đưa kéo lõm thân. Chia đỉnh quét
    # thành TAY / THÂN theo khoảng cách TRÊN LƯỚI (đường đi trên bề mặt từ tay sang vạt áo phải vòng qua nách) rồi mỗi đỉnh
    # chỉ lấy trọng số từ đúng phần đó của Rocketbox; dải ranh giới (vai) trộn tự do cho mềm.
    src = rs != 2                                                       # bỏ opacity (lông mi / tóc thẻ)
    is_arm = part_rb(rbones, rw, rb["bone_names"]) == "arm"
    arm_v = mesh_part_arm(v, f, cKDTree(rv[src & is_arm]).query(v)[0], cKDTree(rv[src & ~is_arm]).query(v)[0])
    d = np.zeros((len(v), K_NN))
    j = np.zeros((len(v), K_NN), int)
    for sel, pool in ((arm_v == 1, src & is_arm), (arm_v == 0, src & ~is_arm), (arm_v == 2, src)):
        if sel.any():
            dd, jj = cKDTree(rv[pool]).query(v[sel], k=K_NN)
            d[sel], j[sel] = dd, np.nonzero(pool)[0][jj]
    print(f"phần: tay {(arm_v == 1).sum()}, thân {(arm_v == 0).sum()}, ranh giới {(arm_v == 2).sum()} đỉnh")
    wnn = 1.0 / (d + 1e-3) ** 2
    nb = len(rb["bone_names"])
    acc = np.zeros((len(v), nb))
    for k in range(K_NN):
        for q in range(4):
            np.add.at(acc, (np.arange(len(v)), rbones[j[:, k], q]), wnn[:, k] * rw[j[:, k], q])
    top = np.argsort(-acc, axis=1)[:, :4]
    tw = np.take_along_axis(acc, top, 1)
    tw /= tw.sum(1, keepdims=True) + 1e-12
    used_b = np.unique(top[tw > 0])
    bmap = -np.ones(nb, int)
    bmap[used_b] = np.arange(len(used_b))
    print(f"skin: {len(used_b)} xương dùng, khoảng cách tới đỉnh RB trung vị {np.median(d[:, 0]) * 100:.1f} cm")

    # ---- xuất (không gian skeleton; bind = nghịch đảo global pose lúc xuất)
    S = xf12(rb["skel_xform"])
    Sinv = np.linalg.inv(S)
    vs = (np.c_[v, np.ones(len(v))] @ Sinv.T)[:, :3]
    nrm = vertex_normals(v, f) @ Sinv[:3, :3].T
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
                bo.append(np.maximum(bmap[top[vi]], 0))                # ô trọng số 0: xương 0 (GPU không nhận −1)
                we.append(tw[vi])
            idx.append(key[kk])
    tri = np.asarray(idx).reshape(-1, 3)[:, [0, 2, 1]]                 # Godot: mặt trước theo chiều kim đồng hồ
    # vòng mép cổ (cạnh biên của lưới kín, phía trên vai) ➔ Godot ghim mép đầu quét đúng vào đây
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bv = np.unique(ue[cnt == 1])
    bv = bv[v[bv, 1] > eyes_rb[1] - a.cut - 0.06]
    neck_loop = sorted({key[k] for k in key if k[0] in set(bv.tolist())})
    print(f"mép cổ: {len(bv)} đỉnh biên")
    names = [rb["bone_names"][b] for b in used_b]
    binds = [to12(np.linalg.inv(xf12(rb["bone_pose"][b]))) for b in used_b]
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"npc": a.npc, "neck_cut": [float(eyes_rb[1]), float(eyes_rb[2]), a.cut, a.cut_back, 0.14],
            "neck_loop": neck_loop,
            "bone_names": names, "binds": np.round(binds, 6).tolist(),
            "vertices": np.asarray(pos, np.float32).round(5).ravel().tolist(),
            "normals": np.asarray(nn, np.float32).round(4).ravel().tolist(),
            "uvs": np.asarray(uvs, np.float32).round(6).ravel().tolist(),
            "bones": np.asarray(bo, np.int32).ravel().tolist(),
            "weights": np.asarray(we, np.float32).round(4).ravel().tolist(),
            "indices": tri.ravel().tolist()}
    (OUT / f"{a.npc}.json").write_text(json.dumps(data), encoding="utf-8")
    cv2.imwrite(str(OUT / f"{a.npc}.png"), tex)
    print(f"➔ {OUT / a.npc}.json: {len(pos)} đỉnh, {len(tri)} tam giác")

    # ảnh kiểm: thân quét đã căn (màu) chồng điểm Rocketbox, nhìn trước / nghiêng
    imgs = []
    for yawv in (0, 90):
        R2 = rot_y(yawv)
        img, _ = view(v, f, vt, ft, tex, R2, 600, np.array([0, 0.9, 0]), 600 / 2.0)
        p = (rv - [0, 0.9, 0]) @ R2.T
        for q in p[::3]:
            cv2.circle(img, (int(q[0] * 300 + 300), int(-q[1] * 300 + 300)), 1, (0, 0, 255), -1)
        imgs.append(img)
    cv2.imwrite(str(a.scan.parent / "body_check.png"), np.hstack(imgs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
