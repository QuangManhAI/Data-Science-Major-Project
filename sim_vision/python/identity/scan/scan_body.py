"""Thân quét điện thoại (Object Capture, tượng đứng yên) ➔ thân có skin theo bộ xương Rocketbox của một NPC (Godot).

1. Hướng: y lên (Object Capture theo trọng lực; kiểm bằng trục dài nhất), mặt nhìn +Z (68 landmark trên ảnh render vùng
   đầu ➔ hướng mũi), chân chạm sàn, tỉ lệ sao cho giữa hai mắt = giữa hai xương mắt Rocketbox (đầu quét nét gắn theo xương
   mắt ➔ khớp cổ thân quét).
2. Cắt đầu thân quét (quay từ xa ➔ mặt mờ) dưới cằm: đầu quét riêng (npc_heads_scan) thay vào.
3. Trọng số skin: k đỉnh Rocketbox gần nhất (cùng tư thế đứng, tools/export_rb_pose.gd), nghịch đảo bình phương khoảng cách,
   giữ 4 xương lớn nhất. Bind = nghịch đảo global pose xương lúc xuất ➔ tư thế đứng = hình quét nguyên vẹn.

    python -m identity.scan.scan_body <scan_obj_dir> <rb_pose.json> <npc> [--cut 0.08] [--carve <scan_dir>/carve.npz]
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


def carve_webs(v, f, ft, cz, rv, rs, rbones, rw, names):
    """Bỏ tam giác của màng Object Capture lấp khe hẹp (xem carve_body). Chỉ trong vùng khe ➔ không khoét chỗ người
    nhúc nhích lúc quay (lưng áo rộng). Bỏ thêm mảnh rời nhỏ còn lại."""
    from identity.scan.carve_body import components
    dom = np.array([part_of(names[b]) for b in rbones[np.arange(len(rbones)), rw.argmax(1)]])
    ok = rs != 2
    d = {k: cKDTree(rv[ok & (dom == k)]).query(v)[0] for k in ("arm", "torso", "legL", "legR")}
    body = np.minimum(d["torso"], np.minimum(d["legL"], d["legR"]))
    legs = np.minimum(d["legL"], d["legR"])
    armpit = np.percentile(rv[ok & (dom == "arm"), 1], 97) - 0.12           # dưới nách: vai / lưng trên không khắc
    gap_arm = (d["arm"] < ZONE_M) & (body < ZONE_M) & (v[:, 1] < armpit)
    gap_leg = (d["legL"] < ZONE_M) & (d["legR"] < ZONE_M)
    zone = gap_arm | gap_leg
    tex_zone = gap_leg | (gap_arm & (legs < ZONE_M))                    # tô lại màu: giữa hai chân, tay sát đùi (không đụng ngực)
    web = zone & (cz["n_bg"] >= 3) & (cz["frac"] >= WEB_FRAC)
    drop = web[f].any(1)
    f, ft = f[~drop], ft[~drop]
    lab = components(f)
    big = np.bincount(lab)[lab] >= 200
    print(f"khắc màng: vùng khe {zone.sum()} đỉnh, màng {web.sum()} ➔ bỏ {drop.sum()} tam giác "
          f"+ {(~big).sum()} mảnh rời")
    return f[big], ft[big], tex_zone


def clean_zone_texture(tex, vt, f, ft, zone):
    """Mặt trong thật của khe (trong ống quần, dưới nách) bị Object Capture tô màu NỀN (trắng / xám nhạt) ➔ texel của
    tam giác trong vùng khe mà nhạt, ít màu, không phải da ➔ tô lại bằng màu vải quanh đó (chuẩn hoá tích chập nhiều cỡ)."""
    from identity.scan.scan_to_tu import rasterize
    H, W = tex.shape[:2]
    uvxy = np.c_[vt[:, 0] * W, (1 - vt[:, 1]) * H]
    fid, _ = rasterize(uvxy, None, ft, W)
    covered = fid >= 0
    zf = np.zeros(len(f) + 1, bool)
    zf[:-1] = zone[f].any(1)
    inz = covered & zf[fid]
    hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    skin = (h <= 25) & (sat >= 45) & (val >= 90)
    bad = inz & (sat < 45) & (val > 95) & ~skin
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & covered
    good = covered & ~bad
    out = tex.astype(np.float32)
    acc = np.zeros_like(out)
    filled = np.zeros((H, W), bool)
    for k in (9, 25, 65, 161, 401):                                     # nhỏ ➔ lớn: lấy màu vải gần nhất trước
        num = cv2.blur(out * good[..., None], (k, k))
        den = cv2.blur(good.astype(np.float32), (k, k))
        ok = bad & ~filled & (den > 0.05)
        acc[ok] = num[ok] / den[ok, None]
        filled |= ok
    out[filled] = acc[filled]
    print(f"texture khe: tô lại {filled.sum()} texel nhạt màu nền ({filled.sum() / max(inz.sum(), 1):.0%} vùng khe)")
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("rb", type=Path)
    ap.add_argument("npc")
    ap.add_argument("--cut", type=float, default=0.08, help="cắt thân quét cao hơn (mắt − cut) m")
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
    print(f"tỉ lệ {s:.3f}, cao {v[:, 1].max():.2f} m (Rocketbox {rv[:, 1].max():.2f} m), mắt ➔ {eyes_rb.round(3)}")

    # ---- 2. cắt đầu
    keep = np.all(v[f][:, :, 1] < eyes_rb[1] - a.cut, axis=1)
    f, ft = f[keep], ft[keep]
    print(f"cắt đầu: giữ {keep.sum()}/{len(keep)} tam giác")

    # ---- 2b. khắc màng: đỉnh ra nền ở nhiều frame (carve_body) VÀ nằm trong khe theo bộ xương Rocketbox
    if a.carve is not None:
        f, ft, zone = carve_webs(v, f, ft, np.load(a.carve), rv, rs, rbones, rw, rb["bone_names"])
        tex = clean_zone_texture(tex, vt, f, ft, zone)

    # ---- 3. trọng số skin
    src = rs != 2                                                       # bỏ opacity (lông mi / tóc thẻ)
    tree = cKDTree(rv[src])
    d, j = tree.query(v, k=K_NN)
    j = np.nonzero(src)[0][j]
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
    names = [rb["bone_names"][b] for b in used_b]
    binds = [to12(np.linalg.inv(xf12(rb["bone_pose"][b]))) for b in used_b]
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"npc": a.npc, "bone_names": names, "binds": np.round(binds, 6).tolist(),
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
