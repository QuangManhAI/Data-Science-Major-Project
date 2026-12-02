"""Texture nét cho đầu TU-topology: chiếu màu thẳng từ frame video (thay vì texture Object Capture 2048² trải cả nửa người).

1. 68 landmark mỗi frame ➔ hiệu chỉnh camera (cv2.calibrateCamera, vật 3D = đỉnh landmark trên lưới đã khớp, mm)
   ➔ pose từng frame (solvePnP), bỏ frame sai số chiếu lớn.
2. Mỗi texel UV (TEX²) ➔ điểm 3D + pháp tuyến trên lưới ➔ chiếu vào từng frame; che khuất = bản đồ độ sâu splat từ chính
   các texel. Trọng số = cos(góc nhìn)^K × độ nét frame / (1 + sai số chiếu) ➔ trộn mềm thiên về frame tốt nhất.
3. Texel không frame nào thấy (đỉnh đầu, gáy…) ➔ giữ texture cũ (1_neutral.jpg từ scan_to_tu), pha mép.

    python -m identity.scan.project_frames <tu_dir> <frames_dir>   ➔ ghi đè <tu_dir>/1_neutral.jpg (bản cũ ➔ 1_neutral_oc.jpg)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from identity.make_npc_heads_tu import FS, read_obj
from identity.scan.scan_to_tu import rasterize, vertex_normals

TEX = 4096
K_COS = 6.0          # thiên mạnh về frame nhìn thẳng texel
TOP_SOFT = 4.0       # trộn mềm: trọng số^TOP_SOFT (gần lấy frame tốt nhất, đỡ mờ do lệch pose)


def sharp(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main() -> int:
    tu, frames_dir = Path(sys.argv[1]), Path(sys.argv[2])
    X, vt, F, ft = read_obj(tu / "1_neutral.obj")
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]
    obj_lm = X[lm10].astype(np.float32)

    import face_alignment
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=False)
    files = sorted(frames_dir.glob("*.jpg"))
    frames, lms = [], []
    for f in files:
        img = cv2.imread(str(f))
        p = fa.get_landmarks(img[..., ::-1])
        if not p:
            continue
        q = max(p, key=lambda a: np.ptp(a[:, 0]) * np.ptp(a[:, 1]))
        frames.append((f, img))
        lms.append(q.astype(np.float32))
    h, w = frames[0][1].shape[:2]
    print(f"landmark: {len(frames)}/{len(files)} frame có mặt, ảnh {w}x{h}")

    # Pose camera: Object Capture (posed.json, cùng session với mesh) ➔ chính xác dưới pixel. Quy ước (cam➔world hay
    # world➔cam, nhìn −Z hay +Z) + tiêu cự: dò bằng landmark 2D so với landmark 3D lưới đã khớp (đưa về hệ bản quét).
    import json
    T = np.load(tu / "scan_to_tu.npz")
    Xs = ((X - T["t"]) @ T["R"]) / float(T["s"])                       # lưới TU ➔ hệ bản quét (hệ pose)
    raw = json.loads((tu.parent / "posed.json").read_text())["poses"]
    by_id = {r["id"]: r for r in raw}

    def quat(q):
        x, y, z, w_ = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w_), 2 * (x * z + y * w_)],
                         [2 * (x * y + z * w_), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w_)],
                         [2 * (x * z - y * w_), 2 * (y * z + x * w_), 1 - 2 * (x * x + y * y)]])

    def cams(conv):
        out = []
        for i, (f, _) in enumerate(frames):
            r = by_id.get(ids[i])
            if r is None:
                out.append(None)
                continue
            Rq, tq = quat(r["q"]), np.array(r["t"])
            if conv[0] == "c2w":
                Rw, tw = Rq.T, -Rq.T @ tq
            else:
                Rw, tw = Rq, tq
            out.append((Rw, tw))
        return out

    cc = [w / 2, h / 2]                                                 # tâm ảnh (tối ưu cùng tiêu cự bên dưới)

    def project(pts, Rw, tw, fpx, flip):
        pc = pts @ Rw.T + tw
        if flip:                                                       # RealityKit / ARKit: nhìn −Z, y lên
            pc = pc * np.array([1, -1, -1])
        z = pc[:, 2]
        return np.c_[fpx * pc[:, 0] / z + cc[0], fpx * pc[:, 1] / z + cc[1]], z

    inner = np.arange(17, 68)                                           # điểm trong: ổn định hơn đường hàm khi nghiêng
    all_files = sorted(frames_dir.glob("*.jpg"))
    ids = [all_files.index(f) for f, _ in frames]                       # id mẫu = thứ tự file trong thư mục (đã kiểm: lệch ±1 ➔ sai số ×5)
    lm3 = Xs[lm10]
    # Quy ước pose Object Capture (đã kiểm trên duc_huy): cam➔world, camera nhìn −Z, y lên. Tối ưu f, cx, cy (robust).
    from scipy.optimize import least_squares
    conv, flip = ("c2w",), True
    cl = cams(conv)

    def resid(prm):
        cc[0], cc[1] = prm[1], prm[2]
        return np.concatenate([(project(lm3[inner], *c, prm[0], flip)[0] - l[inner]).ravel()
                               for c, l in zip(cl, lms) if c is not None])
    sol = least_squares(resid, [h, w / 2, h / 2], loss="soft_l1", f_scale=5.0)
    fpx, cc[0], cc[1] = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    e = float(np.median(np.linalg.norm(resid(sol.x).reshape(-1, 2), axis=1)))
    print(f"camera Object Capture: f={fpx:.0f}px, tâm ({cc[0]:.0f}, {cc[1]:.0f}), sai số landmark trung vị {e:.2f}px")
    poses = []
    for (f, img), l, c in zip(frames, lms, cl):
        if c is None:
            poses.append(None)
            continue
        err = float(np.median(np.linalg.norm(project(lm3[inner], *c, fpx, flip)[0] - l[inner], axis=1)))
        eye_px = float(np.linalg.norm(l[36:42].mean(0) - l[42:48].mean(0)))
        poses.append((c, err, sharp(img), eye_px))
    errs = np.array([p[1] for p in poses if p is not None])
    keep = [p is not None and p[1] < max(4.0, 2.5 * np.median(errs)) for p in poses]
    print(f"giữ {sum(keep)}/{len(poses)} frame")

    # Texel ➔ 3D
    uvxy = np.c_[vt[:, 0] * TEX, (1 - vt[:, 1]) * TEX]
    fid, bary = rasterize(uvxy, None, ft, TEX)
    m = fid >= 0
    b = bary[m][..., None]
    P = (X[F[fid[m]]] * b).sum(1)
    vn = vertex_normals(X, F)
    if np.mean(((vn) * (X - X.mean(0))).sum(1)) < 0:
        vn = -vn
    N = (vn[F[fid[m]]] * b).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    print(f"texel: {len(P)}")

    Ps = ((P - T["t"]) @ T["R"]) / float(T["s"])
    Ns = N @ T["R"]
    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    smax = max(p[2] for p in poses if p is not None)
    for (f, img), pz, k in zip(frames, poses, keep):
        if not k:
            continue
        (Rw, tw), err, s_, eye_px = pz
        C = -Rw.T @ tw                                                  # tâm camera (hệ bản quét)
        d = C - Ps
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cos = (Ns * d).sum(1)
        sel = np.nonzero(cos > 0.25)[0]
        if len(sel) == 0:
            continue
        uv, z = project(Ps[sel], Rw, tw, fpx, flip)
        inb = (uv[:, 0] >= 1) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 2) & (z > 0)
        sel, uv, z = sel[inb], uv[inb], z[inb]
        g = 2                                                           # che khuất: splat độ sâu texel, lưới 1/2 px
        ix = (uv[:, 0] * g).astype(int)
        iy = (uv[:, 1] * g).astype(int)
        zbuf = np.full((h * g, w * g), np.inf)
        np.minimum.at(zbuf, (iy, ix), z)
        zbuf = cv2.erode(zbuf.astype(np.float32), np.ones((5, 5), np.uint8))
        vis = z <= zbuf[iy, ix] + 4.0 / float(T["s"])                 # 4 mm (đổi sang đơn vị bản quét)
        sel, uv = sel[vis], uv[vis]
        x0, y0 = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)       # nội suy song tuyến
        fx, fy = (uv[:, 0] - x0)[:, None], (uv[:, 1] - y0)[:, None]
        im = img.astype(np.float32)
        col = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
               + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
        wt = (np.clip((cos[sel] - 0.25) / 0.75, 0, 1) ** K_COS) * (s_ / smax) * (eye_px / 100.0) ** 2 / (1.0 + err)
        wt = wt ** TOP_SOFT
        acc[sel] += col * wt[:, None]
        wsum[sel] += wt
    cover = wsum > 0
    print(f"phủ: {cover.mean() * 100:.1f}% texel có màu từ frame")

    old = tu / "1_neutral_oc.jpg"
    if not old.exists():
        shutil.copy(tu / "1_neutral.jpg", old)
    base = cv2.resize(cv2.imread(str(old)), (TEX, TEX), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    proj = np.zeros((TEX, TEX, 3), np.float32)
    wmap = np.zeros((TEX, TEX), np.float32)
    vals = np.zeros((len(P), 3))
    vals[cover] = acc[cover] / wsum[cover, None]
    proj[m] = vals
    wmap[m] = cover.astype(np.float32)
    # màu giữa frame và texture cũ lệch nhau (cân bằng trắng / phơi sáng) ➔ khớp trung bình + độ lệch chuẩn trên vùng chung
    both = wmap > 0
    mu_p, sd_p = proj[both].mean(0), proj[both].std(0) + 1e-6
    mu_b, sd_b = base[both].mean(0), base[both].std(0) + 1e-6
    base = (base - mu_b) / sd_b * sd_p + mu_p
    a = cv2.GaussianBlur(cv2.erode(wmap, np.ones((9, 9), np.uint8)), (0, 0), 6)[..., None]
    out = np.clip(proj * a + base * (1 - a), 0, 255).astype(np.uint8)
    hole = (~m).astype(np.uint8)
    out = cv2.inpaint(out, cv2.dilate(hole, np.ones((3, 3), np.uint8)) & hole, 5, cv2.INPAINT_TELEA)
    cv2.imwrite(str(tu / "1_neutral.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("➔", tu / "1_neutral.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
