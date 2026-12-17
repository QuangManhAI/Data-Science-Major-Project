"""Mặt 3D cho NPC: fit FaceScape bilinear model v1.6 vào ảnh người thật (cùng ảnh với make_npc_faces.py) ➔ lưới mặt
có hình khối thật + texture chiếu từ ảnh. Thay cho "đầu hộp phẳng" (npc_face.gd) để mặt có sống mũi / gò má khi nhìn
nghiêng và có bóng khi đèn chiếu bên.

FaceScape (NJU, chỉ nghiên cứu phi thương mại, không phân phối, không công bố ảnh render): model + toolkit nằm ở
models/facescape/ (.gitignore). Texture / lưới sinh ra cũng chỉ dùng nội bộ (assets/textures/npc_faces_3d/, .gitignore).

Chạy: .venv/bin/python -m identity.make_npc_faces_3d [--npc patient_m02 ...]
Ra:   sim_vision/godot/assets/textures/npc_faces_3d/<npc>.png  (RGBA 1024², alpha mờ dần ở viền ➔ hoà vào đầu Rocketbox)
      sim_vision/godot/assets/textures/npc_faces_3d/<npc>.json (lưới mặt trước: đỉnh (m, gốc = giữa hai mắt, x = bên trái
      của người, y = lên, z = hướng mặt), uv, tam giác; Godot dựng ArrayMesh lúc chạy, không cần import)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from identity.models import PROJECT_ROOT

FS_DIR = PROJECT_ROOT / "models" / "facescape"
FS_NPZ = FS_DIR / "facescape_bm_v1.6_847_50_52_id_front.npz"
FACES_VN = PROJECT_ROOT / "data" / "faces_vn"
MAPPING = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_faces" / "mapping.json"
OUT = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_faces_3d"
TEX = 1024
FEATHER_PX = 48          # viền alpha (ở 1024²): vùng ảnh không thấy ➔ trong suốt dần, lộ da Rocketbox bên dưới


def load_fitter():
    sys.path.insert(0, str(FS_DIR / "toolkit"))
    from src.facescape_fitter import facescape_fitter  # noqa: E402  (toolkit FaceScape, không commit)

    return facescape_fitter(str(FS_NPZ), kp2d_backend="none")


def landmarks68(fa, img_bgr: np.ndarray) -> np.ndarray | None:
    preds = fa.get_landmarks(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not preds:
        return None
    return max(preds, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1])).astype(np.float64)


def closed_front(fitter, verts: np.ndarray):
    """Lưới mặt trước + vá lỗ mắt / miệng (hình quạt từ vòng cạnh biên tới tâm lùi nhẹ vào trong) ➔ mắt / môi lấy từ ảnh
    thật thay vì lộ nhãn cầu / khoang miệng Rocketbox. Trả (fv, ft, verts_ext, uv_ext), chỉ số từ 0."""
    fv = np.asarray(fitter.fv_indices_front) - 1
    ft = np.asarray(fitter.ft_indices_front) - 1
    uv = np.asarray(fitter.texcoords, dtype=np.float64)[:, :2]
    v2t: dict[int, int] = {}
    for tv, tt in zip(fv, ft):
        for a, b in zip(tv, tt):
            v2t.setdefault(int(a), int(b))
    count: dict[tuple[int, int], int] = {}
    for tv in fv:
        for i in range(3):
            e = tuple(sorted((int(tv[i]), int(tv[(i + 1) % 3]))))
            count[e] = count.get(e, 0) + 1
    adj: dict[int, list[int]] = {}
    for (a, b), c in count.items():
        if c == 1:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    lm = np.asarray(fitter.lm_list_v16)
    targets = [verts[lm[36:42]].mean(0), verts[lm[42:48]].mean(0), verts[lm[60:68]].mean(0)]   # mắt, mắt, miệng
    eye_d = float(np.linalg.norm(targets[1] - targets[0]))
    verts_ext, uv_ext = verts.copy(), uv.copy()
    add_fv, add_ft = [], []
    for k, tgt in enumerate(targets):
        best = min(loops, key=lambda L: np.linalg.norm(verts[L].mean(0) - tgt))
        if np.linalg.norm(verts[best].mean(0) - tgt) > 0.5 * eye_d or len(best) > 400:
            continue
        c = verts[best].mean(0)
        c[2] -= (0.06 if k < 2 else 0.02) * eye_d            # mắt hơi lõm, môi gần phẳng
        ci = len(verts_ext)
        verts_ext = np.vstack([verts_ext, c])
        # UV riêng cho phần vá: affine (x, y) ➔ uv khớp theo đỉnh quanh lỗ (mép lỗ mắt có đỉnh thuộc mảnh UV khác ➔
        # dùng uv của chúng sẽ kéo tam giác vá thành gai). Bỏ điểm lệch rồi khớp lại.
        near = np.where(np.linalg.norm(verts[:, :2] - c[:2], axis=1) < 0.6 * eye_d)[0]
        near = np.array([v for v in near if v in v2t])
        X = np.c_[verts[near, :2], np.ones(len(near))]
        Y = uv[[v2t[v] for v in near]]
        for _ in range(3):
            A, *_ = np.linalg.lstsq(X, Y, rcond=None)
            r = np.linalg.norm(X @ A - Y, axis=1)
            keep = r <= max(2.5 * np.median(r), 1e-4)
            X, Y = X[keep], Y[keep]
        loop_uv = np.c_[verts[best, :2], np.ones(len(best))] @ A
        t0 = len(uv_ext)
        uv_ext = np.vstack([uv_ext, loop_uv, np.r_[c[:2], 1.0] @ A])
        cti = len(uv_ext) - 1
        for i, (a, b) in enumerate(zip(best, best[1:] + best[:1])):
            add_fv.append([a, b, ci])
            add_ft.append([t0 + i, t0 + (i + 1) % len(best), cti])
    if add_fv:
        # Chiều tam giác vá: giống chiều tam giác lưới chứa cạnh đó ➔ đảo nếu cùng chiều cạnh (cạnh biên đi ngược nhau).
        tri_of_edge = {}
        for tv in fv:
            for i in range(3):
                tri_of_edge[(int(tv[i]), int(tv[(i + 1) % 3]))] = True
        add_fv, add_ft = np.asarray(add_fv), np.asarray(add_ft)
        same = np.array([(int(a), int(b)) in tri_of_edge for a, b, _ in add_fv])
        add_fv[same] = add_fv[same][:, [1, 0, 2]]
        add_ft[same] = add_ft[same][:, [1, 0, 2]]
        fv = np.vstack([fv, add_fv])
        ft = np.vstack([ft, add_ft])
    return fv, ft, verts_ext, uv_ext


def uv_to_image_map(fitter, img_shape: tuple[int, int], params) -> tuple[np.ndarray, np.ndarray]:
    """Mỗi texel UV (TEX²) ➔ toạ độ pixel trong ảnh gốc, qua lưới đã fit (tam giác quay về camera, nằm trong ảnh).
    Thay get_texture của toolkit (lỗi khi tam giác ra ngoài ảnh, vòng lặp chậm ở 4096²). Texel không có ➔ -1."""
    id_vec, exp_vec, scale, trans, rot = params
    h, w = img_shape
    verts = fitter.shape_bm_core.dot(id_vec).dot(exp_vec).reshape((-1, 3))
    fv, ft, verts, uv = closed_front(fitter, verts)                    # mặt trước + vá mắt / miệng, chỉ số từ 0
    P = fitter.project(verts, rot, scale, trans, keepz=True)          # x phải, y lên (pixel), z
    P[:, 1] = h - 1 - P[:, 1]                                          # ➔ y xuống như ảnh
    T = np.stack([uv[:, 0] * (TEX - 1), (1.0 - uv[:, 1]) * (TEX - 1)], 1)   # texel (cột, hàng)
    # Tam giác quay về camera: dấu diện tích trên ảnh giống dấu của vùng mặt trong (quanh landmark 17–67).
    A, B, C = P[fv[:, 0]], P[fv[:, 1]], P[fv[:, 2]]
    areas = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    inner = np.isin(fv, np.asarray(fitter.lm_list_v16)[17:36]).any(1)   # mũi + lông mày: luôn quay về camera
    front_sign = np.sign(areas[inner].sum())
    mapx = np.full((TEX, TEX), -1.0, np.float32)
    mapy = np.full((TEX, TEX), -1.0, np.float32)
    best_z = np.full((TEX, TEX), -np.inf, np.float32)
    for tv, tt, area in zip(fv, ft, areas):
        if area * front_sign <= 0:
            continue
        a, b, c = P[tv]
        xs, ys = P[tv, 0], P[tv, 1]
        if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 1 or ys.max() > h - 1:
            continue
        t0, t1, t2 = T[tt]
        x0, x1 = int(np.floor(min(t0[0], t1[0], t2[0]))), int(np.ceil(max(t0[0], t1[0], t2[0])))
        y0, y1 = int(np.floor(min(t0[1], t1[1], t2[1]))), int(np.ceil(max(t0[1], t1[1], t2[1])))
        if x1 - x0 > TEX // 4 or y1 - y0 > TEX // 4:                   # tam giác vắt qua đường may UV
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        d = (t1[1] - t2[1]) * (t0[0] - t2[0]) + (t2[0] - t1[0]) * (t0[1] - t2[1])
        if abs(d) < 1e-9:
            continue
        l0 = ((t1[1] - t2[1]) * (gx - t2[0]) + (t2[0] - t1[0]) * (gy - t2[1])) / d
        l1 = ((t2[1] - t0[1]) * (gx - t2[0]) + (t0[0] - t2[0]) * (gy - t2[1])) / d
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
        if not inside.any():
            continue
        gx, gy, l0, l1, l2 = gx[inside], gy[inside], l0[inside], l1[inside], l2[inside]
        z = l0 * a[2] + l1 * b[2] + l2 * c[2]
        keep = z > best_z[gy, gx]
        gx, gy = gx[keep], gy[keep]
        best_z[gy, gx] = z[keep]
        mapx[gy, gx] = l0[keep] * a[0] + l1[keep] * b[0] + l2[keep] * c[0]
        mapy[gy, gx] = l0[keep] * a[1] + l1[keep] * b[1] + l2[keep] * c[1]
    return mapx, mapy


def bake_texture(fitter, img: np.ndarray, params) -> np.ndarray:
    """Chiếu ảnh lên UV ➔ RGBA TEX², vùng không thấy = màu da (inpaint / trung vị), alpha mờ dần ra viền."""
    mapx, mapy = uv_to_image_map(fitter, img.shape[:2], params)
    tex = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
    seen = (mapx >= 0).astype(np.uint8)
    seen = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    seen = cv2.morphologyEx(seen, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    skin = np.median(tex[seen > 0], axis=0)
    rgb = np.where(seen[..., None] > 0, tex, skin).astype(np.float32)
    # Lấp vệt đen mảnh giữa các tam giác bằng inpaint thay cho màu trung bình.
    holes = ((seen == 0) & (cv2.dilate(seen, np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
    rgb = cv2.inpaint(np.clip(rgb, 0, 255).astype(np.uint8), holes, 5, cv2.INPAINT_TELEA)
    # Lỗ bên trong (lỗ mũi, kẽ mắt / môi không thấy): lấp kín ➔ chỉ viền ngoài mờ dần, giữa mặt không bị trong suốt.
    outside = seen.copy()
    cv2.floodFill(outside, np.zeros((TEX + 2, TEX + 2), np.uint8), (0, 0), 2)
    seen = np.where(outside == 0, 1, seen).astype(np.uint8)
    dist = cv2.distanceTransform(seen, cv2.DIST_L2, 5)
    alpha = np.clip(dist / FEATHER_PX, 0.0, 1.0)
    return np.dstack([rgb, (alpha * 255).astype(np.uint8)])


def front_mesh(fitter, id_vec: np.ndarray) -> dict:
    """Lưới mặt trước, biểu cảm trung tính; đỉnh tách theo (đỉnh, uv) cho Godot; toạ độ m, gốc giữa hai mắt."""
    exp = np.zeros(52)
    exp[0] = 1.0
    verts = fitter.shape_bm_core.dot(id_vec).dot(exp).reshape((-1, 3))
    lm = np.asarray(fitter.lm_list_v16)
    eye_a, eye_b = verts[lm[36:42]].mean(0), verts[lm[42:48]].mean(0)   # mắt bên trái ảnh (phải người) / bên phải ảnh
    mid = (eye_a + eye_b) / 2
    eye_dist = float(np.linalg.norm(eye_b - eye_a))
    fv, ft, vfront, uv = closed_front(fitter, verts)                   # mặt trước + vá mắt / miệng, chỉ số từ 0
    key: dict[tuple[int, int], int] = {}
    pos, uvs, idx = [], [], []
    for tri_v, tri_t in zip(fv, ft):
        for v, t in zip(tri_v, tri_t):
            k = (int(v), int(t))
            if k not in key:
                key[k] = len(pos)
                pos.append(vfront[v] - mid)
                uvs.append((uv[t, 0], 1.0 - uv[t, 1]))                 # OBJ (v lên) ➔ Godot (v xuống)
            idx.append(key[k])
    pos = np.asarray(pos) / eye_dist                                     # đơn vị: khoảng cách hai mắt (Godot nhân lại)
    tri = np.asarray(idx).reshape(-1, 3)[:, [0, 2, 1]]                   # Godot: mặt trước theo chiều kim đồng hồ
    nose = verts[lm[30]] - mid
    return {"unit": "eye_distance", "eye_dist_model": eye_dist,
            "nose_tip": (nose / eye_dist).round(5).tolist(),
            "z_max": float(pos[:, 2].max()), "z_min": float(pos[:, 2].min()),
            "vertices": pos.astype(np.float32).round(5).ravel().tolist(),
            "uvs": np.asarray(uvs, np.float32).round(6).ravel().tolist(),
            "indices": tri.ravel().tolist()}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--npc", nargs="*", help="chỉ làm các NPC này (mặc định: tất cả trong mapping.json)")
    a.add_argument("--debug", action="store_true", help="lưu ảnh landmark + mặt fit chiếu lên ảnh")
    args = a.parse_args(sys.argv[1:] if argv is None else argv)

    import face_alignment

    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    todo = args.npc or list(mapping)
    fitter = load_fitter()
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    for npc in todo:
        src = FACES_VN / mapping[npc]["source_file"]
        img = cv2.imread(str(src))
        kp = landmarks68(fa, img)
        if kp is None:
            print(f"{npc}: không thấy landmark trong {src.name}", file=sys.stderr)
            return 1
        kp2d = kp.copy()
        kp2d[:, 1] = img.shape[0] - kp2d[:, 1] - 1                     # toolkit dùng y hướng lên
        mesh, params, verts_img = fitter.fit_kp2d(kp2d)
        id_vec, exp_vec, scale, trans, rot = params
        cv2.imwrite(str(OUT / f"{npc}.png"), bake_texture(fitter, img, params))
        data = front_mesh(fitter, id_vec)
        (OUT / f"{npc}.json").write_text(json.dumps(data), encoding="utf-8")
        if args.debug:
            dbg = img.copy()
            for x, y in kp.astype(int):
                cv2.circle(dbg, (x, y), 2, (0, 255, 0), -1)
            h = img.shape[0]
            for x, y in verts_img[::40].astype(int):
                cv2.circle(dbg, (x, h - 1 - y), 1, (0, 0, 255), -1)
            cv2.imwrite(str(OUT / f"{npc}_debug.jpg"), dbg)
        print(f"{npc:20s} ⇐ {src.name}  rot={np.degrees(np.linalg.norm(rot)):.1f}°  "
              f"verts={len(data['vertices']) // 3}  tris={len(data['indices']) // 3}  nose_z={data['nose_tip'][2]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
