"""Ghép hai bản quét cùng người đã khớp topology TU (cùng UV) ➔ một đầu tốt hơn từng bản.

- base (vd frame 1080p): Object Capture giữ đủ góc gáy / sau đầu ➔ lấy hình học + texture toàn đầu.
- face (vd frame 4K): mặt nét hơn nhưng bỏ nhiều ảnh góc sau ➔ chỉ lấy texture vùng mặt (bao lồi landmark đường hàm +
  lông mày trong UV, nới + pha mép), khớp màu trung bình / độ lệch chuẩn với base trên vùng chung.
- Đỉnh đầu trắng (không có góc quay từ trên xuống, tường / đèn trần lọt vào) ➔ texel vùng da đầu sáng hơn hẳn tóc
  ➔ thay bằng màu tóc (inpaint thô) + vân tóc thật lấy từ vùng tóc tối của chính bản quét.

    python -m identity.scan.merge_scans <base_tu_dir> <face_tu_dir> <out_dir>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from identity.make_npc_heads_tu import FS, read_obj


def uv_of_vertices(fv, ft, vt, idx):
    v2t: dict[int, int] = {}
    for a, b in zip(fv.ravel(), ft.ravel()):
        v2t.setdefault(int(a), int(b))
    return np.array([vt[v2t[int(i)]] for i in idx])


def main() -> int:
    base, face, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    v, vt, fv, ft = read_obj(base / "1_neutral.obj")
    tb = cv2.imread(str(base / "1_neutral.jpg")).astype(np.float32)
    tf = cv2.imread(str(face / "1_neutral.jpg")).astype(np.float32)
    S = tb.shape[0]
    tf = cv2.resize(tf, (S, S), interpolation=cv2.INTER_AREA) if tf.shape[0] != S else tf
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]

    # ---- mặt: bao lồi đường hàm (0–16) + lông mày (17–26) trong UV
    uv = uv_of_vertices(fv, ft, vt, lm10[:27])
    pts = np.c_[uv[:, 0] * S, (1 - uv[:, 1]) * S].astype(np.float32)
    hull = cv2.convexHull(pts).astype(np.int32)
    mask = np.zeros((S, S), np.float32)
    cv2.fillConvexPoly(mask, hull, 1.0)
    eye_px = np.linalg.norm(pts[17:22].mean(0) - pts[22:27].mean(0))
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=max(1, int(0.04 * eye_px)))
    a = cv2.GaussianBlur(mask, (0, 0), 0.08 * eye_px)[..., None]
    core = mask > 0.5
    mu_b, sd_b = tb[core].mean(0), tb[core].std(0) + 1e-6
    mu_f, sd_f = tf[core].mean(0), tf[core].std(0) + 1e-6
    tf = (tf - mu_f) / sd_f * sd_b + mu_b
    tex = tb * (1 - a) + tf * a
    print(f"mặt từ {face.parent.name}: {core.mean() * 100:.1f}% texel (khớp màu: lệch TB {np.abs(mu_f - mu_b).round(1)})")

    # ---- đỉnh đầu trắng ➔ tóc. Vùng da đầu: texel có điểm 3D cao hơn lông mày + 5 mm hoặc phía sau tai.
    brow_y = v[lm10[17:27], 1].mean()
    ear_z = v[lm10[[0, 16]], 2].mean()
    vt_xy = np.c_[vt[:, 0] * S, (1 - vt[:, 1]) * S].astype(np.float32)
    scalp = np.zeros((S, S), np.uint8)
    for tv, tt in zip(fv, ft):
        c = v[tv].mean(0)
        if c[1] > brow_y + 5.0 or (c[2] < ear_z - 10.0 and c[1] > v[lm10[8], 1]):
            cv2.fillConvexPoly(scalp, vt_xy[tt].astype(np.int32), 1)
    scalp = cv2.erode(scalp, np.ones((5, 5), np.uint8)).astype(bool)
    hsv = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    val = hsv[..., 2].astype(np.float32)
    hair_v = np.median(val[scalp])
    dark = scalp & (val < hair_v)
    bright = scalp & (val > hair_v + 45) & (hsv[..., 1] < 90)          # trắng / xám nhạt, không phải da (da S cao hơn)
    bright = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    bright = cv2.dilate(bright, np.ones((9, 9), np.uint8)) & scalp.astype(np.uint8)
    # màu nền tóc: inpaint thô ở 1/8 độ phân giải (vùng lớn) ➔ phóng lên; vân: chi tiết tần cao lấy từ mảng tóc tối thật
    small = cv2.resize(np.clip(tex, 0, 255).astype(np.uint8), (S // 8, S // 8), interpolation=cv2.INTER_AREA)
    sm_mask = cv2.resize(bright, (S // 8, S // 8), interpolation=cv2.INTER_NEAREST)
    fill = cv2.inpaint(small, cv2.dilate(sm_mask, np.ones((3, 3), np.uint8)), 12, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ys, xs = np.nonzero(dark)
    k = int(0.12 * S)
    best, patch = -1.0, None
    rng = np.random.default_rng(0)
    for _ in range(300):                                              # cửa sổ vuông nằm gọn trong tóc tối nhất
        i = rng.integers(len(ys))
        y0, x0 = ys[i] - k // 2, xs[i] - k // 2
        if y0 < 0 or x0 < 0 or y0 + k > S or x0 + k > S:
            continue
        frac = dark[y0:y0 + k, x0:x0 + k].mean()
        if frac > best:
            best, patch = frac, tex[y0:y0 + k, x0:x0 + k]
    detail = patch - cv2.GaussianBlur(patch, (0, 0), 6)
    reps = (S // k + 1, S // k + 1, 1)
    detail = np.tile(np.concatenate([detail, detail[:, ::-1]], 1), (reps[0], reps[1] // 2 + 1, 1))[:S, :S]
    hair = fill + detail
    ab = cv2.GaussianBlur(bright.astype(np.float32), (0, 0), 10)[..., None]
    tex = tex * (1 - ab) + hair * ab
    print(f"đỉnh đầu: thay {bright.mean() * 100:.1f}% texel trắng bằng tóc (mảng vân {k}px, {best * 100:.0f}% tóc tối)")

    shutil.copy(base / "1_neutral.obj", out / "1_neutral.obj")
    shutil.copy(base / "1_neutral.obj.mtl", out / "1_neutral.obj.mtl")
    cv2.imwrite(str(out / "1_neutral.jpg"), np.clip(tex, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("➔", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
