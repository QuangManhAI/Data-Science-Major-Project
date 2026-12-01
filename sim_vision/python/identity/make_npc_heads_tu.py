"""Đầu 3D quét thật (FaceScape TU-Model, mặt trung tính) cho NPC: thay cả lưới đầu Rocketbox để xem thử.

FaceScape (NJU): chỉ nghiên cứu phi thương mại, không phân phối, không công bố ảnh render (trừ publishable list).
Dữ liệu ở models/facescape/TU-Model/<id>/models_reg/1_neutral.{obj,jpg} (.gitignore); đầu ra cũng .gitignore.
Người được quét đội mũ bơi (che tóc) ➔ đỉnh đầu là mũ, không phải tóc.

Chạy: .venv/bin/python -m identity.make_npc_heads_tu
Ra:   sim_vision/godot/assets/textures/npc_heads_tu/<npc>.json (+ .png 2048², không alpha) — cùng định dạng
      make_npc_faces_3d.py: đơn vị = khoảng cách hai mắt, gốc giữa hai mắt, x = bên trái người, y lên, z hướng mặt.
"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from identity.models import PROJECT_ROOT

FS = PROJECT_ROOT / "models" / "facescape"
OUT = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_heads_tu"
TEX = 2048
# NPC ➔ id FaceScape (1–100, không che mắt), khớp giới tính / tuổi (Information/info_list_v2.txt).
MAPPING: dict[str, int] = {
    "patient_elder_m03": 41, "patient_elder_m14": 15, "patient_elder_f09": 14, "patient_m02": 31,
    "patient_m05": 3, "human_m06": 20, "patient_f02": 11, "patient_f08": 43, "medical_doctor": 57, "medical_nurse": 8,
}


def read_obj(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v, vt, fv, ft = [], [], [], []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(x) for x in p[1:3]])
        elif p[0] == "f":
            idx = [q.split("/") for q in p[1:]]
            for k in range(1, len(idx) - 1):                          # tam giác hoá (phòng mặt tứ giác)
                tri = [idx[0], idx[k], idx[k + 1]]
                fv.append([int(t[0]) - 1 for t in tri])
                ft.append([int(t[1]) - 1 for t in tri])
    return np.asarray(v), np.asarray(vt), np.asarray(fv), np.asarray(ft)


EYE_HOLE_GROW = 1.0     # nới đường bao mí mắt (1.0 = đúng 6 điểm mốc)
EYEBALL_R_MM = 12.0     # bán kính nhãn cầu người lớn


def cut_eye_holes(v: np.ndarray, fv: np.ndarray, ft: np.ndarray, lm10: np.ndarray):
    """Máy quét không bắt được nhãn cầu ➔ bản quét phủ vùng mắt bằng lớp da mờ. Bỏ tam giác nằm trong đường bao mí mắt
    (6 điểm mốc mỗi mắt, chiếu lên mặt phẳng x-y, chỉ phía mặt trước) ➔ nhãn cầu Rocketbox phía sau lộ ra."""
    from matplotlib.path import Path as MplPath

    cent = v[fv].mean(1)
    drop = np.zeros(len(fv), bool)
    for idx in (lm10[36:42], lm10[42:48]):
        ring = v[idx]
        c = ring.mean(0)
        poly = MplPath(c[:2] + (ring[:, :2] - c[:2]) * EYE_HOLE_GROW)
        front = cent[:, 2] > c[2] - 15.0                                 # mm: chỉ lớp da trước nhãn cầu, không đụng gáy
        drop |= front & poly.contains_points(cent[:, :2])
    return fv[~drop], ft[~drop]


RB_LOOK_DIR = {"medical_doctor": "medical_m01", "medical_nurse": "medical_f01"}   # NPC ➔ thư mục avatar Rocketbox


def cap_to_hair(tex: np.ndarray, npc: str) -> np.ndarray:
    """Mũ bơi đỏ (người quét đội mũ) ➔ tóc: mảng tóc lấy từ head_color của chính avatar Rocketbox (tóc bạc cho người già)."""
    hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Mũ: đỏ hồng bão hoà (H 166–179, S > 170); da H 7–12 / S < 140, môi S < 175 ➔ ngưỡng H ≥ 163 & S ≥ 165.
    cap = ((h >= 163) & (s_ >= 165) & (v > 40)).astype(np.uint8)
    cap = cv2.morphologyEx(cap, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cap = cv2.morphologyEx(cap, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    rb = cv2.imread(str(PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "models" / RB_LOOK_DIR.get(npc, npc)
                        / "textures" / "head_color.jpg"))
    if rb is None or cap.sum() == 0:
        return tex
    H, W = rb.shape[:2]
    # Mảng tóc: cửa sổ trong nửa trên texture Rocketbox không dính nền đen ngoài đảo UV (khuyết chữ V ở đỉnh), tối nhất
    # (tóc thường tối hơn da; tóc bạc vẫn tối hơn nền tường) ➔ tránh lấy nhầm da trán.
    ph, pw = int(0.12 * H), int(0.16 * W)
    best = None
    for y in range(0, int(0.45 * H) - ph, ph // 2):
        for x in range(0, W - pw, pw // 2):
            if x + pw > 0.3 * W and x < 0.7 * W:                       # giữa texture là mặt / trán ➔ chỉ lấy hai bên đầu
                continue
            win = rb[y:y + ph, x:x + pw]
            gray = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
            if (gray < 12).mean() > 0.03:
                continue
            hsv_w = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
            skin = ((hsv_w[..., 0] < 25) & (hsv_w[..., 1] > 60)).mean()          # cam / da
            score = skin + gray.mean() / 255.0 * 0.3
            if best is None or score < best[0]:
                best = (score, win)
    if best is None:
        return tex
    patch = best[1]
    reps = (tex.shape[0] // patch.shape[0] + 1, tex.shape[1] // patch.shape[1] + 1, 1)
    hair = np.tile(patch, reps)[:tex.shape[0], :tex.shape[1]]
    a = cv2.GaussianBlur(cap.astype(np.float32), (0, 0), 6)[..., None]
    return (tex * (1 - a) + hair * a).astype(np.uint8)


def main() -> int:
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]                 # landmark 68 điểm ➔ chỉ số đỉnh TU (v1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    for npc, pid in MAPPING.items():
        src = FS / "TU-Model" / str(pid) / "models_reg"
        v, vt, fv, ft = read_obj(src / "1_neutral.obj")
        eye_a, eye_b = v[lm10[36:42]].mean(0), v[lm10[42:48]].mean(0)
        mid, eye_d = (eye_a + eye_b) / 2, float(np.linalg.norm(eye_b - eye_a))
        n0 = len(fv)
        fv, ft = cut_eye_holes(v, fv, ft, lm10)
        key: dict[tuple[int, int], int] = {}
        pos, uvs, idx = [], [], []
        for tv, tt in zip(fv, ft):
            for a, t in zip(tv, tt):
                k = (int(a), int(t))
                if k not in key:
                    key[k] = len(pos)
                    pos.append((v[a] - mid) / eye_d)
                    uvs.append((vt[t, 0], 1.0 - vt[t, 1]))
                idx.append(key[k])
        tri = np.asarray(idx).reshape(-1, 3)[:, [0, 2, 1]]           # Godot: mặt trước theo chiều kim đồng hồ
        # Nhãn cầu (Godot tự dựng): tâm sau mép mí ~ (bán kính − 1.5 mm), bán kính 12 mm; đơn vị khoảng cách hai mắt.
        eyes = []
        for ring in (v[lm10[36:42]], v[lm10[42:48]]):
            c = ring.mean(0) - mid
            c[2] -= EYEBALL_R_MM - 1.5
            eyes.append((c / eye_d).round(5).tolist())
        data = {"unit": "eye_distance", "eye_dist_mm": eye_d, "facescape_id": pid,
                "eyes": eyes, "eye_radius": round(EYEBALL_R_MM / eye_d, 5),
                "nose_tip": ((v[lm10[30]] - mid) / eye_d).round(5).tolist(),
                "vertices": np.asarray(pos, np.float32).round(5).ravel().tolist(),
                "uvs": np.asarray(uvs, np.float32).round(6).ravel().tolist(),
                "indices": tri.ravel().tolist()}
        (OUT / f"{npc}.json").write_text(json.dumps(data), encoding="utf-8")
        tex = cv2.resize(cv2.imread(str(src / "1_neutral.jpg")), (TEX, TEX), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{npc}.png"), cap_to_hair(tex, npc))
        print(f"{npc:20s} ⇐ FaceScape {pid:3d}  verts={len(pos)}  tris={len(tri)}  eye_d={eye_d:.1f} mm  "
              f"lỗ mắt: bỏ {n0 - len(fv)} tam giác")
    return 0


if __name__ == "__main__":
    sys.exit(main())
