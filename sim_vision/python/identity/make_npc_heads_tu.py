"""Đầu 3D quét thật (FaceScape TU-Model, mặt trung tính) cho NPC: thay cả lưới đầu Rocketbox để xem thử.

FaceScape (NJU): chỉ nghiên cứu phi thương mại, không phân phối, không công bố ảnh render (trừ publishable list).
Dữ liệu ở models/facescape/TU-Model/<id>/models_reg/1_neutral.{obj,jpg} (.gitignore); đầu ra cũng .gitignore.
Người được quét đội mũ bơi (che tóc) ➔ đỉnh đầu là mũ, không phải tóc.

Chạy: .venv/bin/python -m identity.make_npc_heads_tu
      .venv/bin/python -m identity.make_npc_heads_tu --scan <data/scans/x/tu> <npc> [--keep-eyes]   (bản quét điện thoại ➔ npc_heads_scan/)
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
NECK_EXTEND_MM = 75.0   # đùn đáy cổ bản quét xuống chừng này (cắm vào cổ áo Rocketbox)
NECK_RINGS = 4          # số vòng cổ đùn (Godot uốn dần theo cổ Rocketbox)
NECK_FADE_MM = 30.0     # texture cổ dưới cằm: pha dần sang màu da khuôn mặt trong chừng này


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


def extend_neck(v: np.ndarray, fv: np.ndarray, ft: np.ndarray, vt: np.ndarray):
    """Đùn vòng biên đáy cổ (vòng biên có y thấp nhất) xuống NECK_EXTEND_MM thành NECK_RINGS vòng ➔ một lưới liền với đầu
    quét. Godot (NpcFace.attach_3d) kéo mỗi vòng về mặt cắt cổ Rocketbox cùng độ cao theo trọng số neck_w (vòng trên giữ dáng
    cổ quét, vòng dưới trùng cổ Rocketbox ➔ loe ra gáy / vai, không thành cột trụ). uv đỉnh mới = uv đỉnh biên (texel biên
    đã pha thành da trơn; không nội suy uv tới chỗ khác: dải cổ sẽ lấy mẫu texel nằm giữa — viền hàm — thành vệt).
    Trả (v, fv, ft, vt, neck_w) với neck_w[i] ∈ [0, 1] theo đỉnh lưới."""
    count: dict[tuple[int, int], int] = {}
    owner: dict[tuple[int, int], tuple[int, int]] = {}
    for tv, tt in zip(fv, ft):
        for i in range(3):
            a, b = int(tv[i]), int(tv[(i + 1) % 3])
            count[(min(a, b), max(a, b))] = count.get((min(a, b), max(a, b)), 0) + 1
            owner[(a, b)] = (int(tt[i]), int(tt[(i + 1) % 3]))
    bnd = [(a, b) for (a, b) in owner if count[(min(a, b), max(a, b))] == 1]
    nxt = {a: b for a, b in bnd}
    loops, seen = [], set()
    for a0, _ in bnd:
        if a0 in seen:
            continue
        loop, a = [], a0
        while a not in seen and a in nxt:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        loops.append(loop)
    loop = min((L for L in loops if len(L) > 20), key=lambda L: v[L, 1].mean())
    y0 = v[loop, 1].min()
    neck_w = [0.0] * len(v)
    add_v = []
    prev = {a: a for a in loop}                                        # vòng trước (vòng 0 = biên quét)
    add_fv, add_ft = [], []
    for k in range(1, NECK_RINGS + 1):
        frac = k / NECK_RINGS
        cur = {}
        for a in loop:
            p = v[a].copy()
            p[1] = v[a, 1] + (y0 - NECK_EXTEND_MM - v[a, 1]) * frac
            cur[a] = len(v) + len(add_v)
            add_v.append(p)
            neck_w.append(frac)
        for a in loop:
            b = nxt[a]
            ta, tb = owner[(a, b)]
            add_fv += [[prev[b], prev[a], cur[a]], [prev[b], cur[a], cur[b]]]   # cùng chiều tam giác kề (cạnh b→a)
            add_ft += [[tb, ta, ta], [tb, ta, tb]]
        prev = cur
    return np.vstack([v, add_v]), np.vstack([fv, add_fv]), np.vstack([ft, add_ft]), vt, np.asarray(neck_w)


def remove_scan_markers(tex: np.ndarray) -> np.ndarray:
    """Hai chấm marker lúc quét (trắng + quầng hồng) ở hai bên cổ: cùng giàn chụp, cùng lưới ➔ luôn quanh uv (0.272, 0.716) /
    (0.728, 0.716), lệch ±0.02 giữa các người (đo trên id 8, 14, 31, 43, 57). Inpaint vòng tròn bán kính 6% (nếu không xoá,
    cổ đùn dài kéo chúng thành vệt)."""
    H, W = tex.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for cx, cy in ((0.272, 0.716), (0.728, 0.716)):
        cv2.circle(mask, (int(cx * W), int(cy * H)), int(0.06 * W), 1, -1)
    return cv2.inpaint(tex, mask, 25, cv2.INPAINT_TELEA)


def fix_neck_texture(tex: np.ndarray, v, vt, fv, ft, chin_y: float, dark_band: bool = True) -> np.ndarray:
    """Phần cổ dưới cằm bản quét (máy không bắt được, texture tối / mờ) ➔ pha dần sang màu da khuôn mặt, giữ chi tiết."""
    H, W = tex.shape[:2]
    w = np.zeros((H, W), np.float32)
    cy = v[fv].mean(1)[:, 1]
    for tri_t, y in zip(ft, cy):
        a = np.clip((chin_y - y) / NECK_FADE_MM, 0.0, 1.0)
        if a <= 0:
            continue
        pts = np.stack([vt[tri_t, 0] * (W - 1), (1.0 - vt[tri_t, 1]) * (H - 1)], 1).astype(np.int32)
        cv2.fillConvexPoly(w, pts, float(a))
    w = cv2.GaussianBlur(w, (0, 0), 6)[..., None]
    face = tex[int(0.30 * H):int(0.55 * H), int(0.25 * W):int(0.75 * W)]
    skin = skin_median(face).astype(np.float32)
    # Dải cổ dưới hàm (60–85% chiều cao UV): tóc thật lọt khỏi mũ / bóng tối ➔ vệt cong trên cổ. Điểm tối hơn hẳn da ➔
    # pha về da (mạnh dần theo độ tối), cộng vào trọng số pha dưới cằm.
    lum = cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY).astype(np.float32)
    skin_l = float(cv2.cvtColor(skin.astype(np.uint8)[None, None], cv2.COLOR_BGR2GRAY)[0, 0])
    dark = np.clip((0.75 * skin_l - lum) / (0.35 * skin_l), 0.0, 1.0)
    band = np.zeros_like(dark)
    if dark_band:                                                       # bản quét điện thoại: tóc gáy thật, giữ
        band[int(0.60 * H):int(0.85 * H)] = 1.0
    dark = cv2.GaussianBlur(dark * band, (0, 0), 8)[..., None]
    w = np.maximum(w, dark)
    t = tex.astype(np.float32)
    detail = t - cv2.GaussianBlur(t, (0, 0), 12)
    target = skin + 0.5 * detail * np.clip(2.0 * (1.0 - w), 0.0, 1.0)     # sâu dưới cằm: bỏ hẳn chi tiết (vệt tối quét lỗi)
    out = np.clip(t * (1 - w) + target * w, 0, 255).astype(np.float32)
    # Vùng pha gần hết (đáy cổ, texel bị kéo dài trên phần đùn) ➔ làm mờ mạnh: hết sọc dọc.
    deep = np.clip((w - 0.6) / 0.3, 0.0, 1.0)
    out = out * (1 - deep) + cv2.GaussianBlur(out, (0, 0), 25) * deep
    return np.clip(out, 0, 255).astype(np.uint8)


RB_LOOK_DIR = {"medical_doctor": "medical_m01", "medical_nurse": "medical_f01",     # NPC ➔ thư mục avatar Rocketbox
               "patient_f08": "patient_f14", "nhat_v2": "human_m06"}                 # thân F08 (tóc dài) ➔ F14 (bob ngắn)


def skin_median(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] < 25) & (hsv[..., 1] > 40) & (hsv[..., 1] < 200) & (hsv[..., 2] > 60)
    return np.median(bgr[m], axis=0) if m.sum() > 100 else np.median(bgr.reshape(-1, 3), axis=0)


def neck_tint(tu_tex: np.ndarray, npc: str) -> list[float]:
    """Hệ số nhân RGB cho cổ Rocketbox (giữ lại vì cổ bản quét bị cắt ngắn) ➔ cùng màu da với mặt quét."""
    H, W = tu_tex.shape[:2]
    tu = skin_median(tu_tex[int(0.30 * H):int(0.55 * W), int(0.25 * W):int(0.75 * W)])
    rb = cv2.imread(str(PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "models" / RB_LOOK_DIR.get(npc, npc)
                        / "textures" / "head_color.jpg"))
    if rb is None:
        return [1.0, 1.0, 1.0]
    h2, w2 = rb.shape[:2]
    rbs = skin_median(rb[int(0.56 * h2):int(0.68 * h2), int(0.40 * w2):int(0.60 * w2)])
    return np.clip(tu / np.maximum(rbs, 1.0), 0.4, 1.8)[::-1].round(3).tolist()          # BGR ➔ RGB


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


def build_head(npc: str, src, out_dir, label, lm10, scan: bool = False, keep_eyes: bool = False) -> None:
    """src = thư mục chứa 1_neutral.{obj,jpg} topology TU (TU-Model gốc, hoặc bản quét điện thoại qua scan/scan_to_tu.py).
    scan=True: không có mũ bơi / marker giàn quét ➔ bỏ cap_to_hair, remove_scan_markers, giữ tóc gáy thật.
    keep_eyes=True: không khoét mắt / không nhãn cầu, giữ mắt thật trên texture (người đeo kính: kính dựng thành vỏ
    dính mặt, nhãn cầu sau tròng kính trông trợn)."""
    v, vt, fv, ft = read_obj(src / "1_neutral.obj")
    eye_a, eye_b = v[lm10[36:42]].mean(0), v[lm10[42:48]].mean(0)
    mid, eye_d = (eye_a + eye_b) / 2, float(np.linalg.norm(eye_b - eye_a))
    n0 = len(fv)
    if not keep_eyes:
        fv, ft = cut_eye_holes(v, fv, ft, lm10)
    chin_y = float(v[lm10[8], 1])
    n_v0 = len(v)
    orig = (v, vt, fv, ft)                                             # mask pha màu cổ: chỉ tam giác quét gốc
    v, fv, ft, vt, neck_w = extend_neck(v, fv, ft, vt)               # cổ bản quét ngắn ➔ đùn xuống, Godot uốn theo cổ RB
    key: dict[tuple[int, int], int] = {}
    pos, uvs, idx, nw = [], [], [], []
    for tv, tt in zip(fv, ft):
        for a, t in zip(tv, tt):
            k = (int(a), int(t))
            if k not in key:
                key[k] = len(pos)
                pos.append((v[a] - mid) / eye_d)
                uvs.append((vt[t, 0], 1.0 - vt[t, 1]))
                nw.append(float(neck_w[a]))
            idx.append(key[k])
    tri = np.asarray(idx).reshape(-1, 3)[:, [0, 2, 1]]           # Godot: mặt trước theo chiều kim đồng hồ
    # Nhãn cầu (Godot tự dựng): tâm sau mép mí ~ (bán kính − 1.5 mm), bán kính 12 mm; đơn vị khoảng cách hai mắt.
    eyes = []
    for ring in ([] if keep_eyes else (v[lm10[36:42]], v[lm10[42:48]])):
        c = ring.mean(0) - mid
        c[2] -= EYEBALL_R_MM - 1.5
        eyes.append((c / eye_d).round(5).tolist())
    tex_src = cv2.imread(str(src / "1_neutral.jpg"))
    data = {"unit": "eye_distance", "eye_dist_mm": eye_d, "facescape_id": label,
            "neck_tint": neck_tint(tex_src, npc),
            "eyes": eyes,
            "neck_w": np.round(nw, 3).tolist(), "eye_radius": round(EYEBALL_R_MM / eye_d, 5),
            "nose_tip": ((v[lm10[30]] - mid) / eye_d).round(5).tolist(),
            "vertices": np.asarray(pos, np.float32).round(5).ravel().tolist(),
            "uvs": np.asarray(uvs, np.float32).round(6).ravel().tolist(),
            "indices": tri.ravel().tolist()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{npc}.json").write_text(json.dumps(data), encoding="utf-8")
    tex = cv2.resize(tex_src, (TEX, TEX), interpolation=cv2.INTER_AREA)
    if not scan:
        tex = remove_scan_markers(tex)
    tex = fix_neck_texture(tex, *orig, chin_y, dark_band=not scan)
    cv2.imwrite(str(out_dir / f"{npc}.png"), tex if scan else cap_to_hair(tex, npc))
    print(f"{npc:20s} ⇐ {label}  verts={len(pos)}  tris={len(tri)}  eye_d={eye_d:.1f} mm  "
          f"lỗ mắt / cổ: {len(fv) - n0:+d} tam giác, {len(v) - n_v0:+d} đỉnh")


SCAN_OUT = PROJECT_ROOT / "sim_vision" / "godot" / "assets" / "textures" / "npc_heads_scan"


def main() -> int:
    """Không tham số: 10 NPC ⇐ FaceScape TU. `--scan <thư_mục topology TU> <npc>`: bản quét điện thoại ➔ npc_heads_scan/."""
    bm = np.load(FS / "facescape_bm_v1.6_847_50_52_id_front.npz", allow_pickle=True)
    lm10 = bm["vert_16to10_dict"][bm["lm_list_v16"]]                 # landmark 68 điểm ➔ chỉ số đỉnh TU (v1.0)
    if len(sys.argv) >= 4 and sys.argv[1] == "--scan":
        from pathlib import Path
        src = Path(sys.argv[2]).resolve()
        build_head(sys.argv[3], src, SCAN_OUT, f"scan:{src.parent.name}", lm10, scan=True, keep_eyes="--keep-eyes" in sys.argv)
        return 0
    for npc, pid in MAPPING.items():
        build_head(npc, FS / "TU-Model" / str(pid) / "models_reg", OUT, pid, lm10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
