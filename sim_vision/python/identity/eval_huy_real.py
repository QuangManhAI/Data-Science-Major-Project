"""Khoảng chênh sim–thật của digital twin Huy: twin Godot (đầu + thân quét) vs ảnh thật CÙNG người, cùng khoảng cách ×
hướng nhìn, qua đúng các model của robot (YOLO phát hiện người, YuNet thấy mặt, SFace mặt, OSNet toàn thân).

Ảnh thật (điện thoại, 4608×3456) ➔ thu nhỏ để người có đúng cỡ pixel như camera robot Godot (FOV dọc 70°, 640×480,
f = 342.8 px) ở khoảng cách ghi trên nhãn: s(d) = F_ROBOT / F_PHONE · (d + D_OFF) / d. F_PHONE và D_OFF (nhãn đo từ
vạch đứng, điện thoại lùi sau vạch) fit từ chiều cao box YOLO của chính bộ ảnh: h = F_PHONE · H / (d + D_OFF).

Mỗi ô (khoảng cách × hướng): thật vs sim về phát hiện, cỡ, và độ giống. Độ giống so với ảnh THẬT ghi nhớ (2 m nhìn
thẳng): thật→thật là mốc; sim→thật thấp hơn bao nhiêu = gap. Thêm cos ghép cặp thật(d,v) ↔ sim(d,|v|).

    python -m identity.eval_huy_real <capture_dir> <real_jpg_dir> [--npc patient_m02] [--out md]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from identity.eval_capture import ENROLL_DIST_M, PERSON_CLASSES, YOLO_CONF, YOLO_PATH
from identity.eval_faces import SFACE_THR
from identity.models import FaceModel, FaceRecognizer, ReidModel

F_ROBOT = 240.0 / np.tan(np.radians(35.0))     # camera robot: FOV dọc 70°, cao 480 px
H_PERSON = 1.80                                 # chiều cao box người (m)
VIEW_GROUPS = {"trước (0/±45°)": (0, 45), "ngang (±90°)": (90, 90), "sau (180°)": (135, 180)}


def group_of(v: float) -> str:
    a = abs(v)
    return next(k for k, (lo, hi) in VIEW_GROUPS.items() if lo <= a <= hi)


def largest_box(yolo, img):
    r = yolo.predict(img, conf=YOLO_CONF, classes=list(PERSON_CLASSES), verbose=False)[0]
    b = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
    return max(b, key=lambda q: (q[3] - q[1]) * (q[2] - q[0])) if len(b) else None


def features(img, b, fm, fr, reid) -> dict:
    row = {"detected": b is not None, "face": False, "face_px": 0.0, "box_h": 0.0}
    if b is None:
        return row
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    row["box_h"] = float(y2 - y1)
    row["body"] = reid.embed([img[max(y1, 0):y2, max(x1, 0):x2]])[0]
    faces = [f for f in fm.detect(img)
             if x1 <= f.box[0] + f.box[2] / 2 <= x2 and y1 <= f.box[1] + f.box[3] / 2 <= y1 + 0.5 * (y2 - y1)]
    if faces:
        f = max(faces, key=lambda q: q.score)
        row.update(face=True, face_px=f.box[3], face_emb=fr.embed(img, f))
    return row


def calibrate(files, yolo) -> tuple[float, float]:
    """Fit h = F·H/(d + δ) trên ảnh d ≥ 2 m (1 m: người bị cắt khung)."""
    pts = []
    for f in files:
        d = float(re.search(r"_d([\d.]+)_", f.name).group(1))
        if d < 2:
            continue
        im = cv2.imread(str(f))
        s = 0.25
        b = largest_box(yolo, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        if b is not None:
            pts.append((d, (b[3] - b[1]) / s))
    d, h = np.array(pts).T
    best = None
    for off in np.linspace(-0.5, 1.5, 401):
        k = np.median(h * (d + off))
        err = np.mean((h - k / (d + off)) ** 2 / h ** 2)
        if best is None or err < best[0]:
            best = (err, off, k / H_PERSON)
    return best[2], best[1]


def real_set(real_dir: Path, fm, fr, reid, yolo) -> tuple[pd.DataFrame, float, float]:
    files = sorted(real_dir.glob("*.jpg"))
    f_phone, d_off = calibrate(files, yolo)
    rows = []
    for f in files:
        m = re.search(r"_d([\d.]+)_v([+-](?:180|90|45|0))", f.name)
        d, v = float(m.group(1)), float(m.group(2))
        im = cv2.imread(str(f))
        s = F_ROBOT / f_phone * (d + d_off) / d
        img = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rows.append({"file": f.name, "distance_m": d, "view_deg": v, "src": "real",
                     **features(img, largest_box(yolo, img), fm, fr, reid)})
    return pd.DataFrame(rows), f_phone, d_off


def sim_set(cap: Path, npc: str, fm, fr, reid, yolo, others: bool = False) -> pd.DataFrame:
    import json
    rows = []
    for l in (cap / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(l)
        if (m["identity"] == npc) == others or m["pose"] != "idle" or abs(m["view_deg"]) == 135:
            continue
        img = cv2.imread(str(cap / m["file"]))
        rows.append({"file": m["file"], "distance_m": m["distance_m"], "view_deg": m["view_deg"], "src": "sim",
                     **features(img, largest_box(yolo, img), fm, fr, reid)})
    return pd.DataFrame(rows)


def cos_to(df: pd.DataFrame, col: str, ref: np.ndarray) -> pd.Series:
    return df[col].apply(lambda x: float(x @ ref) if isinstance(x, np.ndarray) else np.nan) if col in df else pd.Series(np.nan, df.index)


def mean_emb(df: pd.DataFrame, col: str) -> np.ndarray:
    e = np.stack([x for x in df[col] if isinstance(x, np.ndarray)]).mean(0)
    return e / np.linalg.norm(e)


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("capture", type=Path)
    a.add_argument("real", type=Path)
    a.add_argument("--npc", default="patient_m02")
    a.add_argument("--out", type=Path)
    a.add_argument("--strangers", type=Path, help="capture có 9 NPC lạ (mặc định = capture)")
    args = a.parse_args(sys.argv[1:] if argv is None else argv)
    from ultralytics import YOLO

    yolo, fm, fr, reid = YOLO(str(YOLO_PATH)), FaceModel(0.6), FaceRecognizer(), ReidModel("x0_25")
    real, f_phone, d_off = real_set(args.real, fm, fr, reid, yolo)
    sim = sim_set(args.capture, args.npc, fm, fr, reid, yolo)
    enr_r = real[(real.distance_m == ENROLL_DIST_M) & (real.view_deg == 0)]
    enr_s = sim[(sim.distance_m == ENROLL_DIST_M) & (sim.view_deg == 0)]
    ref = {("real", c): mean_emb(enr_r, c) for c in ("body", "face_emb")}
    ref |= {("sim", c): mean_emb(enr_s, c) for c in ("body", "face_emb")}
    for df in (real, sim):
        df["grp"] = df.view_deg.map(group_of)
        df["av"] = df.view_deg.abs()
        for c, t in (("body", "b"), ("face_emb", "f")):
            df[f"{t}_vs_real"] = cos_to(df, c, ref[("real", c)])
            df[f"{t}_vs_sim"] = cos_to(df, c, ref[("sim", c)])
    pr_r = real[~real.file.isin(enr_r.file)]
    pr_s = sim[~sim.file.isin(enr_s.file)]
    # ghép cặp thân: ảnh thật (d, v) ↔ trung bình sim cùng (d, |v|)
    pair = []
    for _, r in real[real.detected].iterrows():
        s = sim[(sim.distance_m == r.distance_m) & (sim.av == abs(r.view_deg)) & sim.detected]
        if len(s):
            pair.append({"distance_m": r.distance_m, "grp": r.grp, "cos": float(np.mean([r.body @ e for e in s.body]))})
    pair = pd.DataFrame(pair)
    D = sorted(real.distance_m.unique())
    pc = lambda x: f"{x.mean():.0%}" if len(x) else "–"
    md = lambda x: f"{np.nanmedian(x):.2f}" if np.isfinite(x).any() else "–"
    L = [f"# Gap sim–thật: Huy twin Godot vs Huy ngoài đời", "",
         f"Thật: {len(real)} ảnh điện thoại (đứng; 1–6 m × 0/±45/±90/180°), co về độ phân giải góc camera robot (640×480, "
         f"FOV dọc 70°; f điện thoại fit = {f_phone:.0f} px, nhãn khoảng cách lệch {d_off:+.2f} m). Sim: {len(sim)} frame "
         f"twin (đầu + thân quét, đứng, cùng lưới), camera robot hành lang tầng 1. Model của robot, không fine-tune. "
         f"Mốc ghi nhớ: trung bình embedding ảnh {ENROLL_DIST_M:.0f} m nhìn thẳng (thật / sim).", "",
         "## 1. Phát hiện & cỡ (thật / sim)", "",
         "| m | YOLO thấy người | cao người (px) | YOLO conf | thấy mặt (trước) | cỡ mặt (px) | YuNet score |",
         "|---|---|---|---|---|---|---|"]
    for d in D:
        r, s = real[real.distance_m == d], sim[sim.distance_m == d]
        rf, sf = r[r.av <= 45], s[s.av <= 45]
        L.append(f"| {d:.1f} | {pc(r.detected)} / {pc(s.detected)} | {r[r.detected].box_h.median():.0f} / {s[s.detected].box_h.median():.0f} "
                 f"| – | {pc(rf.face)} / {pc(sf.face)} | {rf[rf.face].face_px.median():.0f} / {sf[sf.face].face_px.median():.0f} | – |")
    L += ["", "## 2. Mặt (SFace, chỉ ảnh thấy mặt) — cos tới mặt ghi nhớ", "",
          "Ngưỡng nhận người của SFace: 0.363. **gap = thật→thật − sim→thật** (twin giống Huy thật kém ảnh thật bao nhiêu).", "",
          "| m | thật→thật | sim→thật | gap | sim→sim | thật→sim |", "|---|---|---|---|---|---|"]
    for d in D:
        r, s = pr_r[(pr_r.distance_m == d) & pr_r.face], pr_s[(pr_s.distance_m == d) & pr_s.face]
        rr, sr = np.nanmedian(r.f_vs_real) if len(r) else np.nan, np.nanmedian(s.f_vs_real) if len(s) else np.nan
        L.append(f"| {d:.1f} | {rr:.2f} (n={len(r)}) | {sr:.2f} (n={len(s)}) | {rr - sr:+.2f} | {md(s.f_vs_sim)} | {md(r.f_vs_sim)} |")
    L += ["", "## 3. Toàn thân (OSNet) — cos tới thân ghi nhớ, theo hướng", "",
          "Ô = thật→thật / sim→thật (gap). OSNet x0.25 MSMT17: hai ảnh cùng người thường > ~0.6, khác người ~0.3–0.5.", "",
          "| m | " + " | ".join(VIEW_GROUPS) + " |", "|" + "---|" * (1 + len(VIEW_GROUPS))]
    for d in D:
        cells = []
        for g in VIEW_GROUPS:
            r = pr_r[(pr_r.distance_m == d) & (pr_r.grp == g) & pr_r.detected]
            s = pr_s[(pr_s.distance_m == d) & (pr_s.grp == g) & pr_s.detected]
            if len(r) and len(s):
                rr, sr = np.nanmedian(r.b_vs_real), np.nanmedian(s.b_vs_real)
                cells.append(f"{rr:.2f} / {sr:.2f} ({rr - sr:+.2f})")
            else:
                cells.append("–")
        L.append(f"| {d:.1f} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Ghép cặp thân: ảnh thật (d, v) ↔ sim cùng (d, |v|)", "",
          "| m | " + " | ".join(VIEW_GROUPS) + " | sim→sim cùng ô (mốc trên) |", "|" + "---|" * (2 + len(VIEW_GROUPS))]
    for d in D:
        cells = [md(pair[(pair.distance_m == d) & (pair.grp == g)].cos) if len(pair) else "–" for g in VIEW_GROUPS]
        s = pr_s[(pr_s.distance_m == d) & pr_s.detected]
        L.append(f"| {d:.1f} | " + " | ".join(cells) + f" | {md(s.b_vs_sim)} |")
    # ---- 5. nhận diện: tỉ lệ frame robot NHẬN RA Huy (đầu-cuối: YOLO thấy người ➔ mặt / thân vượt ngưỡng)
    imp = sim_set(args.strangers or args.capture, args.npc, fm, fr, reid, yolo, others=True)
    thr_b = {k: float(np.nanpercentile(cos_to(imp[imp.detected], "body", ref[(k, "body")]), 99)) for k in ("real", "sim")}
    far_f = {k: float(np.mean(cos_to(imp[imp.face], "face_emb", ref[(k, "face_emb")]) >= SFACE_THR)) for k in ("real", "sim")}
    prot = {"thật→thật": (pr_r, "real"), "sim→thật": (pr_r, "sim"), "thật→sim": (pr_s, "real"), "sim→sim": (pr_s, "sim")}

    def rec(df, k):
        f_ok = df.detected & df.face & (df[f"f_vs_{k}"] >= SFACE_THR)
        b_ok = df.detected & (df[f"b_vs_{k}"] >= thr_b[k])
        return f_ok, b_ok
    L += ["", "## 5. Nhận diện Huy — tỉ lệ frame robot nhận ra (đầu-cuối)", "",
          "Ghi nhớ = ảnh 2 m nhìn thẳng của bên TRƯỚC mũi tên, thử trên ảnh của bên SAU. Một frame được tính là nhận đúng khi: "
          "YOLO thấy người, rồi **mặt**: YuNet thấy mặt trong box và SFace cos ≥ 0.363; **thân**: OSNet cos ≥ ngưỡng FAR 1% "
          f"(đặt trên 9 NPC lạ trong sim: ghi nhớ thật {thr_b['real']:.2f}, ghi nhớ sim {thr_b['sim']:.2f}); "
          "**mặt|thân**: một trong hai. "
          f"Mặt: người lạ vượt 0.363 = {far_f['real']:.1%} (ghi nhớ thật) / {far_f['sim']:.1%} (ghi nhớ sim).", "",
          "### Nhìn trước (0/±45°): mặt / thân / mặt|thân", "",
          "| m | " + " | ".join(prot) + " |", "|" + "---|" * (1 + len(prot))]
    for d in D:
        cells = []
        for name, (df, k) in prot.items():
            x = df[(df.distance_m == d) & (df.av <= 45)]
            f_ok, b_ok = rec(x, k)
            cells.append(f"{pc(f_ok)} / {pc(b_ok)} / {pc(f_ok | b_ok)} (n={len(x)})" if len(x) else "–")
        L.append(f"| {d:.1f} | " + " | ".join(cells) + " |")
    L += ["", "### Mọi hướng (ngang, sau: chỉ còn thân): thân / mặt|thân", "",
          "| m | " + " | ".join(prot) + " |", "|" + "---|" * (1 + len(prot))]
    for d in D:
        cells = []
        for name, (df, k) in prot.items():
            x = df[df.distance_m == d]
            f_ok, b_ok = rec(x, k)
            cells.append(f"{pc(b_ok)} / {pc(f_ok | b_ok)} (n={len(x)})" if len(x) else "–")
        L.append(f"| {d:.1f} | " + " | ".join(cells) + " |")
    L += ["", "### Tổng (mọi khoảng cách, mọi hướng)", "", "| | mặt (chỉ nhìn trước) | thân | mặt|thân |", "|---|---|---|---|"]
    for name, (df, k) in prot.items():
        f_ok, b_ok = rec(df, k)
        fr_ = df.av <= 45
        L.append(f"| {name} | {pc(f_ok[fr_])} | {pc(b_ok)} | {pc(f_ok | b_ok)} |")

    L += ["", "### Riêng từng model nhận người (có điều kiện): mặt | YuNet đã thấy mặt (nhìn trước) · thân | YOLO đã thấy người", "",
          "| m | " + " | ".join(prot) + " |", "|" + "---|" * (1 + len(prot))]
    for d in D:
        cells = []
        for name, (df, k) in prot.items():
            x = df[df.distance_m == d]
            xf, xb = x[(x.av <= 45) & x.detected & x.face], x[x.detected]
            cf = f"{(xf[f'f_vs_{k}'] >= SFACE_THR).mean():.0%} (n={len(xf)})" if len(xf) else "–"
            cb = f"{(xb[f'b_vs_{k}'] >= thr_b[k]).mean():.0%} (n={len(xb)})" if len(xb) else "–"
            cells.append(f"{cf} · {cb}")
        L.append(f"| {d:.1f} | " + " | ".join(cells) + " |")

    tot_b = np.nanmedian(pr_r[pr_r.detected].b_vs_real) - np.nanmedian(pr_s[pr_s.detected].b_vs_real)
    rf, sf = pr_r[pr_r.face & (pr_r.distance_m <= 3)], pr_s[pr_s.face & (pr_s.distance_m <= 3)]
    tot_f = np.nanmedian(rf.f_vs_real) - np.nanmedian(sf.f_vs_real)
    L += ["", f"**Tóm tắt gap** (trung vị thật→thật − sim→thật): thân {tot_b:+.2f} (mọi khoảng cách / hướng), "
          f"mặt {tot_f:+.2f} (≤ 3 m, nhìn trước).", ""]
    out = args.out or args.real.parent / "huy_sim_real_gap.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"➔ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
