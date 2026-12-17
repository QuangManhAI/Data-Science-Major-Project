"""Digital twin: đầu quét điện thoại của người thật trên NPC Godot ➔ robot có nhận ra NGƯỜI THẬT đó không?

Ghi nhớ (enroll) bằng ẢNH THẬT (frame video quét, nhìn thẳng) rồi nhận trên ảnh camera robot trong Godot
(capture_identity.gd --headsscan: twin = đầu quét, 8 NPC khác = đầu TU làm người lạ). So với:
  • ghi nhớ bằng ảnh sim (frame 2 m nhìn thẳng, như eval_faces) ➔ sim→sim;
  • thật→thật CÙNG cỡ mặt: frame thật còn lại thu nhỏ cho mặt bằng đúng cỡ mặt sim ở từng khoảng cách ➔ mốc so sánh,
    chênh lệch thật→sim với thật→thật = khoảng cách sim–real đo trên cùng một người.
Mặt: YuNet + SFace (ngưỡng 0.363). Đúng = giống người đó nhất trong 10 người VÀ ≥ ngưỡng.

    python -m identity.eval_scan_twins <capture_dir> patient_m02=<frames_dir> human_m06=<frames_dir> [--out report.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from identity.eval_capture import ENROLL_DIST_M
from identity.eval_faces import SFACE_THR, extract
from identity.models import PROJECT_ROOT, FaceModel, FaceRecognizer, l2n

N_ENROLL = 5
FRONTAL_YAW = 0.12      # |mũi − giữa hai mắt| / khoảng cách hai mắt (điểm mốc YuNet)
PROBE_YAW = 0.35        # frame thật làm mẫu thử: nhìn trước (~ ≤ 45°)
GAP_FRAMES = 10         # mẫu thử thật cách frame ghi nhớ ≥ chừng này (chỉ số frame video) ➔ không gần trùng ảnh


def yaw_proxy(raw: np.ndarray) -> float:
    re, le, nose = raw[4:6], raw[6:8], raw[8:10]
    return float((nose[0] - (re[0] + le[0]) / 2) / (np.linalg.norm(le - re) + 1e-6))


def real_faces(frames_dir: Path, fm: FaceModel) -> pd.DataFrame:
    rows = []
    for f in sorted(frames_dir.glob("*.jpg")):
        img = cv2.imread(str(f))
        s = min(1.0, 1280.0 / max(img.shape[:2]))                      # 4K ➔ ≤ 1280 (SFace căn về 112² dù sao)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        faces = fm.detect(img)
        if not faces:
            continue
        face = max(faces, key=lambda q: q.box[2] * q.box[3])
        rows.append({"file": f, "idx": int(f.stem[1:]), "img": img, "face": face, "h": face.box[3],
                     "yaw": yaw_proxy(face.raw), "score": face.score})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("capture", type=Path)
    a.add_argument("twins", nargs="+", help="npc=thư_mục_frame_thật")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "scans" / "scan_twins_eval.md")   # dữ liệu người thật ➔ .gitignore
    args = a.parse_args(sys.argv[1:] if argv is None else argv)
    twins = dict(t.split("=", 1) for t in args.twins)
    fm, fr = FaceModel(0.6), FaceRecognizer()

    df = extract(args.capture)
    enr = df[(df.pose == "idle") & (df.view_deg == 0) & (df.distance_m == ENROLL_DIST_M) & df.detected & df.face]
    g_sim = {r.identity: r.face_emb for r in enr.itertuples()}
    ids = sorted(df.identity.unique())

    # ---- ảnh thật: ghi nhớ + mẫu thử còn lại
    real_enroll, real_probe, info = {}, {}, []
    for npc, d in twins.items():
        rf = real_faces(Path(d), fm)
        fr_ = rf[rf.yaw.abs() <= FRONTAL_YAW].sort_values("score", ascending=False)
        picked = []
        for r in fr_.itertuples():
            if all(abs(r.idx - p.idx) >= 2 * GAP_FRAMES for p in picked):
                picked.append(r)
            if len(picked) == N_ENROLL:
                break
        embs = [fr.embed(p.img, p.face) for p in picked]
        real_enroll[npc] = l2n(np.mean(embs, 0))
        used = {p.idx for p in picked}
        real_probe[npc] = rf[(rf.yaw.abs() <= PROBE_YAW)
                             & rf.idx.map(lambda i: all(abs(i - u) >= GAP_FRAMES for u in used))]
        info.append(f"- **{npc}** ⇐ `{Path(d).parent.name}`: {len(rf)} frame thấy mặt, ghi nhớ {len(picked)} frame nhìn "
                    f"thẳng (mặt cao ~{np.median([p.h for p in picked]):.0f}px), {len(real_probe[npc])} frame thật làm mẫu thử")

    def rank1(emb, gallery, truth):
        s = {i: float(emb @ g) for i, g in gallery.items()}
        best = max(s, key=s.get)
        return best == truth and s[best] >= SFACE_THR, s[truth], max(v for k, v in s.items() if k != truth)

    g_real = {**g_sim, **real_enroll}
    p = df[df.detected & ~df.file.isin(enr.file)].copy()
    lines = ["# Digital twin quét điện thoại: robot nhận ra người thật trên ảnh sim?", "",
             "Camera robot Godot (1.2 m, 640×480), hành lang tầng 1. Twin = đầu quét điện thoại (người thật); "
             "8 NPC khác = đầu FaceScape TU (người lạ). YuNet + SFace, ngưỡng 0.363; đúng = top-1 trong 10 người và ≥ ngưỡng.",
             "", *info, "",
             "Cột: **sim→sim** ghi nhớ frame sim 2 m; **thật→sim** ghi nhớ ảnh thật, nhận trên sim; "
             "**thật→thật** ghi nhớ ảnh thật, nhận trên frame thật khác thu nhỏ đúng cỡ mặt sim ở khoảng cách đó "
             "(mốc: robot ngoài đời). cos = tương đồng với người đúng; cos lạ = cao nhất trong 9 người còn lại.", ""]
    summary = []
    for npc in twins:
        q = p[(p.identity == npc) & (p.view_deg.abs() <= 45)]
        lines += [f"## {npc} (nhìn trước, 0–45°, đứng + đi)", "",
                  "| m | thấy mặt sim | sim→sim | thật→sim | cos thật→sim | cos lạ | thật→thật (cùng cỡ mặt) | cos thật→thật |",
                  "|---|---|---|---|---|---|---|---|"]
        for d, g in q.groupby("distance_m"):
            gf = g[g.face]
            ss = [rank1(e, g_sim, npc) for e in gf.face_emb] if npc in g_sim else []
            rs = [rank1(e, g_real, npc) for e in gf.face_emb]
            # thật→thật: thu nhỏ frame thật cho mặt cao = trung vị cỡ mặt sim ở khoảng cách này
            px = float(gf.face_px.median()) if len(gf) else float(g.face_px[g.face_px > 0].median() or 0)
            rr = []
            if px > 0:
                for r in real_probe[npc].itertuples():
                    sc = px / r.h
                    if sc >= 1:
                        im = r.img
                    else:
                        im = cv2.resize(r.img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    fs = fm.detect(im)
                    if not fs:
                        rr.append((False, np.nan, np.nan))
                        continue
                    f = max(fs, key=lambda z: z.box[2] * z.box[3])
                    rr.append(rank1(fr.embed(im, f), g_real, npc))
            fmt = lambda xs, k: f"{np.mean([x[k] for x in xs]):.0%}" if xs else "–"
            cos = lambda xs: f"{np.nanmean([x[1] for x in xs]):.2f}" if xs else "–"
            lines.append(f"| {d:.1f} | {g.face.mean():.0%} ({px:.0f}px) | {fmt(ss, 0)} | {fmt(rs, 0)} | {cos(rs)} | "
                         f"{np.nanmean([x[2] for x in rs]) if rs else float('nan'):.2f} | "
                         f"{fmt(rr, 0)} (n={len(rr)}) | {cos(rr)} |")
            summary.append({"npc": npc, "d": d, "sim_sim": np.mean([x[0] for x in ss]) if ss else np.nan,
                            "real_sim": np.mean([x[0] for x in rs]) if rs else np.nan,
                            "real_real": np.mean([x[0] for x in rr]) if rr else np.nan})
        lines.append("")
    # người lạ có bị nhận nhầm thành twin (ghi nhớ bằng ảnh thật) không
    others = p[~p.identity.isin(list(twins)) & p.face]
    fa = {t: float(np.mean([float(e @ real_enroll[t]) >= SFACE_THR and
                            max(ids, key=lambda i: float(e @ g_real[i]) if i in g_real else -1) == t
                            for e in others.face_emb])) for t in twins}
    lines += ["## Nhận nhầm người lạ thành twin", "",
              "| twin | tỉ lệ frame người lạ (8 NPC, mọi hướng) bị nhận là twin |", "|---|---|",
              *[f"| {t} | {v:.1%} |" for t, v in fa.items()], ""]
    s = pd.DataFrame(summary)
    near = s[s.d <= 3.0]
    far = s[s.d >= 4.0]
    lines += ["## Tóm tắt (trung bình theo khoảng cách)", "", "| | sim→sim | thật→sim | thật→thật |", "|---|---|---|---|",
              f"| 1–3 m | {near.sim_sim.mean():.0%} | {near.real_sim.mean():.0%} | {near.real_real.mean():.0%} |",
              f"| 4–6 m | {far.sim_sim.mean():.0%} | {far.real_sim.mean():.0%} | {far.real_real.mean():.0%} |", ""]
    md = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
