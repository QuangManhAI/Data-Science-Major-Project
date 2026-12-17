"""Improving twin-only enrollment (follow-up of twin_identity_eval.py). Same people, same probes.

Variants, each changes ONE thing vs the baseline (3 twin frames at 2 m, |view| <= 45, mean):
  dist   distance-matched enrollment: the gallery entry used for a probe is the mean of the twin's
         frames at the probe's distance (|view| <= 45). On the robot the distance comes from its
         depth sensor; here the grid's distance label stands in for it. Uses existing Godot renders.
  snorm  symmetric score normalisation (S-norm) against a cohort of 8 generic Godot NPCs: each raw
         cosine is z-scored by the probe's and the gallery's score distribution vs the cohort
         (the gallery side can change rank-1).
  pnorm  probe-side z-norm only (same cohort): rank-1 unchanged, targets stranger rejection.
  aug    the 3 enrollment crops are augmented to look like real phone/robot camera images
         (darker, backlit, low contrast, blur, noise, JPEG); embeddings of originals + augmented
         are averaged.
  all    dist + aug + snorm.
Body = OSNet x0.25, face = SFace; "fused" = face if a face is found and matches >= 0.363, else body.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import twin_identity_eval as T  # noqa: E402

OUT = T.ROOT / "experiments/vision_real_first/eval/twin_identity_improve.json"
RNG = np.random.default_rng(0)
DISTS = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def augment(bgr: np.ndarray, k: int) -> list[np.ndarray]:
    out = []
    for _ in range(k):
        x = bgr.astype(np.float32) / 255.0
        x = x * RNG.uniform(0.35, 1.0)                                  # exposure
        x = np.clip((x - 0.5) * RNG.uniform(0.6, 1.1) + 0.5, 0, 1)      # contrast
        x = x ** RNG.uniform(0.8, 1.6)                                  # gamma
        if RNG.random() < 0.5:                                          # backlight: bright top/side glow
            h, w = x.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            cx, cy = RNG.uniform(0, w), RNG.uniform(0, h * 0.3)
            glow = np.exp(-(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) / 0.08)[..., None]
            x = np.clip(x + glow * RNG.uniform(0.2, 0.6), 0, 1)
        x = (x * 255).astype(np.uint8)
        if RNG.random() < 0.6:
            x = cv2.GaussianBlur(x, (0, 0), RNG.uniform(0.5, 1.8))
        x = np.clip(x.astype(np.float32) + RNG.normal(0, RNG.uniform(2, 10), x.shape), 0, 255).astype(np.uint8)
        _, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(RNG.integers(25, 70))])
        out.append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
    return out


def mean_body(reid, crops):
    return T.l2(reid.embed(crops).mean(0)) if crops else None


def mean_face(crops):
    v = [f for f in (T.face_emb(c) for c in crops) if f is not None]
    return T.l2(np.mean(v, 0)) if v else None


def main() -> None:
    sim_det, real_det, reid = YOLO(str(T.SIM_DET)), YOLO(str(T.REAL_DET)), T.ReidModel("x0_25")
    people = list(T.TWINS)
    twin_crops = defaultdict(dict)   # person -> (dist, ang) -> crop
    for who, (_, (sdir, pre)) in T.TWINS.items():
        for f, dist, ang, c in T.sim_items(sdir, pre):
            cr = T.crop_sim(sim_det, cv2.imread(str(f)), c)
            if cr is not None:
                twin_crops[who][(dist, ang)] = cr
    npc_crops = {}
    for npc in T.NPCS:
        npc_crops[npc] = [cr for f, d, a, c in T.sim_items(T.NPC_DIR, npc + "_")
                          if (cr := T.crop_sim(sim_det, cv2.imread(str(f)), c)) is not None]
    probes = []  # who, is_twin, dist, ang, body, face
    for who, (real_dirs, _) in T.TWINS.items():
        for f, dist, ang, src in T.real_items(real_dirs):
            if T.is_enroll(dist, ang):
                continue
            cr = T.crop_real(real_det, T.load_bgr(f))
            if cr is not None:
                probes.append([who, True, dist, ang, cr])
    for who, dirs in T.STRANGERS.items():
        for f, dist, ang, src in T.real_items(dirs):
            cr = T.crop_real(real_det, T.load_bgr(f))
            if cr is not None:
                probes.append([who, False, dist, ang, cr])
    PB = reid.embed([p[4] for p in probes])
    PF = [T.face_emb(p[4]) for p in probes]

    # cohort for S-norm: every NPC frame (body) and NPC enrollment means
    cohort = reid.embed([c for cs in npc_crops.values() for c in cs])
    npc_gal = np.stack([mean_body(reid, cs[:3]) for cs in npc_crops.values()])

    def front(who, dist):
        return [c for (d, a), c in twin_crops[who].items() if abs(d - dist) < 0.01 and abs(a) <= 45]

    def nearest_dist(who, dist):
        avail = sorted({d for d, _ in twin_crops[who]})
        return min(avail, key=lambda d: abs(d - dist))

    def galleries(dist_match: bool, aug: bool):
        """returns fn(probe_dist) -> (G body [P,512], F face list)"""
        cache = {}

        def build(dist):
            key = nearest_dist(people[0], dist) if dist_match else 2.0
            if key in cache:
                return cache[key]
            G, F = [], []
            for who in people:
                d = nearest_dist(who, dist) if dist_match else 2.0
                cs = front(who, d)
                if aug:
                    cs = cs + [a for c in cs for a in augment(c, 6)]
                G.append(mean_body(reid, cs))
                F.append(mean_face(cs))
            cache[key] = (np.stack(G), F)
            return cache[key]
        return build

    def snorm_scores(G, e):
        raw = G @ e
        pc = cohort @ e                                  # probe vs cohort
        zp = (raw - pc.mean()) / (pc.std() + 1e-6)
        gc = G @ cohort.T                                # each gallery vs cohort
        zg = (raw - gc.mean(1)) / (gc.std(1) + 1e-6)
        return 0.5 * (zp + zg)

    def pnorm_scores(G, e):
        pc = cohort @ e
        return (G @ e - pc.mean()) / (pc.std() + 1e-6)

    def evaluate(name, dist_match, aug, snorm, pnorm=False):
        build = galleries(dist_match, aug)
        r1, r13, fused, gen, imp = [], [], [], [], []
        by_d, by_p = defaultdict(list), defaultdict(list)
        for (who, is_t, dist, ang, _), e, f in zip(probes, PB, PF):
            G, F = build(dist)
            s = snorm_scores(G, e) if snorm else (pnorm_scores(G, e) if pnorm else G @ e)
            if is_t:
                i = people.index(who)
                ok = int(np.argmax(s)) == i
                r1.append(ok); by_d[dist].append(ok); by_p[who].append(ok)
                G13 = np.concatenate([G, npc_gal])
                s13 = G13 @ e
                r13.append(int(np.argmax(s13)) == i)
                pred = int(np.argmax(s))
                if f is not None and all(x is not None for x in F):
                    fs = np.stack(F) @ f
                    if fs.max() >= 0.363:
                        pred = int(np.argmax(fs))
                fused.append(pred == i)
                gen.append(float(s[i]))
                imp += [float(s[j]) for j in range(len(people)) if j != i]
            else:
                imp += [float(x) for x in s]
        y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
        sc = np.r_[gen, imp]
        fpr, tpr, _ = roc_curve(y, sc)
        pct = lambda v: round(100 * float(np.mean(v)), 1)  # noqa: E731
        res = {"rank1_5way": pct(r1), "rank1_13way": pct(r13), "fused_rank1": pct(fused),
               "auc": round(float(roc_auc_score(y, sc)), 3),
               "tar_far1": round(100 * float(np.interp(0.01, fpr, tpr)), 1),
               "tar_far5": round(100 * float(np.interp(0.05, fpr, tpr)), 1),
               "by_dist": {str(k): pct(v) for k, v in sorted(by_d.items())},
               "by_person": {k: pct(v) for k, v in by_p.items()}}
        print(f"{name:8s} r1 {res['rank1_5way']:5.1f} r13 {res['rank1_13way']:5.1f} fused {res['fused_rank1']:5.1f} "
              f"AUC {res['auc']:.3f} TAR@1 {res['tar_far1']:5.1f} TAR@5 {res['tar_far5']:5.1f} | "
              f"1m {res['by_dist'].get('1.0')} | {res['by_person']}")
        return res

    out = {"n_twin_probes": sum(p[1] for p in probes), "n_stranger_probes": sum(not p[1] for p in probes)}
    global RNG
    for name, dm, ag, sn, pn, seed in [("base", False, False, False, False, 0), ("dist", True, False, False, False, 0),
                                       ("snorm", False, False, True, False, 0), ("pnorm", False, False, False, True, 0),
                                       ("aug", False, True, False, False, 0), ("aug_s1", False, True, False, False, 1),
                                       ("aug_s2", False, True, False, False, 2), ("aug+pnorm", False, True, False, True, 0),
                                       ("all", True, True, True, False, 0)]:
        RNG = np.random.default_rng(seed)
        out[name] = evaluate(name, dm, ag, sn, pn)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
