"""Do the digital twins imported into Godot help the robot in the real world?

Test: enroll a person ONLY from their twin rendered in Godot, then recognise the real person in
real photos (team distance/angle grids), with the two-model setup:
  Godot images -> Sim v6 finds the person -> OSNet x0.25 embedding (gallery)
  real photos  -> R2 finds the person     -> OSNet x0.25 embedding (probe)
No model is trained or fine-tuned on any of these people.

Conditions for the gallery of each twin person
  twin : mean embedding of the twin's Godot frames at 2 m, |view| <= 45 deg (sim -> real)
  real : mean embedding of the person's own real photos at 2 m, |view| <= 45 deg (real -> real,
         upper bound: needs a photo of the person taken beforehand)
  none : no twin exists -> the robot can only guess among the candidates (chance = 1/K)
Real 2 m frontal photos are used for the "real" gallery, so they are removed from every probe set.

Metrics
  rank-1 identification among the 5 twin people (chance 20%), and with 8 generic Godot NPCs added
  as extra candidates (13-way); open-set verification against 4 real people who have no twin
  (strangers): ROC AUC and true-accept rate at 1% / 5% false-accept.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from sklearn.metrics import roc_auc_score, roc_curve
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim_vision/python"))
from identity.models import FaceModel, FaceRecognizer, ReidModel  # noqa: E402

register_heif_opener()
OLD = Path.home() / "Project/Data-Science-Major-Project"
SC = OLD / "data/scans"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PAT = re.compile(r"_d(\d\.\d)_v([-+]?\d+)")

TWINS = {  # person: (real grid dirs, (sim dir, sim file prefix))
    "ha_v2": (["data/scans/ha_v2/real_3a"], (SC / "ha_v2/bench_sim", "ha_v2_")),
    "Lac": (["thu-video-3d/Lạc/lac_3a"], (SC / "lac_eval/bench_sim", "lac_")),
    # Nhật_Sgod/Nhật_3a is excluded: its face matches neither Nhật's other session (SFace cos 0.37,
    # same level as two different people) nor the nhat_v2 twin (0.27); identity unverified.
    "Nhat": (["thu-video-3d/Nhật/nhat_3a"], (SC / "nhat_v2_eval/bench_sim", "nhat_v2_")),
    "Thuan": (["Thuận/thuận_3a/auto_rename"], (OLD / ".claude/worktrees/antigravity/data/scans/thuan_eval/bench_v5", "thuan_")),
    "Huy": (["thu-video-3d/huy/huy_3a"], (SC / "cap_huy_ss4_hi", "patient_m02_idle_")),
}
STRANGERS = {"Nhat_Sgod": ["Nhật_Sgod/Nhật_3a/auto_rename"],  # a different person from Nhật, no twin
             "Manh": ["manh/auto_rename"], "Tien": ["Tiên/Tiên_3a/auto_rename"], "Lam": ["thu-video-3d/Lâm/lam_3a"],
             "Thanh": ["thu-video-3d/thanh/thanh_3a", "thu-video-3d/thanh/thanh_3b"]}
NPC_DIR = SC / "lac_eval/bench_sim"
NPCS = ["medical_doctor", "medical_nurse", "patient_elder_f09", "patient_elder_m03", "patient_elder_m14",
        "patient_f02", "patient_f08", "patient_m05"]
SIM_DET = ROOT / "models/sim_ref/sim_v6.pt"
REAL_DET = ROOT / "experiments/vision_real_first/runs/R2_coco_f10_s0/weights/best.pt"
OUT = ROOT / "experiments/vision_real_first/eval/twin_identity.json"


def load_bgr(p: Path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((1280, 1280))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def crop_real(det, img):
    r = det.predict(img, imgsz=640, conf=0.25, classes=[0, 1], device=DEVICE, verbose=False)[0]
    b = r.boxes.xyxy.cpu().numpy()
    if len(b) == 0:
        return None
    x1, y1, x2, y2 = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))].astype(int)
    return img[max(0, y1):y2, max(0, x1):x2]


def crop_sim(det, img, center):
    r = det.predict(img, imgsz=640, conf=0.25, classes=[0, 1], device=DEVICE, verbose=False)[0]
    k = img.shape[1] / 640.0  # frames.jsonl centers are in 640x480 robot-camera pixels; some captures are supersampled
    cx, cy = center[0] * k, center[1] * k
    inside = [b for b in r.boxes.xyxy.cpu().numpy() if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
    if not inside:
        return None
    x1, y1, x2, y2 = min(inside, key=lambda b: ((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2).astype(int)
    return img[max(0, y1):y2, max(0, x1):x2]


def sim_items(d: Path, prefix: str):
    meta = {}
    fj = d / "frames.jsonl"
    if fj.exists():
        for line in fj.read_text().splitlines():
            m = json.loads(line)
            meta[m["file"]] = m
    for f in sorted(d.glob(prefix + "*.png")):
        m = PAT.search(f.name)
        if m and f.name in meta:
            yield f, float(m.group(1)), int(m.group(2)), meta[f.name]["center"]


def real_items(dirs):
    for d in dirs:
        for f in sorted((OLD / d).iterdir()):
            m = PAT.search(f.name)
            if m and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                yield f, float(m.group(1)), int(m.group(2)), d


FM, FR = None, None


def face_emb(crop):
    """YuNet face in the person crop (upscaled if small) -> SFace 128-D, or None."""
    global FM, FR
    if FM is None:
        FM, FR = FaceModel(0.6), FaceRecognizer()
    h = crop.shape[0]
    if h < 320:
        crop = cv2.resize(crop, None, fx=320 / h, fy=320 / h, interpolation=cv2.INTER_CUBIC)
    faces = FM.detect(crop)
    if not faces:
        return None
    return FR.embed(crop, max(faces, key=lambda f: f.score))


def is_enroll(dist, ang):
    return abs(dist - 2.0) < 0.01 and abs(ang) <= 45


def l2(v):
    return v / max(np.linalg.norm(v), 1e-8)


def main() -> None:
    sim_det, real_det, reid = YOLO(str(SIM_DET)), YOLO(str(REAL_DET)), ReidModel("x0_25")
    stats = {"sim_missed": 0, "real_missed": 0}

    def embed(crops):
        return reid.embed(crops) if crops else np.zeros((0, 512), np.float32)

    gal_twin, gal_real, gal_npc = {}, {}, {}
    face_twin, face_real, probe_face = {}, {}, []
    probes = []  # (person, is_twin_person, dist, ang, emb)
    sim_probe = defaultdict(list)
    for who, (real_dirs, (sdir, pre)) in TWINS.items():
        crops, all_sim = [], []
        for f, dist, ang, c in sim_items(sdir, pre):
            cr = crop_sim(sim_det, cv2.imread(str(f)), c)
            if cr is None:
                stats["sim_missed"] += 1
                continue
            (crops if is_enroll(dist, ang) else all_sim).append(cr)
        gal_twin[who] = l2(embed(crops).mean(0))
        fe = [v for v in (face_emb(c) for c in crops) if v is not None]
        face_twin[who] = l2(np.mean(fe, 0)) if fe else None
        sim_probe[who] = embed(all_sim)
        enr, pr = [], []
        for f, dist, ang, src in real_items(real_dirs):
            cr = crop_real(real_det, load_bgr(f))
            if cr is None:
                stats["real_missed"] += 1
                continue
            (enr if is_enroll(dist, ang) else pr).append((dist, ang, src, cr))
        gal_real[who] = l2(embed([c for *_, c in enr]).mean(0))
        fe = [v for v in (face_emb(c) for *_, c in enr) if v is not None]
        face_real[who] = l2(np.mean(fe, 0)) if fe else None
        for (dist, ang, src, c), e in zip(pr, embed([c for *_, c in pr])):
            probes.append((who, True, dist, ang, e, src))
            probe_face.append(face_emb(c))
        stats[f"n_{who}"] = {"twin_enroll": len(crops), "real_enroll": len(enr), "probes": len(pr)}
    for npc in NPCS:
        crops = [crop_sim(sim_det, cv2.imread(str(f)), c) for f, d, a, c in sim_items(NPC_DIR, npc + "_") if is_enroll(d, a)]
        crops = [c for c in crops if c is not None]
        gal_npc[npc] = l2(embed(crops).mean(0))
    for who, dirs in STRANGERS.items():
        items = list(real_items(dirs))
        crops = []
        for f, dist, ang, src in items:
            cr = crop_real(real_det, load_bgr(f))
            if cr is not None:
                crops.append((dist, ang, src, cr))
        for (dist, ang, src, _), e in zip(crops, embed([c for *_, c in crops])):
            probes.append((who, False, dist, ang, e, src))

    people = list(TWINS)
    res = {"stats": stats, "chance_5way": 1 / 5, "chance_13way": 1 / 13}
    tw = [p for p in probes if p[1]]
    for cond, gal in (("twin", gal_twin), ("real", gal_real)):
        G = np.stack([gal[p] for p in people])
        G13 = np.concatenate([G, np.stack([gal_npc[n] for n in NPCS])])
        r1, r13, by_d, by_a, by_p, by_s = [], [], defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for who, _, dist, ang, e, src in tw:
            ok = people[int(np.argmax(G @ e))] == who
            ok13 = int(np.argmax(G13 @ e)) == people.index(who)
            r1.append(ok); r13.append(ok13)
            by_d[dist].append(ok); by_a[ang].append(ok); by_p[who].append(ok); by_s[src].append(ok)
        gen = [float(gal[who] @ e) for who, _, _, _, e, _ in tw]
        imp = [float(gal[g] @ e) for who, _, _, _, e, _ in tw for g in people if g != who]
        imp += [float(gal[g] @ e) for who, t, _, _, e, _ in probes if not t for g in people]
        y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
        s = np.r_[gen, imp]
        fpr, tpr, _ = roc_curve(y, s)
        pct = lambda v: round(100 * float(np.mean(v)), 1)  # noqa: E731
        res[cond] = {
            "rank1_5way": pct(r1), "rank1_13way_with_npcs": pct(r13),
            "auc": round(float(roc_auc_score(y, s)), 3),
            "tar_at_far1": round(100 * float(np.interp(0.01, fpr, tpr)), 1),
            "tar_at_far5": round(100 * float(np.interp(0.05, fpr, tpr)), 1),
            "by_person": {k: pct(v) for k, v in by_p.items()},
            "by_session": {k: [pct(v), len(v)] for k, v in by_s.items()},
            "by_dist": {str(k): pct(v) for k, v in sorted(by_d.items())},
            "by_angle": {str(k): pct(v) for k, v in sorted(by_a.items())},
            "n_probes": len(tw), "n_stranger_probes": sum(1 for p in probes if not p[1]),
        }
    for cond, fg, bg in (("twin", face_twin, gal_twin), ("real", face_real, gal_real)):
        F = np.stack([fg[p] for p in people])
        B = np.stack([bg[p] for p in people])
        fok, fused, by_s = [], [], defaultdict(list)
        for (who, _, _, _, e, src), f in zip(tw, probe_face):
            if f is not None:
                sc = F @ f
                ok = people[int(np.argmax(sc))] == who
                fok.append(ok)
                use_face = sc.max() >= 0.363  # SFace standard threshold
            else:
                use_face = False
            pred = people[int(np.argmax(F @ f))] if use_face else people[int(np.argmax(B @ e))]
            fused.append(pred == who)
            by_s[src].append(pred == who)
        res[cond]["face_coverage"] = round(100 * len(fok) / len(tw), 1)
        res[cond]["face_rank1_when_face_found"] = round(100 * float(np.mean(fok)), 1)
        res[cond]["fused_face_then_body_rank1"] = round(100 * float(np.mean(fused)), 1)
        res[cond]["fused_by_session"] = {k: [round(100 * float(np.mean(v)), 1), len(v)] for k, v in by_s.items()}
    G = np.stack([gal_twin[p] for p in people])
    sim_ok = [people[int(np.argmax(G @ e))] == who for who in people for e in sim_probe[who]]
    res["twin_sim_to_sim_rank1_5way"] = round(100 * float(np.mean(sim_ok)), 1)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
