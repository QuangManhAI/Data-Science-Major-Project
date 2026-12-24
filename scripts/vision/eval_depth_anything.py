"""Can Depth Anything V2 replace the Godot depth ray-cast as the RL depth input?

Input: pairs captured by sim_vision/godot/tools/capture_depth_pairs.gd (front camera JPEG + physics ground truth).
For every method the SAME pipeline turns a depth map into the policy's 15 rays / 5 sectors:
  depth map (z, m) -> back-project with known camera height + head tilt -> keep points 0.08..1.5 m above floor
  -> 15 horizontal bins over the 86.4 deg camera FOV -> min horizontal distance (cap 4 m) -> depth_rays_to_sectors.
"gt_band" is that pipeline on the ground-truth depth grid (what a perfect depth camera would give);
"raycast" is today's 15-ray fan at 0.35 m (robot.get_depth_readings).

Methods
  da_<size>        Depth-Anything-V2-Metric-Indoor-<size> (metric, m), raw output
  da_<size>_floor  same, scale corrected per frame from the floor plane (camera height and tilt are known on the robot)
  rel_s_floor      Depth-Anything-V2-Small (relative disparity), scale+shift fitted to the floor plane per frame

Run:  python scripts/vision/eval_depth_anything.py [--pairs experiments/depth_anything/pairs] [--lat-n 40]
Out:  experiments/depth_anything/eval.json, experiments/depth_anything/examples.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.training.hospital_env_pure_vision_v2 import DEPTH_HFOV_RAD, DEPTH_MAX_RANGE_M, depth_rays_to_sectors  # noqa: E402

OUT = ROOT / "experiments/depth_anything"
H_MIN, H_MAX = 0.08, 1.5           # obstacle band above the floor (m)
N_RAYS = 15
MODELS = {
    "S": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "B": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "rel_S": "depth-anything/Depth-Anything-V2-Small-hf",
}


# ----------------------------------------------------------------------------- geometry
def grid_rays(meta):
    """Camera-frame unit-z ray directions (x right, y up, z forward) at the centres of the gw x gh grid."""
    c = meta["cam"]
    W, H, gw, gh = c["w"], c["h"], meta["gw"], meta["gh"]
    fy = (H / 2) / math.tan(math.radians(c["fov_v"]) / 2)
    u = (np.arange(gw) + 0.5) * W / gw
    v = (np.arange(gh) + 0.5) * H / gh
    uu, vv = np.meshgrid(u, v)
    return (uu - W / 2) / fy, -(vv - H / 2) / fy


def to_robot(z, meta):
    """z-depth grid -> (height above floor, forward, lateral) in the robot frame."""
    xr, yr = grid_rays(meta)
    t = math.radians(meta["cam"]["tilt_deg"])
    xc, yc = xr * z, yr * z
    fwd = z * math.cos(t) - yc * math.sin(t)
    up = yc * math.cos(t) + z * math.sin(t)
    return meta["cam"]["height"] + up, fwd, xc


def rays15(z, meta):
    h, f, x = to_robot(z, meta)
    ok = (z > 0) & (h > H_MIN) & (h < H_MAX) & (f > 0)
    ang = np.arctan2(x, f)
    dist = np.hypot(x, f)
    edges = np.linspace(-DEPTH_HFOV_RAD / 2, DEPTH_HFOV_RAD / 2, N_RAYS + 1)
    out = np.full(N_RAYS, DEPTH_MAX_RANGE_M, dtype=np.float32)
    b = np.clip(np.digitize(ang, edges) - 1, 0, N_RAYS - 1)
    for i in range(N_RAYS):
        m = ok & (b == i)
        if m.any():
            out[i] = min(DEPTH_MAX_RANGE_M, float(dist[m].min()))
    return out


def floor_z(meta):
    """z-depth each grid pixel would have if it saw the floor (nan above the horizon)."""
    xr, yr = grid_rays(meta)
    t = math.radians(meta["cam"]["tilt_deg"])
    down = -(yr * math.cos(t) + math.sin(t))      # height drop per unit z
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(down > 0.02, meta["cam"]["height"] / down, np.nan)
    return np.where(z < 8.0, z, np.nan)


def floor_scale(pred, meta, rel=False):
    """Fit pred to the floor plane on the lower image half, keeping only pixels that agree (floor inliers).
    metric: one scale s (z = s * pred). relative: disparity d = a / z + b on floor pixels -> z = a / (d - b)."""
    fz = floor_z(meta)
    m = np.isfinite(fz)
    m[: meta["gh"] // 2] = False
    if m.sum() < 30:
        return pred
    if not rel:
        r = fz[m] / np.maximum(pred[m], 1e-3)
        # robust mode: the scale most floor pixels agree on (an obstacle filling the bottom half must not win)
        cand = np.exp(np.linspace(np.log(0.5), np.log(2.0), 61))
        votes = [(np.abs(r / s - 1) < 0.08).sum() for s in cand]
        s = float(cand[int(np.argmax(votes))])
        keep = np.abs(r / s - 1) < 0.08
        if keep.sum() < 0.3 * m.sum():  # floor not visible enough: trust the metric model as is
            return pred
        return pred * float(np.median(r[keep]))
    x, y = 1.0 / fz[m], pred[m]
    best, best_n = None, -1
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.choice(len(x), 2, replace=False)
        if abs(x[i] - x[j]) < 1e-4:
            continue
        a = (y[i] - y[j]) / (x[i] - x[j])
        b = y[i] - a * x[i]
        if a <= 0:
            continue
        n = int((np.abs(a * x + b - y) < 0.05 * np.abs(y).mean()).sum())
        if n > best_n:
            best, best_n = (a, b), n
    if best is None:
        return np.full_like(pred, -1.0)
    a, b = best
    inl = np.abs(a * x + b - y) < 0.05 * np.abs(y).mean()
    a, b = np.polyfit(x[inl], y[inl], 1)
    with np.errstate(divide="ignore"):
        z = a / np.maximum(pred - b, 1e-6)
    return np.clip(z, 0.05, 20.0)


# ----------------------------------------------------------------------------- models
class DA:
    def __init__(self, key, device, size=518):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.proc = AutoImageProcessor.from_pretrained(MODELS[key], size={"height": size, "width": size})
        self.net = AutoModelForDepthEstimation.from_pretrained(MODELS[key]).to(device).eval()
        self.dev, self.rel = device, key.startswith("rel")
        self.params = sum(p.numel() for p in self.net.parameters())

    @torch.inference_mode()
    def __call__(self, img: Image.Image, gw, gh):
        x = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.dev)
        y = self.net(pixel_values=x).predicted_depth[None]  # 1x1xhxw
        y = torch.nn.functional.interpolate(y, size=(gh, gw), mode="bilinear", align_corners=False)[0, 0]
        return y.float().cpu().numpy()


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def latency(model, imgs, dev, n):
    for im in imgs[:5]:
        model(im, 80, 60)
    ts = []
    for im in imgs[:n]:
        sync(dev)
        t0 = time.perf_counter()
        model(im, 80, 60)
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95))}


# ----------------------------------------------------------------------------- metrics
def depth_err(pred, gt):
    m = (gt > 0.2) & (gt < 8.0) & (pred > 0)
    p, g = pred[m], gt[m]
    ratio = np.maximum(p / g, g / p)
    return {"absrel": float(np.mean(np.abs(p - g) / g)), "delta1": float(np.mean(ratio < 1.25))}


def ray_err(pred15, ref15):
    ps, rs = depth_rays_to_sectors(pred15), depth_rays_to_sectors(ref15)
    ps_d = pred15.reshape(5, 3).min(1)
    rs_d = ref15.reshape(5, 3).min(1)
    return {"ray_mae": float(np.abs(pred15 - ref15).mean()), "sector_mae": float(np.abs(ps - rs).mean()),
            # obstacle really within 1 m of the sector but method says > 1.5 m: the policy would drive into it
            "miss": int(((rs_d < 1.0) & (ps_d > 1.5)).sum()),
            # sector really clear past 2 m but method says < 1 m: phantom wall, robot stops / detours
            "phantom": int(((rs_d > 2.0) & (ps_d < 1.0)).sum()),
            "near_sectors": int((rs_d < 1.0).sum()), "far_sectors": int((rs_d > 2.0).sum())}


def agg(rows):
    keys = rows[0].keys()
    out = {}
    for k in keys:
        v = [r[k] for r in rows]
        out[k] = float(np.sum(v)) if k in ("miss", "phantom", "near_sectors", "far_sectors") else float(np.mean(v))
    if "near_sectors" in out:
        out["miss_rate"] = out["miss"] / max(out["near_sectors"], 1)
        out["phantom_rate"] = out["phantom"] / max(out["far_sectors"], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(OUT / "pairs"))
    ap.add_argument("--lat-n", type=int, default=40)
    a = ap.parse_args()
    pairs = sorted(Path(a.pairs).glob("*.json"))
    metas = [json.loads(p.read_text()) for p in pairs]
    imgs = [Image.open(p.with_suffix(".jpg")).convert("RGB") for p in pairs]
    gts = [np.array(m["gt"], dtype=np.float32).reshape(m["gh"], m["gw"]) for m in metas]
    gt15 = [rays15(g, m) for g, m in zip(gts, metas)]
    fan15 = [np.array(m["fan"], dtype=np.float32) for m in metas]
    res = {"n_frames": len(pairs), "band_m": [H_MIN, H_MAX], "methods": {}}
    res["methods"]["raycast"] = {"rays_vs_gt_band": agg([ray_err(f, g) for f, g in zip(fan15, gt15)])}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    preds_keep = {}
    for key, size in (("S", 518), ("S", 308), ("B", 518), ("rel_S", 518)):
        tag = f"{key}@{size}"
        print("==", tag, flush=True)
        model = DA(key, dev, size)
        preds = [model(im, m["gw"], m["gh"]) for im, m in zip(imgs, metas)]
        lat = {"mps": latency(model, imgs, dev, a.lat_n)}
        cpu = DA(key, "cpu", size)
        torch.set_num_threads(4)
        lat["cpu4"] = latency(cpu, imgs, "cpu", min(a.lat_n, 20))
        torch.set_num_threads(os.cpu_count() or 8)
        variants = {} if key.startswith("rel") else {tag: preds}
        variants[tag + "+floor"] = [floor_scale(p, m, rel=key.startswith("rel")) for p, m in zip(preds, metas)]
        for vt, vp in variants.items():
            r15 = [rays15(p, m) for p, m in zip(vp, metas)]
            res["methods"][vt] = {"params_M": model.params / 1e6, "latency_ms": lat,
                                  "depth": agg([depth_err(p, g) for p, g in zip(vp, gts)]),
                                  "rays_vs_gt_band": agg([ray_err(r, g) for r, g in zip(r15, gt15)]),
                                  "rays_vs_raycast": agg([ray_err(r, f) for r, f in zip(r15, fan15)])}
            preds_keep[vt] = vp
            print("  ", vt, json.dumps({k: round(v, 3) for k, v in res["methods"][vt]["rays_vs_gt_band"].items()}),
                  lat, flush=True)
        del model, cpu
    (OUT / "eval.json").write_text(json.dumps(res, indent=2))
    examples(imgs, gts, preds_keep, metas)
    print("wrote", OUT / "eval.json")


def examples(imgs, gts, preds, metas, k=4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [m for m in ("S@518+floor", "B@518+floor") if m in preds]
    near = sorted(range(len(gts)), key=lambda i: np.where(gts[i] > 0, gts[i], 99).min())[: k * 6 : 6]
    fig, ax = plt.subplots(len(near), 2 + len(show), figsize=(3.0 * (2 + len(show)), 2.3 * len(near)))
    for r, i in enumerate(near):
        ax[r, 0].imshow(imgs[i])
        ax[r, 1].imshow(np.clip(gts[i], 0, 6), cmap="viridis_r", vmin=0, vmax=6)
        for c, m in enumerate(show):
            ax[r, 2 + c].imshow(np.clip(preds[m][i], 0, 6), cmap="viridis_r", vmin=0, vmax=6)
        for c, t in enumerate(["Ảnh Godot", "Ground truth"] + show):
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(t, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=150)


if __name__ == "__main__":
    main()
