"""Check the fused LiDAR + camera depth in robot.gd against a dense reference, and how much it changes the RL input.

Reference ("ideal sensor") per frame = min(LiDAR plane at 0.35 m, camera-band depth from the 80x60 physics grid),
both turned into 15 rays with the same pipeline as eval_depth_anything.rays15.
Input: frames from sim_vision/godot/tools/capture_depth_pairs.gd (keys fan = old slice, fused = new readings).
Run:  python scripts/vision/eval_depth_fused.py [--pairs experiments/depth_anything/pairs_fused]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_depth_anything import H_MAX, H_MIN, N_RAYS, agg, ray_err, to_robot  # noqa: E402
from src.training.hospital_env_pure_vision_v2 import DEPTH_HFOV_RAD, DEPTH_MAX_RANGE_M, depth_rays_to_sectors  # noqa: E402


def rays15_aligned(z, meta):
    """Camera-band rays binned like robot.gd: wedge of +-step/2 around each LiDAR ray (ends at +-43.2 deg)."""
    h, f, x = to_robot(z, meta)
    ok = (z > 0) & (h > H_MIN) & (h < H_MAX) & (f > 0)
    ang, dist = np.arctan2(x, f), np.hypot(x, f + 0.16)  # distance from robot centre (camera is 0.16 m ahead)
    half = DEPTH_HFOV_RAD / 2
    step = 2 * half / (N_RAYS - 1)
    out = np.full(N_RAYS, DEPTH_MAX_RANGE_M, dtype=np.float32)
    for i in range(N_RAYS):
        c = -half + step * i
        m = ok & (ang >= max(c - step / 2, -half)) & (ang <= min(c + step / 2, half))
        if m.any():
            out[i] = min(DEPTH_MAX_RANGE_M, float(dist[m].min()))
    return out

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/depth_anything/pairs_fused"))
    a = ap.parse_args()
    metas = [json.loads(p.read_text()) for p in sorted(Path(a.pairs).glob("*.json"))]
    old, new, ref, us, changed = [], [], [], [], []
    for m in metas:
        fan = np.array(m["fan"], dtype=np.float32)
        fused = np.array(m["fused"], dtype=np.float32)
        band = rays15_aligned(np.array(m["gt"], dtype=np.float32).reshape(m["gh"], m["gw"]), m)
        r = np.minimum(fan, band)
        old.append(ray_err(fan, r))
        new.append(ray_err(fused, r))
        ref.append(r)
        us.append(m["fused_us"])
        changed.append(np.abs(depth_rays_to_sectors(fused) - depth_rays_to_sectors(fan)) > 0.05)
    ch = np.array(changed)
    res = {"n_frames": len(metas),
           "old_slice_vs_ideal": agg(old), "fused_vs_ideal": agg(new),
           "sectors_changed_vs_old_frac": float(ch.mean()), "frames_with_any_change_frac": float(ch.any(1).mean()),
           "fused_us": {"p50": float(np.percentile(us, 50)), "p95": float(np.percentile(us, 95))}}
    out = ROOT / "experiments/depth_anything/eval_fused.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
