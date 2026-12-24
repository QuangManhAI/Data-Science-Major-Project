"""Runtime benchmark of the Sim / hybrid / Real detectors (Chapter 5, runtime trade-off).

Measures, for each detector and hardware target, on the SAME frames (real test + Godot test):
  static   : params, GFLOPs @640, weight file size
  latency  : preprocess / inference / postprocess and end-to-end detect() (p50, p95, mean), FPS
  resource : RSS after load and peak, MPS driver memory, process CPU utilisation (% of one core)
  stack    : detector + OSNet x0.25 ReID (track) + YuNet faces on real frames (full Vision/ReID stack)
  ws       : round-trip time through the real yolo_server WebSocket (JPEG encode -> reply)

Each (model, device) runs in its own subprocess so memory numbers do not leak between runs.

Run:  python scripts/vision/bench_vision_runtime.py            # all
      python scripts/vision/bench_vision_runtime.py --one v6 mps   # (internal) single run, prints JSON
Out:  experiments/vision_real_first/eval/runtime_bench.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments/vision_real_first/runs"
MODELS = {
    "v6": ROOT / "models/sim_ref/sim_v6.pt",
    "M2": RUNS / "M2_bushle_f0/weights/best.pt",
    "R2": RUNS / "R2_coco_f10_s0/weights/best.pt",
    "T2": RUNS / "T2_yolo26s/weights/best.pt",
    "T2b": RUNS / "T2b_yolo26s_bushle/weights/best.pt",
}
REAL = ROOT / "data/external/real_v2_split/test/images"
SIM = Path.home() / "Project/Data-Science-Major-Project/data/hospital_env_godot_yolo26/test/images"
OUT = ROOT / "experiments/vision_real_first/eval/runtime_bench.json"
DEVICES = ["mps", "cpu", "cpu4"]  # cpu = ultralytics default (8 threads), cpu4 = 4 threads (edge SBC proxy)


def frames(n_each: int):
    import cv2

    real = sorted(REAL.glob("*"))[:n_each]
    sim = sorted(SIM.glob("*"))[:: max(1, len(list(SIM.glob("*"))) // n_each)][:n_each]
    load = lambda ps: [im for im in (cv2.imread(str(p)) for p in ps) if im is not None]  # noqa: E731
    return load(real), load(sim)


def stats(xs):
    import numpy as np

    a = np.asarray(xs, dtype=float)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "std": float(a.std())}


def rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**20


def one(tag: str, dev: str, n_each: int, reps: int) -> dict:
    if dev == "cpu4":
        os.environ["OMP_NUM_THREADS"] = "4"
    import torch

    if dev == "cpu4":
        torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT / "sim_vision/python"))
    real, sim = frames(n_each)
    rss0 = rss_mb()
    from detector import YoloDetector  # warm-up happens inside

    device = "mps" if dev == "mps" else "cpu"
    det = YoloDetector(str(MODELS[tag]), device=device)
    model = det._model
    if dev == "cpu4":
        torch.set_num_threads(4)  # ultralytics resets the thread count on import, so set it after loading
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    info = (None, get_num_params(model.model), None, get_flops(model.model, 640))
    rss_load = rss_mb()
    for im in (real + sim)[:20]:
        det.detect(im)
    out = {"tag": tag, "device": dev, "threads": torch.get_num_threads(),
           "params_M": info[1] / 1e6, "gflops": info[3], "size_MB": MODELS[tag].stat().st_size / 2**20,
           "n_classes": len(model.names), "rss_load_MB": rss_load - rss0}
    for name, ims in (("real", real), ("sim", sim)):
        e2e, pre, inf, post, ndet = [], [], [], [], []
        c0, t0 = time.process_time(), time.perf_counter()
        for _ in range(reps):
            for im in ims:
                d, ms = det.detect(im)
                e2e.append(ms)
                ndet.append(len(d))
                sp = model.predictor.speed  # last call, ms
                pre.append(sp["preprocess"])
                inf.append(sp["inference"])
                post.append(sp["postprocess"])
        wall = time.perf_counter() - t0
        out[name] = {"n": len(e2e), "e2e_ms": stats(e2e), "pre_ms": stats(pre), "infer_ms": stats(inf),
                     "post_ms": stats(post), "fps": len(e2e) / wall,
                     "cpu_util_pct": 100 * (time.process_time() - c0) / wall, "mean_det": sum(ndet) / len(ndet)}
    # full stack on real frames: detector + OSNet (track) + YuNet faces
    from identity.reid_service import ReidAugmenter

    if dev == "mps":
        reid = ReidAugmenter()
    else:  # CPU-only robot: OSNet must not silently use the GPU
        from identity.models import FaceModel, ReidModel

        reid = ReidAugmenter(reid=ReidModel("x0_25", device="cpu"), face=FaceModel())
    if reid.preload():
        for im in real[:10]:
            d, _ = det.detect(im)
            reid.augment(im, d, "track")
            reid.detect_faces(im)
        tot, rid, fac, npat = [], [], [], []
        for im in real:
            t0 = time.perf_counter()
            d, _ = det.detect(im)
            t1 = time.perf_counter()
            reid.augment(im, d, "track")
            t2 = time.perf_counter()
            reid.detect_faces(im)
            t3 = time.perf_counter()
            tot.append((t3 - t0) * 1e3)
            rid.append((t2 - t1) * 1e3)
            fac.append((t3 - t2) * 1e3)
            npat.append(sum("emb_b64" in x for x in d))
        fixed = {}
        crop = real[0][100:356, 200:328]  # 256x128 person-sized crop
        for k in (1, 3):
            for _ in range(5):
                reid._reid.embed([crop] * k)
            ts = []
            for _ in range(50):
                t0 = time.perf_counter()
                reid._reid.embed([crop] * k)
                ts.append((time.perf_counter() - t0) * 1e3)
            fixed[f"osnet_{k}"] = stats(ts)
        out["stack"] = {"total_ms": stats(tot), "reid_ms": stats(rid), "face_ms": stats(fac),
                        "mean_patients": sum(npat) / len(npat), "reid_device": str(reid._reid.device), **fixed}
    if dev == "mps":
        out["ws"] = asyncio.run(ws_rtt(det, reid, real))
        out["mps_driver_MB"] = torch.mps.driver_allocated_memory() / 2**20
    out["rss_peak_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    out["rss_end_MB"] = rss_mb()
    return out


async def ws_rtt(det, reid, ims) -> dict:
    """RTT seen by the Godot client: JPEG encode + JSON + WebSocket + decode + detect (+ReID) + reply."""
    import cv2
    from websockets.asyncio.client import connect

    from yolo_server import start_server

    res = {}
    for mode in ("", "track"):
        server = await start_server(det, "127.0.0.1", 8799, reid)
        rtts = []
        async with connect("ws://127.0.0.1:8799", max_size=2**24) as ws:
            for i, im in enumerate(ims[:10] + ims):
                t0 = time.perf_counter()
                im = cv2.resize(im, (640, 480))
                ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
                msg = {"type": "frame", "frame_id": i, "width": 640, "height": 480,
                       "jpeg_b64": base64.b64encode(buf.tobytes()).decode()}
                if mode:
                    msg["reid"] = mode
                await ws.send(json.dumps(msg))
                await ws.recv()
                if i >= 10:
                    rtts.append((time.perf_counter() - t0) * 1e3)
        server.close()
        await server.wait_closed()
        res[mode or "det_only"] = stats(rtts)
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--one", nargs=2, metavar=("TAG", "DEV"))
    p.add_argument("--n", type=int, default=100, help="frames per domain")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--devices", nargs="+", default=DEVICES, help="re-run only these; other results are kept")
    a = p.parse_args()
    if a.one:
        print("JSON:" + json.dumps(one(a.one[0], a.one[1], a.n, a.reps)))
        return 0
    old = json.loads(OUT.read_text())["results"] if OUT.exists() else []
    results = [r for r in old if r["device"] not in a.devices]
    for tag in MODELS:
        for dev in a.devices:
            print(f"== {tag} {dev}", flush=True)
            cp = subprocess.run([sys.executable, __file__, "--one", tag, dev, "--n", str(a.n), "--reps", str(a.reps)],
                                capture_output=True, text=True, cwd=ROOT / "sim_vision/python")
            line = [x for x in cp.stdout.splitlines() if x.startswith("JSON:")]
            if not line:
                print(cp.stderr[-3000:])
                continue
            r = json.loads(line[0][5:])
            results.append(r)
            print(f"   real e2e p50 {r['real']['e2e_ms']['p50']:.1f} ms  fps {r['real']['fps']:.1f}  "
                  f"stack {r.get('stack', {}).get('total_ms', {}).get('p50', float('nan')):.1f} ms", flush=True)
    import platform

    import torch
    import ultralytics

    meta = {"machine": "Apple M4 (10 cores, 16 GB)", "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "python": platform.python_version(), "imgsz": 640, "batch": 1, "frames_per_domain": a.n, "reps": a.reps,
            "date": time.strftime("%Y-%m-%d")}
    results.sort(key=lambda r: (list(MODELS).index(r["tag"]), DEVICES.index(r["device"])))
    OUT.write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
