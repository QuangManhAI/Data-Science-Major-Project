#!/usr/bin/env python3
"""Generation worker subprocess: omnivoice voice cloning for jobs JSONL -> manifest CSV. Resumable.
Usage: worker_gen.py jobs.jsonl manifest.csv
Job: {"speaker_id","test_id","text","ref","out","gt"}
"""
import sys, json, csv, os, time, subprocess
from pathlib import Path

jobs_f, mani_f = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(mani_f):
    with open(mani_f) as fh:
        done = {(r["speaker_id"], r["test_id"]) for r in csv.DictReader(fh) if r["status"] == "ok"}
jobs = [json.loads(l) for l in open(jobs_f) if l.strip()]
todo = [j for j in jobs if (j["speaker_id"], j["test_id"]) not in done]
print(f"gen jobs={len(jobs)} todo={len(todo)}", flush=True)
if not todo:
    sys.exit(0)

import torch, soundfile as sf
from omnivoice import OmniVoice
model = OmniVoice.from_pretrained("g-group-ai-lab/g-omnivoice", device_map="cpu", dtype=torch.float32)

new = not os.path.exists(mani_f)
fh = open(mani_f, "a", newline="")
w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "input_transcript", "reference_audio",
                                   "gt_audio", "generated_audio", "latency_s", "rtf",
                                   "output_duration_s", "status", "error"])
if new:
    w.writeheader()

def dur(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                                   "-show_format", p], capture_output=True, text=True).stdout)
    return float(j.get("format", {}).get("duration") or 0)

for j in todo:
    Path(j["out"]).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        audio = model.generate(text=j["text"], language="vi", ref_audio=j["ref"])
        sf.write(j["out"], audio[0], 24000)
        lat = time.time() - t0
        od = dur(j["out"])
        w.writerow({"speaker_id": j["speaker_id"], "test_id": j["test_id"],
                    "input_transcript": j["text"], "reference_audio": j["ref"],
                    "gt_audio": j["gt"], "generated_audio": j["out"],
                    "latency_s": round(lat, 2), "rtf": round(lat / od, 3) if od else "",
                    "output_duration_s": round(od, 3), "status": "ok", "error": ""})
        print(f"[gen] {j['speaker_id']}/{j['test_id']} {lat:.0f}s", flush=True)
    except Exception as e:
        w.writerow({"speaker_id": j["speaker_id"], "test_id": j["test_id"],
                    "input_transcript": j["text"], "reference_audio": j["ref"],
                    "gt_audio": j["gt"], "generated_audio": "", "latency_s": "",
                    "rtf": "", "output_duration_s": "", "status": "FAILED",
                    "error": str(e)[:200]})
        print(f"[gen] {j['speaker_id']}/{j['test_id']} FAILED {e}", flush=True)
    fh.flush()
fh.close()
print("GEN DONE", flush=True)
