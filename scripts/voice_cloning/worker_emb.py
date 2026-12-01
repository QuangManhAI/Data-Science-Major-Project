#!/usr/bin/env python3
"""Speaker-similarity worker: WavLM x-vector cosine sim for pairs JSONL -> results JSONL.
Usage: worker_emb.py pairs.jsonl results.jsonl
Pair: {"key": "...", "a": "path_gt", "b": "path_gen"}
"""
import sys, json, os

pairs_f, res_f = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(res_f):
    done = {json.loads(l)["key"] for l in open(res_f) if l.strip()}
pairs = [json.loads(l) for l in open(pairs_f) if l.strip()]
todo = [p for p in pairs if p["key"] not in done]
print(f"emb pairs={len(pairs)} todo={len(todo)}", flush=True)
if not todo:
    sys.exit(0)

import torch, soundfile as sfd
import numpy as np
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

MODEL = "microsoft/wavlm-base-plus-sv"
fe = AutoFeatureExtractor.from_pretrained(MODEL)
mdl = AutoModelForAudioXVector.from_pretrained(MODEL).eval()

def emb(path):
    x, sr = sfd.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:  # linear resample (ratios are exact for 24k/48k -> 16k)
        n = int(len(x) * 16000 / sr)
        x = np.interp(np.linspace(0, len(x), n, endpoint=False), np.arange(len(x)), x).astype("float32")
    inp = fe(x, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        return mdl(**inp).embeddings.squeeze(0)

with open(res_f, "a") as fh:
    for p in todo:
        try:
            a, b = emb(p["a"]), emb(p["b"])
            sim = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
            rec = {"key": p["key"], "similarity": round(sim, 4), "status": "ok", "model": MODEL}
        except Exception as e:
            rec = {"key": p["key"], "similarity": "", "status": "failed", "error": str(e)[:200]}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[emb] {p['key']} {rec.get('similarity','-')}", flush=True)
print("EMB DONE", flush=True)
