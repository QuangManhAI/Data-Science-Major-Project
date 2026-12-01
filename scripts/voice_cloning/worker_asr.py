#!/usr/bin/env python3
"""ASR worker subprocess: transcribe files listed in jobs JSONL -> results JSONL. Resumable.
Usage: worker_asr.py jobs.jsonl results.jsonl
Each job: {"path": "...", "key": "..."}
"""
import sys, json, os
from pathlib import Path

jobs_f, res_f = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(res_f):
    done = {json.loads(l)["key"] for l in open(res_f) if l.strip()}
jobs = [json.loads(l) for l in open(jobs_f) if l.strip()]
todo = [j for j in jobs if j["key"] not in done]
print(f"asr jobs={len(jobs)} todo={len(todo)}", flush=True)
if not todo:
    sys.exit(0)

from transformers import pipeline
import torch
asr = pipeline("automatic-speech-recognition", "openai/whisper-large-v3-turbo",
               device=-1, torch_dtype=torch.float32)

with open(res_f, "a") as fh:
    for j in todo:
        try:
            out = asr(j["path"], generate_kwargs={"language": "vi", "task": "transcribe"})
            rec = {"key": j["key"], "text": out["text"].strip(), "status": "ok"}
        except Exception as e:
            rec = {"key": j["key"], "text": "", "status": "failed", "error": str(e)[:200]}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[asr] {j['key']} -> {rec['status']}", flush=True)
print("ASR DONE", flush=True)
