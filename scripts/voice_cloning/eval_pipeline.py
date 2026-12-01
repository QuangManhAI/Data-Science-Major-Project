#!/usr/bin/env python3
"""Orchestrator: Ref/Test split -> ASR(GT) -> clone generation -> ASR(gen) -> WER/CER/similarity/latency.
Usage: eval_pipeline.py [--pilot]
Subprocess isolation for model work (memory safety). Resumable via manifests + state.json.
"""
import os, sys, json, csv, subprocess, logging, unicodedata, hashlib, re, shutil, time
from pathlib import Path

REPO = Path("/Users/pickapu/Documents/PyCharmMiscProject/Data-Science-Major-Project")
RAW = REPO / "data/raw/real_voice"
VC = REPO / "data/processed/voice_cloning"
PROF, TEST, EVAL = VC / "profiles", VC / "test", VC / "test/evaluation"
WORK = VC / "test/work"
PY = "/opt/homebrew/anaconda3/bin/python3"
SC = Path(__file__).parent
EXCLUDE = {"Open_Datasets", "Giọng clone"}
AUDIO_EXT = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aac", ".opus"}
PILOT = {"Female 30", "Lê Hà_Nam 20_A2", "Lê Hà_Nữ 20_B8"}
for p in (PROF, TEST, EVAL, WORK, TEST / "manifests", VC / "manifests", VC / "reports"):
    Path(p).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(VC / "reports/eval_pipeline.log"),
                              logging.StreamHandler()])
log = logging.getLogger("eval")


def dur(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                                   "-show_format", str(p)], capture_output=True, text=True,
                                  timeout=30).stdout or "{}")
    return float(j.get("format", {}).get("duration") or 0)


def pcm_dur(p, sr=16000):
    r = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True, timeout=120)
    return len(r.stdout) / 4 / sr if r.returncode == 0 else 0.0


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def norm(t):
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", t)
    return " ".join(t.split())


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer_cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    rw, hw = r.split(), h.split()
    return lev(rw, hw) / max(len(rw), 1), lev(list(r), list(h)) / max(len(r), 1)


def run_worker(script, *args):
    r = subprocess.run([PY, str(SC / script), *args], capture_output=True, text=True)
    log.info("%s rc=%d tail=%s", script, r.returncode, (r.stdout or "")[-300:].replace("\n", " | "))
    if r.returncode != 0:
        log.error("%s stderr=%s", script, (r.stderr or "")[-400:])


def main():
    pilot = "--pilot" in sys.argv
    scripts = {}
    f = REPO / "src/data/stt/finetuning/datasets/unannotated/metadata.csv"
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("script_reference"):
                scripts[Path(r.get("audio_path") or r.get("raw_path", "")).stem] = r["script_reference"]

    state_f = WORK / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}

    # ---------- Phase A: refs + test selection + GT export ----------
    speakers = []
    for root, dirs, files in os.walk(RAW):
        rel = Path(root).relative_to(RAW)
        if any(p in EXCLUDE for p in rel.parts):
            dirs[:] = []
            continue
        af = sorted(x for x in files if Path(x).suffix.lower() in AUDIO_EXT)
        if af:
            speakers.append((rel, Path(root), af))
        dirs[:] = [x for x in dirs if x not in EXCLUDE]
    speakers.sort(key=lambda t: str(t[0]))

    asr_jobs, gen_jobs = [], []
    done_gen = set()
    gm_path = TEST / "manifests/test_generation_manifest.csv"
    if gm_path.exists():
        done_gen = {(r["speaker_id"], r["test_id"]) for r in csv.DictReader(open(gm_path))
                    if r["status"] == "ok"}

    for rel, d, af in speakers:
        sid = "_".join(rel.parts)
        if pilot and sid not in PILOT:
            continue
        s0 = state.get(sid, {})
        meta0 = VC / rel / "metadata.json"
        ref_src = json.loads(meta0.read_text()).get("reference_audio", {}).get("source_file") if meta0.exists() else None
        ref_sel = VC / rel / "reference" / "reference_selected.wav"
        ref_orig = VC / rel / "reference" / "reference_original.wav"
        if not ref_sel.exists():
            state[sid] = {"status": "NOT_EVALUABLE:no_reference_profile"}
            continue
        pref_dir = PROF / rel / "reference"
        pref_dir.mkdir(parents=True, exist_ok=True)
        pref, porig = pref_dir / "reference_processed.wav", pref_dir / "reference_original.wav"
        if not pref.exists():
            shutil.copy2(ref_sel, pref)
        if ref_orig.exists() and not porig.exists():
            shutil.copy2(ref_orig, porig)

        if not s0.get("test_id"):
            cands = [(x, scripts.get(Path(x).stem, "")) for x in af if x != ref_src]
            if not cands:
                state[sid] = {"status": "NOT_EVALUABLE:no_independent_audio", "ref": str(pref)}
                continue
            cands.sort(key=lambda c: (not bool(c[1]), abs(min(pcm_dur(d / c[0]) or 99, 10) - 6)))
            tf, scr = cands[0]
            s0 = {"test_id": Path(tf).stem, "test_src": str(d / tf), "script_ref": scr,
                  "ref": str(pref), "ref_src": ref_src}
            gt = TEST / "ground_truth" / rel / f"{s0['test_id']}.wav"
            if not gt.exists():
                gt.parent.mkdir(parents=True, exist_ok=True)
                r = subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", str(d / tf), "-ac", "1",
                                    "-ar", "24000", str(gt)], timeout=120)
                if r.returncode != 0:
                    s0["status"] = "FAILED:gt_decode"
                    state[sid] = s0
                    continue
            s0["gt"] = str(gt)
            state[sid] = s0
        state_f.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        asr_jobs.append({"key": f"GT::{sid}::{s0['test_id']}", "path": s0["gt"]})

    state_f.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    n_ready = sum(1 for v in state.values() if v.get("gt"))
    log.info("Phase A done: %d speakers, %d with GT", len(state), n_ready)

    # ---------- Phase B: ASR on GT ----------
    (WORK / "asr_gt_jobs.jsonl").write_text("\n".join(json.dumps(j) for j in asr_jobs))
    run_worker("worker_asr.py", str(WORK / "asr_gt_jobs.jsonl"), str(WORK / "asr_gt_results.jsonl"))
    gt_asr = {}
    if (WORK / "asr_gt_results.jsonl").exists():
        for l in open(WORK / "asr_gt_results.jsonl"):
            r = json.loads(l)
            gt_asr[r["key"]] = r

    # finalize transcripts
    for sid, s0 in state.items():
        if not s0.get("gt"):
            continue
        r = gt_asr.get(f"GT::{sid}::{s0['test_id']}", {})
        hyp = r.get("text", "")
        if s0.get("script_ref"):
            w, _ = wer_cer(s0["script_ref"], hyp) if hyp else (1.0, 1.0)
            s0["transcript"] = s0["script_ref"]
            s0["tstatus"] = ("script_inferred+asr_corroborated" if w <= 0.25
                             else f"script_inferred+asr_divergent(wer={w:.2f})")
        else:
            s0["transcript"] = hyp
            s0["tstatus"] = "asr_unverified"
        if s0["transcript"] and (sid, s0["test_id"]) not in done_gen:
            gen_jobs.append({"speaker_id": sid, "test_id": s0["test_id"], "text": s0["transcript"],
                             "ref": s0["ref"],
                             "out": str(TEST / "generated_audio" / sid.replace("_", "/") / f"{s0['test_id']}.wav"),
                             "gt": s0["gt"]})
    state_f.write_text(json.dumps(state, ensure_ascii=False, indent=1))

    # ---------- Phase C: generation ----------
    (WORK / "gen_jobs.jsonl").write_text("\n".join(json.dumps(j, ensure_ascii=False) for j in gen_jobs))
    run_worker("worker_gen.py", str(WORK / "gen_jobs.jsonl"), str(gm_path))

    # ---------- Phase D: ASR on generated + similarity ----------
    gen_rows = [r for r in csv.DictReader(open(gm_path))] if gm_path.exists() else []
    ok = [r for r in gen_rows if r["status"] == "ok" and (not pilot or r["speaker_id"] in PILOT)]
    (WORK / "asr_gen_jobs.jsonl").write_text("\n".join(
        json.dumps({"key": f"GEN::{r['speaker_id']}::{r['test_id']}", "path": r["generated_audio"]})
        for r in ok))
    run_worker("worker_asr.py", str(WORK / "asr_gen_jobs.jsonl"), str(WORK / "asr_gen_results.jsonl"))
    gen_asr = {}
    if (WORK / "asr_gen_results.jsonl").exists():
        for l in open(WORK / "asr_gen_results.jsonl"):
            r = json.loads(l)
            gen_asr[r["key"]] = r
    (WORK / "emb_pairs.jsonl").write_text("\n".join(
        json.dumps({"key": f"{r['speaker_id']}::{r['test_id']}", "a": r["gt_audio"],
                    "b": r["generated_audio"]}) for r in ok))
    run_worker("worker_emb.py", str(WORK / "emb_pairs.jsonl"), str(WORK / "emb_results.jsonl"))
    emb = {}
    if (WORK / "emb_results.jsonl").exists():
        for l in open(WORK / "emb_results.jsonl"):
            r = json.loads(l)
            emb[r["key"]] = r

    # ---------- Phase E: evaluation CSVs ----------
    with open(EVAL / "wer_cer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "reference_text",
                                           "transcript_status", "asr_hypothesis", "wer", "cer", "status"])
        w.writeheader()
        for r in ok:
            k = f"GEN::{r['speaker_id']}::{r['test_id']}"
            hyp = gen_asr.get(k, {}).get("text", "")
            st = state.get(r["speaker_id"], {})
            wr, cr = wer_cer(r["input_transcript"], hyp) if hyp else ("", "")
            w.writerow({"speaker_id": r["speaker_id"], "test_id": r["test_id"],
                        "reference_text": r["input_transcript"],
                        "transcript_status": st.get("tstatus", ""), "asr_hypothesis": hyp,
                        "wer": round(wr, 4) if wr != "" else "", "cer": round(cr, 4) if cr != "" else "",
                        "status": "ok" if hyp else "NOT_EVALUABLE:asr_failed"})
    with open(EVAL / "speaker_similarity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "gt_audio", "generated_audio",
                                           "cosine_similarity", "model", "status"])
        w.writeheader()
        for r in ok:
            e = emb.get(f"{r['speaker_id']}::{r['test_id']}", {})
            w.writerow({"speaker_id": r["speaker_id"], "test_id": r["test_id"],
                        "gt_audio": r["gt_audio"], "generated_audio": r["generated_audio"],
                        "cosine_similarity": e.get("similarity", ""),
                        "model": e.get("model", "microsoft/wavlm-base-plus-sv"),
                        "status": e.get("status", "NOT_EVALUABLE")})
    with open(EVAL / "latency.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "latency_s",
                                           "output_duration_s", "rtf"])
        w.writeheader()
        for r in ok:
            w.writerow({k: r[k] for k in ["speaker_id", "test_id", "latency_s",
                                        "output_duration_s", "rtf"]})
    with open(EVAL / "audio_quality.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "generated_audio", "mos_naturalness",
                                           "mos_intelligibility", "n_raters", "status"])
        w.writeheader()
        for r in ok:
            w.writerow({"speaker_id": r["speaker_id"], "test_id": r["test_id"],
                        "generated_audio": r["generated_audio"], "mos_naturalness": "",
                        "mos_intelligibility": "", "n_raters": 0, "status": "pending_human_eval"})

    # reference_manifest + test_manifest + summary
    with open(VC / "manifests/reference_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "source_path", "reference_audio",
                                           "duration_s", "md5", "status"])
        w.writeheader()
        for rel, d, af in speakers:
            sid = "_".join(rel.parts)
            if pilot and sid not in PILOT:
                continue
            s0 = state.get(sid, {})
            pref = s0.get("ref", "")
            w.writerow({"speaker_id": sid, "source_path": str(d / (s0.get("ref_src") or "?")),
                        "reference_audio": pref,
                        "duration_s": round(dur(pref), 3) if pref and Path(pref).exists() else "",
                        "md5": md5(pref) if pref and Path(pref).exists() else "",
                        "status": "ok" if pref else s0.get("status", "?")})
    with open(VC / "manifests/test_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["speaker_id", "test_id", "source_path", "gt_audio",
                                           "duration_s", "md5", "transcript", "transcript_status",
                                           "split_status"])
        w.writeheader()
        for sid, s0 in sorted(state.items()):
            gt = s0.get("gt", "")
            w.writerow({"speaker_id": sid, "test_id": s0.get("test_id", ""),
                        "source_path": s0.get("test_src", ""),
                        "gt_audio": gt, "duration_s": round(dur(gt), 3) if gt else "",
                        "md5": md5(gt) if gt and Path(gt).exists() else "",
                        "transcript": s0.get("transcript", ""),
                        "transcript_status": s0.get("tstatus", ""),
                        "split_status": s0.get("status", "ok")})

    rows = list(csv.DictReader(open(EVAL / "wer_cer.csv")))
    wers = [float(r["wer"]) for r in rows if r["wer"]]
    cers = [float(r["cer"]) for r in rows if r["cer"]]
    sims = [float(r["cosine_similarity"]) for r in csv.DictReader(open(EVAL / "speaker_similarity.csv")) if r["cosine_similarity"]]
    lats = [float(r["rtf"]) for r in csv.DictReader(open(EVAL / "latency.csv")) if r["rtf"]]
    summary = {"speakers_total": len(state),
               "speakers_evaluable": sum(1 for v in state.values() if v.get("gt")),
               "generated_ok": len(ok), "generated_failed": sum(1 for r in gen_rows if r["status"] != "ok"),
               "wer_mean": round(sum(wers) / len(wers), 4) if wers else None,
               "cer_mean": round(sum(cers) / len(cers), 4) if cers else None,
               "similarity_mean": round(sum(sims) / len(sims), 4) if sims else None,
               "rtf_mean": round(sum(lats) / len(lats), 3) if lats else None,
               "model": "g-group-ai-lab/g-omnivoice (omnivoice 0.2.1, cpu, fp32)",
               "asr": "openai/whisper-large-v3-turbo",
               "speaker_embedding": "microsoft/wavlm-base-plus-sv"}
    (EVAL / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    log.info("DONE %s", json.dumps(summary))


if __name__ == "__main__":
    main()
