#!/usr/bin/env python3
"""Phase 6A — audio dataset validation.

Revalidates audio_inventory.csv against the real filesystem:
  * on-disk files   : stat + md5 checksum + decode probe (soundfile, ffmpeg for m4a)
  * archive members : ZIPPATH::member rows via zipfile (CRC on read) + md5 + ffprobe/ffmpeg
  * coverage scan   : audio files on disk not represented in the inventory
  * reconciliation  : download_manifest.csv md5/size, annotations.json expected files

Writes logs/phase6/validation_rows.csv, validation_issues.csv, validation_summary.json.
Read-only against the dataset; temp files go under logs/phase6/tmp.
"""
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "audio_inventory.csv"
ANNOTATIONS = ROOT / "data" / "annotations.json"
MANIFEST = ROOT / "src" / "data" / "stt" / "manifests" / "download_manifest.csv"
OUTDIR = ROOT / "logs" / "phase6"
PROBE_CACHE = OUTDIR / "probe_rows.csv"
TMPDIR = OUTDIR / "tmp"

FFPROBE = "/opt/homebrew/bin/ffprobe"
FFMPEG = "/opt/homebrew/bin/ffmpeg"

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".opus", ".ogg", ".flac", ".webm", ".mka", ".mp4", ".aac", ".wma"}
COVERAGE_SKIP_PARTS = {"Open_Datasets", ".venv", "node_modules", ".git"}
SILENCE_ABS = 1e-4          # |x| below this counts as silence
SILENT_RMS_DBFS = -60.0     # whole file below this is "silent"
CLIP_FRAC_MIN = 0.001       # fraction of samples at full scale before flagging
DUR_TOL_S = 0.15            # inventory-vs-probed duration tolerance
FFMPEG_TIMEOUT = 90

_tls = threading.local()


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def zip_handle(path: Path) -> zipfile.ZipFile:
    key = str(path)
    z = _tls.__dict__.get(key)
    if z is None:
        z = zipfile.ZipFile(key)
        _tls.__dict__[key] = z
    return z


def pcm_stats(pcm: np.ndarray, nch: int) -> dict:
    if pcm.size == 0 or nch <= 0:
        return {"frames": 0}
    frames = pcm.reshape(-1, nch)
    peak = float(np.abs(frames).max())
    rms = float(np.sqrt(np.mean(frames.astype(np.float64) ** 2)))
    return {
        "peak": peak,
        "rms_dbfs": 20.0 * math.log10(rms) if rms > 0 else -np.inf,
        "clip_frac": float(np.mean(np.abs(frames) >= 0.999)),
        "silence_frac": float(np.mean(np.abs(frames) < SILENCE_ABS)),
        "frames": int(frames.shape[0]),
    }


def ffprobe_file(probe_path: str):
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries",
         "stream=codec_name,sample_rate,channels,bits_per_sample:format=duration",
         "-of", "json", probe_path],
        capture_output=True, text=True, timeout=FFMPEG_TIMEOUT,
    )
    if r.returncode != 0:
        return None
    streams = (json.loads(r.stdout)).get("streams") or []
    if not streams:
        return None
    a = streams[0]
    fmt = json.loads(r.stdout).get("format", {})
    try:
        dur = float(fmt.get("duration"))
    except (TypeError, ValueError):
        dur = None
    return {
        "codec": a.get("codec_name"),
        "sample_rate": int(a.get("sample_rate") or 0),
        "channels": int(a.get("channels") or 0),
        "bits_per_sample": a.get("bits_per_sample"),
        "duration": dur,
    }


def decode_via_ffmpeg(src, suffix=".bin"):
    """src: bytes or filesystem path. Returns (info, pcm_float32|None) or None."""
    if isinstance(src, (bytes, bytearray)):
        TMPDIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TMPDIR, delete=False) as t:
            t.write(src)
        probe_path, is_temp = t.name, True
    else:
        probe_path, is_temp = str(src), False
    try:
        info = ffprobe_file(probe_path)
        if not info:
            return None
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-i", probe_path,
             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
            capture_output=True, timeout=FFMPEG_TIMEOUT,
        )
        pcm = np.frombuffer(r.stdout, dtype=np.float32) if r.returncode == 0 and r.stdout else None
        if pcm is not None and info["sample_rate"] and info["channels"]:
            info["decoded_duration"] = pcm.size / info["channels"] / info["sample_rate"]
        else:
            info["decoded_duration"] = info.get("duration")
        return info, pcm
    except Exception:
        return None
    finally:
        if is_temp:
            try:
                os.unlink(probe_path)
            except OSError:
                pass


def decode_via_soundfile(raw, path):
    """Returns (info, pcm_float32) or None."""
    try:
        if raw is not None:
            bio = io.BytesIO(raw)
            i = sf.info(bio)
            bio.seek(0)
            data, sr = sf.read(bio, dtype="float32", always_2d=True)
        else:
            i = sf.info(str(path))
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        dur = i.frames / sr if sr else None
        return {
            "codec": f"{i.format}/{i.subtype}",
            "sample_rate": sr,
            "channels": data.shape[1],
            "bits_per_sample": i.subtype,
            "duration": dur,
            "decoded_duration": dur,
        }, data
    except Exception:
        return None


def probe_member(relpath: str) -> dict:
    out = {"relative_path": relpath, "issues": []}
    zpath_str, member = relpath.split("::", 1)
    zpath = ROOT / zpath_str
    if not zpath.exists():
        out["issues"].append("MISSING_ZIP")
        return out
    try:
        raw = zip_handle(zpath).read(member)  # raises on CRC failure
    except KeyError:
        out["issues"].append("MISSING_MEMBER")
        return out
    except zipfile.BadZipFile:
        out["issues"].append("CRC_FAIL")
        return out
    out["md5"] = md5_bytes(raw)
    res = decode_via_soundfile(raw, None) or decode_via_ffmpeg(raw, Path(member).suffix.lower())
    if not res:
        out["issues"].append("DECODE_FAIL")
        return out
    info, pcm = res
    out.update(info)
    if pcm is not None:
        out.update(pcm_stats(pcm, info["channels"]))
    return out


def probe_file(relpath: str) -> dict:
    out = {"relative_path": relpath, "issues": []}
    p = ROOT / relpath
    if not p.exists():
        out["issues"].append("MISSING_FILE")
        return out
    out["md5"] = md5_bytes(p.read_bytes())
    res = decode_via_soundfile(None, p) or decode_via_ffmpeg(str(p), p.suffix.lower())
    if not res:
        out["issues"].append("DECODE_FAIL")
        return out
    info, pcm = res
    out.update(info)
    if pcm is not None:
        out.update(pcm_stats(pcm, info["channels"]))
    return out


def classify_issues(row: dict, probe: dict) -> list:
    issues = list(probe.get("issues") or [])
    if pd.notna(probe.get("md5")) and pd.notna(row.get("checksum")) and probe["md5"] != row["checksum"]:
        issues.append("MD5_MISMATCH")
    ext = str(row.get("file_extension") or "").lower()
    codec = str(probe.get("codec") or "")
    if ext == ".wav" and codec and not codec.upper().startswith("WAV"):
        issues.append("CONTAINER_MISMATCH")
    if pd.notna(row.get("sample_rate")) and pd.notna(probe.get("sample_rate")) \
            and probe.get("sample_rate") and int(row["sample_rate"]) != probe["sample_rate"]:
        issues.append("SR_MISMATCH")
    if pd.notna(row.get("channels")) and pd.notna(probe.get("channels")) \
            and probe.get("channels") and int(row["channels"]) != probe["channels"]:
        issues.append("CH_MISMATCH")
    if pd.notna(row.get("duration_seconds")) and pd.notna(probe.get("decoded_duration")) \
            and abs(float(row["duration_seconds"]) - probe["decoded_duration"]) > DUR_TOL_S:
        issues.append("DURATION_MISMATCH")
    if probe.get("frames") == 0:
        issues.append("EMPTY")
    elif pd.notna(probe.get("rms_dbfs")) and probe.get("rms_dbfs") != -np.inf \
            and probe["rms_dbfs"] < SILENT_RMS_DBFS:
        issues.append("SILENT")
    if pd.notna(probe.get("clip_frac")) and probe["clip_frac"] > CLIP_FRAC_MIN:
        issues.append("CLIPPED")
    return issues


def find_audio_files():
    for dirpath, _dirs, files in os.walk(ROOT):
        rel_dir = Path(dirpath).relative_to(ROOT)
        if set(rel_dir.parts) & COVERAGE_SKIP_PARTS:
            continue
        for f in files:
            if Path(f).suffix.lower() in AUDIO_EXTS:
                yield str(rel_dir / f)


def coverage_info(relpath: str) -> dict:
    """Light header-only probe for uncovered files."""
    try:
        i = sf.info(str(ROOT / relpath))
        return {"relative_path": relpath, "codec": f"{i.format}/{i.subtype}",
                "sample_rate": i.samplerate, "channels": i.channels,
                "duration": i.frames / i.samplerate if i.samplerate else None}
    except Exception:
        res = ffprobe_file(str(ROOT / relpath))
        out = {"relative_path": relpath}
        out.update(res or {"codec": "UNREADABLE"})
        return out


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    TMPDIR.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(INVENTORY)
    print(f"inventory rows: {len(inv)}", flush=True)

    ordered = inv
    is_member = ordered["relative_path"].astype(str).str.contains("::")
    print(f"  on-disk rows: {(~is_member).sum()}, archive-member rows: {is_member.sum()}", flush=True)

    def work(rel):
        return probe_member(rel) if "::" in str(rel) else probe_file(rel)

    if PROBE_CACHE.exists():
        res_df = pd.read_csv(PROBE_CACHE).set_index("relative_path")
        res_df["issues"] = res_df["issues"].apply(
            lambda s: json.loads(s) if isinstance(s, str) else [])
        print(f"  probe cache: loaded {len(res_df)} rows", flush=True)
    else:
        results = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for n, probe in enumerate(ex.map(work, ordered["relative_path"].tolist(), chunksize=4)):
                results.append(probe)
                if (n + 1) % 250 == 0:
                    print(f"  probed {n + 1}/{len(ordered)}", flush=True)
        res_df = pd.DataFrame(results).set_index("relative_path")
        cache_out = res_df.copy()
        cache_out["issues"] = cache_out["issues"].apply(json.dumps)
        cache_out.to_csv(PROBE_CACHE)
        print(f"  probe cache: wrote {len(res_df)} rows", flush=True)
    joined = ordered.copy()
    joined["issues"] = [
        classify_issues(row, res_df.loc[rp].to_dict() if rp in res_df.index else {"issues": ["NOT_PROBED"]})
        for row, rp in zip(ordered.to_dict("records"), ordered["relative_path"])
    ]
    for col in ("codec", "decoded_duration", "rms_dbfs", "clip_frac", "silence_frac"):
        joined[col] = [res_df.loc[rp][col] if rp in res_df.index and col in res_df.columns else np.nan
                       for rp in ordered["relative_path"]]

    # duplicates among on-disk files by content md5
    disk_md5 = res_df[~res_df.index.astype(str).str.contains("::")]["md5"].dropna()
    dup_groups = {k: v for k, v in
                  disk_md5.groupby(disk_md5).apply(lambda s: list(s.index)).items()
                  if len(v) > 1}
    dup_paths = set(p for paths in dup_groups.values() for p in paths)
    joined["issues"] = [
        i + ["DUPLICATE"] if rp in dup_paths else i
        for i, rp in zip(joined["issues"], joined["relative_path"])
    ]

    # coverage scan: audio on disk not represented in the inventory
    inv_paths = set(inv["relative_path"].astype(str))
    disk_audio = sorted(find_audio_files())
    uncovered = [p for p in disk_audio if p not in inv_paths]
    print(f"coverage: {len(disk_audio)} audio files on disk, {len(uncovered)} not in inventory", flush=True)

    coverage_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, info in enumerate(ex.map(coverage_info, uncovered, chunksize=8)):
            coverage_rows.append(info)
            if (n + 1) % 1000 == 0:
                print(f"  coverage-probed {n + 1}/{len(uncovered)}", flush=True)
    cov_df = pd.DataFrame(coverage_rows)
    cov_df.to_csv(OUTDIR / "coverage_rows.csv", index=False)

    # manifest reconciliation; rows with a null local_relative_path cannot be
    # checked and are counted separately, not as missing files
    man = pd.read_csv(MANIFEST)
    man_missing, man_md5_bad, man_null_path = [], [], 0
    for r in man.itertuples(index=False):
        lp = r.local_relative_path
        if pd.isna(lp) or not str(lp).strip():
            man_null_path += 1
            continue
        lp = str(lp)
        p = ROOT / lp
        if not p.exists():
            man_missing.append(lp)
        elif md5_bytes(p.read_bytes()) != str(r.md5):
            man_md5_bad.append(lp)

    # annotations reconciliation: recorded paths are flat (no speaker subdir),
    # actual files live under <speaker>/<group>/ dirs, so match by basename.
    # When a basename exists in several speaker dirs, resolve it the same way
    # evaluate_asr.py does: paths under BENCHMARK_SOURCE_DIRS win by tuple
    # order (canonical folders for annotated file_ids).
    from stt_paths import BENCHMARK_SOURCE_DIRS
    ann = json.loads(ANNOTATIONS.read_text())
    recs = ann.get("annotations") or ann.get("recordings") or ann.get("entries") or {}
    recs = list(recs.values()) if isinstance(recs, dict) else recs
    base_idx = {}
    for rp in res_df.index.astype(str):
        base_idx.setdefault(rp.rsplit("/", 1)[-1], set()).add(rp)
    ann_missing, ann_ambiguous = set(), set()
    ann_resolved, ann_multi = [], []
    scopes = {
        "expected_raw_file": "data/raw/real_voice/",
        "expected_wav_file": "src/data/stt/processed/real_voice/wav/",
    }

    def canon_rank(hit: str, scope: str) -> int:
        rel_dir = hit[len(scope):].rsplit("/", 1)[0]
        try:
            return BENCHMARK_SOURCE_DIRS.index(rel_dir)
        except ValueError:
            return len(BENCHMARK_SOURCE_DIRS)

    for rec in recs:
        for k, scope in scopes.items():
            f = rec.get(k)
            if not f:
                continue
            if (ROOT / f).exists() or (ROOT / "src" / "data" / "stt" / f).exists():
                continue
            hits = base_idx.get(Path(f).name, set())
            scoped = sorted(hits, key=lambda h: (canon_rank(h, scope), h))
            scoped = [h for h in scoped if h.startswith(scope)]
            if not scoped:
                (ann_ambiguous if hits else ann_missing).add(f)
            elif len(scoped) == 1:
                ann_resolved.append({"recorded": f, "resolved": scoped[0], "candidates": 1})
            elif canon_rank(scoped[0], scope) < len(BENCHMARK_SOURCE_DIRS):
                ann_resolved.append({"recorded": f, "resolved": scoped[0], "candidates": len(scoped)})
                ann_multi.append({"recorded": f, "resolved": scoped[0], "candidates": scoped})
            else:
                ann_ambiguous.add(f)

    joined.to_csv(OUTDIR / "validation_rows.csv", index=False)
    joined[joined["issues"].apply(bool)][
        ["relative_path", "data_type", "file_extension", "issues"]
    ].to_csv(OUTDIR / "validation_issues.csv", index=False)

    cov_by_group = cov_df["relative_path"].astype(str).str.split("/").str[:3].str.join("/").value_counts()
    summary = {
        "inventory_rows": int(len(inv)),
        "on_disk_rows": int((~is_member).sum()),
        "archive_member_rows": int(is_member.sum()),
        "probed": int(len(res_df)),
        "valid_rows": int((~joined["issues"].apply(bool)).sum()),
        "rows_with_issues": int(joined["issues"].apply(bool).sum()),
        "issue_counts": {str(k): int(v) for k, v in joined["issues"].explode().value_counts().items()},
        "n_duplicate_groups": len(dup_groups),
        "duplicate_md5_groups": dup_groups,
        "audio_files_on_disk": len(disk_audio),
        "uncovered_on_disk_count": len(uncovered),
        "uncovered_by_group": {str(k): int(v) for k, v in cov_by_group.items()},
        "coverage_unreadable": sorted(cov_df[cov_df["codec"] == "UNREADABLE"]["relative_path"].tolist()) if "codec" in cov_df else [],
        "manifest_rows": int(len(man)),
        "manifest_null_path_rows": man_null_path,
        "manifest_missing_files": man_missing,
        "manifest_md5_mismatch": man_md5_bad,
        "annotations_expected_missing": sorted(ann_missing),
        "annotations_basename_ambiguous": sorted(ann_ambiguous),
        "annotations_resolved_count": len(ann_resolved),
        "annotations_resolved_multi_candidate": ann_multi,
        "sample_rate_distribution": {
            str(k): int(v) for k, v in res_df["sample_rate"].dropna().astype(int).value_counts().items()
        },
        "format_distribution": {
            str(k): int(v) for k, v in res_df["codec"].dropna().value_counts().head(30).items()
        },
    }
    (OUTDIR / "validation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in (
        "inventory_rows", "probed", "valid_rows", "rows_with_issues",
        "issue_counts", "uncovered_on_disk_count", "manifest_rows")}, indent=2))


if __name__ == "__main__":
    main()
