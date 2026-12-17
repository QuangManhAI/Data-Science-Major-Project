"""Survey all subjects, metadata, poses, and file inventories of digitalrealitylab/HSRD-100 on Hugging Face."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request, urlopen

OUT_JSON = Path("experiments/results/real_npc_bench/hsrd100_catalog.json")
API_BASE = "https://huggingface.co/api/datasets/digitalrealitylab/HSRD-100/tree/main"
RAW_BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main"


def fetch_json(url: str) -> object:
    req = Request(url, headers={"User-Agent": "real-npc-survey/1.0"})
    with urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    root_entries = fetch_json(API_BASE)
    print("ROOT_ENTRIES:", [(e.get("type"), e.get("path")) for e in root_entries])

    # Find prefix holding HSR* directories
    base_prefix = ""
    subject_dirs = [e["path"] for e in root_entries if e.get("type") == "directory" and Path(e["path"]).name.startswith("HSR")]
    if not subject_dirs:
        for e in root_entries:
            if e.get("type") == "directory":
                sub = fetch_json(f"{API_BASE}/{e['path']}")
                hsrs = [x["path"] for x in sub if x.get("type") == "directory" and Path(x["path"]).name.startswith("HSR")]
                if hsrs:
                    base_prefix = e["path"]
                    subject_dirs = sorted(hsrs)
                    break
    else:
        subject_dirs = sorted(subject_dirs)

    print(f"Found {len(subject_dirs)} HSRD-100 subjects under '{base_prefix}': {[Path(s).name for s in subject_dirs]}")

    catalog = {
        "dataset": "digitalrealitylab/HSRD-100",
        "license": "CC BY 4.0",
        "base_prefix": base_prefix,
        "subjects": [],
    }
    for subj_path in subject_dirs:
        subj_id = Path(subj_path).name
        subj_entries = fetch_json(f"{API_BASE}/{subj_path}")
        meta = {}
        pose_dirs = []
        for e in subj_entries:
            name = Path(e["path"]).name
            if name.endswith("person_meta.json") or name == "meta.json":
                try:
                    meta = fetch_json(f"{RAW_BASE}/{e['path']}")
                except Exception as exc:
                    meta = {"error": str(exc)}
            elif e.get("type") == "directory":
                pose_dirs.append(e["path"])
        pose_dirs.sort()
        poses_info = []
        for pd in pose_dirs:
            p_entries = fetch_json(f"{API_BASE}/{pd}")
            files = {}
            pose_meta = {}
            for fe in p_entries:
                fname = Path(fe["path"]).name
                files[fname] = {
                    "path": fe["path"],
                    "size_mb": round(fe.get("size", 0) / 1e6, 2),
                }
                if fname.endswith("pose_meta.json") or fname == "meta.json":
                    try:
                        pose_meta = fetch_json(f"{RAW_BASE}/{fe['path']}")
                    except Exception:
                        pass
            poses_info.append({
                "pose_id": Path(pd).name,
                "path": pd,
                "pose_meta": pose_meta,
                "files": files,
            })
        catalog["subjects"].append({
            "subject_id": subj_id,
            "path": subj_path,
            "person_meta": meta,
            "n_poses": len(poses_info),
            "poses": poses_info,
        })
        print(f"  {subj_id}: {len(poses_info)} poses | meta={meta}")

    OUT_JSON.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved full catalog -> {OUT_JSON}")


if __name__ == "__main__":
    main()
