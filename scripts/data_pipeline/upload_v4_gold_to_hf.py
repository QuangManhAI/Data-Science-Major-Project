#!/usr/bin/env python3
"""Batch 4 / Task 4.2: Upload sealed `v4_gold` Real+Sim 17-Class Dataset Archive to Private Hugging Face Repo.

Authentication (NEVER hardcode tokens):
  - Export `HF_TOKEN=hf_...` or login via `.venv/bin/hf auth login` (`~/.cache/huggingface/token`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_DIR = REPO_ROOT / "data" / "hf_release_v4_gold"
DEFAULT_REPO_ID = "bushle/hospital-merged-yolo26-v4-gold"

REQUIRED_FILES = [
    "hospital_merged_yolo26_v4_gold.tar.gz",
    "README.md",
    "dataset_audit_report.json",
    "test_manifest_sha256.json",
    "sha256sums.txt",
]


def upload_v4_gold_release(
    release_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    private: bool = True,
    commit_message: str = "Upload sealed v4_gold 17-class Real+Sim YOLO26 dataset archive (audit_passed=True)",
) -> None:
    missing = [f for f in REQUIRED_FILES if not (release_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required v4_gold release files in {release_dir}: {missing}")

    # Fail-closed: refuse to publish unless dataset_audit_report.json passed 100%!
    audit = json.loads((release_dir / "dataset_audit_report.json").read_text(encoding="utf-8"))
    if not audit.get("audit_passed", False):
        raise RuntimeError(
            f"Refusing to upload unsealed dataset: audit_passed=False, violations={audit.get('violations')}"
        )

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    user = who.get("name") or who.get("fullname") or "unknown"
    print(f"Authenticated on Hugging Face as: {user}")
    print(f"Ensuring private dataset repo exists: {repo_id} (private={private}) ...")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    print(f"Uploading {len(REQUIRED_FILES)} files from {release_dir} -> {repo_id} ...")
    api.upload_folder(
        folder_path=str(release_dir),
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=REQUIRED_FILES,
        commit_message=commit_message,
    )

    remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    missing_remote = [f for f in REQUIRED_FILES if f not in remote_files]
    if missing_remote:
        raise RuntimeError(f"Upload verification failed; missing on remote: {missing_remote}")

    print(f"Upload verified 100%! Sealed v4_gold dataset live at: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload sealed v4_gold dataset archive to Hugging Face Hub.")
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--public", action="store_true")
    parser.add_argument(
        "--message",
        default="Upload sealed v4_gold 17-class Real+Sim YOLO26 dataset archive (0% leak, 17-class verified)",
    )
    args = parser.parse_args()
    upload_v4_gold_release(
        release_dir=args.release_dir,
        repo_id=args.repo_id,
        private=not args.public,
        commit_message=args.message,
    )


if __name__ == "__main__":
    main()
