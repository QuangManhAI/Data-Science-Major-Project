#!/usr/bin/env python3
"""Rename and convert Session 2 phone-captured images into pose-labeled PNGs.

Scans an input folder (recursively by default) for images, sorts them
chronologically using embedded filename timestamps (``YYYYMMDD_HHMMSS``),
EXIF capture timestamps, or file modification times, groups them into
(distance, angle) pose slots, converts them to orientation-corrected PNGs,
and writes ``rename_manifest.csv`` plus ``preview.html`` into the output folder.

Source files are NEVER modified or deleted. By default, outputs go to
``<input_dir>/test`` so you can inspect them before generating the final
``<name>_3a`` folder.

Local usage example:
    python scripts/vision/rename_session2_images.py ^
        --input-dir "path/to/downloaded_drive_folder" ^
        --name huy

Google Colab usage snippet:
    from google.colab import drive
    drive.mount('/content/drive')

    !python scripts/vision/rename_session2_images.py \\
        --input-dir "/content/drive/MyDrive/path/to/session2_folder" \\
        --name huy

    # After inspecting <input_dir>/test/preview.html and rename_manifest.csv,
    # optionally edit rename_manifest.csv and export to your final folder:
    !python scripts/vision/rename_session2_images.py \\
        --from-manifest "/content/drive/MyDrive/path/to/session2_folder/test/rename_manifest.csv" \\
        --output-dir "/content/drive/MyDrive/path/to/huy_3a"
"""

from __future__ import annotations

import argparse
import csv
import html
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageOps

DEFAULT_DISTANCES: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
DEFAULT_ANGLES: list[int] = [0, -45, -90, 180, 90, 45]
DEFAULT_IMAGES_PER_POSE: int = 2
DEFAULT_GAP_THRESHOLD: float = 2.5

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
FILENAME_TS_RE = re.compile(r"(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<seq>\d+))?")
EXIF_IFD_TAG = 0x8769
EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME = 306


@dataclass(frozen=True)
class ImageRecord:
    """Discovered source image with extracted capture timestamp metadata."""

    source_path: Path
    relative_path: str
    timestamp: datetime
    seq: int
    timestamp_source: str


@dataclass(frozen=True)
class RenamePlanItem:
    """Planned or manifest-loaded mapping from a source image to a PNG output."""

    index: int
    source_path: Path
    timestamp: str
    gap_seconds: str
    timestamp_source: str
    distance: str
    angle: str
    pose_index: str
    target_name: str
    status: str
    note: str


def _parse_exif_timestamp(path: Path) -> datetime | None:
    """Attempt to read DateTimeOriginal or DateTime from image EXIF metadata."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            raw_dt = None
            try:
                exif_ifd = exif.get_ifd(EXIF_IFD_TAG)
                if exif_ifd:
                    raw_dt = exif_ifd.get(EXIF_DATETIME_ORIGINAL)
            except Exception:
                raw_dt = None
            if not raw_dt:
                raw_dt = exif.get(EXIF_DATETIME_ORIGINAL) or exif.get(EXIF_DATETIME)
            if isinstance(raw_dt, bytes):
                raw_dt = raw_dt.decode("utf-8", errors="ignore")
            if isinstance(raw_dt, str):
                raw_dt = raw_dt.strip().rstrip("\x00")
                return datetime.strptime(raw_dt, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None
    return None


def parse_image_timestamp(path: Path) -> tuple[datetime, int, str]:
    """Extract capture timestamp from filename, EXIF metadata, or file mtime.

    Returns:
        (timestamp, sequence_number, source_label) where source_label is one of
        ``"filename"``, ``"exif"``, or ``"mtime"``.
    """
    match = FILENAME_TS_RE.search(path.stem)
    if match:
        date_part = match.group("date")
        time_part = match.group("time")
        seq_part = match.group("seq")
        try:
            dt = datetime.strptime(f"{date_part}_{time_part}", "%Y%m%d_%H%M%S")
            seq = int(seq_part) if seq_part is not None else 0
            return dt, seq, "filename"
        except ValueError:
            pass

    exif_dt = _parse_exif_timestamp(path)
    if exif_dt is not None:
        return exif_dt, 0, "exif"

    mtime_dt = datetime.fromtimestamp(path.stat().st_mtime)
    return mtime_dt, 0, "mtime"


def format_angle(angle: int) -> str:
    """Format an integer angle with an explicit sign (e.g. ``+0``, ``-45``, ``+180``)."""
    return f"+{angle}" if angle >= 0 else f"{angle}"


def build_target_name(name: str, distance: float, angle: int, pose_index: int) -> str:
    """Build the standardized Session 2 output PNG filename."""
    clean_name = name.strip().lower()
    if not clean_name:
        raise ValueError("Subject name must not be empty.")
    return f"{clean_name}_d{distance:.1f}_v{format_angle(angle)}_{pose_index}.png"


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return True if ``path`` equals or is inside ``parent``."""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def discover_images(
    input_dir: Path, output_dir: Path, recursive: bool = True
) -> list[Path]:
    """Discover supported image files under ``input_dir`` without touching outputs.

    Excludes ``output_dir``, any directory named ``test``, and any dot-directory
    encountered while walking ``input_dir``.
    """
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    input_resolved = input_dir.resolve()
    output_resolved = output_dir.resolve()
    discovered: list[Path] = []

    if not recursive:
        for entry in sorted(input_resolved.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                if _is_relative_to(entry.resolve(), output_resolved):
                    continue
                discovered.append(entry)
        return discovered

    for root, dirs, files in os.walk(input_resolved):
        root_path = Path(root)
        # Prune output directory, 'test' folders, and hidden directories in-place.
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d.startswith(".") or d.lower() == "test":
                continue
            candidate = (root_path / d).resolve()
            if _is_relative_to(candidate, output_resolved):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for filename in sorted(files):
            file_path = root_path / filename
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(file_path)

    return discovered


def build_image_records(paths: Iterable[Path], input_dir: Path) -> list[ImageRecord]:
    """Build and chronologically sort ``ImageRecord`` objects for discovered paths."""
    input_resolved = input_dir.resolve()
    records: list[ImageRecord] = []
    for path in paths:
        dt, seq, ts_source = parse_image_timestamp(path)
        try:
            rel = path.resolve().relative_to(input_resolved).as_posix()
        except ValueError:
            rel = path.name
        records.append(
            ImageRecord(
                source_path=path,
                relative_path=rel,
                timestamp=dt,
                seq=seq,
                timestamp_source=ts_source,
            )
        )

    records.sort(key=lambda r: (r.timestamp, r.seq, r.relative_path.lower()))
    return records


def _build_pose_slots(
    distances: Sequence[float], angles: Sequence[int]
) -> list[tuple[float, int]]:
    """Return ordered ``(distance, angle)`` pose slots."""
    return [(float(d), int(a)) for d in distances for a in angles]


def _make_item(
    index: int,
    rec: ImageRecord,
    gap_seconds: float | None,
    distance: float | None,
    angle: int | None,
    pose_index: int | None,
    target_name: str,
    status: str,
    note: str,
) -> RenamePlanItem:
    return RenamePlanItem(
        index=index,
        source_path=rec.source_path,
        timestamp=rec.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        gap_seconds="" if gap_seconds is None else f"{gap_seconds:.1f}",
        timestamp_source=rec.timestamp_source,
        distance="" if distance is None else f"{distance:.1f}",
        angle="" if angle is None else format_angle(angle),
        pose_index="" if pose_index is None else str(pose_index),
        target_name=target_name,
        status=status,
        note=note,
    )


def plan_renames(
    records: Sequence[ImageRecord],
    name: str,
    distances: Sequence[float] = DEFAULT_DISTANCES,
    angles: Sequence[int] = DEFAULT_ANGLES,
    images_per_pose: int = DEFAULT_IMAGES_PER_POSE,
    mode: str = "auto",
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
) -> tuple[list[RenamePlanItem], str]:
    """Map sorted ``ImageRecord`` entries to target pose filenames.

    Returns:
        ``(plan_items, effective_mode)`` where ``effective_mode`` is ``"fixed"``
        or ``"cluster"``.
    """
    if images_per_pose < 1:
        raise ValueError("--images-per-pose must be >= 1.")
    clean_name = name.strip().lower()
    if not clean_name:
        raise ValueError("--name must not be empty.")

    slots = _build_pose_slots(distances, angles)
    expected_total = len(slots) * images_per_pose

    if mode == "auto":
        effective_mode = "fixed" if len(records) == expected_total else "cluster"
    elif mode in {"fixed", "cluster"}:
        effective_mode = mode
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    items: list[RenamePlanItem] = []
    if not records:
        return items, effective_mode

    gaps: list[float | None] = [None]
    for i in range(1, len(records)):
        delta = (records[i].timestamp - records[i - 1].timestamp).total_seconds()
        gaps.append(delta)

    if effective_mode == "fixed":
        extra_counter = 0
        for idx, rec in enumerate(records):
            slot_idx = idx // images_per_pose
            pose_idx = (idx % images_per_pose) + 1
            if slot_idx < len(slots):
                dist, ang = slots[slot_idx]
                target = build_target_name(clean_name, dist, ang, pose_idx)
                items.append(
                    _make_item(
                        index=idx + 1,
                        rec=rec,
                        gap_seconds=gaps[idx],
                        distance=dist,
                        angle=ang,
                        pose_index=pose_idx,
                        target_name=target,
                        status="OK",
                        note="",
                    )
                )
            else:
                extra_counter += 1
                target = f"{clean_name}_extra_{extra_counter}.png"
                items.append(
                    _make_item(
                        index=idx + 1,
                        rec=rec,
                        gap_seconds=gaps[idx],
                        distance=None,
                        angle=None,
                        pose_index=None,
                        target_name=target,
                        status="EXTRA",
                        note=f"Exceeds {expected_total} expected images ({len(slots)} slots x {images_per_pose})",
                    )
                )
        return items, effective_mode

    # Cluster mode: split into pose bursts whenever gap > gap_threshold.
    clusters: list[list[tuple[int, ImageRecord, float | None]]] = []
    for idx, rec in enumerate(records):
        gap = gaps[idx]
        if not clusters or (gap is not None and gap > gap_threshold):
            clusters.append([(idx, rec, gap)])
        else:
            clusters[-1].append((idx, rec, gap))

    extra_counter = 0
    for cluster_idx, cluster in enumerate(clusters):
        cluster_size = len(cluster)
        if cluster_idx < len(slots):
            dist, ang = slots[cluster_idx]
            if cluster_size != images_per_pose:
                status = "WARN"
                note = f"Burst size {cluster_size} != expected {images_per_pose}"
            else:
                status = "OK"
                note = ""

            for pos_in_cluster, (orig_idx, rec, gap) in enumerate(cluster, start=1):
                target = build_target_name(clean_name, dist, ang, pos_in_cluster)
                items.append(
                    _make_item(
                        index=orig_idx + 1,
                        rec=rec,
                        gap_seconds=gap,
                        distance=dist,
                        angle=ang,
                        pose_index=pos_in_cluster,
                        target_name=target,
                        status=status,
                        note=note,
                    )
                )
        else:
            for orig_idx, rec, gap in cluster:
                extra_counter += 1
                target = f"{clean_name}_extra_{extra_counter}.png"
                items.append(
                    _make_item(
                        index=orig_idx + 1,
                        rec=rec,
                        gap_seconds=gap,
                        distance=None,
                        angle=None,
                        pose_index=None,
                        target_name=target,
                        status="EXTRA",
                        note=f"Cluster {cluster_idx + 1} exceeds {len(slots)} pose slots",
                    )
                )

    return items, effective_mode


def _convert_to_png(src: Path, dst: Path) -> None:
    """Open ``src``, apply EXIF orientation transpose, and save as PNG to ``dst``."""
    with Image.open(src) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "RGB", "L", "LA"):
            save_img = img
        elif img.mode == "P":
            has_transparency = "transparency" in img.info
            save_img = img.convert("RGBA" if has_transparency else "RGB")
        else:
            save_img = img.convert("RGB")
        save_img.save(dst, format="PNG")


def _write_manifest(items: Sequence[RenamePlanItem], manifest_path: Path) -> None:
    """Write ``rename_manifest.csv`` for inspection or ``--from-manifest`` edits."""
    fieldnames = [
        "index",
        "source_path",
        "timestamp",
        "gap_seconds",
        "timestamp_source",
        "distance",
        "angle",
        "pose_index",
        "target_name",
        "status",
        "note",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "index": item.index,
                    "source_path": str(item.source_path),
                    "timestamp": item.timestamp,
                    "gap_seconds": item.gap_seconds,
                    "timestamp_source": item.timestamp_source,
                    "distance": item.distance,
                    "angle": item.angle,
                    "pose_index": item.pose_index,
                    "target_name": item.target_name,
                    "status": item.status,
                    "note": item.note,
                }
            )


def _write_preview_html(items: Sequence[RenamePlanItem], preview_path: Path) -> None:
    """Generate a lightweight self-contained HTML contact sheet of output PNGs."""
    active = [it for it in items if it.target_name and it.status.upper() != "SKIP"]
    groups: dict[tuple[str, str], list[RenamePlanItem]] = {}
    for item in active:
        key = (
            item.distance if item.distance else "Extra",
            item.angle if item.angle else "Extra",
        )
        groups.setdefault(key, []).append(item)

    sections: list[str] = []
    for (dist, ang), group_items in groups.items():
        heading = (
            "Extra / Unassigned"
            if dist == "Extra"
            else f"Distance {html.escape(dist)}m &mdash; Angle {html.escape(ang)}&deg;"
        )
        cards: list[str] = []
        for it in group_items:
            badge_cls = "ok"
            if it.status.upper() == "WARN":
                badge_cls = "warn"
            elif it.status.upper() == "EXTRA":
                badge_cls = "extra"
            target_esc = html.escape(it.target_name)
            src_esc = html.escape(it.source_path.name)
            ts_esc = html.escape(it.timestamp)
            note_html = (
                f'<div class="note">{html.escape(it.note)}</div>' if it.note else ""
            )
            cards.append(
                f"""
                <div class="card {badge_cls}">
                  <a href="{target_esc}" target="_blank">
                    <img src="{target_esc}" alt="{target_esc}" loading="lazy">
                  </a>
                  <div class="meta">
                    <div class="target">{target_esc}</div>
                    <div class="sub">{src_esc} | {ts_esc}</div>
                    {note_html}
                  </div>
                </div>
                """
            )
        sections.append(
            f"<section><h2>{heading}</h2><div class='grid'>{''.join(cards)}</div></section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Session 2 Rename Preview</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  h1 {{ margin-bottom: 4px; }}
  .summary {{ color: #475569; margin-bottom: 24px; }}
  section {{ margin-bottom: 28px; }}
  h2 {{ font-size: 1.05rem; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 12px; }}
  .card {{ width: 220px; background: #fff; border: 2px solid #cbd5e1; border-radius: 8px; overflow: hidden; }}
  .card.warn {{ border-color: #f59e0b; }}
  .card.extra {{ border-color: #ef4444; }}
  .card img {{ width: 100%; height: 200px; object-fit: contain; background: #0f172a; display: block; }}
  .meta {{ padding: 8px; font-size: 12px; }}
  .target {{ font-weight: 600; word-break: break-all; }}
  .sub {{ color: #64748b; margin-top: 2px; }}
  .note {{ color: #b45309; margin-top: 4px; font-weight: 500; }}
</style>
</head>
<body>
  <h1>Session 2 Rename Preview</h1>
  <div class="summary">Total exported PNGs: {len(active)} | Inspect images and edit <code>rename_manifest.csv</code> if any pose needs adjustment.</div>
  {''.join(sections)}
</body>
</html>
"""
    preview_path.write_text(doc, encoding="utf-8")


def execute_plan(
    items: Sequence[RenamePlanItem], output_dir: Path, dry_run: bool = False
) -> None:
    """Convert and write PNGs, ``rename_manifest.csv``, and ``preview.html``."""
    if dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    seen_targets: set[str] = set()
    for item in items:
        if not item.target_name or item.status.upper() == "SKIP":
            continue
        if item.target_name in seen_targets:
            raise ValueError(f"Duplicate target filename in plan: {item.target_name}")
        seen_targets.add(item.target_name)
        if not item.source_path.exists():
            raise FileNotFoundError(f"Source image not found: {item.source_path}")
        _convert_to_png(item.source_path, output_dir / item.target_name)

    _write_manifest(items, output_dir / "rename_manifest.csv")
    _write_preview_html(items, output_dir / "preview.html")


def load_plan_from_manifest(manifest_path: Path) -> list[RenamePlanItem]:
    """Load an existing (optionally user-edited) ``rename_manifest.csv``."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    items: list[RenamePlanItem] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row_num, row in enumerate(reader, start=1):
            idx_str = (row.get("index") or "").strip()
            idx = int(idx_str) if idx_str.isdigit() else row_num
            items.append(
                RenamePlanItem(
                    index=idx,
                    source_path=Path((row.get("source_path") or "").strip()),
                    timestamp=(row.get("timestamp") or "").strip(),
                    gap_seconds=(row.get("gap_seconds") or "").strip(),
                    timestamp_source=(row.get("timestamp_source") or "").strip(),
                    distance=(row.get("distance") or "").strip(),
                    angle=(row.get("angle") or "").strip(),
                    pose_index=(row.get("pose_index") or "").strip(),
                    target_name=(row.get("target_name") or "").strip(),
                    status=(row.get("status") or "OK").strip(),
                    note=(row.get("note") or "").strip(),
                )
            )
    return items


def _print_plan_summary(
    items: Sequence[RenamePlanItem],
    effective_mode: str,
    expected_total: int,
    output_dir: Path,
    dry_run: bool,
) -> None:
    """Print human-readable mapping preview and summary counts."""
    print(f"Mode: {effective_mode} | Images: {len(items)} (expected {expected_total})")
    print(f"Output directory: {output_dir}{' [DRY RUN]' if dry_run else ''}")
    if len(items) != expected_total:
        print(
            f"Note: Found {len(items)} image(s) vs {expected_total} expected "
            "(extra shots or missing pose shots are flagged below)."
        )
    print("-" * 100)
    print(f"{'#':>3}  {'Source':<26} {'Timestamp':<19} {'Gap':>5}  {'Target':<28} {'Status'}")
    print("-" * 100)
    for item in items:
        gap_disp = f"{item.gap_seconds}s" if item.gap_seconds else "-"
        note_disp = f" ({item.note})" if item.note else ""
        print(
            f"{item.index:>3}  {item.source_path.name:<26} {item.timestamp:<19} "
            f"{gap_disp:>5}  {item.target_name:<28} {item.status}{note_disp}"
        )
    print("-" * 100)

    warn_count = sum(1 for it in items if it.status.upper() == "WARN")
    extra_count = sum(1 for it in items if it.status.upper() == "EXTRA")
    skip_count = sum(
        1 for it in items if not it.target_name or it.status.upper() == "SKIP"
    )
    print(
        f"Summary: total={len(items)}, ok={len(items) - warn_count - extra_count - skip_count}, "
        f"warn={warn_count}, extra={extra_count}, skipped={skip_count}"
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chronologically rename Session 2 phone photos to <name>_d<dist>_v<angle>_<idx>.png."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder containing captured phone images (scanned recursively by default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder for renamed PNGs (default: <input-dir>/test or <manifest-dir>/applied).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Subject name prefix (lowercased, e.g. 'huy'). Required unless --from-manifest is used.",
    )
    parser.add_argument(
        "--distances",
        type=float,
        nargs="+",
        default=DEFAULT_DISTANCES,
        help="Ordered capture distances in meters (default: 1.0 2.0 3.0 4.0 5.0 6.0).",
    )
    parser.add_argument(
        "--angles",
        type=int,
        nargs="+",
        default=DEFAULT_ANGLES,
        help="Ordered capture angles per distance (default: 0 -45 -90 180 90 45).",
    )
    parser.add_argument(
        "--images-per-pose",
        type=int,
        default=DEFAULT_IMAGES_PER_POSE,
        help="Expected images per (distance, angle) pose (default: 2).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "fixed", "cluster"),
        default="auto",
        help="Pose grouping mode: 'fixed', 'cluster', or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=DEFAULT_GAP_THRESHOLD,
        help="Max seconds between consecutive shots in the same pose burst in cluster mode (default: 2.5).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level --input-dir instead of recursing into subfolders.",
    )
    parser.add_argument(
        "--from-manifest",
        type=Path,
        default=None,
        help="Apply exact source_path -> target_name mappings from an existing rename_manifest.csv.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned renames and summary without writing any output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.from_manifest is not None:
        manifest_path = args.from_manifest
        output_dir = (
            args.output_dir
            if args.output_dir is not None
            else manifest_path.parent / "applied"
        )
        items = load_plan_from_manifest(manifest_path)
        _print_plan_summary(
            items=items,
            effective_mode="manifest",
            expected_total=len(items),
            output_dir=output_dir,
            dry_run=args.dry_run,
        )
        execute_plan(items, output_dir=output_dir, dry_run=args.dry_run)
        return 0

    if args.input_dir is None:
        print("Error: --input-dir is required unless --from-manifest is provided.", file=sys.stderr)
        return 2
    if not args.name or not args.name.strip():
        print("Error: --name is required unless --from-manifest is provided.", file=sys.stderr)
        return 2

    output_dir = (
        args.output_dir if args.output_dir is not None else args.input_dir / "test"
    )
    paths = discover_images(
        input_dir=args.input_dir,
        output_dir=output_dir,
        recursive=not args.no_recursive,
    )
    records = build_image_records(paths, input_dir=args.input_dir)
    items, effective_mode = plan_renames(
        records=records,
        name=args.name,
        distances=args.distances,
        angles=args.angles,
        images_per_pose=args.images_per_pose,
        mode=args.mode,
        gap_threshold=args.gap_threshold,
    )
    expected_total = len(args.distances) * len(args.angles) * args.images_per_pose
    _print_plan_summary(
        items=items,
        effective_mode=effective_mode,
        expected_total=expected_total,
        output_dir=output_dir,
        dry_run=args.dry_run,
    )
    execute_plan(items, output_dir=output_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
