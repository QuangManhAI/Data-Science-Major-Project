"""Unit and integration tests for scripts/vision/rename_session2_images.py."""

from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

from scripts.vision.rename_session2_images import (
    DEFAULT_ANGLES,
    DEFAULT_DISTANCES,
    ImageRecord,
    build_target_name,
    discover_images,
    format_angle,
    main,
    parse_image_timestamp,
    plan_renames,
)


def _create_jpeg(path: Path, size: tuple[int, int] = (40, 20), orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(120, 180, 220))
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, format="JPEG", exif=exif.tobytes())
    else:
        img.save(path, format="JPEG")


def test_format_angle_and_target_name() -> None:
    assert [format_angle(a) for a in DEFAULT_ANGLES] == [
        "+0",
        "-45",
        "-90",
        "+180",
        "+90",
        "+45",
    ]
    assert build_target_name("Huy", 2.0, -45, 1) == "huy_d2.0_v-45_1.png"
    assert build_target_name("  HUY ", 6, 180, 2) == "huy_d6.0_v+180_2.png"
    assert build_target_name("An", 1.0, 0, 1) == "an_d1.0_v+0_1.png"


def test_parse_timestamp_variants(tmp_path: Path) -> None:
    p1 = tmp_path / "20261204_142032.jpg"
    p2 = tmp_path / "20261204_142032_02.jpg"
    p3 = tmp_path / "IMG_20261204_142032.jpg"
    p4 = tmp_path / "random_photo.jpg"
    for p in (p1, p2, p3, p4):
        _create_jpeg(p)

    dt1, seq1, src1 = parse_image_timestamp(p1)
    assert dt1 == datetime(2026, 12, 4, 14, 20, 32)
    assert seq1 == 0
    assert src1 == "filename"

    dt2, seq2, src2 = parse_image_timestamp(p2)
    assert dt2 == datetime(2026, 12, 4, 14, 20, 32)
    assert seq2 == 2
    assert src2 == "filename"

    dt3, seq3, src3 = parse_image_timestamp(p3)
    assert dt3 == datetime(2026, 12, 4, 14, 20, 32)
    assert seq3 == 0
    assert src3 == "filename"

    fixed_mtime = datetime(2026, 12, 4, 15, 0, 0).timestamp()
    os.utime(p4, (fixed_mtime, fixed_mtime))
    dt4, seq4, src4 = parse_image_timestamp(p4)
    assert dt4 == datetime(2026, 12, 4, 15, 0, 0)
    assert seq4 == 0
    assert src4 == "mtime"


def test_fixed_mode_exact_72_and_overflow(tmp_path: Path) -> None:
    base = datetime(2026, 12, 4, 14, 20, 0)
    records = [
        ImageRecord(
            source_path=tmp_path / f"img_{i:03d}.jpg",
            relative_path=f"img_{i:03d}.jpg",
            timestamp=base + timedelta(seconds=i * 2),
            seq=0,
            timestamp_source="filename",
        )
        for i in range(72)
    ]

    items, eff_mode = plan_renames(records, name="Huy", mode="auto")
    assert eff_mode == "fixed"
    assert len(items) == 72
    assert all(it.status == "OK" for it in items)

    expected_targets = [
        build_target_name("huy", d, a, idx)
        for d in DEFAULT_DISTANCES
        for a in DEFAULT_ANGLES
        for idx in (1, 2)
    ]
    assert [it.target_name for it in items] == expected_targets

    # Verify overflow in explicit fixed mode.
    extra_records = records + [
        ImageRecord(
            source_path=tmp_path / "img_072.jpg",
            relative_path="img_072.jpg",
            timestamp=base + timedelta(seconds=150),
            seq=0,
            timestamp_source="filename",
        ),
        ImageRecord(
            source_path=tmp_path / "img_073.jpg",
            relative_path="img_073.jpg",
            timestamp=base + timedelta(seconds=152),
            seq=0,
            timestamp_source="filename",
        ),
    ]
    overflow_items, eff_overflow_mode = plan_renames(
        extra_records, name="Huy", mode="fixed"
    )
    assert eff_overflow_mode == "fixed"
    assert overflow_items[72].target_name == "huy_extra_1.png"
    assert overflow_items[72].status == "EXTRA"
    assert overflow_items[73].target_name == "huy_extra_2.png"
    assert overflow_items[73].status == "EXTRA"


def test_cluster_mode_handles_irregular_bursts(tmp_path: Path) -> None:
    base = datetime(2026, 12, 4, 14, 20, 56)
    # Burst 1 (2 shots, 2s gap), Burst 2 (1-shot outlier), Burst 3 (3-shot burst), Burst 4 (2 shots)
    offsets = [0, 2, 10, 14, 15, 16, 22, 23]
    records = [
        ImageRecord(
            source_path=tmp_path / f"20261204_{(base + timedelta(seconds=s)).strftime('%H%M%S')}.jpg",
            relative_path=f"shot_{i}.jpg",
            timestamp=base + timedelta(seconds=s),
            seq=0,
            timestamp_source="filename",
        )
        for i, s in enumerate(offsets)
    ]

    items, eff_mode = plan_renames(
        records,
        name="huy",
        distances=[1.0],
        angles=[0, -45, -90],
        images_per_pose=2,
        mode="auto",
        gap_threshold=2.5,
    )
    assert eff_mode == "cluster"
    assert [it.target_name for it in items] == [
        "huy_d1.0_v+0_1.png",
        "huy_d1.0_v+0_2.png",
        "huy_d1.0_v-45_1.png",
        "huy_d1.0_v-90_1.png",
        "huy_d1.0_v-90_2.png",
        "huy_d1.0_v-90_3.png",
        "huy_extra_1.png",
        "huy_extra_2.png",
    ]
    assert items[0].status == "OK"
    assert items[1].status == "OK"
    assert items[2].status == "WARN"
    assert "Burst size 1" in items[2].note
    assert items[3].status == "WARN"
    assert "Burst size 3" in items[3].note
    assert items[6].status == "EXTRA"
    assert items[7].status == "EXTRA"


def test_end_to_end_conversion_exif_orientation_and_backup(tmp_path: Path) -> None:
    src_dir = tmp_path / "drive_backup"
    nested = src_dir / "nested_sub"

    # Orientation=6 (rotate 90 CW) on a 40x20 image -> transposed PNG should be 20x40.
    f1 = src_dir / "20261204_142056.jpg"
    f2 = nested / "20261204_142058.jpg"
    f3 = src_dir / "20261204_142106.jpg"
    f4 = nested / "20261204_142107.jpg"
    for f in (f1, f2, f3, f4):
        _create_jpeg(f, size=(40, 20), orientation=6)

    rc = main(
        [
            "--input-dir",
            str(src_dir),
            "--name",
            "Huy",
            "--distances",
            "1.0",
            "--angles",
            "0",
            "-45",
        ]
    )
    assert rc == 0

    # Originals are untouched.
    assert all(f.exists() for f in (f1, f2, f3, f4))

    out_dir = src_dir / "test"
    expected_pngs = [
        "huy_d1.0_v+0_1.png",
        "huy_d1.0_v+0_2.png",
        "huy_d1.0_v-45_1.png",
        "huy_d1.0_v-45_2.png",
    ]
    for name in expected_pngs:
        out_path = out_dir / name
        assert out_path.exists()
        with Image.open(out_path) as img:
            assert img.format == "PNG"
            assert img.size == (20, 40)

    manifest_path = out_dir / "rename_manifest.csv"
    preview_path = out_dir / "preview.html"
    assert manifest_path.exists()
    assert preview_path.exists()
    assert "huy_d1.0_v+0_1.png" in preview_path.read_text(encoding="utf-8")

    # Recursive discovery must ignore <src_dir>/test even on re-run.
    discovered = discover_images(src_dir, output_dir=out_dir, recursive=True)
    assert sorted(p.name for p in discovered) == sorted(f.name for f in (f1, f2, f3, f4))


def test_from_manifest_workflow(tmp_path: Path) -> None:
    src_dir = tmp_path / "raw"
    f1 = src_dir / "20261204_142056.jpg"
    f2 = src_dir / "20261204_142058.jpg"
    _create_jpeg(f1)
    _create_jpeg(f2)

    test_out = src_dir / "test"
    assert (
        main(
            [
                "--input-dir",
                str(src_dir),
                "--output-dir",
                str(test_out),
                "--name",
                "huy",
                "--distances",
                "1.0",
                "--angles",
                "0",
            ]
        )
        == 0
    )

    manifest_path = test_out / "rename_manifest.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())

    # Rename first target and skip second target.
    rows[0]["target_name"] = "huy_d1.0_v+0_custom.png"
    rows[1]["status"] = "SKIP"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    final_dir = tmp_path / "huy_3a"
    assert (
        main(
            [
                "--from-manifest",
                str(manifest_path),
                "--output-dir",
                str(final_dir),
            ]
        )
        == 0
    )

    assert (final_dir / "huy_d1.0_v+0_custom.png").exists()
    assert not (final_dir / "huy_d1.0_v+0_2.png").exists()
    assert (final_dir / "rename_manifest.csv").exists()
    assert (final_dir / "preview.html").exists()
