"""Unit tests for RL Training & Telemetry Dashboard helper functions."""

import json
import logging
from pathlib import Path

from src.ui.rl_dashboard import (
    find_existing_runs,
    find_checkpoints_for_run,
    load_history_records,
    generate_metric_plots,
    inspect_run,
    build_dashboard,
    warn_if_unauthenticated_exposure,
)


def _ensure_runs(tmp_path: Path, monkeypatch):
    runs = find_existing_runs()
    if runs:
        return runs
    run_dir = tmp_path / "20261101_000000_SampleRun"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "metrics" / "sample_history.jsonl").write_text(
        json.dumps({"epoch": 1, "train_r_team": 1.0, "val_r_team": 2.0, "train_loss": 0.5, "val_patients_helped": 1.0}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "checkpoints" / "sample_best.pt").write_bytes(b"")
    monkeypatch.setattr("src.ui.rl_dashboard.RUNS_DIRS", (tmp_path,))
    return find_existing_runs()


def test_find_existing_runs_returns_runs(tmp_path, monkeypatch):
    runs = _ensure_runs(tmp_path, monkeypatch)
    assert isinstance(runs, list)
    assert len(runs) > 0
    # First entry should have label and path
    label, path_str = runs[0]
    assert isinstance(label, str)
    assert Path(path_str).is_dir()


def test_find_existing_runs_scans_multiple_roots(tmp_path):
    r1 = tmp_path / "train_runs" / "20261101_000000_RunA"
    r2 = tmp_path / "fewshot_runs" / "20261102_000000_RunB"
    (r1 / "metrics").mkdir(parents=True)
    (r2 / "metrics").mkdir(parents=True)
    (r1 / "metrics" / "a_history.jsonl").write_text(
        json.dumps({"epoch": 2, "val_r_team": 12.5, "val_patients_helped": 1.0}) + "\n",
        encoding="utf-8",
    )
    runs = find_existing_runs(runs_dirs=(r1.parent, r2.parent, tmp_path / "missing"))
    paths = {p for _, p in runs}
    assert str(r1.resolve()) in paths
    assert str(r2.resolve()) in paths
    labels = dict((p, lbl) for lbl, p in runs)
    assert "Peak R: 12.5" in labels[str(r1.resolve())]


def test_find_checkpoints_for_run(tmp_path, monkeypatch):
    runs = _ensure_runs(tmp_path, monkeypatch)
    assert len(runs) > 0
    ckpts = find_checkpoints_for_run(runs[0][1])
    assert isinstance(ckpts, list)
    if ckpts:
        lbl, p_str = ckpts[0]
        assert isinstance(lbl, str)
        assert Path(p_str).is_file()


def test_inspect_run_and_generate_plots(tmp_path, monkeypatch):
    runs = _ensure_runs(tmp_path, monkeypatch)
    assert len(runs) > 0
    target_path = runs[0][1]

    records = load_history_records(target_path)
    assert isinstance(records, list)

    figs = generate_metric_plots(records)
    assert len(figs) == 4
    for fig in figs:
        assert fig is not None

    # Test full inspect_run output
    fig1, fig2, fig3, fig4, ep, r, help_cnt, eta, status, ckpt_upd = inspect_run(target_path)
    assert fig1 is not None
    assert isinstance(ep, str)
    assert isinstance(r, str)
    assert isinstance(status, str)
    assert ckpt_upd is not None


def test_generate_metric_plots_empty_fallback():
    figs = generate_metric_plots([])
    assert len(figs) == 4
    for fig in figs:
        assert fig is not None


def test_build_dashboard_instantiation():
    demo = build_dashboard()
    assert demo is not None


def test_unauthenticated_exposure_warning(caplog):
    assert not warn_if_unauthenticated_exposure(host="127.0.0.1", share=False)
    with caplog.at_level(logging.WARNING, logger="rl_dashboard"):
        assert warn_if_unauthenticated_exposure(host="127.0.0.1", share=True)
        assert warn_if_unauthenticated_exposure(host="0.0.0.0", share=False)
    assert "no authentication enabled" in caplog.text
    assert not warn_if_unauthenticated_exposure(host="0.0.0.0", share=True, auth=("u", "p"))
