"""Validation tests for the unseen 3-floor OOD Test Hospital layout (room_test.tscn)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.training import godot_reward, hospital_env, hospital_env_vision

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = REPO_ROOT / "src" / "training" / "hospital_layout.json"
TEST_LAYOUT = REPO_ROOT / "src" / "training" / "hospital_layout_test.json"

CANONICAL_KEYS_BY_FLOOR: dict[int, tuple[str, ...]] = {
    1: ("101", "cap_cuu", "110", "112", "nha_thuoc", "tiep_don", "ghe_cho", "thu_ngan", "bhyt", "thang_may", "nha_ve_sinh", "hanh_lang"),
    2: ("201", "204", "205", "210", "220", "sanh_t2", "wc_t2", "thang_may_t2", "hanh_lang_t2"),
    3: ("301", "dept_tim_mach", "302", "dept_nhi", "303", "315", "dept_co_xuong_khop", "dept_san", "sanh_t3", "wc_t3", "thang_may_t3", "hanh_lang_t3"),
}


@pytest.fixture
def active_test_layout():
    assert TEST_LAYOUT.is_file(), f"Missing {TEST_LAYOUT}"
    hospital_env.set_active_layout(TEST_LAYOUT)
    try:
        yield
    finally:
        hospital_env.set_active_layout(DEFAULT_LAYOUT)


def test_test_layout_differs_from_training_layout(active_test_layout):
    # RobotDock moved from West (-10.6, 0, -PI/2) to South-West (-8.0, 9.4, 0.0)
    dx, dz, dyaw = hospital_env.ROBOT_DOCK
    assert math.isclose(dx, -8.0, abs_tol=0.1)
    assert math.isclose(dz, 9.4, abs_tol=0.1)
    assert math.isclose(dyaw, 0.0, abs_tol=0.05)

    # Rooms & Elevators relocated relative to room.tscn
    assert hospital_env.ELEVATOR_POSITIONS[1] != (12.8, 4.6)
    assert hospital_env.ELEVATOR_POSITIONS[2] != (62.8, 4.6)
    assert hospital_env.ELEVATOR_POSITIONS[3] != (112.8, 4.6)
    assert hospital_env_vision.PUBLIC_PATROL_WAYPOINTS[1][0] != (0.0, 4.5)


def test_all_canonical_waypoints_unobstructed_and_reachable(active_test_layout):
    anchors = {
        1: (hospital_env.ROBOT_DOCK[0], hospital_env.ROBOT_DOCK[1]),
        2: hospital_env.ELEVATOR_POSITIONS[2],
        3: hospital_env.ELEVATOR_POSITIONS[3],
    }
    for fl, keys in CANONICAL_KEYS_BY_FLOOR.items():
        ax, az = anchors[fl]
        assert not hospital_env.is_blocked(ax, az, 0.32), f"Floor {fl} anchor blocked: {(ax, az)}"
        grid = hospital_env.nav_grid(fl)
        for key in keys:
            tx, tz = hospital_env.DESTINATION_POSITIONS[key]
            assert not hospital_env.is_blocked(tx, tz, 0.32), f"Room '{key}' waypoint {(tx, tz)} is blocked"
            d = godot_reward.path_dist(ax, az, tx, tz)
            assert math.isfinite(d) and d < 50.0, f"Room '{key}' unreachable from floor {fl} anchor: dist={d}"

    # Staff position on Floor 1 is also free and reachable
    sx, sz = hospital_env.DESTINATION_POSITIONS["staff"]
    assert not hospital_env.is_blocked(sx, sz, 0.32), f"Staff target {(sx, sz)} is blocked"
    assert godot_reward.path_dist(anchors[1][0], anchors[1][1], sx, sz) < 50.0
