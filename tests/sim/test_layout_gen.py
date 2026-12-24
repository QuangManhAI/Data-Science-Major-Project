"""Random maps (layout_gen.py) and switching maps inside one process."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.training import hospital_env as he
from src.training import hospital_env_engage_v3 as v3
from src.training import hospital_env_pure_vision as pv
from src.training.layout_gen import check_active_layout, generate
from src.training.train_engage_v3_skills import make_env

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "src" / "training" / "hospital_layout.json"
TEST = ROOT / "src" / "training" / "hospital_layout_test.json"


@pytest.fixture(autouse=True)
def restore_layout():
    yield
    he.set_active_layout(DEFAULT)


def test_generate_is_reproducible_valid_and_varied(tmp_path):
    a, b = generate(6, 3, tmp_path / "a"), generate(6, 3, tmp_path / "b")
    texts = [p.read_text() for p in a]
    assert texts == [p.read_text() for p in b]
    assert len(set(texts)) == 6
    assert he.LAYOUT_PATH == DEFAULT
    for p in a:
        he.set_active_layout(p)
        assert check_active_layout() is None
        assert sum(n["role"] == "patient" for n in he.HOSPITAL_NPCS) == 6


def test_switching_map_reaches_modules_that_imported_the_names():
    he.set_active_layout(TEST)
    assert pv.ROBOT_DOCK == he.ROBOT_DOCK and pv.HOSPITAL_NPCS is he.HOSPITAL_NPCS and v3._DOORS is he._DOORS
    env = make_env(1, 30.0)
    env.reset(seed=1)
    assert (env.robot_x, env.robot_z) == he.ROBOT_DOCK[:2]


def test_robot_can_move_on_a_map_larger_than_the_original():
    he.set_active_layout(TEST)                     # dock at z = 9.4: outside the old hard-coded |z| <= 8.6
    env = make_env(1, 30.0)
    env.reset(seed=1)
    x0, z0 = env.robot_x, env.robot_z
    for _ in range(10):
        env.step(np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert math.hypot(env.robot_x - x0, env.robot_z - z0) > 0.5


def test_elevator_exit_uses_the_elevator_of_the_destination_floor():
    x, z = he.ELEVATOR_POSITIONS[1]
    assert he.elevator_exit(x - 1.0, z, 1, 3) == (x + 99.0, z)                  # original map: plain +50 m per floor
    he.set_active_layout(TEST)
    ex, ez = he.ELEVATOR_POSITIONS[1]
    for fl in (2, 3):
        nx, nz = he.elevator_exit(ex, ez, 1, fl)
        assert he.floor_of(nx) == fl and not he.is_blocked(nx, nz, he.ROBOT_RADIUS_M)
        assert math.dist((nx, nz), he.ELEVATOR_POSITIONS[fl]) < 2.0


def test_exit_drill_works_on_generated_maps(tmp_path):
    for p in generate(4, 5, tmp_path):
        he.set_active_layout(p)
        env = make_env(7, 40.0)
        env.reset(seed=7)
        assert env.setup_exit_drill()
