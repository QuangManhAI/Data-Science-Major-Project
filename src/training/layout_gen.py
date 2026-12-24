"""Random 3-floor hospital maps for domain randomization of the Engage V3 policy (docs/RL_V3_DESIGN.md, round 13).

Rounds 1-12 trained on one floorplan (hospital_layout.json). A generated map keeps what the task needs (6 seated patients
on floor 1, the same room keys, one elevator per floor, a corridor at |z| < 2 with one door per room so the exit drill and
"make way" logic work) and draws the rest: building size, which room is where, room and door widths, furniture, benches,
elevator side per floor, dock end, walking people. Every map is checked with the env's own NavGrid before it is used.

`room_test.tscn` / hospital_layout_test.json (L-shaped corridor) is NOT a source here: it stays the held-out test map.

  python -m src.training.layout_gen --n 64 --seed 0 --out experiments/layouts/train
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CORR_Z = 2.0                        # corridor walls, as in room.tscn (_derive_doors, exit drill)
WALL_T = 0.1
ELEV_Z = 4.6
ELEV_HALF_GAP = 1.05
ROOMS: dict[int, tuple[str, ...]] = {
    1: ("101", "110", "112", "nha_thuoc", "nha_ve_sinh", "LOBBY"),
    2: ("201", "205", "210", "220", "wc_t2", "LOBBY"),
    3: ("301", "302", "303", "315", "wc_t3", "LOBBY"),
}
ALIASES = {"101": ("cap_cuu",), "110": ("xet_nghiem",), "201": ("204",), "301": ("dept_tim_mach",),
           "302": ("dept_nhi",), "315": ("dept_co_xuong_khop", "dept_san")}
FURNITURE = ((1.0, 2.1), (2.0, 0.95), (0.7, 0.5), (0.5, 1.1), (0.45, 0.45), (1.3, 1.3), (1.6, 0.4), (3.0, 0.8))


class _Floor:
    def __init__(self, rng: np.random.Generator, floor: int) -> None:
        self.rng, self.floor, self.xb = rng, floor, (floor - 1) * 50.0
        self.hx, self.hz = float(rng.uniform(10.8, 13.5)), float(rng.uniform(7.8, 10.5))
        self.rects: list[dict[str, Any]] = []
        self.keep: list[tuple[float, float, float]] = []      # (x, z, r) discs that must stay free (local x)
        self.rooms: dict[str, tuple[float, float]] = {}
        self.columns: dict[str, tuple[float, float, float, float]] = {}   # key -> x0, x1, side, door centre
        self.elev_sx, self.elev_sz = (float(rng.choice((-1.0, 1.0))) for _ in range(2))
        self._walls()

    def rect(self, name: str, x0: float, x1: float, z0: float, z1: float) -> None:
        pre = "" if self.floor == 1 else f"Floor{self.floor}/"
        self.rects.append({"name": pre + name, "x0": round(x0 + self.xb, 3), "x1": round(x1 + self.xb, 3),
                           "z0": round(z0, 3), "z1": round(z1, 3)})

    def _walls(self) -> None:
        rng, hx, hz = self.rng, self.hx, self.hz
        self.rect("Shell/N", -hx - 0.2, hx + 0.2, -hz - 0.2, -hz)
        self.rect("Shell/S", -hx - 0.2, hx + 0.2, hz, hz + 0.2)
        for sx, nm in ((-1.0, "W"), (1.0, "E")):
            a, b = sorted((sx * hx, sx * (hx + 0.2)))
            if sx == self.elev_sx:                             # gap + cabin behind the end wall
                g0, g1 = self.elev_sz * ELEV_Z - ELEV_HALF_GAP, self.elev_sz * ELEV_Z + ELEV_HALF_GAP
                self.rect(f"Shell/{nm}1", a, b, -hz, g0)
                self.rect(f"Shell/{nm}2", a, b, g1, hz)
                c0, c1 = sorted((sx * hx, sx * (hx + 2.0)))
                k0, k1 = sorted((sx * (hx + 2.0), sx * (hx + 2.1)))
                self.rect("Elevator/Back", k0, k1, g0, g1)
                self.rect("Elevator/Left", c0, c1, g0, g0 + 0.1)
                self.rect("Elevator/Right", c0, c1, g1 - 0.1, g1)
            else:
                self.rect(f"Shell/{nm}", a, b, -hz, hz)
        self.elevator = (self.elev_sx * (hx + 0.8), self.elev_sz * ELEV_Z)
        self.keep.append((self.elev_sx * (hx - 0.9), self.elev_sz * ELEV_Z, 1.3))
        # rooms -> 6 slots (3 per side); the elevator hall is a WC / lobby slot like in the real scene, never a ward
        keys = list(rng.permutation(ROOMS[self.floor]))
        hall = next(k for k in keys if k == "LOBBY" or "wc" in k or k == "nha_ve_sinh")
        end = 0 if self.elev_sx < 0 else 2
        slot = (0 if self.elev_sz < 0 else 3) + end
        i = keys.index(hall)
        keys[slot], keys[i] = keys[i], keys[slot]
        for s, sz in enumerate((-1.0, 1.0)):
            name = "North" if sz < 0 else "South"
            third = 2.0 * hx / 3.0
            d1, d2 = -hx + third + float(rng.uniform(-1.4, 1.4)), hx - third + float(rng.uniform(-1.4, 1.4))
            edges = (-hx, d1, d2, hx)
            for j, d in enumerate((d1, d2)):
                z0, z1 = sorted((sz * CORR_Z, sz * hz))
                self.rect(f"InteriorWalls/{name}Div{j}", d - WALL_T, d + WALL_T, z0, z1)
            segs, x_prev = [], -hx
            for c in range(3):
                key = str(keys[s * 3 + c])
                x0, x1 = edges[c], edges[c + 1]
                w = float(rng.uniform(2.6, 4.4)) if key == "LOBBY" else float(rng.uniform(1.6, 2.3))
                w = min(w, x1 - x0 - 1.6)
                door = float(rng.uniform(x0 + w / 2 + 0.7, x1 - w / 2 - 0.7))
                segs.append((x_prev, door - w / 2))
                x_prev = door + w / 2
                self.columns[key] = (x0, x1, sz, door)
                self.keep += [(door, sz * z, 1.0) for z in (1.4, 2.0, 2.8, 3.4)]
            segs.append((x_prev, hx))
            for j, (a, b) in enumerate(segs):
                self.rect(f"InteriorWalls/{name}Corr{j}", a, b, sz * CORR_Z - WALL_T, sz * CORR_Z + WALL_T)
        self.keep += [(float(x), 0.0, 0.85) for x in np.arange(-hx + 1.0, hx - 0.9, 0.5)]
        for key, (x0, x1, sz, door) in self.columns.items():
            if key == "LOBBY":
                continue
            gx = float(np.clip(door + rng.uniform(-0.9, 0.9), x0 + 1.2, x1 - 1.2))
            gz = sz * float(rng.uniform(4.4, min(6.2, self.hz - 1.6)))
            self.rooms[key] = (gx, gz)
            self.keep.append((gx, gz, 1.0))
            self.keep.append(((gx + door) / 2, sz * (abs(gz) + CORR_Z) / 2, 0.8))

    def free(self, x0: float, x1: float, z0: float, z1: float, gap: float = 0.0) -> bool:
        """Local rectangle clear of keep-clear discs and (by `gap`) of furniture already placed."""
        for kx, kz, r in self.keep:
            if math.hypot(max(x0 - kx, 0.0, kx - x1), max(z0 - kz, 0.0, kz - z1)) < r:
                return False
        return not any(x0 + self.xb < r["x1"] + gap and x1 + self.xb > r["x0"] - gap and z0 < r["z1"] + gap and z1 > r["z0"] - gap
                       for r in self.rects if "Furniture" in r["name"])

    def place(self, name: str, w: float, d: float, box: tuple[float, float, float, float], gap: float, tries: int = 30,
              ) -> tuple[float, float] | None:
        x0, x1, z0, z1 = box
        if x1 - x0 < w or z1 - z0 < d:
            return None
        for _ in range(tries):
            x, z = float(self.rng.uniform(x0 + w / 2, x1 - w / 2)), float(self.rng.uniform(z0 + d / 2, z1 - d / 2))
            if self.free(x - w / 2, x + w / 2, z - d / 2, z + d / 2, gap):
                self.rect(f"Furniture/{name}", x - w / 2, x + w / 2, z - d / 2, z + d / 2)
                return x, z
        return None

    def box(self, key: str, m: float = 0.25) -> tuple[float, float, float, float]:
        x0, x1, sz, _ = self.columns[key]
        z0, z1 = sorted((sz * (CORR_Z + m), sz * (self.hz - m)))
        return x0 + m, x1 - m, z0, z1

    def furnish(self) -> None:
        rng = self.rng
        for key in self.columns:
            for i in range(int(rng.integers(1, 5 if key == "LOBBY" else 9))):
                w, d = FURNITURE[int(rng.integers(len(FURNITURE)))]
                if rng.random() < 0.5:
                    w, d = d, w
                self.place(f"{key}_{i}", w, d, self.box(key), 0.75 if rng.random() < 0.6 else 0.0)
        for i in range(int(rng.integers(0, 5))):               # small things against the corridor walls
            sz = float(rng.choice((-1.0, 1.0)))
            z0, z1 = sorted((sz * 1.35, sz * 1.88))
            self.place(f"Corr_{i}", float(rng.uniform(0.3, 0.9)), 0.4, (-self.hx + 0.5, self.hx - 0.5, z0, z1), 0.8)


def _npc(name: str, role: str, x: float, z: float, seated: bool = False, waypoints: list | None = None) -> dict[str, Any]:
    return {"name": name, "role": role, "x": round(x, 3), "z": round(z, 3), "seated": seated, "walks": bool(waypoints),
            "waypoints": waypoints or [], "walk_speed": 0.48, "pardon_enabled": True, "half_x": 0.25, "half_z": 0.27}


def _draw(rng: np.random.Generator) -> dict[str, Any] | None:
    floors = [_Floor(rng, f) for f in (1, 2, 3)]
    f1 = floors[0]
    dock_sx = -f1.elev_sx if rng.random() < 0.7 else f1.elev_sx
    dock = {"x": dock_sx * (f1.hx - 1.4), "z": 0.0, "yaw": -math.pi / 2 if dock_sx < 0 else math.pi / 2}   # faces inwards
    rooms: dict[str, tuple[float, float]] = {}
    npcs: list[dict[str, Any]] = []
    patrol: dict[str, list[list[float]]] = {}
    for f in floors:
        x0, x1, sz, door = f.columns["LOBBY"]
        mid = (float(np.clip(door, x0 + 1.5, x1 - 1.5)), sz * float(rng.uniform(4.2, 4.9)))
        f.keep.append((*mid, 1.0))
        patrol[str(f.floor)] = [[mid[0] + f.xb, mid[1]], [0.58 * f.hx + f.xb, 0.0], [-0.58 * f.hx + f.xb, 0.0], [f.xb, 0.0]]
        if f.floor == 1:
            seats: list[tuple[float, float]] = []
            for i in range(12):                                # benches: mostly the lobby, some along the corridor
                if len(seats) >= 8:
                    break
                if i % 4 == 3:
                    s = float(rng.choice((-1.0, 1.0)))
                    b = (-f.hx + 0.6, f.hx - 0.6, *sorted((s * 1.17, s * 1.88)))
                    w, d = 2.15, 0.62
                else:
                    b = f.box("LOBBY", 0.4)
                    w, d = (2.15, 0.62) if rng.random() < 0.7 else (0.62, 2.15)
                p = f.place(f"Bench_{i}", w, d, b, 0.8)
                if p is not None:
                    o = 0.55
                    seats += [(p[0] - o, p[1]), (p[0] + o, p[1])] if w > d else [(p[0], p[1] - o), (p[0], p[1] + o)]
            if len(seats) < 6:
                return None
            for k, i in enumerate(rng.permutation(len(seats))[:6]):
                npcs.append(_npc(f"Patient_{k + 1:02d}", "patient", *seats[int(i)], seated=True))
            cands = [(mid[0] + dx, mid[1] + dz) for dx in (-1.2, 1.2, 0.0) for dz in (sz * 1.6, 0.0)]
            for key, (cx, cz) in zip(("tiep_don", "bhyt", "thu_ngan", "staff"), (mid, *cands)):
                rooms[key] = (cx, cz) if f.free(cx - 0.1, cx + 0.1, cz - 0.1, cz + 0.1, 0.45) or key == "tiep_don" else mid
            nurse = f.place("NurseDesk", 1.6, 0.7, f.box("LOBBY"), 0.5)
            if nurse is not None:
                npcs.insert(0, _npc("MedicalStaffNurse", "nurse", nurse[0], nurse[1]))
            rooms["hanh_lang"], rooms["ghe_cho"] = (0.0, 0.0), mid
        else:
            rooms[f"sanh_t{f.floor}"], rooms[f"hanh_lang_t{f.floor}"] = (mid[0] + f.xb, mid[1]), (f.xb, 0.0)
        f.furnish()
        for k, p in f.rooms.items():
            for name in (k, *ALIASES.get(k, ())):
                rooms[name] = (p[0] + f.xb, p[1])
        rooms["thang_may" if f.floor == 1 else f"thang_may_t{f.floor}"] = (f.elevator[0] + f.xb, f.elevator[1])
        for i in range(int(rng.integers(1, 4)) if f.floor == 1 else int(rng.integers(0, 2))):      # people walking about
            z = float(rng.uniform(-1.1, 1.1))
            a, b = sorted(rng.uniform(-f.hx + 2.5, f.hx - 2.5, 2))
            if b - a > 3.0:
                sp = float(rng.uniform(a, b))
                npcs.append(_npc(f"Walker_{f.floor}_{i}", "doctor", sp + f.xb, z,
                                 waypoints=[[a + f.xb, z], [b + f.xb, z]]))
    return {"source": "layout_gen/room.tscn", "lidar_height_y": 0.35, "robot_dock": dock,
            "bounds": {str(f.floor): [f.xb - f.hx, f.xb + f.hx, -f.hz, f.hz] for f in floors},
            "elevators": {str(f.floor): [f.elevator[0] + f.xb, f.elevator[1]] for f in floors},
            "rooms": {k: [round(float(v[0]), 3), round(float(v[1]), 3)] for k, v in rooms.items()},
            "patrol_waypoints": patrol, "npcs": npcs, "rects": [r for f in floors for r in f.rects]}


def check_active_layout() -> str | None:
    """None if the active layout can be played (dock free, every room / patient / elevator reachable), else the reason."""
    from src.training import hospital_env as he
    from src.training import hospital_env_vision as hv
    starts = {1: he.ROBOT_DOCK[:2], 2: he.ELEVATOR_POSITIONS[2], 3: he.ELEVATOR_POSITIONS[3]}
    if he.is_blocked(*starts[1], he.ROBOT_RADIUS_M + 0.05):
        return "dock blocked"
    targets = {k: v for k, v in he.DESTINATION_POSITIONS.items()} | {f"wp{f}_{i}": tuple(p) for f, ps in hv.PUBLIC_PATROL_WAYPOINTS.items() for i, p in enumerate(ps)}
    targets |= {n["name"]: (n["x"], n["z"]) for n in he.HOSPITAL_NPCS if n["role"] == "patient"}
    for name, (x, z) in targets.items():
        g = he.nav_grid(he.floor_of(x))
        if not g.is_approachable(x, z):
            return f"{name} not approachable"
        if not math.isfinite(g.distance(g.field(x, z), *starts[he.floor_of(x)])):
            return f"{name} unreachable"
        if name in he.DESTINATION_POSITIONS and not name.startswith("thang_may") and he.is_blocked(x, z, he.ROBOT_RADIUS_M):
            return f"{name} blocked"
    return None


def generate(n: int, seed: int, out: Path) -> list[Path]:
    """Write n valid maps to `out` (same n / seed -> same maps); restores the active layout afterwards."""
    from src.training import hospital_env as he
    active = he.LAYOUT_PATH
    out.mkdir(parents=True, exist_ok=True)
    paths, reasons = [], {}
    try:
        for i in range(n):
            for attempt in range(200):
                data = _draw(np.random.default_rng([seed, i, attempt]))
                why = "too few seats"
                if data is not None:
                    p = out / f"layout_{seed}_{i:03d}.json"
                    p.write_text(json.dumps(data), encoding="utf-8")
                    he.set_active_layout(p)
                    why = check_active_layout()
                    if why is None:
                        paths.append(p)
                        break
                reasons[why] = reasons.get(why, 0) + 1
            else:
                raise RuntimeError(f"map {i}: no valid layout in 200 draws ({reasons})")
    finally:
        he.set_active_layout(active)
    if reasons:
        print(f"redrawn: {reasons}")
    return paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("experiments/layouts/train"))
    a = p.parse_args()
    print(f"{len(generate(a.n, a.seed, a.out))} maps -> {a.out}")


if __name__ == "__main__":
    main()
