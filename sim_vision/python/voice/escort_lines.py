"""Câu robot tự nói khi dẫn đường (docs/UPGRADE_HRI_PLAN.md mục B).

Nguồn duy nhất: sim_vision/godot/data/escort_lines.json (Godot đọc trong robot_announcer.gd). Module này
mở rộng mọi biến thể {place} / {floor} để tts.pregen sinh sẵn giọng, giống all_responses() của NLU.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

GODOT_DIR: Path = Path(__file__).resolve().parents[2] / "godot"
LINES_PATH: Path = GODOT_DIR / "data" / "escort_lines.json"
# Mã phòng số có thể làm đích: lấy từ chính code Godot để không lệch nhau.
_ROOM_SOURCES: tuple[Path, ...] = (GODOT_DIR / "scripts" / "room.gd", GODOT_DIR / "scripts" / "rl_env_bridge.gd")


def load_lines(path: Path = LINES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def room_numbers(sources: tuple[Path, ...] = _ROOM_SOURCES) -> list[str]:
    nums: set[str] = set()
    for p in sources:
        nums.update(re.findall(r'"(\d{3})"', p.read_text(encoding="utf-8")))
    return sorted(nums)


def place_name(key: str, places: dict[str, str]) -> str:
    """Giống RobotAnnouncer.place_name_of: số ➔ "Phòng 205", mã khác ➔ bảng places."""
    return f"Phòng {key}" if key.isdigit() else places.get(key, "")


_FLOOR_BY_PLACE_KEY: dict[str, list[str]] = {
    "cap_cuu": ["1"],
    "nha_thuoc": ["1"],
    "tiep_don": ["1"],
    "ghe_cho": ["1"],
    "thang_may": ["1"],
    "nha_ve_sinh": ["1"],
    "hanh_lang": ["1"],
    "sanh_t2": ["2"],
    "thang_may_t2": ["2"],
    "wc_t2": ["2"],
    "hanh_lang_t2": ["2"],
    "sanh_t3": ["3"],
    "thang_may_t3": ["3"],
    "wc_t3": ["3"],
    "hanh_lang_t3": ["3"],
    "staff": [],
}


def _valid_place_floor_pairs(places_map: dict[str, str], rooms: list[str], floors: list[str]) -> list[tuple[str, str]]:
    """Chỉ ghép mỗi địa điểm với tầng thực tế của nó khi câu có cả {place} và {floor}."""
    pairs: set[tuple[str, str]] = set()
    for key in places_map:
        pname = place_name(key, places_map)
        valid_fls = _FLOOR_BY_PLACE_KEY.get(key, floors)
        for fl in valid_fls:
            pairs.add((pname, fl))
    for num in rooms:
        pname = place_name(num, {})
        fl = num[0] if num[0] in floors else floors[0]
        pairs.add((pname, fl))
    return sorted(pairs)


def escort_texts(data: dict | None = None, rooms: list[str] | None = None) -> list[str]:
    d = load_lines() if data is None else data
    lines: dict[str, str] = d["lines"]
    room_list = room_numbers() if rooms is None else rooms
    names = {place_name(k, d["places"]) for k in d["places"]} | {place_name(n, {}) for n in room_list}
    floors = [str(f) for f in d.get("floors", [1, 2, 3])]
    valid_pairs = _valid_place_floor_pairs(d["places"], room_list, floors)
    out: set[str] = set()
    for text in lines.values():
        has_place = "{place}" in text
        has_floor = "{floor}" in text
        if has_place and has_floor:
            for place, fl in valid_pairs:
                out.add(text.replace("{place}", place).replace("{floor}", fl))
        elif has_place:
            for place in sorted(names):
                out.add(text.replace("{place}", place))
        elif has_floor:
            for fl in floors:
                out.add(text.replace("{floor}", fl))
        else:
            out.add(text)
    return sorted(out)
