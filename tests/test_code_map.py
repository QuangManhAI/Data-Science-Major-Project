"""docs/CODE_MAP.md phải luôn trỏ đúng: file còn đó và tên hàm / lớp còn được định nghĩa trong file."""
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
ROW = re.compile(r"^\| .*\]\(([^)]+)\).*\|([^|]*)\|$")


def test_code_map_targets_exist():
    rows = [m for line in (DOCS / "CODE_MAP.md").read_text(encoding="utf8").splitlines() if (m := ROW.match(line))]
    assert len(rows) > 40
    missing = []
    for m in rows:
        path = DOCS / m[1]
        if not path.exists():
            missing.append(m[1])
            continue
        for name in re.findall(r"`(\w+)`", m[2]):
            definition = rf"^\s*(?:(?:static |async )?(?:def|func)|class) {name}\b|^{name}\b.*="
            if not re.search(definition, path.read_text(encoding="utf8"), re.M):
                missing.append(f"{m[1]}: {name}")
    assert not missing, missing
