"""Đóng gói slides_10p.html thành MỘT file HTML tự chứa (CSS, font, ảnh nhúng base64).

Chạy:  python3 presentation/build_standalone.py
Ra:    presentation/slides_10p_standalone.html  (gửi file này cho máy khác)
"""
import base64
import mimetypes
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "slides_10p.html"
OUT = HERE / "slides_10p_standalone.html"


def data_uri(rel: str) -> str:
    p = HERE / rel
    mime = mimetypes.guess_type(p.name)[0] or ("font/woff2" if p.suffix == ".woff2" else "application/octet-stream")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


html = SRC.read_text(encoding="utf-8")
css = (HERE / "styles.css").read_text(encoding="utf-8")
css = re.sub(r'url\("(assets/fonts/[^"]+)"\)', lambda m: f'url("{data_uri(m.group(1))}")', css)

html = html.replace('<link rel="stylesheet" href="styles.css">', f"<style>\n{css}\n</style>")
html = re.sub(r'src="(assets/img/[^"]+)"', lambda m: f'src="{data_uri(m.group(1))}"', html)

left = re.findall(r'(?:src|href)="(assets/[^"]+)"', html)
assert not left, f"còn tham chiếu ngoài: {left}"
OUT.write_text(html, encoding="utf-8")
print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")
