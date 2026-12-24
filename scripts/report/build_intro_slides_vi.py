"""Build a standalone, 100% offline 10-Slide Vietnamese Introduction Deck
designed for a first-time reader with zero prior context about the project.

Applies the Impeccable visual craft system (archival paper ground, calm ink
hierarchy, tabular numerals, Vietnamese-safe Segoe UI typography with NFC
normalization, zero gradient text / thick left-border stripes / emoji chrome,
full Dark/Light mode parity, interactive slide-by-slide & read-all modes,
keyboard navigation, lightbox zoom, and print-ready layout).

Emits ``docs/reports/00_PROJECT_INTRO_SLIDES_VI.html``.
"""

from __future__ import annotations

import base64
import io
import re
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_HTML = PROJECT_ROOT / "docs" / "reports" / "00_PROJECT_INTRO_SLIDES_VI.html"

ASSET_PATHS: dict[str, Path] = {
    "demo_lobby_listen": PROJECT_ROOT / "docs/reports/assets/demo_lobby_listen.jpg",
    "demo_corridor_escort": PROJECT_ROOT / "docs/reports/assets/demo_corridor_escort.jpg",
    "exp01_zeroshot": PROJECT_ROOT
    / "experiments/generalization_test/figures/fig1_presentation_zeroshot.png",
    "exp01_fewshot": PROJECT_ROOT
    / "experiments/generalization_test/figures/fig2_presentation_fewshot.png",
    "nhat_v2_real_vs_sim_2m": PROJECT_ROOT
    / "docs/experiments/benchmarks/nhat_v2/artifacts/nhat_v2_real_vs_sim_grid_2m.png",
    "wer_vs_snr": PROJECT_ROOT / "sim_vision/reports/wer_vs_snr.png",
    "nlu_f1_vs_snr": PROJECT_ROOT / "sim_vision/reports/nlu_f1_vs_snr.png",
    "view_3d_sim": PROJECT_ROOT
    / "experiments/generalization_test/figures/view_3d_godot_sim.png",
    "twin_sim_vs_real_2m_grid": PROJECT_ROOT
    / "docs/reports/assets/twin_sim_vs_real_2m_grid.jpg",
    "twin_sim_rig_2m_front": PROJECT_ROOT
    / "docs/reports/assets/twin_sim_rig_2m_front.jpg",
}


def encode_image_data_uri(image_path: Path, max_width: int = 1360) -> str:
    """Serialize any raster or vector graphic to a Base64 Data URI."""
    if not image_path.exists():
        raise FileNotFoundError(f"Required visual asset not found: {image_path}")

    raw_bytes = image_path.read_bytes()
    ext = image_path.suffix.lstrip(".").lower()

    if Image is not None and ext in {"png", "jpg", "jpeg"} and len(raw_bytes) > 350_000:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.width > max_width:
                new_h = max(1, round(img.height * (max_width / img.width)))
                img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=86, method=6)
            webp_bytes = buf.getvalue()
            if len(webp_bytes) < len(raw_bytes):
                b64 = base64.b64encode(webp_bytes).decode("ascii")
                return f"data:image/webp;base64,{b64}"

    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "svg": "image/svg+xml",
        "webp": "image/webp",
    }.get(ext, "image/png")
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


class StrictHTMLValidator(HTMLParser):
    """Validate tag nesting and confirm zero non-Data-URI image sources."""

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.img_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "img":
            self.img_srcs.append(dict(attrs).get("src") or "")
        if tag_l not in self.VOID_TAGS:
            self.stack.append(tag_l)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self.VOID_TAGS:
            return
        if not self.stack:
            raise ValueError(f"Unexpected closing tag </{tag_l}> with empty stack")
        top = self.stack.pop()
        if top != tag_l:
            raise ValueError(f"Mismatched HTML tag: expected </{top}>, got </{tag_l}>")


# Clean 1.5px stroke icons (zero emojis)
ICON_SUN = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41'
    'M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>'
)
ICON_MOON = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>'
)
ICON_PRINT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5'
    'a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>'
)
ICON_PREV = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="15 18 9 12 15 6"/></svg>'
)
ICON_NEXT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="9 18 15 12 9 6"/></svg>'
)
ICON_GRID = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>'
    '<rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>'
)
ICON_CLOSE = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>'
)

SVG_PLAIN_ARCH = """
<svg viewBox="0 0 1080 310" class="diagram-svg" role="img" aria-label="Sơ đồ tổng quan 4 khối chức năng của Robot">
  <defs>
    <marker id="intro-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-teal"/>
    </marker>
    <marker id="intro-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-ink"/>
    </marker>
  </defs>

  <rect x="20" y="20" width="320" height="118" rx="8" class="svg-box svg-box-teal"/>
  <text x="38" y="48" class="svg-tag">KHỐI 1 · ĐÔI MẮT THỊ GIÁC</text>
  <text x="38" y="72" class="svg-h">Nhận diện &amp; Nhớ tạm người đang dẫn</text>
  <text x="38" y="94" class="svg-sub">Phân biệt bệnh nhân, bác sĩ, ghế, cửa</text>
  <text x="38" y="114" class="svg-sub">Khóa nhận diện trong RAM, xong tự xóa sạch</text>

  <rect x="20" y="172" width="320" height="118" rx="8" class="svg-box"/>
  <text x="38" y="200" class="svg-tag">KHỐI 2 · ĐÔI TAI &amp; GIỌNG NÓI</text>
  <text x="38" y="224" class="svg-h">Nghe hiểu &amp; Nói tiếng Việt chuẩn y tế</text>
  <text x="38" y="246" class="svg-sub">Lọc ồn sảnh chờ, hiểu 20 nhóm yêu cầu</text>
  <text x="38" y="266" class="svg-sub">Chỉ nói từ 83 mẫu đã duyệt, không bịa đặt</text>

  <rect x="396" y="74" width="300" height="162" rx="8" class="svg-box svg-box-teal"/>
  <text x="414" y="104" class="svg-tag">KHỐI 3 · BỘ NÃO ĐIỀU HƯỚNG (RL)</text>
  <text x="414" y="130" class="svg-h">Quyết định bước đi, hướng nhìn &amp; hỏi thăm</text>
  <text x="414" y="154" class="svg-sub">5 lần/giây đọc camera trước + hướng tiếng nói</text>
  <text x="414" y="176" class="svg-sub">Tránh va chạm không cần cảm biến LiDAR</text>
  <text x="414" y="198" class="svg-sub">Nhường lối chỗ đông &amp; quay lại gọi người tụt sau</text>
  <text x="414" y="220" class="svg-sub">Tự đi thang máy lên Tầng 2–3 hoặc gọi bác sĩ</text>

  <rect x="752" y="20" width="308" height="270" rx="8" class="svg-box svg-box-rust"/>
  <text x="770" y="48" class="svg-tag">KHỐI 4 · THẾ GIỚI 3D &amp; NGƯỜI THẬT</text>
  <text x="770" y="74" class="svg-h">Bệnh viện 3D mô phỏng chuẩn thực tế</text>
  <text x="770" y="98" class="svg-sub">Dựng lại tòa nhà 3 tầng có thang máy,</text>
  <text x="770" y="118" class="svg-sub">quầy tiếp đón, phòng khám và tiếng ồn nền.</text>
  <line x1="770" y1="138" x2="1040" y2="138" class="svg-divider"/>
  <text x="770" y="164" class="svg-h">Người bệnh quét 3D từ người thật</text>
  <text x="770" y="188" class="svg-sub">8 nhân vật thật dựng từ 2 video điện thoại</text>
  <text x="770" y="208" class="svg-sub">để kiểm tra robot nhận đúng áo quần,</text>
  <text x="770" y="228" class="svg-sub">khuôn mặt như ngoài hành lang thật.</text>
  <text x="770" y="262" class="svg-sub" style="font-weight:700;">-&gt; Chạy thử toàn hệ thống trước khi ra viện thật</text>

  <path d="M 340 79 C 368 79, 368 122, 392 122" fill="none" class="svg-stroke-teal" marker-end="url(#intro-teal)"/>
  <path d="M 340 231 C 368 231, 368 188, 392 188" fill="none" class="svg-stroke-ink" marker-end="url(#intro-ink)"/>
  <path d="M 696 155 L 748 155" fill="none" class="svg-stroke-teal" marker-end="url(#intro-teal)" marker-start="url(#intro-teal)"/>
</svg>
"""


def _detect_kind(data_uri: str) -> str:
    if data_uri.startswith("data:image/webp"):
        return "WEBP"
    if data_uri.startswith("data:image/jpeg"):
        return "JPEG"
    return "PNG"


def build_intro_slides() -> None:
    print("Đang mã hóa toàn bộ ảnh sang Base64 Data URI cho slide nhập môn...")
    b64_map: dict[str, str] = {}
    for key, path in ASSET_PATHS.items():
        uri = encode_image_data_uri(path)
        b64_map[key] = uri
        print(f"  [OK] {key:<26} -> {len(uri) / 1024:7.1f} KB ({_detect_kind(uri)})")

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robo-helper-in-Hospital — Giới thiệu Dự án cho Người đọc Lần đầu (10 Slides)</title>
    <style>
        :root {{
            --ground: #f7f6f2;
            --plate: #ffffff;
            --surface: #efede6;
            --rule: #d9d6cc;
            --rule-strong: #bdb8ab;
            --ink: #15191c;
            --ink-2: #3b444b;
            --ink-3: #5d6770;
            --accent: #0f766e;
            --accent-tint: #e7f4f2;
            --accent-ink: #0c544e;
            --ok: #15803d;
            --ok-tint: #eaf6ee;
            --warn: #b45309;
            --warn-tint: #fbf2e6;
            --danger: #b91c1c;
            --danger-tint: #fbeaea;
            --radius: 8px;
            --shadow-slide: 0 8px 30px rgba(21, 25, 28, 0.06);
            --font-sans: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
            --font-mono: 'Cascadia Code', 'Fira Code', Consolas, monospace;
        }}

        body.dark-mode {{
            --ground: #111417;
            --plate: #181d22;
            --surface: #1e242b;
            --rule: #2d353e;
            --rule-strong: #434f5c;
            --ink: #e8ecef;
            --ink-2: #b9c3cc;
            --ink-3: #8c98a4;
            --accent: #2dd4bf;
            --accent-tint: #152b29;
            --accent-ink: #99f6e4;
            --ok: #34d399;
            --ok-tint: #132920;
            --warn: #fbbf24;
            --warn-tint: #2b2213;
            --danger: #f87171;
            --danger-tint: #2d1819;
            --shadow-slide: 0 12px 36px rgba(0, 0, 0, 0.35);
        }}

        * {{ box-sizing: border-box; margin: 0; padding: 0; }}

        ::selection {{
            background-color: var(--accent-tint);
            color: var(--accent-ink);
        }}

        body {{
            font-family: var(--font-sans);
            font-size: 16px;
            line-height: 1.62;
            color: var(--ink);
            background-color: var(--ground);
            font-variant-numeric: tabular-nums;
            -webkit-font-smoothing: antialiased;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }}

        /* Top Presentation Bar */
        header.deck-bar {{
            position: sticky;
            top: 0;
            z-index: 40;
            background: var(--plate);
            border-bottom: 1px solid var(--rule);
        }}
        .deck-bar-inner {{
            max-width: 1220px;
            margin: 0 auto;
            padding: 10px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            flex-wrap: wrap;
        }}
        .deck-brand {{
            display: flex;
            align-items: baseline;
            gap: 12px;
            min-width: 0;
        }}
        .deck-title {{
            font-weight: 700;
            font-size: 0.96rem;
            color: var(--ink);
        }}
        .deck-sub {{
            font-size: 0.82rem;
            color: var(--ink-3);
        }}
        .deck-controls {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .slide-counter {{
            font-family: var(--font-mono);
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--accent);
            background: var(--accent-tint);
            padding: 5px 10px;
            border-radius: 5px;
            margin-right: 4px;
        }}
        .ctrl-btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: var(--surface);
            color: var(--ink);
            border: 1px solid var(--rule);
            padding: 6px 12px;
            border-radius: 5px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            font-family: var(--font-sans);
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        .ctrl-btn:hover:not(:disabled) {{
            border-color: var(--accent);
            color: var(--accent);
        }}
        .ctrl-btn:disabled {{
            opacity: 0.42;
            cursor: not-allowed;
        }}
        .ctrl-btn.is-active {{
            background: var(--accent-tint);
            border-color: var(--accent);
            color: var(--accent-ink);
        }}

        /* Thin reading progress bar */
        .progress-track {{
            width: 100%;
            height: 3px;
            background: var(--surface);
        }}
        .progress-fill {{
            height: 100%;
            width: 10%;
            background: var(--accent);
            transition: width 0.2s ease;
        }}

        /* Quick Slide Strip */
        nav.dot-strip {{
            max-width: 1220px;
            width: 100%;
            margin: 14px auto 0;
            padding: 0 24px;
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }}
        .dot-btn {{
            border: 1px solid var(--rule);
            background: var(--plate);
            color: var(--ink-3);
            font-family: var(--font-sans);
            font-size: 12.5px;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            cursor: pointer;
            transition: all 0.15s ease;
        }}
        .dot-btn:hover {{
            border-color: var(--accent);
            color: var(--ink);
        }}
        .dot-btn.active {{
            background: var(--accent);
            border-color: var(--accent);
            color: #ffffff;
        }}
        body.dark-mode .dot-btn.active {{
            color: #111417;
        }}

        /* Main Stage */
        main.deck-stage {{
            max-width: 1220px;
            width: 100%;
            margin: 14px auto 40px;
            padding: 0 24px;
            flex: 1;
        }}

        section.slide-card {{
            display: none;
            background: var(--plate);
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            box-shadow: var(--shadow-slide);
            padding: 36px 42px 32px;
            min-height: 620px;
            flex-direction: column;
            justify-content: space-between;
            gap: 20px;
        }}
        section.slide-card.active {{
            display: flex;
        }}

        /* Overview / All-Slides Mode */
        body.all-slides-mode nav.dot-strip {{
            display: none;
        }}
        body.all-slides-mode main.deck-stage {{
            display: flex;
            flex-direction: column;
            gap: 28px;
        }}
        body.all-slides-mode section.slide-card {{
            display: flex;
        }}

        .slide-top {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 16px;
            border-bottom: 1px solid var(--rule);
            padding-bottom: 14px;
        }}
        .slide-kicker {{
            font-family: var(--font-mono);
            font-size: 12.5px;
            font-weight: 600;
            color: var(--accent);
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 4px;
        }}
        .slide-h1 {{
            font-size: clamp(1.7rem, 2.8vw, 2.35rem);
            font-weight: 750;
            line-height: 1.18;
            letter-spacing: -0.02em;
            color: var(--ink);
            text-wrap: balance;
        }}
        .slide-h2 {{
            font-size: clamp(1.38rem, 2.1vw, 1.75rem);
            font-weight: 700;
            line-height: 1.24;
            letter-spacing: -0.015em;
            color: var(--ink);
            text-wrap: balance;
        }}
        .slide-num-badge {{
            font-family: var(--font-mono);
            font-size: 13px;
            font-weight: 600;
            color: var(--ink-3);
            white-space: nowrap;
        }}

        .slide-lead {{
            font-size: 1.06rem;
            line-height: 1.58;
            color: var(--ink-2);
            max-width: 78ch;
        }}

        /* Layout helpers */
        .split-2 {{
            display: grid;
            grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.05fr);
            gap: 28px;
            align-items: start;
        }}
        .split-wide-img {{
            display: grid;
            grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.18fr);
            gap: 28px;
            align-items: center;
        }}
        .card-grid-2 {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
        }}
        .card-grid-3 {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
        }}
        .card-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
        }}
        .card-grid-5 {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 12px;
        }}

        .info-card {{
            background: var(--surface);
            border: 1px solid var(--rule);
            border-radius: 6px;
            padding: 16px 18px;
        }}
        .info-card.accent-card {{
            background: var(--accent-tint);
            border-color: var(--rule-strong);
        }}
        .info-card.warn-card {{
            background: var(--warn-tint);
            border-color: var(--rule-strong);
        }}
        .info-card.ok-card {{
            background: var(--ok-tint);
            border-color: var(--rule-strong);
        }}
        .card-step {{
            font-family: var(--font-mono);
            font-size: 12px;
            font-weight: 700;
            color: var(--accent);
            margin-bottom: 6px;
        }}
        .card-title {{
            font-size: 1rem;
            font-weight: 700;
            color: var(--ink);
            margin-bottom: 6px;
            line-height: 1.35;
        }}
        .card-body {{
            font-size: 0.93rem;
            color: var(--ink-2);
            line-height: 1.54;
        }}

        /* Stat strip */
        .stat-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            border: 1px solid var(--rule);
            border-radius: 6px;
            background: var(--surface);
            overflow: hidden;
        }}
        .stat-cell {{
            padding: 14px 16px;
            border-right: 1px solid var(--rule);
        }}
        .stat-cell:last-child {{ border-right: none; }}
        .stat-k {{
            font-size: 12px;
            font-weight: 600;
            color: var(--ink-3);
            margin-bottom: 4px;
        }}
        .stat-v {{
            font-size: 1.32rem;
            font-weight: 750;
            color: var(--accent);
            line-height: 1.2;
        }}
        .stat-note {{
            font-size: 12.5px;
            color: var(--ink-2);
            margin-top: 4px;
            line-height: 1.4;
        }}

        /* Compare Box */
        .compare-box {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            border: 1px solid var(--rule);
            border-radius: 6px;
            overflow: hidden;
        }}
        .compare-side {{
            padding: 16px 20px;
            font-size: 0.95rem;
            color: var(--ink-2);
        }}
        .compare-side.old {{
            background: var(--danger-tint);
            border-right: 1px solid var(--rule);
        }}
        .compare-side.new {{
            background: var(--ok-tint);
        }}
        .compare-head {{
            font-weight: 700;
            font-size: 0.95rem;
            margin-bottom: 8px;
        }}
        .compare-side.old .compare-head {{ color: var(--danger); }}
        .compare-side.new .compare-head {{ color: var(--ok); }}

        ul.clean-list {{
            padding-left: 20px;
            color: var(--ink-2);
            font-size: 0.95rem;
        }}
        ul.clean-list li {{ margin-bottom: 7px; }}
        ul.clean-list strong {{ color: var(--ink); }}

        /* Figures & SVG */
        figure.slide-fig {{
            border: 1px solid var(--rule);
            border-radius: 6px;
            background: var(--surface);
            overflow: hidden;
        }}
        figure.slide-fig img {{
            display: block;
            width: 100%;
            height: auto;
            max-height: 360px;
            object-fit: cover;
            cursor: zoom-in;
            background: #ffffff;
        }}
        figure.slide-fig.contain img {{
            object-fit: contain;
            max-height: 320px;
            padding: 6px;
        }}
        figure.slide-fig figcaption {{
            padding: 10px 14px;
            font-size: 13px;
            line-height: 1.48;
            color: var(--ink-2);
            border-top: 1px solid var(--rule);
            background: var(--plate);
        }}
        figure.slide-fig figcaption strong {{ color: var(--ink); }}

        .svg-frame {{
            border: 1px solid var(--rule);
            border-radius: 6px;
            background: var(--plate);
            padding: 12px;
            overflow-x: auto;
        }}
        .diagram-svg {{
            width: 100%;
            height: auto;
            min-width: 720px;
            display: block;
        }}
        .svg-box {{ fill: var(--plate); stroke: var(--rule-strong); stroke-width: 1.5; }}
        .svg-box-teal {{ fill: var(--accent-tint); stroke: var(--accent); stroke-width: 1.6; }}
        .svg-box-rust {{ fill: var(--warn-tint); stroke: var(--warn); stroke-width: 1.5; }}
        .svg-tag {{ font-family: var(--font-mono); font-size: 11px; font-weight: 700; fill: var(--accent); }}
        .svg-h {{ font-family: var(--font-sans); font-size: 14px; font-weight: 700; fill: var(--ink); }}
        .svg-sub {{ font-family: var(--font-sans); font-size: 12.2px; fill: var(--ink-2); }}
        .svg-divider {{ stroke: var(--rule-strong); stroke-width: 1; }}
        .svg-stroke-teal {{ stroke: var(--accent); stroke-width: 2; }}
        .svg-stroke-ink {{ stroke: var(--ink-3); stroke-width: 2; }}
        .svg-arrow-teal {{ fill: var(--accent); }}
        .svg-arrow-ink {{ fill: var(--ink-3); }}

        /* Slide Footer */
        .slide-footer {{
            border-top: 1px solid var(--rule);
            padding-top: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            font-size: 12.5px;
            color: var(--ink-3);
        }}
        .takeaway-pill {{
            font-weight: 600;
            color: var(--accent-ink);
            background: var(--accent-tint);
            padding: 4px 10px;
            border-radius: 4px;
        }}

        /* Lightbox */
        .modal {{
            display: none;
            position: fixed;
            z-index: 90;
            inset: 0;
            background: rgba(17, 20, 23, 0.92);
            align-items: center;
            justify-content: center;
            flex-direction: column;
            padding: 24px;
        }}
        .modal-content {{
            max-width: 92vw;
            max-height: 84vh;
            border-radius: 6px;
            background: #ffffff;
        }}
        .modal-caption {{
            color: #d9e0e6;
            font-size: 14px;
            margin-top: 12px;
            max-width: 72ch;
            text-align: center;
        }}
        .modal-close {{
            position: absolute;
            top: 18px;
            right: 24px;
            width: 40px;
            height: 40px;
            border-radius: 50%;
            border: 1px solid rgba(255, 255, 255, 0.25);
            background: rgba(255, 255, 255, 0.08);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
        }}

        @media (max-width: 960px) {{
            section.slide-card {{ padding: 24px 20px; min-height: auto; }}
            .split-2, .split-wide-img, .card-grid-2, .card-grid-3, .card-grid-4, .card-grid-5, .stat-strip, .compare-box {{
                grid-template-columns: 1fr;
            }}
            .stat-cell {{ border-right: none; border-bottom: 1px solid var(--rule); }}
            .stat-cell:last-child {{ border-bottom: none; }}
            .compare-side.old {{ border-right: none; border-bottom: 1px solid var(--rule); }}
        }}

        @media print {{
            header.deck-bar, nav.dot-strip {{ display: none !important; }}
            body {{ background: #ffffff !important; color: #000000 !important; }}
            main.deck-stage {{ max-width: 100%; margin: 0; padding: 0; display: block !important; }}
            section.slide-card {{
                display: flex !important;
                box-shadow: none;
                border: 1px solid #ccc;
                min-height: 0;
                break-inside: avoid;
                page-break-after: always;
                margin-bottom: 18px;
            }}
            section.slide-card:last-child {{ page-break-after: auto; }}
        }}
    </style>
</head>
<body>

    <header class="deck-bar">
        <div class="deck-bar-inner">
            <div class="deck-brand">
                <span class="deck-title">Robo-helper-in-Hospital</span>
                <span class="deck-sub">Bộ Slide Giới thiệu Dự án · Dành cho người đọc lần đầu</span>
            </div>
            <div class="deck-controls">
                <span class="slide-counter" id="slideCounter">Slide 01 / 10</span>
                <button class="ctrl-btn" type="button" id="btnPrev" onclick="stepSlide(-1)" title="Slide trước (Mũi tên trái)">
                    {ICON_PREV} <span>Trước</span>
                </button>
                <button class="ctrl-btn" type="button" id="btnNext" onclick="stepSlide(1)" title="Slide sau (Mũi tên phải)">
                    <span>Sau</span> {ICON_NEXT}
                </button>
                <button class="ctrl-btn" type="button" id="btnViewMode" onclick="toggleAllSlides()" title="Xem tất cả 10 slide theo chiều dọc (Phím G)">
                    {ICON_GRID} <span id="viewModeLabel">Xem tất cả</span>
                </button>
                <button class="ctrl-btn" type="button" onclick="window.print()">
                    {ICON_PRINT} <span>In / PDF</span>
                </button>
                <button class="ctrl-btn" type="button" onclick="toggleTheme()" id="themeBtn">
                    <span id="themeIcon">{ICON_MOON}</span> <span id="themeLabel">Dark</span>
                </button>
            </div>
        </div>
        <div class="progress-track">
            <div class="progress-fill" id="progressFill"></div>
        </div>
    </header>

    <nav class="dot-strip" aria-label="Chọn nhanh từng slide" id="dotStrip">
        <button class="dot-btn active" type="button" onclick="goSlide(0)">01 Tổng quan</button>
        <button class="dot-btn" type="button" onclick="goSlide(1)">02 Bài toán</button>
        <button class="dot-btn" type="button" onclick="goSlide(2)">03 Quy trình</button>
        <button class="dot-btn" type="button" onclick="goSlide(3)">04 5 Nhiệm vụ</button>
        <button class="dot-btn" type="button" onclick="goSlide(4)">05 Kiến trúc</button>
        <button class="dot-btn" type="button" onclick="goSlide(5)">06 Điều hướng RL</button>
        <button class="dot-btn" type="button" onclick="goSlide(6)">07 Thị giác &amp; RAM</button>
        <button class="dot-btn" type="button" onclick="goSlide(7)">08 Nghe &amp; Nói</button>
        <button class="dot-btn" type="button" onclick="goSlide(8)">09 Người thật 3D</button>
        <button class="dot-btn" type="button" onclick="goSlide(9)">10 Lộ trình</button>
    </nav>

    <main class="deck-stage">

        <!-- ======================================================= -->
        <!-- SLIDE 01: BẠN SẼ XEM GÌ TRONG DỰ ÁN NÀY?                -->
        <!-- ======================================================= -->
        <section class="slide-card active" data-slide="1">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Giới thiệu dự án · Robo-helper-in-Hospital</div>
                        <h1 class="slide-h1">Robot AI Tự Hành Hỗ Trợ &amp; Dẫn Đường Bệnh Nhân Trong Bệnh Viện</h1>
                    </div>
                    <span class="slide-num-badge">01 / 10</span>
                </div>
                <p class="slide-lead" style="margin-top:16px;">
                    Một robot y tế mô phỏng hoàn chỉnh: <strong>tự tìm người đang lúng túng trong sảnh chờ</strong>, <strong>nghe hiểu tiếng Việt giữa nơi đông ồn</strong>, rồi <strong>dẫn họ lên đúng phòng khám hoặc gọi bác sĩ</strong> — không dùng cảm biến LiDAR đắt tiền và không lưu ảnh khuôn mặt bệnh nhân lên ổ đĩa.
                </p>

                <div class="split-wide-img" style="margin-top:20px;">
                    <div class="card-grid-2" style="grid-template-columns:1fr;">
                        <div class="info-card accent-card">
                            <div class="card-step">ĐIỂM NỔI BẬT 1</div>
                            <div class="card-title">Chủ động phục vụ bằng camera thường</div>
                            <div class="card-body">Robot không đứng im một chỗ như ki-ốt màn hình. Nó tự tuần tra bằng camera trước/sau, phân biệt bệnh nhân với bác sĩ và tự mở lời hỏi thăm.</div>
                        </div>
                        <div class="info-card">
                            <div class="card-step">ĐIỂM NỔI BẬT 2</div>
                            <div class="card-title">Trả lời đúng quy trình, không bịa đặt</div>
                            <div class="card-body">Mọi câu thoại đều lấy từ bộ <strong>83 mẫu câu y tế đã kiểm duyệt</strong> (không dùng AI tạo sinh tự do), đảm bảo an toàn trong bệnh viện.</div>
                        </div>
                        <div class="info-card">
                            <div class="card-step">ĐIỂM NỔI BẬT 3</div>
                            <div class="card-title">Bảo vệ quyền riêng tư tuyệt đối</div>
                            <div class="card-body">Đặc trưng nhận dạng chỉ giữ tạm trong bộ nhớ RAM lúc đang dẫn đường và <strong>tự xóa sạch 100%</strong> ngay khi đưa tới nơi.</div>
                        </div>
                    </div>

                    <figure class="slide-fig">
                        <img src="{b64_map['demo_lobby_listen']}" alt="Robot tiếp cận bệnh nhân trong sảnh bệnh viện 3D" onclick="openModal(this.src, 'Hình 1: Robot tự tiến tới cạnh bệnh nhân (1.85 m), nhận diện qua camera và chuyển sang trạng thái lắng nghe yêu cầu bằng tiếng Việt.')">
                        <figcaption>
                            <strong>Ảnh thực tế trong mô phỏng 3D (Godot 4.7.2):</strong> Robot phát hiện bệnh nhân ở sảnh, né ghế chờ và tiến lại gần <code>1.85 m</code> để lắng nghe yêu cầu.
                        </figcaption>
                    </figure>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Tóm tắt 1 câu: "Mắt camera + Tai tiếng Việt + Não tự học đường đi + An toàn dữ liệu trong RAM"</span>
                <span>Mẹo: Dùng phím mũi tên Trái / Phải để chuyển slide, hoặc bấm "Xem tất cả" để đọc liền mạch.</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 02: VÌ SAO CẦN ROBOT NÀY?                         -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="2">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Bối cảnh &amp; Bài toán thực tế</div>
                        <h2 class="slide-h2">Bốn khó khăn thực tế tại sảnh bệnh viện mà dự án giải quyết</h2>
                    </div>
                    <span class="slide-num-badge">02 / 10</span>
                </div>

                <div class="card-grid-2" style="margin-top:20px;">
                    <div class="info-card">
                        <div class="card-step">VẤN ĐỀ 01</div>
                        <div class="card-title">Quầy tiếp đón quá tải, người cao tuổi dễ đi lạc</div>
                        <div class="card-body">Bệnh viện nhiều tầng (Phòng xét nghiệm, Siêu âm, Thang máy, Nhà thuốc...) khiến người bệnh lần đầu đến khám rất dễ rẽ nhầm hoặc đi bộ vòng vèo.</div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">VẤN ĐỀ 02</div>
                        <div class="card-title">Sảnh chờ luôn ồn và đông người qua lại</div>
                        <div class="card-body">Tiếng loa gọi số, tiếng nói chuyện xung quanh làm hệ thống nghe giọng nói thông thường dễ nghe nhầm hoặc hiểu sai số phòng, tên khoa.</div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">VẤN ĐỀ 03</div>
                        <div class="card-title">Robot truyền thống vừa đắt vừa khó dẫn đúng người</div>
                        <div class="card-body">Dùng cảm biến quét laser 360° (LiDAR) làm tăng chi phí phần cứng; ngoài ra khi rẽ qua ngã ba đông người, robot dễ nhận nhầm người đi phía sau mình.</div>
                    </div>
                    <div class="info-card warn-card">
                        <div class="card-step">VẤN ĐỀ 04</div>
                        <div class="card-title">Ràng buộc pháp lý về dữ liệu khuôn mặt &amp; giọng nói</div>
                        <div class="card-body">Nghị định 13/2023/NĐ-CP bảo vệ dữ liệu cá nhân: không được lưu trữ lâu dài khuôn mặt bệnh nhân làm cơ sở dữ liệu nhận diện nếu không cần thiết.</div>
                    </div>
                </div>

                <div class="compare-box" style="margin-top:20px;">
                    <div class="compare-side old">
                        <div class="compare-head">Cách làm truyền thống (Ki-ốt / Robot cơ bản)</div>
                        <ul class="clean-list">
                            <li>Bệnh nhân phải tự đi tìm màn hình bấm chữ giữa sảnh đông.</li>
                            <li>Chỉ chỉ đường bằng mũi tên trên màn hình, không dắt đi tận nơi.</li>
                            <li>Dễ sập độ chính xác khi có tiếng ồn sảnh hoặc gặp sơ đồ tầng mới.</li>
                        </ul>
                    </div>
                    <div class="compare-side new">
                        <div class="compare-head">Giải pháp Robo-helper-in-Hospital</div>
                        <ul class="clean-list">
                            <li>Tự tìm người cần giúp, bước lại gần hỏi bằng tiếng Việt tự nhiên.</li>
                            <li>Dẫn đường trực tiếp lên nhiều tầng qua thang máy, biết quay lại nhắc khi người đi cùng tụt lại.</li>
                            <li>Tạm nhớ khuôn mặt/dáng người trong RAM và xóa trắng hoàn toàn sau khi xong lượt.</li>
                        </ul>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Mục tiêu cốt lõi: Chủ động giúp đúng người, dẫn tới đúng nơi, giữ riêng tư tuyệt đối.</span>
                <span>Slide 02 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 03: MỘT LƯỢT HỖ TRỢ DIỄN RA NHƯ THẾ NÀO?         -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="3">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Trải nghiệm người dùng đầu-cuối</div>
                        <h2 class="slide-h2">Hành trình 4 bước của một bệnh nhân khi gặp Robot</h2>
                    </div>
                    <span class="slide-num-badge">03 / 10</span>
                </div>

                <div class="card-grid-4" style="margin-top:18px;">
                    <div class="info-card">
                        <div class="card-step">BƯỚC 1 · TIẾP CẬN</div>
                        <div class="card-title">Tìm &amp; Mở lời chào</div>
                        <div class="card-body">Robot phát hiện bệnh nhân đang đứng/ngồi chờ, bỏ qua bác sĩ và người vừa giúp xong, tiến lại <code>1.85 m</code> rồi hỏi: <em>"Cần tôi giúp gì không ạ?"</em></div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">BƯỚC 2 · NGHE HIỂU</div>
                        <div class="card-title">Nghe yêu cầu &amp; Khóa RAM</div>
                        <div class="card-body">Khi bệnh nhân trả lời (ví dụ: <em>"Đưa tôi lên phòng 302"</em>), camera xác nhận đúng người đối diện và lưu tạm dấu nhận dạng vào RAM.</div>
                    </div>
                    <div class="info-card accent-card">
                        <div class="card-step">BƯỚC 3 · ĐỒNG HÀNH</div>
                        <div class="card-title">Dẫn đi &amp; Ngoái lại trông</div>
                        <div class="card-body">Robot đi tốc độ chậm phù hợp người bệnh (<code>0.52 m/s</code>), dẫn qua thang máy nếu khác tầng; camera sau kiểm tra liên tục để không bỏ rơi bệnh nhân.</div>
                    </div>
                    <div class="info-card ok-card">
                        <div class="card-step">BƯỚC 4 · BÀN GIAO</div>
                        <div class="card-title">Đến nơi &amp; Xóa trí nhớ</div>
                        <div class="card-body">Robot giơ tay chỉ cửa phòng đích, phát thông báo xác nhận, <strong>xóa sạch dấu nhận dạng khỏi RAM</strong> rồi tự quay về sảnh đón ca tiếp theo.</div>
                    </div>
                </div>

                <div class="split-2" style="margin-top:18px;">
                    <figure class="slide-fig">
                        <img src="{b64_map['demo_lobby_listen']}" alt="Bước 1-2 tại sảnh bệnh viện" onclick="openModal(this.src, 'Bước 1–2 tại sảnh: Robot lại gần, kiểm tra khuôn mặt qua camera trước (góc phải) và lắng nghe câu hỏi.')">
                        <figcaption><strong>Bước 1–2 (Tại sảnh):</strong> Camera trước tách riêng <code>bệnh nhân</code> khỏi <code>bác sĩ</code>, khóa khuôn mặt trước khi nghe thoại.</figcaption>
                    </figure>
                    <figure class="slide-fig">
                        <img src="{b64_map['demo_corridor_escort']}" alt="Bước 3-4 trên hành lang dẫn đường" onclick="openModal(this.src, 'Bước 3–4 trên hành lang: Camera trước nhìn đường đi, camera sau luôn giữ khung xanh trên đúng bệnh nhân đang được dẫn.')">
                        <figcaption><strong>Bước 3–4 (Trên hành lang):</strong> Camera trước dò đường trống, còn camera sau liên tục bám khung xanh đúng người đang dẫn.</figcaption>
                    </figure>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Điểm khác biệt: Robot chủ động đi tìm người cần giúp chứ không đứng chờ bị bấm nút.</span>
                <span>Slide 03 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 04: 5 NHIỆM VỤ CHÍNH ROBOT ĐẢM NHẬN               -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="4">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Phạm vi công việc của Robot (Designated Jobs)</div>
                        <h2 class="slide-h2">5 Nhiệm vụ chính Robot được thiết kế để đảm nhiệm trọn ca trực</h2>
                    </div>
                    <span class="slide-num-badge">04 / 10</span>
                </div>
                <p class="slide-lead" style="margin-top:14px;">
                    Dựa trên ngữ cảnh đối thoại và trạng thái hiện tại, bộ não điều hướng tự động chuyển đổi linh hoạt giữa 5 nhiệm vụ sau trong một ca làm việc liên tục nhiều tầng:
                </p>

                <div class="card-grid-5" style="margin-top:18px;">
                    <div class="info-card">
                        <div class="card-step">NHIỆM VỤ 01</div>
                        <div class="card-title">Tìm &amp; Tiếp cận bệnh nhân</div>
                        <div class="card-body">
                            Tuần tra sảnh, tự xoay theo hướng có người gọi, phân biệt bác sĩ/y tá để không làm phiền nhân viên y tế, và tự giữ ký ức <code>30 giây</code> để không hỏi lại người vừa giúp xong.
                        </div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">NHIỆM VỤ 02</div>
                        <div class="card-title">Giải đáp thủ tục tại chỗ</div>
                        <div class="card-body">
                            Đứng yên lắng nghe và trả lời câu hỏi về giờ khám, thủ tục bảo hiểm, lấy số... bằng <strong>83 mẫu câu chuẩn xác</strong>. Nếu sảnh quá ồn, robot lịch sự hỏi lại tối đa <code>2 lần</code>.
                        </div>
                    </div>
                    <div class="info-card accent-card">
                        <div class="card-step">NHIỆM VỤ 03</div>
                        <div class="card-title">Dẫn đường đa tầng (Escort)</div>
                        <div class="card-body">
                            Dẫn người bệnh đi bộ tới phòng khám hoặc đi cùng thang máy lên Tầng 2–3; tự xin nhường đường lúc đông và biết quay lại hỏi thăm nếu thấy người đi sau tụt lại hoặc dừng nghỉ.
                        </div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">NHIỆM VỤ 04</div>
                        <div class="card-title">Gọi nhân viên y tế hỗ trợ</div>
                        <div class="card-body">
                            Khi câu hỏi ngoài phạm vi hoặc nghe không rõ quá <code>2 lần</code>, robot tự chạy tới bác sĩ/y tá gần nhất để báo cáo rõ <strong>tên khu vực và tầng</strong> nơi bệnh nhân đang đứng chờ.
                        </div>
                    </div>
                    <div class="info-card warn-card">
                        <div class="card-step">NHIỆM VỤ 05</div>
                        <div class="card-title">Cảnh báo khẩn cấp</div>
                        <div class="card-body">
                            Khi nghe từ khóa cấp cứu/khó thở/ngất xỉu, robot bật cảnh báo đỏ trên màn hình, lập tức tìm nhân viên y tế gần nhất và <strong>tự động phát loa báo động mỗi 5 giây</strong> dọc đường đi.
                        </div>
                    </div>
                </div>

                <div class="stat-strip" style="margin-top:18px;">
                    <div class="stat-cell">
                        <div class="stat-k">Tốc độ di chuyển</div>
                        <div class="stat-v">0.52 – 0.8 m/s</div>
                        <div class="stat-note">Đi chậm an toàn khi đang dẫn người lớn tuổi</div>
                    </div>
                    <div class="stat-cell">
                        <div class="stat-k">Khoảng dây bám an toàn</div>
                        <div class="stat-v">&lt;= 2.5 m</div>
                        <div class="stat-note">Tự dừng và quay lại hỏi nếu bệnh nhân tụt xa</div>
                    </div>
                    <div class="stat-cell">
                        <div class="stat-k">Số lần hỏi lại tối đa</div>
                        <div class="stat-v">2 lần</div>
                        <div class="stat-note">Nghe không rõ lần 3 tự động chuyển sang gọi nhân viên</div>
                    </div>
                    <div class="stat-cell">
                        <div class="stat-k">Nhịp phát loa khẩn cấp</div>
                        <div class="stat-v">5 giây / lần</div>
                        <div class="stat-note">Tự phát liên tục dọc hành lang tới khi gặp bác sĩ</div>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Không chỉ biết chỉ đường — robot xử lý cả tình huống mệt giữa đường lẫn ca khẩn cấp.</span>
                <span>Slide 04 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 05: BÊN TRONG ROBOT CÓ GÌ? (4 KHỐI CỐT LÕI)       -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="5">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Bức tranh tổng thể hệ thống</div>
                        <h2 class="slide-h2">Bên trong robot gồm 4 khối AI phối hợp nhịp nhàng như con người</h2>
                    </div>
                    <span class="slide-num-badge">05 / 10</span>
                </div>
                <p class="slide-lead" style="margin-top:12px;">
                    Thay vì nhét tất cả vào một mô hình nặng nề khó sửa lỗi, dự án tách thành 4 khối chuyên biệt kết nối đồng bộ theo từng nhịp đồng hồ mô phỏng:
                </p>

                <div class="svg-frame" style="margin-top:16px;">
                    {SVG_PLAIN_ARCH}
                </div>

                <div class="card-grid-4" style="margin-top:16px;">
                    <div class="info-card">
                        <div class="card-step">KHỐI 1 · VISION</div>
                        <div class="card-title">Đôi mắt camera kép</div>
                        <div class="card-body">Phát hiện người, ghế, cửa phòng và nhận diện đúng người đang đi sau mà không cần lưu ảnh lên ổ cứng.</div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">KHỐI 2 · AUDIO</div>
                        <div class="card-title">Tai nghe &amp; Loa tiếng Việt</div>
                        <div class="card-body">Chuyển giọng nói thành chữ bất chấp ồn sảnh, hiểu đúng ý định rồi phát âm thanh tiếng Việt trong <code>1–3 ms</code>.</div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">KHỐI 3 · RL BRAIN</div>
                        <div class="card-title">Bộ não tự học đường đi</div>
                        <div class="card-body">Học cách rẽ, tránh va chạm và tương tác xã hội qua hàng nghìn ca thử nghiệm mà không cần luật cứng nhắc.</div>
                    </div>
                    <div class="info-card">
                        <div class="card-step">KHỐI 4 · 3D TWINS</div>
                        <div class="card-title">Phòng thí nghiệm 3D thật</div>
                        <div class="card-body">Bệnh viện 3 tầng và dàn bệnh nhân 3D dựng từ người thật giúp kiểm chứng mọi tình huống trước khi làm phần cứng.</div>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Kiến trúc tách module giúp sửa hoặc nâng cấp riêng từng phần (Nghe, Nhìn, Đi) cực kỳ an toàn.</span>
                <span>Slide 05 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 06: CÁCH ROBOT HỌC DI CHUYỂN & THÍCH NGHI (RL)   -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="6">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Khối 3 · Học tăng cường (Reinforcement Learning)</div>
                        <h2 class="slide-h2">Học nhanh trên bản đồ 2D, tinh chỉnh trong 3D &amp; bài kiểm tra bệnh viện lạ</h2>
                    </div>
                    <span class="slide-num-badge">06 / 10</span>
                </div>

                <div class="split-2" style="margin-top:14px;">
                    <div>
                        <div class="card-grid-2" style="grid-template-columns:1fr; gap:12px;">
                            <div class="info-card">
                                <div class="card-step">QUY TRÌNH HUẤN LUYỆN 2 BƯỚC</div>
                                <div class="card-title">Không dạy từ đầu trong 3D vì quá chậm</div>
                                <div class="card-body">
                                    <strong>Bước 1:</strong> Robot luyện phản xạ nhanh trong mô phỏng 2D nhẹ (học cách đi thang máy, nhường cửa, quay lại gọi người tụt sau).<br>
                                    <strong>Bước 2:</strong> Đưa vào bệnh viện 3D thật (Godot) cùng AI camera/giọng nói thật để rèn luyện va chạm vật lý và góc nhìn thực tế — giúp điểm ca trực vọt từ <strong>+0.4</strong> lên <strong>+25.9</strong> (trung bình giúp xong <code>2.83</code> bệnh nhân/ca).
                                </div>
                            </div>
                            <div class="info-card warn-card">
                                <div class="card-step">THỬ THÁCH KHÁCH QUAN (OOD TEST)</div>
                                <div class="card-title">Đổi sang tòa nhà mới hoàn toàn chưa từng thấy</div>
                                <div class="card-body">
                                    Nhóm thiết kế thêm một bệnh viện 3 tầng có sơ đồ hành lang hoàn toàn khác. Kết quả: chạy ngay lập tức (zero-shot) năng suất giảm <strong>-57.1%</strong> do robot quen rẽ theo lối cũ — một phát hiện rất trung thực về giới hạn học máy!
                                </div>
                            </div>
                            <div class="info-card ok-card">
                                <div class="card-step">GIẢI PHÁP · HỌC THÍCH NGHI ÍT MẪU (FEW-SHOT)</div>
                                <div class="card-title">Hồi phục sau 30 ca làm quen &amp; Không quên bài cũ</div>
                                <div class="card-body">
                                    Chỉ cho robot tập làm quen thêm <strong>30 ca</strong> trên bệnh viện mới: điểm số hồi phục từ <code>-5.00</code> lên <strong>+4.62</strong>, số lần kẹt giảm gần một nửa, và khi quay lại bệnh viện cũ thậm chí giảm lỗi hỏi lặp từ <code>27.67</code> xuống còn <code>3.00</code> lần (tăng <strong>+51.83 điểm</strong>).
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="card-grid-2" style="grid-template-columns:1fr; gap:14px;">
                        <figure class="slide-fig">
                            <img src="{b64_map['exp01_zeroshot']}" alt="So sánh chạy ngay trên bệnh viện mới (Zero-shot)" onclick="openModal(this.src, 'Thử nghiệm bệnh viện chưa từng thấy: Phiên bản tinh chỉnh 3D bị giảm năng suất nếu chỉ quen 1 sơ đồ, chứng minh cần đa dạng hóa bản đồ.')">
                            <figcaption><strong>Bài kiểm tra bệnh viện lạ (Zero-shot):</strong> Robot quen 1 bản đồ bị giảm hiệu suất khi gặp ngã ba hoàn toàn mới.</figcaption>
                        </figure>
                        <figure class="slide-fig">
                            <img src="{b64_map['exp01_fewshot']}" alt="Đường cong hồi phục sau 5, 15, 30 ca làm quen" onclick="openModal(this.src, 'Đường cong thích nghi Few-shot (0 -> 5 -> 15 -> 30 ca): Điểm tăng dần và số lần kẹt hành lang giảm gần một nửa.')">
                            <figcaption><strong>Thích nghi sau 30 ca làm quen (Few-shot):</strong> Robot vượt trở lại mức dương trên bệnh viện mới và giảm hẳn kẹt góc tường.</figcaption>
                        </figure>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Giá trị khoa học: Nhóm không chỉ khoe điểm cao mà tự đo lỗi sai khi đổi sang bệnh viện lạ và giải quyết triệt để.</span>
                <span>Slide 06 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 07: ĐÔI MẮT THỊ GIÁC & CAM KẾT BẢO MẬT RAM       -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="7">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Khối 1 · Thị giác máy tính &amp; Theo dõi danh tính tạm thời</div>
                        <h2 class="slide-h2">Nhìn 17 loại đối tượng trong 5.38 ms &amp; Không lưu khuôn mặt xuống đĩa</h2>
                    </div>
                    <span class="slide-num-badge">07 / 10</span>
                </div>

                <div class="split-2" style="margin-top:16px;">
                    <div>
                        <div class="card-grid-2" style="grid-template-columns:1fr; gap:12px;">
                            <div class="info-card">
                                <div class="card-step">1. PHÁT HIỆN MÔI TRƯỜNG (YOLO26n)</div>
                                <div class="card-title">Nhận diện 17 lớp vật thể bệnh viện cực nhanh</div>
                                <div class="card-body">
                                    Huấn luyện trên <strong>4.901 ảnh</strong> gắn nhãn kỹ (lọc trùng chặt chẽ để không gian lận điểm số): đạt <strong>92.63% mAP@50</strong> chỉ với <strong>5.38 ms/ảnh</strong> — phân biệt rạch ròi <em>bệnh nhân</em>, <em>bác sĩ</em>, <em>xe lăn</em>, <em>cáng</em>, <em>ghế chờ</em> và <em>cửa thang máy</em>.
                                </div>
                            </div>
                            <div class="info-card accent-card">
                                <div class="card-step">2. BÁM ĐÚNG BỆNH NHÂN (CAMERA KÉP + OSNet)</div>
                                <div class="card-title">Nhìn cả từ phía sau lưng ở góc 180 độ</div>
                                <div class="card-body">
                                    Khi dẫn đường, người bệnh đi phía sau lưng robot nên thường chỉ thấy dáng áo quần hoặc sau đầu. Robot dùng camera sau (<code>10 hình/giây</code>) kết hợp thuật toán so khớp vóc dáng + mặt <strong>3 tầng</strong>, đạt tỷ lệ giữ đúng người <strong>99%</strong> (<code>100%</code> với các mẫu quét người thật).
                                </div>
                            </div>
                            <div class="info-card ok-card">
                                <div class="card-step">3. NGUYÊN TẮC BẢO MẬT QUYỀN RIÊNG TƯ</div>
                                <div class="card-title">Chỉ nhớ trong RAM tạm, xong việc xóa trắng</div>
                                <div class="card-body">
                                    Đặc trưng khuôn mặt/vóc dáng chỉ sống trong RAM (tối đa <code>8</code> người chờ đồng thời), tuyệt đối <strong>0 tệp ảnh hay vector lưu lên ổ cứng</strong>. Đưa bệnh nhân tới cửa phòng xong là bộ nhớ bị xóa ngay.
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="card-grid-2" style="grid-template-columns:1fr; gap:14px;">
                        <figure class="slide-fig">
                            <img src="{b64_map['demo_corridor_escort']}" alt="Theo dõi đúng bệnh nhân trên hành lang" onclick="openModal(this.src, 'Camera sau 10 Hz phân biệt rõ người đang dẫn (khung xanh) với bác sĩ áo blouse và bệnh nhân đi ngang.')">
                            <figcaption><strong>Bám đúng đối tượng:</strong> Khung xanh khóa chặt người đang được dẫn, không nhận nhầm bác sĩ áo trắng hay người qua đường.</figcaption>
                        </figure>
                        <figure class="slide-fig contain">
                            <img src="{b64_map['nhat_v2_real_vs_sim_2m']}" alt="Đối chiếu người thật ngoài đời và nhân vật 3D ở 6 góc nhìn" onclick="openModal(this.src, 'Kiểm tra nhận diện giữa người thật ngoài đời (hàng trên) và nhân vật 3D trong mô phỏng (hàng dưới) ở các góc 0°, ±45°, ±90°, 180°.')">
                            <figcaption><strong>Đo khoảng cách Thực tế ↔ Mô phỏng (Sim-to-Real):</strong> Thử nghiệm 6 góc quay (<code>0°–180°</code>) chứng minh AI nhìn mô phỏng tương đồng người thật.</figcaption>
                        </figure>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Tốc độ 5.38 ms cho phép chạy mượt thời gian thực mà vẫn bảo vệ trọn vẹn dữ liệu cá nhân bệnh nhân.</span>
                <span>Slide 07 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 08: NGHE HIỂU TIẾNG VIỆT & NÓI AN TOÀN            -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="8">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Khối 2 · Hệ thống Âm thanh &amp; Giao tiếp Y tế</div>
                        <h2 class="slide-h2">Nghe tiếng Việt chịu nhiễu sảnh ồn &amp; Đáp lời tức thì không ảo giác AI</h2>
                    </div>
                    <span class="slide-num-badge">08 / 10</span>
                </div>

                <div class="split-2" style="margin-top:14px;">
                    <div>
                        <div class="card-grid-2" style="grid-template-columns:1fr; gap:12px;">
                            <div class="info-card">
                                <div class="card-step">1. NGHE TIẾNG VIỆT GIỮA SẢNH ỒN (PhoASR LoRA v2)</div>
                                <div class="card-title">Tinh chỉnh riêng với tiếng ồn bệnh viện thật</div>
                                <div class="card-body">
                                    Thu thập <strong>1.466 đoạn thoại</strong> của người nói độc lập (không trùng giọng giữa tập học và tập thi), trộn thêm tiếng ồn sảnh, khoảng cách xa và biến thiên cao độ giọng. Tỷ lệ sai chữ chỉ còn <strong>1.87%</strong> khi yên tĩnh và <strong>11.05%</strong> giữa sảnh cực ồn (<code>10 dB</code>).
                                </div>
                            </div>
                            <div class="info-card accent-card">
                                <div class="card-step">2. HIỂU ĐÚNG Ý ĐỊNH Y KHOA (PhoBERT v2 + Luật Khẩn cấp)</div>
                                <div class="card-title">Nhận diện 20 nhóm yêu cầu đạt 99.62% độ chính xác</div>
                                <div class="card-body">
                                    Từ câu bệnh nhân nói, mô hình phân loại ra <strong>20 nhóm ý định</strong> (tìm phòng, tìm khoa, hỏi bảo hiểm, cấp cứu...). Các từ khóa nguy hiểm (<em>đau ngực, khó thở, ngất...</em>) đi qua lớp luật ưu tiên tuyệt đối để báo bác sĩ ngay.
                                </div>
                            </div>
                            <div class="info-card ok-card">
                                <div class="card-step">3. NÓI TIẾNG VIỆT TRONG 1–3 ms (VieNeu-TTS + Cache)</div>
                                <div class="card-title">Không dùng LLM tự bịa câu trả lời y tế</div>
                                <div class="card-body">
                                    Robot chỉ trả lời theo <strong>83 mẫu câu chuẩn</strong> kèm giọng đọc tiếng Việt đã tổng hợp sẵn vào bộ nhớ đệm, phản hồi chỉ mất <strong>1–3 ms</strong> (và <code>562.8 ms</code> cho trọn vẹn 1 vòng Nghe -> Hiểu -> Đáp).
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="card-grid-2" style="grid-template-columns:1fr; gap:14px;">
                        <figure class="slide-fig contain">
                            <img src="{b64_map['wer_vs_snr']}" alt="Biểu đồ tỷ lệ sai từ WER theo độ ồn môi trường" onclick="openModal(this.src, 'Biểu đồ WER theo mức độ ồn (SNR dB): Phiên bản tinh chỉnh với tiếng ồn giữ sai số thấp vượt trội khi sảnh bệnh viện đông ồn.')">
                            <figcaption><strong>Khả năng chống ồn:</strong> Đường sai số chữ (WER) giữ ổn định ngay cả khi tiếng ồn nền tăng cao.</figcaption>
                        </figure>
                        <figure class="slide-fig contain">
                            <img src="{b64_map['nlu_f1_vs_snr']}" alt="Độ chính xác hiểu ý định NLU theo độ ồn" onclick="openModal(this.src, 'Độ chính xác hiểu 20 ý định (NLU Macro-F1): Dù có tiếng ồn lẫn trong câu thoại, robot vẫn bắt đúng khoa/phòng đích.')">
                            <figcaption><strong>Hiểu đúng mục đích:</strong> Kể cả khi nghe thiếu vài chữ phụ do ồn, mô hình vẫn suy luận đúng khoa hoặc phòng khám bệnh nhân cần tới.</figcaption>
                        </figure>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Trong bệnh viện, 1 câu trả lời chậm hoặc sai nguy hiểm hơn câu ngắn gọn — vì vậy robot chỉ dùng câu duyệt sẵn + cache 2 ms.</span>
                <span>Slide 08 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 09: ĐƯA NGƯỜI THẬT VÀO BỆNH VIỆN 3D               -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="9">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Khối 4 · Tài sản 3D Thực tế (3D Digital Twins)</div>
                        <h2 class="slide-h2">Tái tạo nhân vật 3D từ 2 video điện thoại để kiểm thử giống đời thực nhất</h2>
                    </div>
                    <span class="slide-num-badge">09 / 10</span>
                </div>
                <p class="slide-lead" style="margin-top:12px;">
                    Nếu chỉ thử robot bằng nhân vật hoạt hình nhựa giả tạo trong game, thuật toán camera rất dễ bị đánh lừa khi đem ra bệnh viện thật. Dự án tự xây dựng dây chuyền dựng hình người thật 3D chỉ từ <strong>2 đoạn video quay quanh người bằng điện thoại</strong>:
                </p>

                <div class="split-2" style="margin-top:16px;">
                    <div>
                        <figure class="slide-fig contain">
                            <img src="{b64_map['twin_sim_vs_real_2m_grid']}" alt="Lưới so sánh 6 góc người thật và bản sao 3D" onclick="openModal(this.src, 'Lưới kiểm chứng 6 góc quay tại khoảng cách 2 m: Bản chụp người thật (trên) so với nhân vật 3D đứng trong hành lang bệnh viện (dưới).')">
                            <figcaption><strong>Kiểm chứng 6 góc nhìn (2 m):</strong> Đối chiếu ảnh quay người thật ngoài đời (hàng trên) với mô hình 3D đặt trong hành lang bệnh viện (hàng dưới).</figcaption>
                        </figure>

                        <div class="stat-strip" style="grid-template-columns:repeat(3, minmax(0, 1fr)); margin-top:14px;">
                            <div class="stat-cell">
                                <div class="stat-k">Đầu vào quay chụp</div>
                                <div class="stat-v">2 Video 360°</div>
                                <div class="stat-note">Quay bằng smartphone thường</div>
                            </div>
                            <div class="stat-cell">
                                <div class="stat-k">Số nhân vật đã gắn</div>
                                <div class="stat-v">8 Twins + Lâm</div>
                                <div class="stat-note">Đứng &amp; bước đi trong sảnh 3D</div>
                            </div>
                            <div class="stat-cell">
                                <div class="stat-k">Độ khớp nhận diện</div>
                                <div class="stat-v">100%</div>
                                <div class="stat-note">Khớp từ sau lưng lẫn chính diện</div>
                            </div>
                        </div>
                    </div>

                    <div class="split-2" style="grid-template-columns:1fr 1fr; gap:14px; align-items:stretch;">
                        <figure class="slide-fig contain">
                            <img src="{b64_map['twin_sim_rig_2m_front']}" alt="Bản sao 3D có xương chuyển động đứng trong hành lang" onclick="openModal(this.src, 'Nhân vật 3D hoàn chỉnh có khung xương 20–52 khớp để bước đi, ngồi ghế chờ và quay đầu nói chuyện như người thật.')">
                            <figcaption><strong>Mô hình có khung xương:</strong> Đứng, ngồi ghế chờ và bước đi theo robot mượt mà trong hành lang.</figcaption>
                        </figure>
                        <figure class="slide-fig">
                            <img src="{b64_map['view_3d_sim']}" alt="Toàn cảnh bệnh viện 3 tầng trên Godot" onclick="openModal(this.src, 'Môi trường bệnh viện 3D 3 tầng trên Godot 4.7.2: đầy đủ quầy tiếp đón, thang máy, phòng khám và tiếng ồn nền.')">
                            <figcaption><strong>Bệnh viện 3 tầng mô phỏng:</strong> Quầy tiếp đón, dãy ghế chờ, phòng khám và thang máy hoạt động đồng bộ.</figcaption>
                        </figure>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Ý nghĩa: Thu hẹp tối đa khoảng cách giữa giả lập máy tính và hành lang bệnh viện ngoài đời thật.</span>
                <span>Slide 09 / 10</span>
            </div>
        </section>

        <!-- ======================================================= -->
        <!-- SLIDE 10: HIỆN TRẠNG & LỘ TRÌNH RA BỆNH VIỆN THẬT     -->
        <!-- ======================================================= -->
        <section class="slide-card" data-slide="10">
            <div>
                <div class="slide-top">
                    <div>
                        <div class="slide-kicker">Kết luận &amp; Định hướng tiếp theo</div>
                        <h2 class="slide-h2">Những gì đã chứng minh hôm nay &amp; 4 bước để chạy trên Robot thật</h2>
                    </div>
                    <span class="slide-num-badge">10 / 10</span>
                </div>

                <div class="split-2" style="margin-top:20px;">
                    <div class="info-card ok-card">
                        <div class="card-step">ĐÃ HOÀN THÀNH &amp; KIỂM CHỨNG</div>
                        <div class="card-title" style="font-size:1.12rem; margin-bottom:10px;">Hệ thống chạy thông suốt End-to-End trong 3D</div>
                        <ul class="clean-list">
                            <li><strong>Đủ 4 khối AI hoạt động đồng bộ:</strong> Thị giác (YOLO26n + OSNet + YuNet), Âm thanh tiếng Việt (PhoASR + PhoBERT + VieNeu-TTS), Điều hướng RL không LiDAR, và Bệnh viện 3D với người thật quét 3D.</li>
                            <li><strong>Hoàn thành cả 5 nhiệm vụ bệnh viện:</strong> Tìm người, giải đáp 83 mẫu an toàn, dẫn đường lên thang máy, gọi nhân viên y tế báo rõ vị trí và phát loa khẩn cấp mỗi 5 giây.</li>
                            <li><strong>Kiểm định kỹ thuật chặt chẽ:</strong> <strong>425 / 426 bài kiểm tra tự động</strong> đạt yêu cầu; xác minh độc lập việc thuật toán RL chỉ nhìn bằng camera/chiều sâu chứ không "ăn gian" tọa độ bí mật của game.</li>
                            <li><strong>Thử nghiệm trung thực trên sơ đồ mới:</strong> Phát hiện rõ hạn chế quá khớp 1 bản đồ và chứng minh hồi phục chỉ sau 30 ca học thích nghi.</li>
                        </ul>
                    </div>

                    <div class="info-card accent-card">
                        <div class="card-step">LỘ TRÌNH TRIỂN KHAI THỰC TẾ (4 BƯỚC)</div>
                        <div class="card-title" style="font-size:1.12rem; margin-bottom:10px;">Chuyển giao từ mô phỏng sang phần cứng ngoài đời</div>
                        <ul class="clean-list">
                            <li><strong>1. Gắn cảm biến chiều sâu thật (RGB-D Camera):</strong> Thay nguồn ảnh 3D bằng camera thực tế (như Intel RealSense hoặc Orbbec) giữ nguyên đầu vào góc <code>86.4°</code>.</li>
                            <li><strong>2. Mở rộng học điều hướng đa sơ đồ:</strong> Huấn luyện robot trên nhiều bản vẽ bệnh viện khác nhau cùng lúc để robot đi tự tin ngay từ ngày đầu ở viện mới.</li>
                            <li><strong>3. Bổ sung dữ liệu ánh sáng &amp; phông nền thật:</strong> Tinh chỉnh mô hình thị giác thêm với ảnh chụp sảnh bệnh viện thực tế (chói nắng, kính phản quang, đồng phục đa dạng).</li>
                            <li><strong>4. Kết nối ROS 2 &amp; Nút dừng khẩn cấp (E-Stop):</strong> Bọc lớp điều khiển bánh xe thực tế qua ROS 2 kèm công tắc ngắt điện vật lý và giới hạn va chạm cứng ở tầng phần cứng.</li>
                        </ul>
                    </div>
                </div>
            </div>

            <div class="slide-footer">
                <span class="takeaway-pill">Robo-helper-in-Hospital: Đã sẵn sàng làm nền tảng cho thử nghiệm robot hướng dẫn bệnh nhân ngoài hành lang thật.</span>
                <span>Slide 10 / 10 · Kết thúc bộ giới thiệu</span>
            </div>
        </section>

    </main>

    <!-- Lightbox Modal -->
    <div id="imageModal" class="modal" onclick="closeModal()">
        <button class="modal-close" type="button" onclick="closeModal()" aria-label="Đóng ảnh phóng to">{ICON_CLOSE}</button>
        <img class="modal-content" id="modalImg" alt="Ảnh phóng to">
        <div class="modal-caption" id="modalCaption"></div>
    </div>

    <script>
        const TOTAL_SLIDES = 10;
        let currentSlide = 0;

        const slides = Array.from(document.querySelectorAll("section.slide-card"));
        const dots = Array.from(document.querySelectorAll(".dot-btn"));
        const counterEl = document.getElementById("slideCounter");
        const fillEl = document.getElementById("progressFill");
        const btnPrev = document.getElementById("btnPrev");
        const btnNext = document.getElementById("btnNext");
        const btnViewMode = document.getElementById("btnViewMode");
        const viewModeLabel = document.getElementById("viewModeLabel");

        function renderDeck() {{
            slides.forEach((s, idx) => s.classList.toggle("active", idx === currentSlide));
            dots.forEach((d, idx) => d.classList.toggle("active", idx === currentSlide));
            const num = String(currentSlide + 1).padStart(2, "0");
            counterEl.textContent = `Slide ${{num}} / ${{TOTAL_SLIDES}}`;
            fillEl.style.width = `${{((currentSlide + 1) / TOTAL_SLIDES) * 100}}%`;
            btnPrev.disabled = currentSlide === 0;
            btnNext.disabled = currentSlide === TOTAL_SLIDES - 1;
        }}

        function goSlide(idx) {{
            if (document.body.classList.contains("all-slides-mode")) {{
                toggleAllSlides();
            }}
            currentSlide = Math.max(0, Math.min(TOTAL_SLIDES - 1, idx));
            renderDeck();
            window.scrollTo({{ top: 0, behavior: "smooth" }});
        }}

        function stepSlide(delta) {{
            if (document.body.classList.contains("all-slides-mode")) {{
                toggleAllSlides();
            }}
            const next = currentSlide + delta;
            if (next >= 0 && next < TOTAL_SLIDES) {{
                currentSlide = next;
                renderDeck();
                window.scrollTo({{ top: 0, behavior: "smooth" }});
            }}
        }}

        function toggleAllSlides() {{
            const isAll = document.body.classList.toggle("all-slides-mode");
            btnViewMode.classList.toggle("is-active", isAll);
            viewModeLabel.textContent = isAll ? "Chế độ từng Slide" : "Xem tất cả";
            counterEl.textContent = isAll
                ? `Tất cả ${{TOTAL_SLIDES}} Slides`
                : `Slide ${{String(currentSlide + 1).padStart(2, "0")}} / ${{TOTAL_SLIDES}}`;
        }}

        function openModal(src, caption) {{
            const modal = document.getElementById("imageModal");
            document.getElementById("modalImg").src = src;
            document.getElementById("modalCaption").innerText = caption || "";
            modal.style.display = "flex";
        }}

        function closeModal() {{
            document.getElementById("imageModal").style.display = "none";
        }}

        function toggleTheme() {{
            document.body.classList.toggle("dark-mode");
            const isDark = document.body.classList.contains("dark-mode");
            document.getElementById("themeIcon").innerHTML = isDark ? `{ICON_SUN}` : `{ICON_MOON}`;
            document.getElementById("themeLabel").innerText = isDark ? "Light" : "Dark";
        }}

        document.addEventListener("keydown", (e) => {{
            const modalOpen = document.getElementById("imageModal").style.display === "flex";
            if (e.key === "Escape") {{
                if (modalOpen) closeModal();
                return;
            }}
            if (modalOpen) return;
            if (e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && !e.target.closest("button"))) {{
                e.preventDefault();
                stepSlide(1);
            }} else if (e.key === "ArrowLeft" || e.key === "PageUp") {{
                e.preventDefault();
                stepSlide(-1);
            }} else if (e.key === "Home") {{
                e.preventDefault();
                goSlide(0);
            }} else if (e.key === "End") {{
                e.preventDefault();
                goSlide(TOTAL_SLIDES - 1);
            }} else if (e.key.toLowerCase() === "g") {{
                e.preventDefault();
                toggleAllSlides();
            }}
        }});

        renderDeck();
    </script>
</body>
</html>
"""

    html_content = unicodedata.normalize("NFC", html_content)

    # 1. Strict HTML nesting & Data-URI verification
    validator = StrictHTMLValidator()
    validator.feed(html_content)
    if validator.stack:
        raise ValueError(f"Unclosed HTML tags remaining on stack: {validator.stack}")

    bad_srcs = [s for s in validator.img_srcs if s and not s.startswith("data:image/")]
    if bad_srcs:
        raise ValueError(f"Found non-Base64 <img> src values: {bad_srcs}")
    rel_images_hits = len(re.findall(r'src=["\']images/', html_content))
    if rel_images_hits != 0:
        raise ValueError(f"Expected 0 relative src=\"images/ references, found {rel_images_hits}")

    # 2. Visual craft + Vietnamese font checks
    css_block = html_content.split("<style>", 1)[1].split("</style>", 1)[0]
    assert "Georgia" not in css_block, "Typography check: Georgia lacks Vietnamese diacritics"
    assert "-webkit-background-clip" not in css_block, "Craft floor ban: gradient text CSS present"
    assert "backdrop-filter" not in css_block, "Craft floor ban: decorative blur CSS present"
    thick_borders = re.findall(r"border-(?:left|right):\s*[2-9]\d*px", css_block)
    assert not thick_borders, f"Craft floor ban: thick colored left/right border found: {thick_borders}"
    assert html_content.count('class="diagram-svg"') == 1, "Expected 1 inline SVG overview diagram"
    assert html_content.count('class="slide-card') == 10, "Expected 10 slides"

    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_content, encoding="utf-8")
    size_mb = OUTPUT_HTML.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Bộ slide giới thiệu 10 trang (Zero-Context) đã được tạo: {OUTPUT_HTML}")
    print(
        f"Dung lượng: {size_mb:.2f} MB | Ảnh Data-URI: {len([s for s in validator.img_srcs if s])} "
        f"| Sơ đồ SVG: 1 | Số Slide: 10 | Craft Floor & Font VN: PASS"
    )


if __name__ == "__main__":
    build_intro_slides()
