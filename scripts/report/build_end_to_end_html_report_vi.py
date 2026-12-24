"""Build the standalone, 100% offline 7-Page Vietnamese Clinical Robotics Monograph (v2).

Applies the Impeccable Read-Mode design system (archival paper ground, calm
68ch reading column, sticky editorial wayfinding rail, tabular numerals, zero
gradient text / zero thick left-border stripes / zero emoji chrome / full dark
and light parity) with full Vietnamese NFC glyph coverage (no Georgia serif)
and natural Vietnamese + standard English engineering terminology.

Emits ``docs/reports/00_END_TO_END_PROJECT_FLOW_VI.html``.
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
OUTPUT_HTML = PROJECT_ROOT / "docs" / "reports" / "00_END_TO_END_PROJECT_FLOW_VI.html"

ASSET_PATHS: dict[str, Path] = {
    "demo_lobby_listen": PROJECT_ROOT / "docs/reports/assets/demo_lobby_listen.jpg",
    "demo_corridor_escort": PROJECT_ROOT / "docs/reports/assets/demo_corridor_escort.jpg",
    "ha_v2_gap_curves": PROJECT_ROOT
    / "docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_gap_curves_by_distance.png",
    "ha_v2_yolo_diag": PROJECT_ROOT
    / "docs/AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png",
    "nhat_v2_real_vs_sim_2m": PROJECT_ROOT
    / "docs/experiments/benchmarks/nhat_v2/artifacts/nhat_v2_real_vs_sim_grid_2m.png",
    "exp01_zeroshot": PROJECT_ROOT
    / "experiments/generalization_test/figures/fig1_presentation_zeroshot.png",
    "exp01_fewshot": PROJECT_ROOT
    / "experiments/generalization_test/figures/fig2_presentation_fewshot.png",
    "exp01_forgetting": PROJECT_ROOT
    / "experiments/generalization_test/figures/fig3_forgetting_t0_audit.png",
    "wer_vs_snr": PROJECT_ROOT / "sim_vision/reports/wer_vs_snr.png",
    "nlu_f1_vs_snr": PROJECT_ROOT / "sim_vision/reports/nlu_f1_vs_snr.png",
    "ha_v2_preview": PROJECT_ROOT
    / "docs/AI-Human-logs/hale/feat/render-3d/ha_v2/ha_v2_preview.png",
    "view_3d_sim": PROJECT_ROOT
    / "experiments/generalization_test/figures/view_3d_godot_sim.png",
    "view_3d_test_topdown": PROJECT_ROOT
    / "experiments/generalization_test/figures/view_3d_godot_test_topdown.png",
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


# Authored 1.5px stroke icons (zero emojis)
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
ICON_CLOSE = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>'
)
ICON_CHEVRON = (
    '<svg class="qa-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="6 9 12 15 18 9"/></svg>'
)

SVG_RUNTIME_ARCH = """
<svg viewBox="0 0 1120 456" class="diagram-svg" role="img" aria-label="Runtime Architecture & Localhost WebSocket Ports">
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-teal"/>
    </marker>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-ink"/>
    </marker>
    <marker id="arr-rust" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-rust"/>
    </marker>
  </defs>

  <rect x="14" y="14" width="474" height="428" rx="8" class="svg-frame"/>
  <text x="32" y="40" class="svg-frame-title">GODOT 4.7.2 FORWARD+ SIMULATOR · SIMCLOCK 30 FPS</text>

  <rect x="32" y="58" width="438" height="66" rx="6" class="svg-box"/>
  <text x="48" y="82" class="svg-h">8 Digital Twins trong Sảnh + NPC Hành lang</text>
  <text x="48" y="103" class="svg-sub">Huy, Nhật, Tiên, Thuận, Hà, Vương, Nhật v2, Lạc (+ Lâm v8 showcase)</text>

  <rect x="32" y="140" width="438" height="68" rx="6" class="svg-box svg-box-teal"/>
  <text x="48" y="164" class="svg-h">Dual RGB Cameras (640x480) + 5-Sector Depth</text>
  <text x="48" y="185" class="svg-sub">Camera trước (5-30 Hz) &amp; sau (10 Hz) · HFOV 86.4 deg · 4.0 m · No LiDAR</text>

  <rect x="32" y="224" width="438" height="68" rx="6" class="svg-box svg-box-teal"/>
  <text x="48" y="248" class="svg-h">PatientIdentity (RAM Gallery, MAX=8)</text>
  <text x="48" y="269" class="svg-sub">Enroll gate YuNet + DOA · 3-Tier Match · Reset xóa sạch RAM</text>

  <rect x="32" y="308" width="438" height="116" rx="6" class="svg-box"/>
  <text x="48" y="332" class="svg-h">DialogueManager + EscortMonitor + Announcer</text>
  <text x="48" y="353" class="svg-sub">FSM (SEARCH -&gt; APPROACH -&gt; LISTEN -&gt; THINK -&gt; RESPOND)</text>
  <text x="48" y="374" class="svg-sub">Động học: v [0, 0.8] m/s, omega [-1.2, 1.2] rad/s, Cổ [-15, +30] deg</text>
  <text x="48" y="395" class="svg-sub">Scenes: room.tscn (T0 24x18m) &amp; room_test.tscn (OOD T4 26x22m)</text>

  <rect x="610" y="14" width="496" height="428" rx="8" class="svg-frame"/>
  <text x="628" y="40" class="svg-frame-title">LOCALHOST PYTHON SERVICES · 127.0.0.1 · run_simulation.py</text>

  <rect x="628" y="58" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="83" class="svg-h">yolo_server.py (:8765 / :8781+) — Vision + Re-ID</text>
  <text x="644" y="103" class="svg-sub">YOLO26n 17 lớp (92.63% mAP@50, 5.4 ms) + YuNet + OSNet (512-D)</text>

  <rect x="628" y="138" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="163" class="svg-h">stt_server.py (:8766) — PhoASR + NLU + Policy</text>
  <text x="644" y="183" class="svg-sub">PhoASR-whisper-small + emergency_rule + PhoBERT v2 (20 intents)</text>

  <rect x="628" y="218" width="460" height="64" rx="6" class="svg-box svg-box-rust"/>
  <text x="644" y="243" class="svg-h">tts_server.py (:8767) — VieNeu-TTS v3 ONNX</text>
  <text x="644" y="263" class="svg-sub">CPU ONNX fp32 + MOSS Codec + SHA-1 Cache (1-3 ms hit, 2.2% WER)</text>

  <rect x="628" y="298" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="323" class="svg-h">rl_policy_server.py (:8768) — PPO Engage V3 (5 Hz)</text>
  <text x="644" y="343" class="svg-sub">59-D Obs + local_memory -&gt; 4-D [v, omega, head_pitch, ask]</text>

  <rect x="628" y="378" width="224" height="48" rx="6" class="svg-box"/>
  <text x="642" y="399" class="svg-h" style="font-size:12px;">train_godot_v3.py (:8770)</text>
  <text x="642" y="416" class="svg-sub" style="font-size:11px;">Lockstep Multi-Env PPO</text>

  <rect x="864" y="378" width="224" height="48" rx="6" class="svg-box"/>
  <text x="878" y="399" class="svg-h" style="font-size:12px;">rl_dashboard.py (:7860)</text>
  <text x="878" y="416" class="svg-sub" style="font-size:11px;">Gradio Run Monitor</text>

  <path d="M 470 166 C 538 166, 550 86, 623 86" fill="none" class="svg-stroke-teal" marker-end="url(#arr-teal)"/>
  <path d="M 623 102 C 556 102, 544 252, 474 252" fill="none" class="svg-stroke-teal svg-dash" marker-end="url(#arr-teal)"/>
  <text x="498" y="92" class="svg-edge">JPEG / 512-D emb</text>

  <path d="M 470 330 C 544 330, 554 170, 623 170" fill="none" class="svg-stroke-ink" marker-end="url(#arr-ink)"/>
  <path d="M 470 350 C 544 350, 554 250, 623 250" fill="none" class="svg-stroke-rust" marker-end="url(#arr-rust)" marker-start="url(#arr-rust)"/>
  <text x="494" y="232" class="svg-edge">Audio / PCM 24 kHz</text>

  <path d="M 470 378 C 544 378, 554 330, 623 330" fill="none" class="svg-stroke-teal" marker-end="url(#arr-teal)" marker-start="url(#arr-teal)"/>
  <text x="502" y="356" class="svg-edge">59-D &lt;-&gt; 4-D</text>

  <path d="M 470 404 L 623 402" fill="none" class="svg-stroke-ink svg-dash" marker-end="url(#arr-ink)"/>
  <path d="M 852 402 L 860 402" fill="none" class="svg-stroke-ink" marker-end="url(#arr-ink)"/>
</svg>
"""

SVG_SEQUENCE = """
<svg viewBox="0 0 1120 530" class="diagram-svg" role="img" aria-label="End-to-End Single-Patient Escort Sequence">
  <defs>
    <marker id="s-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-teal"/>
    </marker>
    <marker id="s-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-ink"/>
    </marker>
    <marker id="s-rust" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-rust"/>
    </marker>
  </defs>

  <g>
    <rect x="18"  y="12" width="144" height="42" rx="6" class="svg-box"/>
    <text x="90" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">Bệnh nhân NPC</text>
    <text x="90" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">Patient_12 Lạc</text>

    <rect x="190" y="12" width="176" height="42" rx="6" class="svg-box svg-box-teal"/>
    <text x="278" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">Godot Core + HRI</text>
    <text x="278" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">DialogueMgr + Identity</text>

    <rect x="394" y="12" width="156" height="42" rx="6" class="svg-box svg-box-teal"/>
    <text x="472" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">YOLO + Re-ID</text>
    <text x="472" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">:8765 (YOLO26n+OSNet)</text>

    <rect x="578" y="12" width="156" height="42" rx="6" class="svg-box"/>
    <text x="656" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">RL Policy (5 Hz)</text>
    <text x="656" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">:8768 (59-D -&gt; 4-D)</text>

    <rect x="762" y="12" width="164" height="42" rx="6" class="svg-box svg-box-teal"/>
    <text x="844" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">STT + NLU</text>
    <text x="844" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">:8766 (PhoASR+PhoBERT)</text>

    <rect x="954" y="12" width="148" height="42" rx="6" class="svg-box svg-box-rust"/>
    <text x="1028" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">VieNeu-TTS</text>
    <text x="1028" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">:8767 (ONNX+Cache)</text>
  </g>

  <line x1="90" y1="54" x2="90" y2="508" class="svg-lifeline"/>
  <line x1="278" y1="54" x2="278" y2="508" class="svg-lifeline"/>
  <line x1="472" y1="54" x2="472" y2="508" class="svg-lifeline"/>
  <line x1="656" y1="54" x2="656" y2="508" class="svg-lifeline"/>
  <line x1="844" y1="54" x2="844" y2="508" class="svg-lifeline"/>
  <line x1="1028" y1="54" x2="1028" y2="508" class="svg-lifeline"/>

  <rect x="256" y="68" width="424" height="94" rx="6" class="svg-band"/>
  <text x="268" y="84" class="svg-band-label">PHASE 1 · SEARCH &amp; APPROACH (5 Hz RL + VISION)</text>
  <line x1="278" y1="102" x2="468" y2="102" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="375" y="96" text-anchor="middle" class="svg-msg">1. Front RGB frame (mode=track)</text>
  <line x1="472" y1="122" x2="282" y2="122" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="375" y="117" text-anchor="middle" class="svg-msg">2. patient/doctor boxes + 512-D emb</text>
  <line x1="278" y1="146" x2="652" y2="146" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <line x1="656" y1="154" x2="282" y2="154" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="466" y="141" text-anchor="middle" class="svg-msg">3. 59-D obs &lt;-&gt; [v, omega, pitch, ask &gt; 0.5 ("Cần tôi giúp gì không ạ?")]</text>

  <line x1="90" y1="190" x2="274" y2="190" class="svg-stroke-rust" marker-end="url(#s-rust)"/>
  <text x="182" y="184" text-anchor="middle" class="svg-msg">4. Tiến lại (&lt;=2.0m), LISTEN</text>

  <line x1="278" y1="212" x2="468" y2="212" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <line x1="472" y1="226" x2="282" y2="226" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="375" y="207" text-anchor="middle" class="svg-msg">5. mode=enroll -&gt; YuNet + neo OSNet (RAM)</text>

  <line x1="90" y1="252" x2="840" y2="252" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="466" y="246" text-anchor="middle" class="svg-msg">6. Speech: "Chỉ giúp tôi đến phòng 302 với" (PhoASR -&gt; emergency_rule -&gt; PhoBERT v2 -&gt; slots)</text>

  <line x1="844" y1="276" x2="282" y2="276" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="562" y="270" text-anchor="middle" class="svg-msg">7. intent="dan_duong", target="room_302", "Mời anh chị đi theo tôi đến Phòng 302..."</text>

  <line x1="278" y1="300" x2="1024" y2="300" class="svg-stroke-rust" marker-end="url(#s-rust)"/>
  <line x1="1028" y1="316" x2="282" y2="316" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="652" y="294" text-anchor="middle" class="svg-msg">8. speak() -&gt; PCM16 24 kHz (~2 ms SHA-1 cache hit) -&gt; RobotVoice + Subtitle</text>

  <rect x="64" y="334" width="992" height="114" rx="6" class="svg-band"/>
  <text x="76" y="350" class="svg-band-label">PHASE 3 · MULTI-FLOOR ESCORT (FRONT + 10 Hz REAR CAM · THANG MÁY T1 -&gt; T3)</text>
  <line x1="278" y1="370" x2="468" y2="370" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <line x1="472" y1="384" x2="282" y2="384" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="375" y="364" text-anchor="middle" class="svg-msg">9. Re-ID Trước/Sau (0-180 deg) &amp; back-template</text>

  <line x1="278" y1="408" x2="652" y2="408" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="466" y="402" text-anchor="middle" class="svg-msg">10. 59-D obs (tether + PatientTrack) -&gt; Thang máy / Nhường cửa ("excuse_me")</text>

  <line x1="656" y1="432" x2="282" y2="432" class="svg-stroke-rust svg-dash" marker-end="url(#s-rust)"/>
  <text x="466" y="426" text-anchor="middle" class="svg-msg">11. Nếu bệnh nhân tụt lại (&gt;2.8m): RL quay lại hỏi "Anh/chị đi tiếp được không ạ?"</text>

  <line x1="278" y1="468" x2="1024" y2="468" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="652" y="462" text-anchor="middle" class="svg-msg">12. Tới Phòng 302 -&gt; RobotAnnouncer ("arrive", utt_id &gt;= 1M)</text>
  <rect x="166" y="480" width="228" height="24" rx="4" class="svg-box svg-box-teal"/>
  <text x="280" y="496" text-anchor="middle" class="svg-sub" style="font-size:11px;">13. PatientIdentity.reset() xóa sạch RAM</text>
</svg>
"""

SVG_OFFLINE_PIPELINE = """
<svg viewBox="0 0 1120 392" class="diagram-svg" role="img" aria-label="Offline Data, Training & Sim-to-Real Pipeline">
  <defs>
    <marker id="o-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-teal"/>
    </marker>
    <marker id="o-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-ink"/>
    </marker>
  </defs>

  <rect x="14" y="14" width="1092" height="108" rx="8" class="svg-frame"/>
  <text x="30" y="36" class="svg-frame-title">TRACK 1 · VISION &amp; 3D DIGITAL TWINS</text>

  <rect x="30" y="48" width="230" height="58" rx="6" class="svg-box"/>
  <text x="145" y="72" text-anchor="middle" class="svg-h" style="font-size:12.5px;">4,901 Golden Frames</text>
  <text x="145" y="91" text-anchor="middle" class="svg-sub" style="font-size:11px;">17 Classes · SHA-256 Zero-Leak</text>

  <rect x="302" y="48" width="246" height="58" rx="6" class="svg-box svg-box-teal"/>
  <text x="425" y="72" text-anchor="middle" class="svg-h" style="font-size:12.5px;">YOLO26n v6 Golden</text>
  <text x="425" y="91" text-anchor="middle" class="svg-sub" style="font-size:11px;">92.63% mAP@50 · 5.38 ms (.pt/.onnx)</text>

  <rect x="590" y="48" width="246" height="58" rx="6" class="svg-box"/>
  <text x="713" y="72" text-anchor="middle" class="svg-h" style="font-size:12.5px;">2x 360 Smartphone Clips</text>
  <text x="713" y="91" text-anchor="middle" class="svg-sub" style="font-size:11px;">Object Capture + 4.5mm SDF &#8745; VH</text>

  <rect x="876" y="48" width="212" height="58" rx="6" class="svg-box svg-box-teal"/>
  <text x="982" y="72" text-anchor="middle" class="svg-h" style="font-size:12.5px;">8 Wired Twins + Lâm v8</text>
  <text x="982" y="91" text-anchor="middle" class="svg-sub" style="font-size:11px;">20–52 Bones · Lạc/Hà 100% OSNet</text>

  <line x1="260" y1="77" x2="298" y2="77" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
  <line x1="836" y1="77" x2="872" y2="77" class="svg-stroke-teal" marker-end="url(#o-teal)"/>

  <rect x="14" y="138" width="1092" height="112" rx="8" class="svg-frame"/>
  <text x="30" y="160" class="svg-frame-title">TRACK 2 · VIETNAMESE AUDIO PIPELINE (ASR, NLU &amp; TTS CACHE)</text>

  <rect x="30" y="172" width="242" height="62" rx="6" class="svg-box"/>
  <text x="151" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Medallion Silver -&gt; Gold</text>
  <text x="151" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">1,466 clips · 946/255/265 Spk-Disjoint</text>

  <rect x="312" y="172" width="258" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="441" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">PhoASR LoRA v1 -&gt; v2</text>
  <text x="441" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">Noise+Dist+Pitch · 1.87% / 11.05% WER</text>

  <rect x="610" y="172" width="240" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="730" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">PhoBERT NLU v2 (20 Intents)</text>
  <text x="730" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">underthesea · Optuna · 99.25% GT</text>

  <rect x="890" y="172" width="198" height="62" rx="6" class="svg-box svg-box-rust"/>
  <text x="989" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">VieNeu Cache (pregen)</text>
  <text x="989" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">83 Templates + 147 Escort</text>

  <line x1="272" y1="203" x2="308" y2="203" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
  <line x1="570" y1="203" x2="606" y2="203" class="svg-stroke-teal" marker-end="url(#o-teal)"/>

  <rect x="14" y="266" width="1092" height="112" rx="8" class="svg-frame"/>
  <text x="30" y="288" class="svg-frame-title">TRACK 3 · TWO-STAGE RL TRAINING &amp; EXP-01 OOD GENERALIZATION</text>

  <rect x="30" y="300" width="256" height="62" rx="6" class="svg-box"/>
  <text x="158" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Stage 1: 2D Python + Drills</text>
  <text x="158" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">hospital_env_engage_v3.py (round11c)</text>

  <rect x="328" y="300" width="268" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="462" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Stage 2: Godot Lockstep PPO</text>
  <text x="462" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">train_godot_v3.py (R12 u52: +25.9)</text>

  <rect x="638" y="300" width="224" height="62" rx="6" class="svg-box svg-box-rust"/>
  <text x="750" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">EXP-01 Zero-Shot OOD</text>
  <text x="750" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">room_test.tscn (-57.1% Drop)</text>

  <rect x="904" y="300" width="184" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="996" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">30-Shot Adaptation</text>
  <text x="996" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">T4 +4.62 · T0 +51.83 Transfer</text>

  <line x1="286" y1="331" x2="324" y2="331" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
  <line x1="596" y1="331" x2="634" y2="331" class="svg-stroke-ink" marker-end="url(#o-ink)"/>
  <line x1="862" y1="331" x2="900" y2="331" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
</svg>
"""


def _detect_kind(data_uri: str) -> str:
    if data_uri.startswith("data:image/webp"):
        return "WEBP"
    if data_uri.startswith("data:image/jpeg"):
        return "JPEG"
    return "PNG"


def build_vietnamese_report() -> None:
    print("Đang mã hóa toàn bộ ảnh sang Base64 Data URI...")
    b64_map: dict[str, str] = {}
    for key, path in ASSET_PATHS.items():
        uri = encode_image_data_uri(path)
        b64_map[key] = uri
        print(f"  [OK] {key:<22} -> {len(uri) / 1024:7.1f} KB ({_detect_kind(uri)})")

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robo-helper-in-Hospital — Báo cáo Kỹ thuật 7 Trang (v2 · Tiếng Việt)</title>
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
            --radius: 6px;
            --shadow-plate: 0 2px 10px rgba(21, 25, 28, 0.04);
            --body-leading: 1.68;
            --body-tracking: 0em;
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
            --shadow-plate: 0 4px 16px rgba(0, 0, 0, 0.25);
            --body-leading: 1.72;
            --body-tracking: 0.008em;
        }}

        * {{ box-sizing: border-box; margin: 0; padding: 0; }}

        ::selection {{
            background-color: var(--accent-tint);
            color: var(--ink);
        }}

        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-track {{ background: var(--ground); }}
        ::-webkit-scrollbar-thumb {{ background: var(--rule-strong); border-radius: 4px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: var(--ink-3); }}

        html {{
            scroll-behavior: smooth;
            scrollbar-color: var(--rule-strong) var(--ground);
            scrollbar-width: thin;
        }}

        body {{
            font-family: var(--font-sans);
            background-color: var(--ground);
            color: var(--ink);
            font-size: 16px;
            line-height: var(--body-leading);
            letter-spacing: var(--body-tracking);
            transition: background-color 0.2s ease, color 0.2s ease;
        }}

        a {{
            color: var(--accent);
            text-underline-offset: 0.22em;
            text-decoration-thickness: 1px;
        }}
        a:hover {{ color: var(--ink); }}

        button:focus-visible, a:focus-visible, summary:focus-visible {{
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }}

        code {{
            font-family: var(--font-mono);
            font-size: 0.85em;
            background: var(--surface);
            border: 1px solid var(--rule);
            padding: 1px 5px;
            border-radius: 4px;
            color: var(--ink);
        }}

        /* Masthead Bar (Flat Editorial, No Blur) */
        header.masthead {{
            background-color: var(--plate);
            border-bottom: 1px solid var(--rule);
            position: sticky;
            top: 0;
            z-index: 80;
        }}
        .masthead-inner {{
            max-width: 1260px;
            margin: 0 auto;
            padding: 11px 28px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
        }}
        .masthead-id {{
            display: flex;
            align-items: baseline;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .masthead-name {{
            font-weight: 700;
            font-size: 15px;
            color: var(--ink);
            letter-spacing: -0.01em;
        }}
        .masthead-doc {{
            font-family: var(--font-mono);
            font-size: 12px;
            color: var(--ink-3);
        }}
        .masthead-actions {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .action-btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: var(--ground);
            border: 1px solid var(--rule);
            color: var(--ink-2);
            padding: 6px 12px;
            border-radius: var(--radius);
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            transition: border-color 0.15s ease, color 0.15s ease;
        }}
        .action-btn:hover {{
            border-color: var(--accent);
            color: var(--accent);
        }}

        /* 2-Column Editorial Read Shell */
        .page-shell {{
            max-width: 1260px;
            margin: 0 auto;
            padding: 36px 28px 96px;
            display: grid;
            grid-template-columns: 232px minmax(0, 1fr);
            gap: 50px;
            align-items: start;
        }}

        /* Sticky Left Wayfinding Rail */
        aside.toc-rail {{
            position: sticky;
            top: 74px;
            font-size: 13px;
        }}
        .rail-label {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ink-3);
            padding-bottom: 8px;
            border-bottom: 1px solid var(--rule);
            margin-bottom: 10px;
        }}
        .toc-list {{
            list-style: none;
            margin-bottom: 24px;
        }}
        .toc-link {{
            display: flex;
            align-items: baseline;
            gap: 8px;
            padding: 7px 10px;
            color: var(--ink-3);
            text-decoration: none;
            border-left: 1px solid var(--rule);
            transition: color 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
        }}
        .toc-link:hover {{ color: var(--ink); }}
        .toc-link.active {{
            color: var(--accent);
            font-weight: 600;
            border-left-color: var(--accent);
            background-color: var(--accent-tint);
        }}
        .toc-num {{
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 11.5px;
            opacity: 0.8;
        }}
        .companion-list {{
            list-style: none;
            font-size: 12.5px;
            color: var(--ink-3);
        }}
        .companion-list li {{
            padding: 5px 0;
            border-bottom: 1px solid var(--rule);
            display: flex;
            gap: 8px;
        }}
        .companion-num {{
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            color: var(--accent);
            font-weight: 600;
        }}

        /* Responsive Mobile Quick Nav */
        nav.mobile-toc {{
            display: none;
            margin-bottom: 24px;
            padding: 12px 14px;
            background: var(--plate);
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            font-size: 13.5px;
        }}

        /* Editorial Document Column */
        article.doc-column {{
            min-width: 0;
            max-width: 960px;
        }}

        /* Paginated Chapter Spreads */
        .page-spread {{
            scroll-margin-top: 72px;
        }}
        .page-spread + .page-spread {{
            margin-top: 64px;
            padding-top: 44px;
            border-top: 1px solid var(--rule-strong);
        }}

        /* Headings & Typography (Clean Vietnamese Glyph Rendering, Zero Eyebrows) */
        h1 {{
            font-family: var(--font-sans);
            font-size: clamp(2.05rem, 3.2vw, 2.7rem);
            font-weight: 800;
            line-height: 1.18;
            letter-spacing: -0.025em;
            color: var(--ink);
            text-wrap: balance;
            max-width: 24ch;
            margin-bottom: 12px;
        }}
        .doc-meta-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px 20px;
            font-family: var(--font-mono);
            font-size: 12px;
            color: var(--ink-3);
            margin-bottom: 22px;
        }}
        .doc-meta-strip span strong {{ color: var(--ink-2); font-weight: 600; }}

        h2 {{
            font-family: var(--font-sans);
            font-size: 1.54rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink);
            text-wrap: balance;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--rule);
            margin-bottom: 16px;
        }}
        h2 .page-tag {{
            font-family: var(--font-mono);
            font-size: 0.78em;
            font-weight: 600;
            color: var(--accent);
            margin-right: 10px;
        }}
        h3 {{
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--ink);
            margin-top: 26px;
            margin-bottom: 8px;
            text-wrap: balance;
        }}

        .hook-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 24px;
            margin-bottom: 24px;
            max-width: 82ch;
        }}
        .hook-col p {{
            font-size: 16px;
            line-height: 1.62;
            color: var(--ink-2);
            text-wrap: pretty;
        }}
        .hook-label {{
            font-size: 13px;
            font-weight: 700;
            color: var(--ink);
            margin-bottom: 4px;
        }}

        p.prose, ul.prose {{
            max-width: 68ch;
            color: var(--ink-2);
            text-wrap: pretty;
            margin-bottom: 14px;
        }}
        ul.prose {{ padding-left: 22px; }}
        ul.prose li {{ margin-bottom: 6px; }}

        /* Page 1 Live Demo Diptych */
        .diptych {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 18px;
            margin: 18px 0 24px;
        }}

        /* Editorial Headline Ledger (Replaces SaaS KPI Boxes) */
        .ledger-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            border-top: 1px solid var(--rule);
            border-bottom: 1px solid var(--rule);
            margin: 22px 0 6px;
        }}
        .ledger-cell {{
            padding: 14px 14px;
            border-right: 1px solid var(--rule);
        }}
        .ledger-cell:first-child {{ padding-left: 0; }}
        .ledger-cell:last-child {{ border-right: none; }}
        .ledger-k {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--ink-3);
            margin-bottom: 4px;
        }}
        .ledger-v {{
            font-family: var(--font-sans);
            font-size: 21px;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
            color: var(--ink);
            line-height: 1.2;
        }}
        .ledger-v.teal {{ color: var(--accent); }}
        .ledger-note {{
            font-size: 12px;
            color: var(--ink-3);
            margin-top: 4px;
            line-height: 1.38;
        }}

        /* Publication Tables (Tabular Numerals, Hairline Rules) */
        .table-wrap {{
            overflow-x: auto;
            margin: 16px 0 24px;
            background: var(--plate);
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            box-shadow: var(--shadow-plate);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13.5px;
            text-align: left;
            font-variant-numeric: tabular-nums;
        }}
        th {{
            background: var(--surface);
            color: var(--ink);
            font-weight: 700;
            font-size: 11.5px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 10px 14px;
            border-bottom: 1px solid var(--rule-strong);
            white-space: nowrap;
        }}
        td {{
            padding: 10px 14px;
            border-bottom: 1px solid var(--rule);
            color: var(--ink-2);
            vertical-align: top;
        }}
        tr:last-child td {{ border-bottom: none; }}
        tbody tr:hover td {{ background-color: var(--surface); color: var(--ink); }}
        .num {{ font-family: var(--font-mono); font-size: 12.5px; }}
        .m-ok {{ color: var(--ok); font-weight: 700; }}
        .m-teal {{ color: var(--accent); font-weight: 700; }}
        .m-warn {{ color: var(--warn); font-weight: 700; }}
        .m-bad {{ color: var(--danger); font-weight: 700; }}

        .prio-tag {{
            display: inline-block;
            font-family: var(--font-mono);
            font-size: 11.5px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid var(--rule);
        }}
        .prio-p0 {{ background: var(--danger-tint); color: var(--danger); }}
        .prio-p1 {{ background: var(--warn-tint); color: var(--warn); }}
        .prio-p2 {{ background: var(--accent-tint); color: var(--accent-ink); }}

        /* Figure Plates & Inline Diagrams */
        figure.plate {{
            background: var(--plate);
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            padding: 16px;
            margin: 18px 0 24px;
            box-shadow: var(--shadow-plate);
        }}
        .svg-scroll {{ overflow-x: auto; }}
        .diagram-svg {{ width: 100%; min-width: 740px; height: auto; display: block; }}
        .svg-frame {{ fill: var(--ground); stroke: var(--rule-strong); stroke-width: 1.25; }}
        .svg-frame-title {{ fill: var(--ink-3); font-size: 11px; font-weight: 700; letter-spacing: 0.05em; }}
        .svg-box {{ fill: var(--plate); stroke: var(--rule-strong); stroke-width: 1.25; }}
        .svg-box-teal {{ fill: var(--plate); stroke: var(--accent); stroke-width: 1.35; }}
        .svg-box-rust {{ fill: var(--plate); stroke: var(--warn); stroke-width: 1.35; }}
        .svg-h {{ fill: var(--ink); font-size: 13px; font-weight: 700; }}
        .svg-sub {{ fill: var(--ink-3); font-size: 11.5px; }}
        .svg-edge {{ fill: var(--ink-3); font-size: 11px; font-weight: 600; }}
        .svg-stroke-teal {{ stroke: var(--accent); stroke-width: 1.8; }}
        .svg-stroke-ink {{ stroke: var(--ink-3); stroke-width: 1.6; }}
        .svg-stroke-rust {{ stroke: var(--warn); stroke-width: 1.8; }}
        .svg-dash {{ stroke-dasharray: 5,4; }}
        .svg-arrow-teal {{ fill: var(--accent); }}
        .svg-arrow-ink {{ fill: var(--ink-3); }}
        .svg-arrow-rust {{ fill: var(--warn); }}
        .svg-lifeline {{ stroke: var(--rule-strong); stroke-width: 1.2; stroke-dasharray: 4,4; }}
        .svg-band {{ fill: var(--surface); fill-opacity: 0.45; stroke: var(--rule-strong); stroke-width: 1.1; stroke-dasharray: 5,4; }}
        .svg-band-label {{ fill: var(--accent); font-size: 10.5px; font-weight: 700; letter-spacing: 0.04em; }}
        .svg-msg {{ fill: var(--ink); font-size: 11.5px; font-weight: 500; }}

        .plate-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(390px, 1fr));
            gap: 18px;
            margin: 18px 0 22px;
        }}
        figure.img-plate {{
            background: var(--plate);
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            padding: 12px;
            box-shadow: var(--shadow-plate);
        }}
        .report-img {{
            width: 100%;
            height: auto;
            display: block;
            border-radius: 4px;
            border: 1px solid var(--rule);
            background: #ffffff;
            cursor: zoom-in;
            transition: border-color 0.15s ease;
        }}
        .report-img:hover {{ border-color: var(--accent); }}
        figcaption {{
            margin-top: 10px;
            font-size: 12.5px;
            line-height: 1.48;
            color: var(--ink-3);
        }}
        figcaption strong {{ color: var(--ink-2); }}

        /* Side-by-Side Comparison Strips (1px Rules Only, No Heavy Borders) */
        .compare-strip {{
            border: 1px solid var(--rule);
            border-radius: var(--radius);
            background: var(--plate);
            margin: 18px 0;
            overflow: hidden;
            box-shadow: var(--shadow-plate);
        }}
        .compare-head {{
            padding: 10px 16px;
            background: var(--surface);
            border-bottom: 1px solid var(--rule);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .compare-title {{ font-weight: 700; font-size: 13.5px; color: var(--ink); }}
        .compare-tag {{
            font-family: var(--font-mono);
            font-size: 11px;
            color: var(--ink-3);
        }}
        .compare-cols {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        }}
        .compare-col {{
            padding: 13px 16px;
            border-right: 1px solid var(--rule);
            font-size: 13.5px;
            color: var(--ink-2);
        }}
        .compare-col:last-child {{ border-right: none; }}
        .compare-col.ok-tint {{ background: var(--ok-tint); }}
        .compare-col.bad-tint {{ background: var(--danger-tint); }}
        .compare-col.warn-tint {{ background: var(--warn-tint); }}
        .compare-k {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 5px;
        }}
        .compare-k.ok {{ color: var(--ok); }}
        .compare-k.bad {{ color: var(--danger); }}
        .compare-k.warn {{ color: var(--warn); }}

        /* Layered Disclosures & Defense Q&A (Hairline Accordions) */
        .qa-stack {{
            border-top: 1px solid var(--rule);
            margin-top: 18px;
        }}
        details.qa-row {{
            border-bottom: 1px solid var(--rule);
        }}
        details.qa-row summary {{
            padding: 13px 4px;
            font-weight: 600;
            font-size: 14.5px;
            color: var(--ink);
            cursor: pointer;
            list-style: none;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
        }}
        details.qa-row summary::-webkit-details-marker {{ display: none; }}
        .qa-chevron {{ flex-shrink: 0; color: var(--ink-3); transition: transform 0.2s ease; }}
        details.qa-row[open] .qa-chevron {{ transform: rotate(180deg); color: var(--accent); }}
        .qa-body {{
            padding: 4px 4px 18px;
            font-size: 14px;
            color: var(--ink-2);
        }}
        .qa-body p {{ max-width: 68ch; margin-bottom: 10px; }}
        .qa-body ul {{ max-width: 68ch; padding-left: 20px; margin-top: 6px; }}
        .qa-body li {{ margin-bottom: 6px; }}

        /* Lightbox Modal */
        .modal {{
            display: none;
            position: fixed;
            inset: 0;
            z-index: 1000;
            background: rgba(17, 20, 23, 0.90);
            justify-content: center;
            align-items: center;
            flex-direction: column;
            padding: 24px;
        }}
        .modal-content {{
            max-width: 92vw;
            max-height: 85vh;
            border-radius: 4px;
            background: #ffffff;
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
        }}
        .modal-caption {{
            color: #e8ecef;
            margin-top: 12px;
            font-size: 13.5px;
            max-width: 72ch;
            text-align: center;
        }}
        .modal-close {{
            position: absolute;
            top: 18px;
            right: 24px;
            background: #1e242b;
            border: 1px solid #434f5c;
            color: #e8ecef;
            width: 36px;
            height: 36px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
        }}
        .modal-close:hover {{ border-color: #2dd4bf; color: #2dd4bf; }}

        footer.doc-footer {{
            margin-top: 52px;
            padding-top: 16px;
            border-top: 1px solid var(--rule);
            font-size: 12.5px;
            color: var(--ink-3);
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
        }}

        @media (max-width: 980px) {{
            .page-shell {{ grid-template-columns: 1fr; padding: 24px 18px 64px; gap: 0; }}
            aside.toc-rail {{ display: none; }}
            nav.mobile-toc {{ display: block; }}
            .hook-grid, .diptych, .plate-grid {{ grid-template-columns: 1fr; }}
            .ledger-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .ledger-cell:nth-child(2n) {{ border-right: none; }}
            .ledger-cell {{ border-bottom: 1px solid var(--rule); padding-left: 12px; }}
            .compare-col {{ border-right: none; border-bottom: 1px solid var(--rule); }}
            .compare-col:last-child {{ border-bottom: none; }}
        }}

        @media (max-width: 600px) {{
            .ledger-grid {{ grid-template-columns: 1fr; }}
            .ledger-cell {{ border-right: none; padding-left: 0; }}
            .ledger-cell:last-child {{ border-bottom: none; }}
        }}

        @media print {{
            header.masthead, aside.toc-rail, nav.mobile-toc {{ display: none !important; }}
            .page-shell {{ display: block; padding: 0; max-width: 100%; }}
            article.doc-column {{ max-width: 100%; }}
            body {{ background: #ffffff !important; color: #000000 !important; font-size: 10.5pt; }}
            .page-spread + .page-spread {{
                break-before: page;
                page-break-before: always;
                margin-top: 0;
                padding-top: 0;
                border-top: none;
            }}
            figure.plate, figure.img-plate, .table-wrap, .compare-strip, details.qa-row {{
                box-shadow: none; border-color: #bbb; break-inside: avoid;
            }}
        }}
    </style>
</head>
<body>

    <header class="masthead">
        <div class="masthead-inner">
            <div class="masthead-id">
                <span class="masthead-name">Robo-helper-in-Hospital</span>
                <span class="masthead-doc">Phiên bản v2 · Tiếng Việt · antigravity (d2007cc)</span>
            </div>
            <div class="masthead-actions">
                <button class="action-btn" type="button" onclick="window.print()">
                    {ICON_PRINT} <span>In / PDF</span>
                </button>
                <button class="action-btn" type="button" onclick="toggleTheme()" id="theme-btn">
                    <span id="theme-icon">{ICON_MOON}</span> <span id="theme-label">Dark</span>
                </button>
            </div>
        </div>
    </header>

    <div class="page-shell">
        <aside class="toc-rail" aria-label="Điều hướng tài liệu">
            <div class="rail-label">Các trang (1–7)</div>
            <ul class="toc-list">
                <li><a href="#page-1" class="toc-link active"><span class="toc-num">01</span> <span>Tổng quan &amp; Demo</span></a></li>
                <li><a href="#page-2" class="toc-link"><span class="toc-num">02</span> <span>Modules &amp; Kiến trúc</span></a></li>
                <li><a href="#page-3" class="toc-link"><span class="toc-num">03</span> <span>RL Navigation V3</span></a></li>
                <li><a href="#page-4" class="toc-link"><span class="toc-num">04</span> <span>Vision &amp; Patient Re-ID</span></a></li>
                <li><a href="#page-5" class="toc-link"><span class="toc-num">05</span> <span>Audio Pipeline</span></a></li>
                <li><a href="#page-6" class="toc-link"><span class="toc-num">06</span> <span>3D Digital Twins &amp; Sim</span></a></li>
                <li><a href="#page-7" class="toc-link"><span class="toc-num">07</span> <span>Feature Improvements</span></a></li>
            </ul>

            <div class="rail-label">Hồ sơ chi tiết</div>
            <ul class="companion-list">
                <li><span class="companion-num">00</span> <span>End-to-End Flow</span></li>
                <li><span class="companion-num">01</span> <span>Vision &amp; Re-ID</span></li>
                <li><span class="companion-num">02</span> <span>RL Engage V3</span></li>
                <li><span class="companion-num">03</span> <span>PhoASR &amp; PhoBERT</span></li>
                <li><span class="companion-num">04</span> <span>VieNeu TTS &amp; HRI</span></li>
                <li><span class="companion-num">05</span> <span>3D Twins &amp; Godot</span></li>
            </ul>
        </aside>

        <article class="doc-column">
            <nav class="mobile-toc" aria-label="Điều hướng nhanh">
                <strong>Trang:</strong>
                <a href="#page-1">01 Tổng quan</a> ·
                <a href="#page-2">02 Modules</a> ·
                <a href="#page-3">03 RL</a> ·
                <a href="#page-4">04 Vision</a> ·
                <a href="#page-5">05 Audio</a> ·
                <a href="#page-6">06 3D Twins</a> ·
                <a href="#page-7">07 Cải tiến</a>
            </nav>

            <!-- ========================================================= -->
            <!-- TRANG 1: TỔNG QUAN & DEMO THỰC TẾ                         -->
            <!-- ========================================================= -->
            <section id="page-1" class="page-spread">
                <h1>Robo-helper-in-Hospital</h1>
                <div class="doc-meta-strip">
                    <span><strong>Trang 1 / 7</strong></span>
                    <span><strong>Simulator:</strong> Godot 4.7.2 Forward+</span>
                    <span><strong>Pytest:</strong> 425 / 426 Pass</span>
                    <span><strong>Branch:</strong> antigravity (d2007cc)</span>
                </div>

                <div class="hook-grid">
                    <div class="hook-col">
                        <div class="hook-label">Robot làm được gì?</div>
                        <p>
                            Tự động tìm người cần hỗ trợ trong sảnh bệnh viện đông đúc mà không cần LiDAR, nghe hiểu câu hỏi tiếng Việt giữa tiếng ồn hành lang, lưu tạm đặc trưng nhận diện trong RAM, rồi dẫn đường liên tầng qua thang máy đồng thời bám sát đúng người được dẫn bằng camera sau.
                        </p>
                    </div>
                    <div class="hook-col">
                        <div class="hook-label">Tại sao thiết kế này quan trọng?</div>
                        <p>
                            Quầy tiếp đón thường quá tải và bệnh viện nhiều tầng rất dễ khiến người lớn tuổi lạc đường. Kết hợp RL thuần thị giác với tập 83 câu thoại đóng (zero LLM hallucination) và cơ chế xóa sạch template sinh trắc trong RAM giúp đảm bảo an toàn y tế và tuân thủ Nghị định 13/2023/NĐ-CP.
                        </p>
                    </div>
                </div>

                <div class="diptych">
                    <figure class="img-plate">
                        <img src="{b64_map['demo_lobby_listen']}" alt="Demo Godot Sảnh chờ LISTEN" class="report-img" onclick="openModal(this.src, 'Phase 1 — Lobby Engagement (LISTEN): RL Navigation (SEARCH_PATIENT, d_goal=1.85 m) + YOLO26n 17 lớp + YuNet 92% face enroll + thanh 5-sector depth.')">
                        <figcaption>
                            <strong>Phase 1 — Tiếp cận tại sảnh (<code>LISTEN</code>).</strong>
                            RL lái robot tiến tới bệnh nhân (<code>d_goal = 1.85 m</code>), né vật cản bằng <code>YOLO26n</code> cùng 5-sector depth, và xác nhận mặt qua <code>YuNet</code> (<code>92%</code>) trước khi bắt đầu hội thoại.
                        </figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['demo_corridor_escort']}" alt="Demo Godot Hành lang ESCORT" class="report-img" onclick="openModal(this.src, 'Phase 2 — Corridor Escort (ESCORT: thang_may): Camera trước quét hành lang, còn Camera sau 10 Hz bám đúng bệnh nhân đang dẫn (khung xanh) và tách biệt người qua đường + bác sĩ.')">
                        <figcaption>
                            <strong>Phase 2 — Dẫn đường hành lang (<code>ESCORT: thang_may</code>).</strong>
                            Camera trước dò đường đi thông thoáng, còn camera sau <code>10 Hz</code> liên tục khóa đúng bệnh nhân đang dẫn (khung xanh) và tách biệt <code>bệnh nhân khác</code> lẫn <code>bác sĩ</code>.
                        </figcaption>
                    </figure>
                </div>

                <div class="ledger-grid" aria-label="Headline Metrics">
                    <div class="ledger-cell">
                        <div class="ledger-k">RL Control (Godot R12)</div>
                        <div class="ledger-v teal">+25.9 Score</div>
                        <div class="ledger-note">Từ +0.4 (Python 2D) · 2.83 ca/shift · +51.83 T0 backward transfer</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">Vision &amp; Escort Re-ID</div>
                        <div class="ledger-v teal">99–100%</div>
                        <div class="ledger-note">YOLO26n 92.63% mAP@50 (5.38 ms) · Lạc/Hà 100% OSNet S-&gt;R</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">Voice Pipeline E2E</div>
                        <div class="ledger-v">562.8 ms</div>
                        <div class="ledger-note">99.62% policy acc (sạch) · 11.05% WER @ 10 dB · 1–3 ms TTS cache</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">3D Digital Twins</div>
                        <div class="ledger-v teal">8 Twins + Lâm</div>
                        <div class="ledger-note">8 twin đã wire trong room.tscn + 0 tệp sinh trắc lưu đĩa</div>
                    </div>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 2: DANH MỤC MODULE & RUNTIME ARCHITECTURE           -->
            <!-- ========================================================= -->
            <section id="page-2" class="page-spread">
                <h2><span class="page-tag">Trang 02</span> Danh mục Module &amp; Runtime Architecture</h2>
                <p class="prose">
                    Hệ thống gồm bốn module độc lập chạy qua các WebSocket server cục bộ (<code>127.0.0.1</code>) đồng bộ lockstep với Godot 4.7.2 Forward+. Cách tách process giúp cô lập PyTorch GPU khỏi ONNX TTS (không cần PyTorch) và giữ tần số cập nhật riêng cho từng module.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Thứ tự / Module</th>
                                <th>Vai trò trong Runtime Loop</th>
                                <th>Model &amp; Thuật toán chính</th>
                                <th>Port &amp; Tần số</th>
                                <th>Kết quả nổi bật</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>1. <a href="#page-3">RL Navigation V3</a></strong><br><span class="num">Trang 03</span></td>
                                <td>Di chuyển không LiDAR, chỉnh góc đầu, nhường cửa &amp; quay lại hỏi khi bệnh nhân tụt lại</td>
                                <td>PPO <code>59-D -&gt; 4-D</code> MLP, <code>local_memory.py</code>, 5-sector depth trước</td>
                                <td class="num"><code>:8768</code> (5 Hz)<br><code>:8770</code> train · <code>:7860</code> UI</td>
                                <td><span class="m-ok">+25.9</span> R12 Godot score · <code>30-shot</code> T4 recovery &amp; <span class="m-teal">+51.83</span> T0 transfer</td>
                            </tr>
                            <tr>
                                <td><strong>2. <a href="#page-4">Vision &amp; Patient Re-ID</a></strong><br><span class="num">Trang 04</span></td>
                                <td>Detect 17 object bệnh viện, gate khuôn mặt lúc bắt đầu hỏi &amp; Re-ID 2 camera khi dẫn</td>
                                <td><code>YOLO26n</code> v6 Golden, <code>YuNet</code> gate, <code>OSNet x0.25</code> (<code>SFace</code> eval-only)</td>
                                <td class="num"><code>:8765</code> (<code>:8781+</code> train)<br>5–30 Hz trước / 10 Hz sau</td>
                                <td><span class="m-ok">92.63%</span> mAP@50 (<code>5.38 ms</code>) · <span class="m-ok">99%</span> escort · <code>100%</code> OSNet (<code>ha_v2</code>, <code>lac</code>)</td>
                            </tr>
                            <tr>
                                <td><strong>3. <a href="#page-5">Audio Pipeline</a></strong><br><span class="num">Trang 05</span></td>
                                <td>Nhận dạng giọng nói chịu nhiễu, hiểu 20 intents &amp; phát giọng nói tiếng Việt qua cache</td>
                                <td><code>PhoASR</code> LoRA v2, <code>PhoBERT v2</code> + rule, <code>VieNeu-TTS v3</code> ONNX</td>
                                <td class="num"><code>:8766</code> STT+NLU<br><code>:8767</code> TTS (ONNX)</td>
                                <td><span class="m-ok">1.87%</span> clean / <span class="m-teal">11.05%</span> 10 dB WER · <code>99.62%</code> E2E · <code>1–3 ms</code> cache hit</td>
                            </tr>
                            <tr>
                                <td><strong>4. <a href="#page-6">3D Digital Twins &amp; Sim</a></strong><br><span class="num">Trang 06</span></td>
                                <td>Tái tạo người thật từ video 360°, đồng hồ <code>SimClock</code> lockstep &amp; map 3 tầng OOD</td>
                                <td>Object Capture, <code>4.5 mm SDF &#8745; VH</code>, rig <code>20–52 bones</code>, <code>SimClock</code></td>
                                <td class="num">Godot 4.7.2 Forward+<br>30 FPS Lockstep</td>
                                <td><span class="m-ok">8 twins</span> trong <code>room.tscn</code> (+ <code>lam v8</code>) · OOD <code>room_test.tscn</code></td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <figure class="plate">
                    <div class="svg-scroll">{SVG_RUNTIME_ARCH}</div>
                    <figcaption><strong>Diagram 1 — Localhost Runtime Architecture (<code>127.0.0.1</code>).</strong> Godot 4.7.2 điều phối scene 3D, camera kép và bộ nhớ RAM <code>PatientIdentity</code>; các server Python xử lý inference qua WebSocket.</figcaption>
                </figure>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Chi tiết bổ sung: End-to-End Sequence (13 bước từ tiếp cận tới xóa RAM) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Mô tả tuần tự từ lúc RL tìm bệnh nhân, gate YuNet + OSNet lưu template tạm, xử lý STT/NLU/TTS, nhường lối đông người (<code>excuse_me</code>), quay lại gọi khi tụt phía sau cho đến lúc kết thúc và gọi <code>PatientIdentity.reset()</code>.</p>
                            <figure class="plate">
                                <div class="svg-scroll">{SVG_SEQUENCE}</div>
                                <figcaption><strong>Diagram 2 — Single-Patient Escort Sequence.</strong> Khóa danh tính tạm thời khi bắt đầu hội thoại và xóa sạch RAM ngay khi bàn giao xong.</figcaption>
                            </figure>
                        </div>
                    </details>

                    <details class="qa-row">
                        <summary>Chi tiết bổ sung: 3 Tracks Offline Data, Training &amp; Sim-to-Real Validation {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Tổng hợp 3 nhánh xử lý dữ liệu và huấn luyện ngoại tuyến: CVAT + 3D Twin Carving (Track 1), Medallion Gold Speech + LoRA v2 (Track 2), và Two-Stage 2D-&gt;3D PPO + EXP-01 (Track 3).</p>
                            <figure class="plate">
                                <div class="svg-scroll">{SVG_OFFLINE_PIPELINE}</div>
                                <figcaption><strong>Diagram 3 — Offline Data &amp; Training Pipeline.</strong></figcaption>
                            </figure>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 3: MODULE 1 — RL NAVIGATION & ENGAGEMENT            -->
            <!-- ========================================================= -->
            <section id="page-3" class="page-spread">
                <h2><span class="page-tag">Trang 03</span> Module 1 · RL Navigation &amp; Engagement (Engage V3)</h2>
                <p class="prose">
                    Chạy ở tần số <code>5 Hz</code> qua <code>127.0.0.1:8768</code> (<code>rl_policy_server.py</code>), policy điều hướng bỏ hoàn toàn LiDAR <code>200°</code> để dùng <strong>observation 59-D</strong> ghép từ 5 vùng depth camera trước (<code>86.4°</code> HFOV, tầm xa <code>4.0 m</code>), box <code>YOLO26n</code> / <code>YuNet</code> / <code>OSNet</code> và bộ nhớ ngắn hạn <code>local_memory.py</code> (nhớ vật cản <code>8.0 s</code> + tether bám người). Mạng PPO 2 lớp <code>128-&gt;128</code> Tanh xuất 4 action liên tục <code>[v, omega, head_pitch, ask]</code>.
                </p>

                <h3>Các nhiệm vụ &amp; pha vận hành của Robot (Designated Tasks &amp; Phases)</h3>
                <p class="prose">
                    Tín hiệu <code>TaskPhase</code> (<code>obs[9..12]</code>) kết hợp cùng bộ điều phối Dialogue/NLU quy định <strong>5 nhiệm vụ cốt lõi</strong> mà robot đảm nhiệm xuyên suốt một ca trực đa tầng liên tục:
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Nhiệm vụ / Job</th>
                                <th>TaskPhase &amp; Trigger</th>
                                <th>Hành vi RL &amp; HRI cụ thể</th>
                                <th>Điều kiện hoàn tất / Chuyển pha</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>1. Tìm &amp; Tiếp cận bệnh nhân</strong></td>
                                <td><code>SEARCH_PATIENT -&gt; APPROACH_PATIENT</code><br><span class="num">VAD/DOA · YOLO26n · YuNet gate</span></td>
                                <td>Tuần tra sảnh và hành lang, bỏ qua bác sĩ/y tá cùng người vừa phục vụ (<code>SERVED_FORGET_S = 30 s</code>); xoay theo hướng tiếng nói (<code>remembered_voice_dir</code>), chỉnh <code>head_pitch</code> (<code>-15°..+30°</code>) và né vật cản tới <code>&lt;= 1.85 m</code>.</td>
                                <td><code>ask &gt; 0.5</code> mở lời chào hoặc bệnh nhân lên tiếng -&gt; dừng xe chuyển sang <code>LISTEN</code> (hoặc <code>ARRIVED</code>).</td>
                            </tr>
                            <tr>
                                <td><strong>2. Hội thoại &amp; Giải đáp tại chỗ</strong></td>
                                <td><code>LISTEN -&gt; THINK -&gt; RESPOND</code><br><span class="num">action=&quot;answer&quot; / &quot;clarify&quot;</span></td>
                                <td>Giữ vận tốc <code>v = 0, omega = 0</code>; trả lời thủ tục/thông tin bệnh viện bằng tập 83 template đóng (zero hallucination) hoặc hỏi lại tối đa <code>2</code> lần (<code>MAX_CLARIFY = 2</code>) khi môi trường ồn.</td>
                                <td>Hoàn tất <code>answer</code> -&gt; xóa trạng thái lượt cũ và tiếp tục tìm người khác; nếu quá <code>MAX_CLARIFY</code> -&gt; tự chuyển sang gọi nhân viên.</td>
                            </tr>
                            <tr>
                                <td><strong>3. Dẫn đường đa tầng (Escort)</strong></td>
                                <td><code>GUIDE_ESCORT</code><br><span class="num">action=&quot;guide&quot;</span></td>
                                <td>Dẫn bệnh nhân cùng tầng hoặc đi <strong>thang máy</strong> sang Tầng 2/3 (<code>0.52 m/s</code>), bám dây <code>tether &lt;= 2.5 m</code> qua camera sau <code>10 Hz</code> + <code>OSNet Re-ID</code>; tự nói <code>&quot;excuse_me&quot;</code> khi đông người và tự quay lại hỏi (<code>PatientTrack</code> + <code>ask_continue</code>) khi bệnh nhân tụt lại hoặc xin nghỉ.</td>
                                <td>Tới phòng đích -&gt; chỉ tay &amp; phát thông báo (<code>arrive</code>), gọi <code>PatientIdentity.reset()</code> xóa sạch RAM rồi tự về sảnh Tầng 1.</td>
                            </tr>
                            <tr>
                                <td><strong>4. Gọi nhân viên y tế</strong></td>
                                <td><code>CALL_STAFF</code><br><span class="num">action=&quot;call_staff&quot;</span></td>
                                <td>Kích hoạt khi yêu cầu vượt phạm vi hỗ trợ hoặc không nghe rõ sau <code>MAX_CLARIFY</code>: robot tự định tuyến tới bác sĩ/y tá gần nhất (<code>find_nearest_staff_position</code>) mà không kéo bệnh nhân đi cùng.</td>
                                <td>Tiếp cận nhân viên y tế -&gt; phát loa <code>call_staff_alert</code> báo rõ khu vực gần nhất &amp; số tầng nơi bệnh nhân đang chờ -&gt; về pha tìm người mới.</td>
                            </tr>
                            <tr>
                                <td><strong>5. Cảnh báo khẩn cấp</strong></td>
                                <td><code>CALL_STAFF</code><br><span class="num">action=&quot;emergency&quot; (emergency_rule)</span></td>
                                <td>Bật cảnh báo đỏ trên HUD, điều hướng nhanh tới nhân viên y tế gần nhất đồng thời tự động phát loa <code>emergency_alert</code> định kỳ <strong>mỗi <code>5.0 s</code></strong> (đã pre-cache TTS) dọc đường đi để thu hút bác sĩ gần đó.</td>
                                <td>Tới vị trí bác sĩ/y tá -&gt; lặp lại thông báo khu vực bệnh nhân đang chờ tại bàn giao, xóa trạng thái khẩn cấp và quay lại <code>SEARCH_PATIENT</code>.</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <h3>Kết quả Định lượng &amp; Khả năng Tổng quát hóa (EXP-01)</h3>
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Checkpoint / Bậc đánh giá</th>
                                <th>Môi trường</th>
                                <th>Score (Mean ± SD)</th>
                                <th>Helped / Shift</th>
                                <th>Stagnation</th>
                                <th>Collisions</th>
                                <th>Ask Wasted</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>PPO-Sim</strong> (<code>round11c_59d.pt</code>, Python-only)</td>
                                <td>Seen <code>T0</code> (R12 ref)</td>
                                <td class="num">+0.4</td>
                                <td class="num">1.50</td>
                                <td class="num">4.00</td>
                                <td class="num">3.50</td>
                                <td class="num">3.67</td>
                            </tr>
                            <tr>
                                <td><strong>PPO-Godot</strong> (<code>EngageV3_best.pt</code>, R12 u52)</td>
                                <td>Seen <code>T0</code> (R12 eval)</td>
                                <td class="num m-ok">+25.9</td>
                                <td class="num m-ok">2.83</td>
                                <td class="num m-ok">1.00</td>
                                <td class="num m-ok">1.33</td>
                                <td class="num">2.00</td>
                            </tr>
                            <tr>
                                <td><strong>EXP-01 Zero-Shot: PPO-Sim vs PPO-Godot</strong></td>
                                <td>Unseen OOD <code>T4</code></td>
                                <td class="num">+0.64 vs <span class="m-bad">-5.00</span></td>
                                <td class="num">1.50 vs 1.00</td>
                                <td class="num">4.17 vs 5.83</td>
                                <td class="num">4.83 vs 3.33</td>
                                <td class="num">1.67 vs 1.17</td>
                            </tr>
                            <tr>
                                <td><strong>EXP-01 Few-Shot: 5-shot / 15-shot trên T4</strong></td>
                                <td>Unseen OOD <code>T4</code></td>
                                <td class="num">+1.81 / +0.28</td>
                                <td class="num">1.33 / <span class="m-teal">1.67</span></td>
                                <td class="num">4.67 / 3.17</td>
                                <td class="num">4.17 / 5.33</td>
                                <td class="num">0.17 / 3.83</td>
                            </tr>
                            <tr>
                                <td><strong>EXP-01 Few-Shot: 30-shot (65.5k steps)</strong></td>
                                <td>Unseen OOD <code>T4</code></td>
                                <td class="num m-teal">+4.62 ± 16.04</td>
                                <td class="num">1.50 ± 1.05</td>
                                <td class="num m-ok">3.33 ± 2.94</td>
                                <td class="num">3.83 ± 2.93</td>
                                <td class="num">1.50 ± 3.67</td>
                            </tr>
                            <tr>
                                <td><strong>T0 Forgetting Audit (Sau 30-shot trên T4)</strong></td>
                                <td>Seen <code>T0</code> (<code>--seed 100</code>)</td>
                                <td class="num m-ok">+14.17 ± 17.99</td>
                                <td class="num m-ok">2.33 ± 1.37</td>
                                <td class="num m-ok">2.17 ± 3.54</td>
                                <td class="num">2.83 ± 2.32</td>
                                <td class="num m-ok">3.00 (từ 27.67)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['exp01_zeroshot']}" alt="EXP-01 Zero-Shot T0 vs T4" class="report-img" onclick="openModal(this.src, 'RL Figure 1: EXP-01 Zero-Shot Generalization (PPO-Sim giữ 75% throughput so với 43% của PPO-Godot trên unseen T4)')">
                        <figcaption><strong>Zero-Shot Retention (EXP-01).</strong> Fine-tune chỉ trên một map <code>T0</code> khiến <code>PPO-Godot</code> rớt <code>-57.1%</code> số ca dẫn xong khi gặp <code>room_test.tscn</code> (<code>43%</code> so với <code>75%</code> của <code>PPO-Sim</code>).</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['exp01_fewshot']}" alt="EXP-01 Few-Shot Adaptation trên T4" class="report-img" onclick="openModal(this.src, 'RL Figure 2: Few-Shot Adaptation trên unseen T4 (0 -> 5 -> 15 -> 30-shot)')">
                        <figcaption><strong>Few-Shot Adaptation Curve trên <code>T4</code>.</strong> Sau <code>30 shifts</code> (<code>65.5k</code> steps), score trên <code>T4</code> tăng từ <code>-5.00</code> lên <code>+4.62</code> và số lần kẹt giảm gần một nửa (<code>5.83 -&gt; 3.33</code>).</figcaption>
                    </figure>
                </div>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — Single-Layout Overfit vs. Multi-Layout Recovery</span>
                        <span class="compare-tag">EXP-01 · --seed 100 · 6 x 480 s</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col bad-tint">
                            <div class="compare-k bad">Overfit một layout &amp; Ask-Spam Loop</div>
                            <div>Fine-tune trên duy nhất một tòa nhà tĩnh (<code>room.tscn</code>) tạo thói quen rẽ cứng nhắc ở ngã ba mới (<code>-5.00</code>) và lỗi hỏi lặp thừa (<code>27.67</code> lần/ep) trong <code>3/6</code> lượt <code>T0</code> với seed 100.</div>
                        </div>
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Positive Backward Transfer (+51.83)</div>
                            <div>Few-shot <code>30-shot</code> trên <code>T4</code> không chỉ vượt <code>PPO-Sim</code> trên môi trường mới (<code>+4.62</code> vs <code>+0.64</code>), mà còn dứt hẳn lỗi hỏi thừa khi test lại trên <code>T0</code> (<code>27.67 -&gt; 3.00</code>, tăng <strong>+51.83 điểm</strong>).</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Biểu đồ bổ trợ: Catastrophic Forgetting Audit trên T0 (+51.83 Positive Backward Transfer) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Thay vì quên kỹ năng trên bệnh viện cũ sau khi adapt sang <code>room_test.tscn</code>, việc học thêm hành lang chữ L giúp ổn định hóa hành vi hỏi và giảm hẳn lỗi kẹt trên <code>T0</code>.</p>
                            <figure class="img-plate" style="max-width:660px;">
                                <img src="{b64_map['exp01_forgetting']}" alt="EXP-01 T0 Forgetting Audit" class="report-img" onclick="openModal(this.src, 'Catastrophic Forgetting Audit trên T0 (+51.83 positive backward transfer)')">
                                <figcaption><strong>T0 Backward Transfer Audit.</strong> Số lần hỏi thừa (<code>ask_wasted</code>) giảm từ <code>27.67</code> xuống còn <code>3.00/ep</code>.</figcaption>
                            </figure>
                        </div>
                    </details>

                    <details class="qa-row">
                        <summary>Hỏi–Đáp Hội đồng: Vì sao bỏ LiDAR? Làm sao đảm bảo RL không cheat bằng ground truth của Godot? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Sát phần cứng thực tế:</strong> 5-sector depth góc mở <code>86.4°</code> (<code>4.0 m</code>) phản ánh đúng camera RGB-D thay vì LiDAR công nghiệp 360° đắt tiền; vùng khuất phía sau được bù bằng <code>ObstacleMemory</code> giữ <code>8 s</code>.</li>
                                <li><strong>Cách ly Ground Truth:</strong> Đã verify tự động qua <code>tests/test_disconnection_pure_vision.py</code>: dict <code>gt</code> từ Godot chỉ dùng phía server tính reward (<code>godot_reward.py</code>), còn <code>rl_policy_server.py</code> chỉ nhận YOLO/YuNet/OSNet, 5-sector depth và odometry.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 4: MODULE 2 — VISION & PATIENT RE-ID                -->
            <!-- ========================================================= -->
            <section id="page-4" class="page-spread">
                <h2><span class="page-tag">Trang 04</span> Module 2 · Vision &amp; Patient Re-ID (YOLO26n + OSNet)</h2>
                <p class="prose">
                    Nhận stream RGB từ cả camera trước (<code>5–30 Hz</code>) và camera sau (<code>10 Hz</code>) qua <code>127.0.0.1:8765</code> (<code>yolo_server.py</code>), hệ thống kết hợp <strong><code>YOLO26n</code> 17-class detector</strong> với pipeline Re-ID hai tầng: <strong><code>YuNet</code></strong> làm enroll gate khi bệnh nhân bắt đầu nói, và <strong><code>OSNet x0.25</code></strong> trích embedding cơ thể <code>512-D</code> giữ hoàn toàn trong RAM Godot (<code>MAX_TEMPLATES = 8</code>) rồi xóa bằng <code>PatientIdentity.reset()</code>.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Model / Benchmark Subject</th>
                                <th>Dataset / Protocol</th>
                                <th>Sim Performance</th>
                                <th>Real / Escort Performance</th>
                                <th>Vai trò &amp; Ghi chú</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong><code>YOLO26n</code> v6 Golden</strong> (<code>5.45 MB</code>, 17 classes)</td>
                                <td><code>884</code> golden test frames (<code>3,082</code> CVAT boxes)</td>
                                <td class="num m-ok">92.63% mAP@50<br>(95.1% P / 87.6% R)</td>
                                <td class="num"><span class="m-bad">3.3%</span> (<code>ha_3a</code>) · <span class="m-bad">21.7%</span> (<code>nhat_3a</code>) · <span class="m-warn">53.3%</span> (<code>lac_3a</code>)</td>
                                <td>Detector chính (<code>5.38 ms</code> RTX 3050; có <code>YOLOv8n</code> fallback)</td>
                            </tr>
                            <tr>
                                <td><strong><code>YOLO26n</code> COCO Pretrained</strong> (đối chứng)</td>
                                <td>Outdoor real sets (<code>ha_3a</code>, <code>nhat_3a</code>, <code>lac_3a</code>, 1–5 m)</td>
                                <td class="num m-ok">100.0% recall</td>
                                <td class="num m-ok">100.0% (<code>ha</code>, <code>nhat</code>) · 96.7% (<code>lac</code>)</td>
                                <td>Xác nhận <code>YOLO26n FT</code> bị background overfit nội thất</td>
                            </tr>
                            <tr>
                                <td><strong><code>OSNet x0.25</code> Live &amp; Multi-Twin</strong> (<code>512-D</code>)</td>
                                <td>10 NPC (1,120f) + 5 escorts + <code>ha_v2</code>/<code>lac</code>/<code>vuong</code>/<code>nhat</code></td>
                                <td class="num m-ok">99% (2f escort)<br>100% (<code>vuong</code> vs 28% m06)</td>
                                <td class="num m-ok">100% S-&gt;R (<code>ha_v2</code>, <code>lac</code>)<br>100% R-&gt;S (<code>lac</code>) · 82.6% (<code>v48</code>)</td>
                                <td>Body Re-ID chính; cắt wrong lock từ <code>1–49% -&gt; 0–9%</code> (<code>0%</code> FAR)</td>
                            </tr>
                            <tr>
                                <td><strong><code>YuNet</code> (<code>2023mar</code>, <code>0.23 MB</code>)</strong></td>
                                <td>Nửa trên patient bbox (<code>score &gt;= 0.6</code>)</td>
                                <td class="num">~4 ms/frame (93–100%)</td>
                                <td class="num">100% (<code>manh</code>, <code>ha_v2</code> <code>&lt;=3 m</code>)</td>
                                <td>Face gate khi enroll lúc hội thoại</td>
                            </tr>
                            <tr>
                                <td><strong><code>SFace</code> (<code>128-D</code> cosine, <code>38.7 MB</code>)</strong></td>
                                <td>11-way Sim&lt;-&gt;Real gallery + back-view eval</td>
                                <td class="num m-bad">0–1% nhìn lưng<br>0.0% tại 4–5 m</td>
                                <td class="num m-ok">94.1% (<code>v48</code> 1–3 m) · 100% (<code>ha_v2</code> &lt;=3 m)</td>
                                <td><strong>Eval-only</strong> (tắt khi runtime; chỉ benchmark 3D twins)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_gap_curves']}" alt="Sim-to-Real Gap Curves ha_v2" class="report-img" onclick="openModal(this.src, 'Vision Figure 1: ha_v2 Sim-to-Real Gap Curves (1–5 m) — OSNet giữ 100%, SFace rớt ngoài 3 m')">
                        <figcaption><strong>Sim-to-Real Curves <code>ha_v2</code> (1–5 m).</strong> <code>OSNet x0.25</code> giữ <code>100.0% S-&gt;R</code> ở mọi cự ly; <code>SFace</code> chỉ hiệu quả ở mặt trước <code>&lt;=3 m</code>.</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_yolo_diag']}" alt="YOLO26n FT vs Pretrained Diagnosis" class="report-img" onclick="openModal(this.src, 'Vision Figure 2: YOLO26n Fine-Tuned (3.3% outdoor real) vs Pretrained (100%)')">
                        <figcaption><strong>Detector Domain-Overfit Diagnosis.</strong> Cùng backbone <code>YOLO26n</code> nhưng bản fine-tune tụt xuống <code>3.3% (2/60)</code> trên ảnh thật ngoài trời <code>ha_3a</code> trong khi COCO Pretrained giữ <code>100%</code>.</figcaption>
                    </figure>
                </div>

                <figure class="img-plate">
                    <img src="{b64_map['nhat_v2_real_vs_sim_2m']}" alt="nhat_v2 Real vs Sim 2m Multi-Angle Grid" class="report-img" onclick="openModal(this.src, 'Vision Figure 3: nhat_v2 Real vs. Sim 2m qua 6 góc quay (YOLO26n FT vs Pretrained, OSNet, SFace)')">
                    <figcaption><strong>Real vs. Sim Vision Grid (<code>nhat_v2</code> tại 2 m, 6 góc).</strong> Trên ảnh chụp đêm ngoài trời (hàng trên), <code>YOLO26n FT</code> miss <code>4/6</code> góc (<code>0°, ±90°, 180°</code>) trong khi COCO Pretrained bắt cả 4 góc (<code>0.82–0.90</code>); trong hành lang Godot (hàng dưới), <code>YOLO26n FT</code> (<code>0.26–0.84</code>), <code>OSNet</code> (<code>0.49–0.60</code>) và <code>SFace</code> (<code>0.60–0.63</code> ở <code>±45°</code>) đều hoạt động ổn định.</figcaption>
                </figure>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — OSNet Re-ID Transfer vs. Detector Background Overfit</span>
                        <span class="compare-tag">Xác nhận lặp lại trên ha_v2, nhat_v2 &amp; lac</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">OSNet x0.25 Transfer Cực Tốt</div>
                            <div><code>OSNet x0.25</code> đạt <code>99%</code> Rank-1 khi escort trong Godot và <code>100% Sim-&gt;Real</code> trên cả <code>ha_v2</code>, <code>vuong</code> lẫn <code>lac</code> (kể cả góc sau lưng <code>180°</code> và chiều <code>Real-&gt;Sim</code> của <code>lac</code> đạt <code>100%</code>, <code>0.0%</code> FAR).</div>
                        </div>
                        <div class="compare-col bad-tint">
                            <div class="compare-k bad">Bottleneck: YOLO26n FT Indoor Overfit</div>
                            <div>Cả 3 bộ test ngoài trời (<code>ha_3a 3.3%</code>, <code>nhat_3a 21.7%</code>, <code>lac_3a 53.3%</code> với <code>0%</code> góc 180°) đều phơi bày việc fine-tune thuần nền Godot làm model nhớ thuộc tường sảnh. Cần mixed COCO/CrowdHuman background replay ở dataset v7.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Hỏi–Đáp Hội đồng: Vì sao không bật SFace lúc runtime và làm sao tuân thủ Nghị định 13/2023/NĐ-CP? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Lý do loại SFace khỏi runtime:</strong> Khi dẫn đường, camera sau <code>10 Hz</code> chủ yếu thấy lưng bệnh nhân ở tầm <code>2–5 m</code>—tại đó face recall tụt xuống <code>0–1%</code> (<code>0.0%</code> từ <code>4–5 m</code>). Trong khi đó, <code>OSNet x0.25</code> giữ độ chính xác <code>94–100%</code> ở mọi góc quay. <code>SFace</code> chỉ giữ lại offline để đánh giá độ giống mặt của 3D twins.</li>
                                <li><strong>Zero Persistent Biometrics:</strong> <code>yolo_server.py</code> không ghi ảnh hoặc vector ra đĩa; <code>PatientIdentity</code> giữ tối đa 8 template trong RAM suốt ca escort và xóa sạch qua <code>reset()</code> ngay khi hoàn tất.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 5: MODULE 3 — AUDIO PIPELINE (ASR, NLU & TTS)       -->
            <!-- ========================================================= -->
            <section id="page-5" class="page-spread">
                <h2><span class="page-tag">Trang 05</span> Module 3 · Audio Pipeline (PhoASR, PhoBERT NLU &amp; VieNeu-TTS)</h2>
                <p class="prose">
                    Chạy qua hai WebSocket server—<code>stt_server.py</code> (<code>:8766</code>) và <code>tts_server.py</code> (<code>:8767</code>, ONNX độc lập trong <code>.venv-tts</code>)—Audio Pipeline kết hợp <strong><code>PhoASR-whisper-small</code> LoRA v2</strong> với bộ NLU lai <strong><code>emergency_rule</code> + <code>PhoBERT-base-v2</code> (20 intents)</strong> dùng <code>underthesea</code> word segmentation và <code>slots.py</code> map grounding, rồi phát âm thanh từ <strong>83 template đóng</strong> qua <strong><code>VieNeu-TTS v3 Turbo</code> ONNX</strong> kèm SHA-1 TTS cache.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Mức test (Gold Test <code>N=265</code>, 5 unseen speakers)</th>
                                <th>ASR WER (Base -&gt; LoRA v2)</th>
                                <th>PhoBERT v2 NLU Acc</th>
                                <th>E2E Policy Acc</th>
                                <th>Latency (FP16 RTX 4060)</th>
                                <th>TTS Cache</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>Ground Truth Text (<code>gt_clean</code>)</strong></td>
                                <td class="num">0.00%</td>
                                <td class="num m-ok">99.25% (F1 99.35%)</td>
                                <td class="num m-ok">100.00%</td>
                                <td class="num">30.5 ms (NLU only)</td>
                                <td class="num" rowspan="4"><strong>1–3 ms</strong> cache hit<br>(<code>74</code> pre-cached WAVs;<br>2.2% norm RT WER)</td>
                            </tr>
                            <tr>
                                <td><strong>Clean Close Mic (<code>clean_1m</code>)</strong></td>
                                <td class="num">8.81% -&gt; <span class="m-ok">1.87%</span></td>
                                <td class="num m-ok">98.87%</td>
                                <td class="num m-ok">99.62%</td>
                                <td class="num m-ok">562.8 ms (531.6 + 31.3)</td>
                            </tr>
                            <tr>
                                <td><strong>Moderate Crowd (<code>babble_20dB_1m</code>)</strong></td>
                                <td class="num">11.05% -&gt; <span class="m-ok">2.28%</span></td>
                                <td class="num m-ok">98.87%</td>
                                <td class="num m-ok">99.62%</td>
                                <td class="num m-ok">454.6 ms (RTF 0.1617)</td>
                            </tr>
                            <tr>
                                <td><strong>Heavy Babble (<code>babble_10dB_2m</code>, <code>+3.98 dB eff</code>)</strong></td>
                                <td class="num">40.78% -&gt; <span class="m-teal">11.05%</span></td>
                                <td class="num m-teal">93.21% (F1 93.24%)</td>
                                <td class="num m-teal">93.21%</td>
                                <td class="num">672.2 ms (663.1 + 9.1)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['wer_vs_snr']}" alt="STT WER vs SNR" class="report-img" onclick="openModal(this.src, 'Audio Figure 1: STT WER theo SNR và loại nhiễu bệnh viện')">
                        <figcaption><strong>Acoustic WER vs. SNR.</strong> Độ suy giảm ở Phase 1 dưới nhiễu babble là động lực cho quy trình augmentation nhiễu động + khoảng cách + pitch của LoRA v2 (kéo WER 10 dB từ <code>40.78% -&gt; 11.05%</code>).</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['nlu_f1_vs_snr']}" alt="NLU Macro-F1 vs SNR" class="report-img" onclick="openModal(this.src, 'Audio Figure 2: NLU Macro-F1 theo SNR (Rule Engine vs PhoBERT)')">
                        <figcaption><strong>NLU Macro-F1 vs. SNR.</strong> Kết hợp rule khẩn cấp với <code>PhoBERT v2</code> (<code>threshold=0.35</code>) giữ được <code>93.21%</code> intent accuracy giữa đám đông ồn.</figcaption>
                    </figure>
                </div>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — Closed Policy Safety vs. Pending Branch Sync</span>
                        <span class="compare-tag">policy.py (83 Responses) · feat/asr-v1-integration</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Zero-Hallucination Clinical Guardrails</div>
                            <div><code>emergency_rule</code> luôn override model khi phát hiện cấp cứu (<code>cap_cuu</code>), <code>slots.py</code> từ chối mọi số phòng không nằm trong <code>hospital_map.json</code>, và 83 template đóng đảm bảo TTS cache hit gần <code>100%</code> (<code>1–3 ms</code>).</div>
                        </div>
                        <div class="compare-col warn-tint">
                            <div class="compare-k warn">Trạng thái Sync trên antigravity</div>
                            <div>Weights LoRA v2 đã có sẵn local, nhưng <code>voice/config.py</code> trên <code>antigravity</code> hiện vẫn trỏ bản Full-FT cũ (wiring LoRA v2 FP16 nằm ở <code>feat/asr-v1-integration</code>); dữ liệu giọng trẻ em vẫn dựa chủ yếu vào pitch-shift augmentation.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Hỏi–Đáp Hội đồng: Vì sao dùng tập 83 response đóng thay vì gọi LLM sinh tự do? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Zero Medical Hallucination:</strong> LLM sinh tự do có rủi ro bịa phòng không tồn tại hoặc đưa tư vấn y khoa trái phép. Kiểm chứng slot qua <code>slots.py</code> trên 33 keys của <code>hospital_map.json</code> vừa an toàn tuyệt đối vừa cho phép pre-generate cache WAV (<code>1–3 ms</code>).</li>
                                <li><strong>Log Hygiene &amp; Fallback:</strong> <code>stt_server.py</code> và <code>tts_server.py</code> không ghi nguyên văn transcript bệnh nhân vào log <code>INFO</code>; nếu TTS vượt timeout <code>8 s</code>, Godot tự fallback sang subtitle mượt mà.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 6: MODULE 4 — 3D DIGITAL TWINS & GODOT 4.7.2        -->
            <!-- ========================================================= -->
            <section id="page-6" class="page-spread">
                <h2><span class="page-tag">Trang 06</span> Module 4 · 3D Digital Twins &amp; Godot 4.7.2 Simulator</h2>
                <p class="prose">
                    Nhân vật stock Rocketbox không giống ngoại hình và trang phục người Việt thật, nên nhóm dựng pipeline scan từ hai video <code>360°</code> bằng điện thoại: Object Capture photogrammetry, khớp đầu FaceScape TU, <strong><code>4.5 mm SDF &#8745; Visual Hull</code> carving</strong> (<code>reconstruct_gaps.py</code>) và gắn rig từ <code>20</code> xương FK cơ bản đến bản nâng cấp <strong><code>52</code> bones (30 finger + 2 toe)</strong> chạy trên <code>SimClock</code> lockstep trong cả <code>room.tscn</code> và unseen OOD <code>room_test.tscn</code>.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Twin ID / Scene</th>
                                <th>Subject &amp; Godot Node</th>
                                <th>Mesh &amp; Skeleton (Body / Head / Bones)</th>
                                <th>Geometry &amp; Rig Gates</th>
                                <th>Sim-to-Real / Scene Highlight</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong><code>patient_m02</code></strong></td>
                                <td>Huy · <code>Main/Human</code> (legacy)</td>
                                <td class="num">115,746v / 27,349v / 51b</td>
                                <td>Prototype digital twin đầu tiên</td>
                                <td><code>68%</code> OSNet Rank-1 (Phase 7)</td>
                            </tr>
                            <tr>
                                <td><strong><code>human_m06</code> (v48)</strong></td>
                                <td>Nhật Sgod · <code>Patient_07</code> (<code>#1031</code>)</td>
                                <td class="num">60,297v / 8,947v / 20b</td>
                                <td><code>neck_gap p95 7.156 mm</code> · <code>0.0%</code> skin bleed</td>
                                <td><code>OSNet</code> <span class="m-ok">82.6% S-&gt;R</span> · <code>SFace</code> <span class="m-ok">94.1%</span> (1–3 m)</td>
                            </tr>
                            <tr>
                                <td><strong><code>tien_v2</code></strong></td>
                                <td>Tiên · <code>Patient_06</code> (<code>#1030</code>)</td>
                                <td class="num">77,868v / 27,349v / 20b</td>
                                <td><code>neck_ratio [1.02, 1.16, 1.09]</code></td>
                                <td>Unified <code>@export twin_id</code> loader</td>
                            </tr>
                            <tr>
                                <td><strong><code>thuan</code> (v7)</strong></td>
                                <td>Thuận · <code>Patient_08</code> (<code>#1032</code>)</td>
                                <td class="num">55,723v / 27,813v / 20b</td>
                                <td><code>neck_gap p95</code> <span class="m-ok">0.402 mm</span> · glasses <code>12 mm</code></td>
                                <td><code>SFace</code> <span class="m-ok">100% S-&gt;R</span> / 92.3% R-&gt;S · <code>0</code> stray</td>
                            </tr>
                            <tr>
                                <td><strong><code>ha_v2</code></strong></td>
                                <td>Hà · <code>Patient_09</code> (<code>#1033</code>)</td>
                                <td class="num">59,036v / 27,349v / 20b</td>
                                <td>VH <span class="m-ok">1.70 px</span> · ICP <span class="m-ok">2.14 mm</span> · 0 thigh pull</td>
                                <td><code>OSNet</code> <span class="m-ok">100% S-&gt;R</span> · <code>450/450</code> video</td>
                            </tr>
                            <tr>
                                <td><strong><code>vuong</code></strong></td>
                                <td>Vương · <code>Patient_10</code> (<code>#1034</code>)</td>
                                <td class="num"><code>m06</code> body + 27,157v <code>ScanHead</code></td>
                                <td>3-bone skinned neck (<code>30°/45°</code> flex PASS)</td>
                                <td><code>OSNet</code> <span class="m-ok">100% Rank-1</span> (vs <code>28%</code> bare <code>m06</code>)</td>
                            </tr>
                            <tr>
                                <td><strong><code>nhat_v2</code></strong></td>
                                <td>Nhật v2 · <code>Patient_11</code> (<code>#1035</code>)</td>
                                <td class="num">218,194v / 27,349v / <strong>52b</strong></td>
                                <td><strong>30 finger + 2 toe</strong> · <code>0.0000 m</code> floor</td>
                                <td><code>OSNet</code> 60% S-&gt;R (<code>100%</code> @ 3m) · <code>SFace</code> <code>0.614</code> @ 2m</td>
                            </tr>
                            <tr>
                                <td><strong><code>lac</code></strong></td>
                                <td>Lạc · <code>Patient_12</code> (<code>#1036</code>)</td>
                                <td class="num">235,301v / 9,813v (4K) / <strong>52b</strong></td>
                                <td>Real sleeves + arms · <strong>30 finger + 2 toe</strong></td>
                                <td><code>OSNet</code> <span class="m-ok">100% S-&gt;R &amp; 100% R-&gt;S</span> (<code>0%</code> FAR)</td>
                            </tr>
                            <tr>
                                <td><strong><code>lam</code> (v8 showcase)</strong></td>
                                <td>Lâm · <code>lam/v8</code> artifacts</td>
                                <td class="num">Watertight flank &amp; hem + 4K head</td>
                                <td><code>450/450</code> frames (<code>lam_3d_godot.mp4</code>)</td>
                                <td>Vừa cập nhật <code>v8</code>; chờ scene &amp; Re-ID benchmark</td>
                            </tr>
                            <tr>
                                <td><strong><code>room.tscn</code> vs <code>room_test.tscn</code></strong></td>
                                <td>Seen <code>T0</code> vs Unseen OOD <code>T4</code></td>
                                <td class="num"><code>24x18 m</code> vs <code>26x22 m</code> (33 keys)</td>
                                <td><code>SimClock</code> lockstep (<code>30 s</code> timeout)</td>
                                <td>Hành lang thẳng vs L-junction + 6 dynamic walkers</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_preview']}" alt="ha_v2 10-Panel Preview" class="report-img" onclick="openModal(this.src, '3D Twin 1: ha_v2 (Patient_09) — 1.70 px VH error, 2.14 mm ICP, clean shirt hem')">
                        <figcaption><strong>Multi-Angle Audit <code>ha_v2</code> (<code>Patient_09</code>).</strong> Dùng <code>4.5 mm SDF &#8745; VH</code>, làm sạch texel tối ở gấu áo và tách trọng số xương đùi khỏi <code>6,013</code> đỉnh áo polo trắng.</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['view_3d_sim']}" alt="Godot 3D Hospital View" class="report-img" onclick="openModal(this.src, 'Godot Sim 2: room.tscn (Seen T0) với hệ thống nhân vật và SimClock lockstep')">
                        <figcaption><strong>Godot 4.7.2 Training Hospital (<code>room.tscn</code>).</strong> Đặt trực tiếp các 3D Digital Twins trong sảnh tầng 1 với đồng bộ thời gian <code>SimClock</code>.</figcaption>
                    </figure>
                </div>

                <h3>Additional AI Human Mesh Examples (6-Angle Real vs. Sim &amp; Rigged Front View)</h3>
                <figure class="img-plate">
                    <img src="{b64_map['twin_sim_vs_real_2m_grid']}" alt="Real 2m vs Sim v3.0 2m 6-Angle Grid" class="report-img" onclick="openModal(this.src, 'AI Human Mesh 1: Ảnh người thật 2 m (trên) vs Digital Twin Sim v3.0 2 m trong hành lang Godot (dưới) ở 0°, ±45°, ±90°, 180°')">
                    <figcaption><strong>Real <code>2 m</code> vs. <code>Sim v3.0 2 m</code> 6-Angle Grid.</strong> So sánh ảnh chụp thực tế (hàng trên) với mô hình lưới 3D đã rig trong Godot qua <code>v+0</code>, <code>±45°</code>, <code>±90°</code> và <code>v+180°</code>.</figcaption>
                </figure>
                <figure class="img-plate" style="margin-top: 16px;">
                    <img src="{b64_map['twin_sim_rig_2m_front']}" alt="Sim rig 2m v+0 Front Portrait" class="report-img" style="max-width: 340px; margin: 0 auto;" onclick="openModal(this.src, 'AI Human Mesh 2: Cận cảnh chính diện Sim rig 2m v+0 trong hành lang Godot')">
                    <figcaption><strong>Rigged AI Human Mesh Front View (<code>Sim rig 2m v+0</code>).</strong> Kiểm tra cận cảnh trong hành lang Godot xác nhận độ nét khuôn mặt, gọng kính và form trang phục sau khi rig FK.</figcaption>
                </figure>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — 4.5 mm SDF∩VH Texture Preservation vs. Full Voxel Remeshing</span>
                        <span class="compare-tag">reconstruct_gaps.py vs. remesh_body.py</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col warn-tint">
                            <div class="compare-k warn">Rejected: Full 7 mm Voxel Remeshing</div>
                            <div>Marching Cubes toàn thân (<code>remesh_body.py</code>) tách được phần dính nách và đùi nhưng làm mờ chi tiết texture <code>4K</code> (cổ áo, túi, sọc áo) vốn rất quan trọng cho OSNet Re-ID.</div>
                        </div>
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Selected: 4.5 mm SDF &#8745; Visual Hull</div>
                            <div>Cắt cục bộ vùng kẹp bằng giao <code>SDF(M_OC) &#8745; Visual Hull</code> giúp giữ nguyên <strong>~95%</strong> đỉnh và UV map gốc, đạt sai số silhouette chỉ <code>1.70 px</code> (<code>ha_v2</code>) và nâng lên <code>52-bone</code> 5 ngón tay trên <code>nhat_v2</code>/<code>lac</code>.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Hình ảnh bổ trợ: Top-Down Layout của Unseen OOD Test Hospital (room_test.tscn, T4) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Đổi toàn bộ cấu trúc sang hành lang chữ L / T-junction kèm đảo sảnh, dời thang máy và thả 6 dynamic walkers trong khi giữ nguyên 33 room keys.</p>
                            <figure class="img-plate" style="max-width:660px;">
                                <img src="{b64_map['view_3d_test_topdown']}" alt="Top-Down Layout room_test.tscn T4" class="report-img" onclick="openModal(this.src, 'Top-Down Architectural Layout của room_test.tscn (OOD T4)')">
                                <figcaption><strong>Unseen OOD Test Hospital (<code>T4</code> Top-Down).</strong> Nền tảng chạy toàn bộ thí nghiệm tổng quát hóa <code>EXP-01</code>.</figcaption>
                            </figure>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- TRANG 7: FEATURE IMPROVEMENTS & DEPLOYMENT ROADMAP        -->
            <!-- ========================================================= -->
            <section id="page-7" class="page-spread">
                <h2><span class="page-tag">Trang 07</span> Feature Improvements &amp; Deployment Roadmap</h2>
                <p class="prose">
                    Dựa trên các gap đã đo đạc ở 4 module trên—gồm sụt giảm outdoor recall của <code>YOLO26n FT</code> (<code>3.3%–53.3%</code>), mất mát zero-shot khi đổi layout (<code>-57.1%</code>), cấu hình <code>PhoASR LoRA v2</code> chưa merge về <code>antigravity</code>, và bước nối từ Godot sang khung robot thật—bảng dưới tổng hợp lộ trình cải tiến theo 3 mức ưu tiên.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Ưu tiên</th>
                                <th>Feature Improvement</th>
                                <th>Gap Hiện tại (Đã đo)</th>
                                <th>Giải pháp Kỹ thuật</th>
                                <th>Target KPI</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><span class="prio-tag prio-p0">P0 · Gấp</span></td>
                                <td><strong>Khắc phục Background Overfit cho <code>YOLO26n</code></strong></td>
                                <td><code>YOLO26n FT</code> tụt còn <code>3.3%</code> (<code>ha_3a</code>), <code>21.7%</code> (<code>nhat_3a</code>), <code>53.3%</code> (<code>lac_3a</code>; <code>0%</code> rear 180°)</td>
                                <td>Train lại <code>YOLO26n/26s</code> (dataset v7) trộn background replay từ <code>COCO/CrowdHuman</code> + ảnh sảnh bệnh viện thật &amp; low-light augmentation</td>
                                <td>Recall &ge; <code>95%</code> trên cả ảnh thật ban đêm lẫn Godot frames (<code>&lt; 7 ms</code>)</td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p0">P0 · Gấp</span></td>
                                <td><strong>Merge cấu hình <code>PhoASR LoRA v2 FP16</code></strong></td>
                                <td><code>voice/config.py</code> trên <code>antigravity</code> vẫn trỏ Full-FT cũ dù weights LoRA v2 đã có trên đĩa</td>
                                <td>Cherry-pick / merge <code>feat/asr-v1-integration</code> về <code>antigravity</code>, bật mặc định <code>PhoASR LoRA v2 FP16</code> và <code>--nlu phobert</code> trong <code>run_simulation.py</code></td>
                                <td>WER <code>&lt;= 2.0%</code> (clean), <code>&lt;= 11.5%</code> (10 dB); E2E latency <code>&lt; 600 ms</code></td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p1">P1 · Cao</span></td>
                                <td><strong>Multi-Layout RL Domain Randomization</strong></td>
                                <td><code>PPO-Godot</code> overfit trên <code>T0</code> nên rớt <code>-57.1%</code> throughput khi gặp <code>T4</code></td>
                                <td>Train <code>train_godot_v3.py</code> xoay vòng qua <code>room.tscn</code>, <code>room_test.tscn</code> + biến thể ngã rẽ sinh thủ tục và siết penalty ask-spam</td>
                                <td>Giữ &ge; <code>85%</code> zero-shot throughput trên unseen hospital layout</td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p1">P1 · Cao</span></td>
                                <td><strong>Real RGB-D / Monocular Depth Adapter</strong></td>
                                <td>5-sector depth hiện lấy từ 15 raycast giả lập trong Godot</td>
                                <td>Viết adapter chuyển depth map từ <code>Intel RealSense</code> hoặc <code>Depth Anything V2</code> thành vector 5 vùng <code>86.4°</code> khớp input <code>59-D</code></td>
                                <td>Sai số 5-sector depth <code>&lt; 0.15 m</code> trong tầm <code>0.5–4.0 m</code> ở <code>15+ Hz</code></td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p1">P1 · Cao</span></td>
                                <td><strong>Multi-Age Voice Data &amp; TTS MOS Audit</strong></td>
                                <td>Giọng trẻ em/cao tuổi dùng <code>pitch-shift</code> tổng hợp; giọng <code>Ngọc Huyền</code> chờ duyệt MOS cuối (<code>U4</code>)</td>
                                <td>Thu thập giọng trẻ em &amp; người cao tuổi thực tế tại phòng khám; hoàn tất chấm điểm nghe tự nhiên MOS cho 83 câu <code>VieNeu-TTS</code></td>
                                <td>Giảm WER nhóm trẻ em/cao tuổi <code>&gt;= 30%</code> · MOS <code>&gt;= 4.0 / 5.0</code></td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p1">P1 · Cao</span></td>
                                <td><strong>Mở rộng 3D Twins &amp; Sync <code>hospital_layout.json</code></strong></td>
                                <td><code>lam v8</code> chưa có Re-ID benchmark; thiếu twin cao tuổi/xe lăn; JSON mới ghi tới <code>Patient_06</code></td>
                                <td>Chạy benchmark S&lt;-&gt;R cho <code>lam v8</code>, <code>tien_v2</code>; bổ sung scan người cao tuổi/xe lăn; chạy lại <code>export_nav_layout.gd</code> đồng bộ <code>Patient_07..12</code></td>
                                <td><code>100%</code> twins trong <code>room.tscn</code> có metric đầy đủ + sync JSON</td>
                            </tr>
                            <tr>
                                <td><span class="prio-tag prio-p2">P2 · Mở rộng</span></td>
                                <td><strong>ROS 2 Chassis Bridge &amp; Hardware E-Stop</strong></td>
                                <td>Điều khiển hiện dừng ở WebSocket trong mô phỏng Godot</td>
                                <td>Đóng gói ROS 2 node map <code>(v, omega, pitch)</code> sang motor đế vi sai và cổ robot, kèm ngắt cứng E-Stop &amp; watchdog mất gói <code>:8768</code></td>
                                <td>Dừng khẩn cấp dưới <code>100 ms</code> khi rớt kết nối hoặc chạm vùng an toàn</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Trạng thái Hiện tại (antigravity · d2007cc) vs. Mục tiêu Phiên bản Triển khai (v2+)</span>
                        <span class="compare-tag">Godot Lockstep Simulation -&gt; Physical Hospital Pilot</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col warn-tint">
                            <div class="compare-k warn">Baseline Hiện tại (Đã verify)</div>
                            <div>
                                Hoàn thiện end-to-end loop trong Godot 4.7.2: <code>425/426 pytest</code> pass, 8 digital twins trong <code>room.tscn</code> (+ <code>lam v8</code>), <code>Engage V3</code> đạt <code>+25.9</code>, <code>OSNet</code> <code>99–100%</code> Rank-1, <code>PhoBERT v2</code> <code>99.25%</code> GT và policy đóng 83 mẫu. Còn 2 nhánh chưa merge và lỗi <code>YOLO26n FT</code> outdoor overfit.
                            </div>
                        </div>
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Mục tiêu sau Roadmap (v2+)</div>
                            <div>
                                Merge <code>PhoASR LoRA v2 FP16</code>, re-train <code>YOLO26n</code> (dataset v7) kháng nền thật (&ge;95% recall), RL train đa sơ đồ + input RGB-D thực tế, cùng ROS 2 bridge có E-Stop để thử nghiệm thực tế tại sảnh bệnh viện.
                            </div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row" open>
                        <summary>Kế hoạch Triển khai 3 Giai đoạn (Từ fix P0 tại chỗ tới thí điểm khung robot thật) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Phase A — Xử lý nợ kỹ thuật P0 (Tuần 1–2):</strong> Merge <code>feat/asr-v1-integration</code> (bật LoRA v2 FP16 + <code>--nlu phobert</code> mặc định), chạy lại <code>export_nav_layout.gd</code> sync <code>Patient_07..12</code>, và fine-tune lại <code>YOLO26n</code> (dataset v7) trộn <code>COCO/CrowdHuman</code> + ảnh ngoài trời fix mù <code>ha_3a</code>/<code>nhat_3a</code>/<code>lac_3a</code>.</li>
                                <li><strong>Phase B — Multi-Layout RL &amp; Real Sensors P1 (Tuần 3–6):</strong> Train <code>train_godot_v3.py</code> trên 3+ biến thể bản đồ song song; thay raycast giả lập bằng <code>RGB-D / Depth Anything V2</code> 5-sector adapter; thu thêm audio trẻ em/cao tuổi và hoàn tất MOS <code>Ngọc Huyền</code>.</li>
                                <li><strong>Phase C — ROS 2 Integration &amp; Pilot P2 (Tuần 7–10):</strong> Viết ROS 2 bridge (<code>cmd_vel</code>, cổ <code>[-15°, +30°]</code>), test <code>E-Stop</code> và kịch bản rớt WebSocket trước khi chạy thử nghiệm tại sảnh bệnh viện thực tế.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <footer class="doc-footer">
                <div>Generated by <code>scripts/report/build_end_to_end_html_report_vi.py</code> · Sources: <code>docs/reports/00</code>–<code>05</code>, twin benchmarks &amp; live Godot captures</div>
                <div>100% Offline Standalone 7-Page Monograph (v2 · Tiếng Việt) · Impeccable Read-Mode</div>
            </footer>
        </article>
    </div>

    <!-- Lightbox Modal -->
    <div id="imageModal" class="modal" onclick="closeModal()">
        <button class="modal-close" type="button" onclick="closeModal()" aria-label="Đóng ảnh phóng to">{ICON_CLOSE}</button>
        <img class="modal-content" id="modalImg" alt="Ảnh phóng to">
        <div class="modal-caption" id="modalCaption"></div>
    </div>

    <script>
        function openModal(src, caption) {{
            const modal = document.getElementById("imageModal");
            document.getElementById("modalImg").src = src;
            document.getElementById("modalCaption").innerText = caption || "";
            modal.style.display = "flex";
        }}
        function closeModal() {{
            document.getElementById("imageModal").style.display = "none";
        }}
        document.addEventListener("keydown", (e) => {{
            if (e.key === "Escape") closeModal();
        }});

        function toggleTheme() {{
            document.body.classList.toggle("dark-mode");
            const isDark = document.body.classList.contains("dark-mode");
            document.getElementById("theme-icon").innerHTML = isDark ? `{ICON_SUN}` : `{ICON_MOON}`;
            document.getElementById("theme-label").innerText = isDark ? "Light" : "Dark";
        }}

        const pages = document.querySelectorAll("section.page-spread");
        const tocLinks = document.querySelectorAll(".toc-link");
        window.addEventListener("scroll", () => {{
            let activeId = "page-1";
            pages.forEach(el => {{
                if (window.pageYOffset >= (el.offsetTop - 140)) {{
                    activeId = el.getAttribute("id");
                }}
            }});
            tocLinks.forEach(link => {{
                link.classList.toggle("active", link.getAttribute("href") === `#${{activeId}}`);
            }});
        }}, {{ passive: true }});
    </script>
</body>
</html>
"""

    html_content = unicodedata.normalize("NFC", html_content)

    # 1. HTMLParser strict validation
    validator = StrictHTMLValidator()
    validator.feed(html_content)
    if validator.stack:
        raise ValueError(f"Unclosed HTML tags remaining on stack: {validator.stack}")

    # 2. 100% offline Base64 image verification
    bad_srcs = [s for s in validator.img_srcs if s and not s.startswith("data:image/")]
    if bad_srcs:
        raise ValueError(f"Found non-Base64 <img> src values: {bad_srcs}")
    rel_images_hits = len(re.findall(r'src=["\']images/', html_content))
    if rel_images_hits != 0:
        raise ValueError(f"Expected 0 relative src=\"images/ references, found {rel_images_hits}")

    # 3. Craft-floor + Vietnamese typography checks
    css_block = html_content.split("<style>", 1)[1].split("</style>", 1)[0]
    assert "Georgia" not in css_block, "Typography check: Georgia lacks Vietnamese diacritics"
    assert "-webkit-background-clip" not in css_block, "Craft floor ban: gradient text CSS present"
    assert "backdrop-filter" not in css_block, "Craft floor ban: decorative blur CSS present"
    thick_borders = re.findall(r"border-(?:left|right):\s*[2-9]\d*px", css_block)
    assert not thick_borders, f"Craft floor ban: thick colored left/right border found: {thick_borders}"
    assert html_content.count('class="diagram-svg"') == 3, "Expected 3 inline SVG diagrams"
    assert html_content.count('class="page-spread"') == 7, "Expected 7 page spreads"

    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_content, encoding="utf-8")
    size_mb = OUTPUT_HTML.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Báo cáo 7 trang tiếng Việt (v2) đã được tạo: {OUTPUT_HTML}")
    print(
        f"Dung lượng: {size_mb:.2f} MB | Ảnh Data-URI: {len([s for s in validator.img_srcs if s])} "
        f"| Sơ đồ SVG: 3 | Số trang: 7 | Craft Floor & Font VN: PASS"
    )


if __name__ == "__main__":
    build_vietnamese_report()
