"""Build the standalone, 100% offline 6-Page Clinical Robotics Monograph HTML.

Applies the Impeccable Read-Mode design system (archival paper ground, calm
68ch reading column, sticky editorial wayfinding rail, tabular numerals, zero
gradient text / zero thick left-border stripes / zero emoji chrome / full dark
and light parity) and emits ``docs/reports/00_END_TO_END_PROJECT_FLOW.html``.

Structure (6-Page Scrollable Paginated Editorial Monograph):
  Page 1 — Hook & Live Robot Demo (What it does, why it matters, Engage -> Escort)
  Page 2 — System Modules Overview (Module inventory, ports, runtime & pipeline SVGs)
  Page 3 — Module 1: RL Navigation & Engagement (59-D Engage V3, R12, EXP-01)
  Page 4 — Module 2: Vision & Patient Identity (YOLO26n, YuNet+OSNet, ha_v2 Sim2Real)
  Page 5 — Module 3: Audio Pipeline — ASR, NLU & TTS (PhoASR v2, PhoBERT v2, VieNeu)
  Page 6 — Module 4: 3D Real-Human Digital Twins & Godot 4.7.2 (SDF cap VH, 5 twins)
"""

from __future__ import annotations

import base64
import io
import re
from html.parser import HTMLParser
from pathlib import Path

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_HTML = PROJECT_ROOT / "docs" / "reports" / "00_END_TO_END_PROJECT_FLOW.html"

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


# Authored 1.5px stroke icons (no emojis)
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
<svg viewBox="0 0 1120 456" class="diagram-svg" role="img" aria-label="Unified Runtime Architecture and Localhost Port Map">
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
  <text x="32" y="40" class="svg-frame-title">GODOT 4.7.2 FORWARD+ SIMULATOR · 30 FPS SIMCLOCK</text>

  <rect x="32" y="58" width="438" height="66" rx="6" class="svg-box"/>
  <text x="48" y="82" class="svg-h">8 Lobby Digital Twins + Corridor Walkers</text>
  <text x="48" y="103" class="svg-sub">Huy, Nhat, Tien, Thuan, Ha, Vuong, Nhat v2, Lac (+ Lam v8 showcase)</text>

  <rect x="32" y="140" width="438" height="68" rx="6" class="svg-box svg-box-teal"/>
  <text x="48" y="164" class="svg-h">Dual RGB Cameras (640x480 JPEG) + 15-Ray Depth</text>
  <text x="48" y="185" class="svg-sub">Front (5-30 Hz) &amp; Rear (10 Hz) · 86.4 deg HFOV · 4.0 m · Zero LiDAR</text>

  <rect x="32" y="224" width="438" height="68" rx="6" class="svg-box svg-box-teal"/>
  <text x="48" y="248" class="svg-h">PatientIdentity (Session RAM Gallery, MAX=8)</text>
  <text x="48" y="269" class="svg-sub">Enroll gate (YuNet + DOA) · 3-Tier Match · Reset wipes templates</text>

  <rect x="32" y="308" width="438" height="116" rx="6" class="svg-box"/>
  <text x="48" y="332" class="svg-h">DialogueManager + EscortMonitor + RobotAnnouncer</text>
  <text x="48" y="353" class="svg-sub">FSM (SEARCH -&gt; APPROACH -&gt; LISTEN -&gt; THINK -&gt; RESPOND) · RobotArms</text>
  <text x="48" y="374" class="svg-sub">Kinematics: v in [0, 0.8] m/s, omega in [-1.2, 1.2] rad/s, Pitch [-15, +30] deg</text>
  <text x="48" y="395" class="svg-sub">Scenes: room.tscn (Seen T0 24x18m) &amp; room_test.tscn (OOD T4 26x22m)</text>

  <rect x="610" y="14" width="496" height="428" rx="8" class="svg-frame"/>
  <text x="628" y="40" class="svg-frame-title">PYTHON LOCALHOST SERVICES · 127.0.0.1 · run_simulation.py</text>

  <rect x="628" y="58" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="83" class="svg-h">yolo_server.py (:8765 / :8781+) — Vision + Re-ID</text>
  <text x="644" y="103" class="svg-sub">YOLO26n 17-Class (92.63% mAP@50, 5.4 ms) + YuNet + OSNet x0.25 (512-D)</text>

  <rect x="628" y="138" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="163" class="svg-h">stt_server.py (:8766) — PhoASR + NLU + Policy</text>
  <text x="644" y="183" class="svg-sub">PhoASR-whisper-small + emergency_rule + underthesea/PhoBERT v2 (20 intents)</text>

  <rect x="628" y="218" width="460" height="64" rx="6" class="svg-box svg-box-rust"/>
  <text x="644" y="243" class="svg-h">tts_server.py (:8767) — VieNeu-TTS v3 Turbo ONNX</text>
  <text x="644" y="263" class="svg-sub">CPU ONNX fp32 + MOSS Codec + SHA-1 Cache (1-3 ms hit, 2.2% norm WER)</text>

  <rect x="628" y="298" width="460" height="64" rx="6" class="svg-box svg-box-teal"/>
  <text x="644" y="323" class="svg-h">rl_policy_server.py (:8768) — PPO Engage V3 (5 Hz)</text>
  <text x="644" y="343" class="svg-sub">59-D Obs + local_memory -&gt; 4-D [v, omega, head_pitch, ask] (21/31-D compat)</text>

  <rect x="628" y="378" width="224" height="48" rx="6" class="svg-box"/>
  <text x="642" y="399" class="svg-h" style="font-size:12px;">train_godot_v3.py (:8770)</text>
  <text x="642" y="416" class="svg-sub" style="font-size:11px;">Lockstep Multi-Env PPO</text>

  <rect x="864" y="378" width="224" height="48" rx="6" class="svg-box"/>
  <text x="878" y="399" class="svg-h" style="font-size:12px;">rl_dashboard.py (:7860)</text>
  <text x="878" y="416" class="svg-sub" style="font-size:11px;">Gradio Run Monitor</text>

  <path d="M 470 166 C 538 166, 550 86, 623 86" fill="none" class="svg-stroke-teal" marker-end="url(#arr-teal)"/>
  <path d="M 623 102 C 556 102, 544 252, 474 252" fill="none" class="svg-stroke-teal svg-dash" marker-end="url(#arr-teal)"/>
  <text x="500" y="92" class="svg-edge">JPEG / 512-D emb</text>

  <path d="M 470 330 C 544 330, 554 170, 623 170" fill="none" class="svg-stroke-ink" marker-end="url(#arr-ink)"/>
  <path d="M 470 350 C 544 350, 554 250, 623 250" fill="none" class="svg-stroke-rust" marker-end="url(#arr-rust)" marker-start="url(#arr-rust)"/>
  <text x="498" y="232" class="svg-edge">Speech / 24 kHz PCM</text>

  <path d="M 470 378 C 544 378, 554 330, 623 330" fill="none" class="svg-stroke-teal" marker-end="url(#arr-teal)" marker-start="url(#arr-teal)"/>
  <text x="502" y="356" class="svg-edge">59-D &lt;-&gt; 4-D</text>

  <path d="M 470 404 L 623 402" fill="none" class="svg-stroke-ink svg-dash" marker-end="url(#arr-ink)"/>
  <path d="M 852 402 L 860 402" fill="none" class="svg-stroke-ink" marker-end="url(#arr-ink)"/>
</svg>
"""

SVG_SEQUENCE = """
<svg viewBox="0 0 1120 530" class="diagram-svg" role="img" aria-label="End-to-End Single-Patient Interaction Sequence">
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
    <text x="90" y="31" text-anchor="middle" class="svg-h" style="font-size:12px;">Patient NPC</text>
    <text x="90" y="45" text-anchor="middle" class="svg-sub" style="font-size:10.5px;">Patient_09 Ha</text>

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
  <text x="466" y="141" text-anchor="middle" class="svg-msg">3. 59-D obs &lt;-&gt; [v, omega, head_pitch, ask &gt; 0.5 ("Can toi giup gi khong a?")]</text>

  <line x1="90" y1="190" x2="274" y2="190" class="svg-stroke-rust" marker-end="url(#s-rust)"/>
  <text x="182" y="184" text-anchor="middle" class="svg-msg">4. Approaches (&lt;=2.0m), LISTEN</text>

  <line x1="278" y1="212" x2="468" y2="212" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <line x1="472" y1="226" x2="282" y2="226" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="375" y="207" text-anchor="middle" class="svg-msg">5. mode=enroll -&gt; YuNet face + OSNet anchor (RAM)</text>

  <line x1="90" y1="252" x2="840" y2="252" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="466" y="246" text-anchor="middle" class="svg-msg">6. Vietnamese speech: "Chi giup toi den phong 302 voi" (PhoASR -&gt; emergency_rule -&gt; PhoBERT v2 -&gt; slots)</text>

  <line x1="844" y1="276" x2="282" y2="276" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="562" y="270" text-anchor="middle" class="svg-msg">7. intent="dan_duong", target="room_302", response="Moi anh chi di theo toi den Phong 302..."</text>

  <line x1="278" y1="300" x2="1024" y2="300" class="svg-stroke-rust" marker-end="url(#s-rust)"/>
  <line x1="1028" y1="316" x2="282" y2="316" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="652" y="294" text-anchor="middle" class="svg-msg">8. speak() -&gt; 24 kHz PCM16 (~2 ms SHA-1 cache hit) -&gt; RobotVoice + Subtitle</text>

  <rect x="64" y="334" width="992" height="114" rx="6" class="svg-band"/>
  <text x="76" y="350" class="svg-band-label">PHASE 3 · MULTI-FLOOR ESCORT (FRONT + 10 Hz REAR CAM · ELEVATOR F1 -&gt; F3)</text>
  <line x1="278" y1="370" x2="468" y2="370" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <line x1="472" y1="384" x2="282" y2="384" class="svg-stroke-ink svg-dash" marker-end="url(#s-ink)"/>
  <text x="375" y="364" text-anchor="middle" class="svg-msg">9. Rear/Front Re-ID (0-180 deg) &amp; online back-template add</text>

  <line x1="278" y1="408" x2="652" y2="408" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="466" y="402" text-anchor="middle" class="svg-msg">10. 59-D obs (tether + PatientTrack) -&gt; Elevator Ride / Doorway Yield ("excuse_me")</text>

  <line x1="656" y1="432" x2="282" y2="432" class="svg-stroke-rust svg-dash" marker-end="url(#s-rust)"/>
  <text x="466" y="426" text-anchor="middle" class="svg-msg">11. If patient lags (&gt;2.8m): RL turns back &amp; asks "Anh/chi di tiep duoc khong a?"</text>

  <line x1="278" y1="468" x2="1024" y2="468" class="svg-stroke-teal" marker-end="url(#s-teal)"/>
  <text x="652" y="462" text-anchor="middle" class="svg-msg">12. Arrival at Room 302 -&gt; RobotAnnouncer ("arrive", utt_id &gt;= 1M)</text>
  <rect x="174" y="480" width="212" height="24" rx="4" class="svg-box svg-box-teal"/>
  <text x="280" y="496" text-anchor="middle" class="svg-sub" style="font-size:11px;">13. PatientIdentity.reset() wipes RAM</text>
</svg>
"""

SVG_OFFLINE_PIPELINE = """
<svg viewBox="0 0 1120 392" class="diagram-svg" role="img" aria-label="Unified Offline Data, Training and Sim-to-Real Pipeline">
  <defs>
    <marker id="o-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-teal"/>
    </marker>
    <marker id="o-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-ink"/>
    </marker>
  </defs>

  <rect x="14" y="14" width="1092" height="108" rx="8" class="svg-frame"/>
  <text x="30" y="36" class="svg-frame-title">TRACK 1 · COMPUTER VISION &amp; 3D DIGITAL TWINS</text>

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
  <text x="982" y="72" text-anchor="middle" class="svg-h" style="font-size:12.5px;">5 Wired Lobby Twins</text>
  <text x="982" y="91" text-anchor="middle" class="svg-sub" style="font-size:11px;">20-Bone FK · ha_v2 100% Re-ID</text>

  <line x1="260" y1="77" x2="298" y2="77" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
  <line x1="836" y1="77" x2="872" y2="77" class="svg-stroke-teal" marker-end="url(#o-teal)"/>

  <rect x="14" y="138" width="1092" height="112" rx="8" class="svg-frame"/>
  <text x="30" y="160" class="svg-frame-title">TRACK 2 · VIETNAMESE VOICE PIPELINE (ASR, NLU &amp; TTS CACHE)</text>

  <rect x="30" y="172" width="242" height="62" rx="6" class="svg-box"/>
  <text x="151" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Medallion Silver -&gt; Gold</text>
  <text x="151" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">1,466 Clean · 946/255/265 Spk-Disjoint</text>

  <rect x="312" y="172" width="258" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="441" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">PhoASR LoRA v1 -&gt; v2</text>
  <text x="441" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">Noise+Dist+Pitch · 1.87% / 11.05% WER</text>

  <rect x="610" y="172" width="240" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="730" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">PhoBERT NLU v2 (20 Intents)</text>
  <text x="730" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">underthesea · Optuna · 99.25% GT</text>

  <rect x="890" y="172" width="198" height="62" rx="6" class="svg-box svg-box-rust"/>
  <text x="989" y="196" text-anchor="middle" class="svg-h" style="font-size:12.5px;">VieNeu Cache (pregen)</text>
  <text x="989" y="216" text-anchor="middle" class="svg-sub" style="font-size:11px;">83 Resp + 147 Escort (.wav)</text>

  <line x1="272" y1="203" x2="308" y2="203" class="svg-stroke-teal" marker-end="url(#o-teal)"/>
  <line x1="570" y1="203" x2="606" y2="203" class="svg-stroke-teal" marker-end="url(#o-teal)"/>

  <rect x="14" y="266" width="1092" height="112" rx="8" class="svg-frame"/>
  <text x="30" y="288" class="svg-frame-title">TRACK 3 · TWO-STAGE RL TRAINING &amp; OOD GENERALIZATION (EXP-01)</text>

  <rect x="30" y="300" width="256" height="62" rx="6" class="svg-box"/>
  <text x="158" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Stage 1: 2D Python + Drills</text>
  <text x="158" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">hospital_env_engage_v3.py (round11c)</text>

  <rect x="328" y="300" width="268" height="62" rx="6" class="svg-box svg-box-teal"/>
  <text x="462" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">Stage 2: Godot Lockstep PPO</text>
  <text x="462" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">train_godot_v3.py (R12 u52: +25.9 Score)</text>

  <rect x="638" y="300" width="224" height="62" rx="6" class="svg-box svg-box-rust"/>
  <text x="750" y="324" text-anchor="middle" class="svg-h" style="font-size:12.5px;">EXP-01 Zero-Shot OOD</text>
  <text x="750" y="344" text-anchor="middle" class="svg-sub" style="font-size:11px;">room_test.tscn (-57.1% Drop Diagnosis)</text>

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


def build_executive_report() -> None:
    print("Serializing visual assets to Base64 Data URIs...")
    b64_map: dict[str, str] = {}
    for key, path in ASSET_PATHS.items():
        uri = encode_image_data_uri(path)
        b64_map[key] = uri
        print(f"  [OK] {key:<22} -> {len(uri) / 1024:7.1f} KB ({_detect_kind(uri)})")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robo-helper-in-Hospital — 6-Page Architecture &amp; Defense Monograph</title>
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
            --body-leading: 1.66;
            --body-tracking: 0em;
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
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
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
            font-family: 'Cascadia Code', 'Fira Code', Consolas, monospace;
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
            font-family: 'Cascadia Code', Consolas, monospace;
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
            grid-template-columns: 224px minmax(0, 1fr);
            gap: 52px;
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
            font-family: 'Cascadia Code', Consolas, monospace;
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
            font-family: 'Cascadia Code', Consolas, monospace;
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

        /* Headings & Typography (Zero Eyebrow Kickers, Zero Gradient Text) */
        h1 {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
            font-size: clamp(2.05rem, 3.2vw, 2.75rem);
            font-weight: 800;
            line-height: 1.15;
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
            font-family: 'Cascadia Code', Consolas, monospace;
            font-size: 12px;
            color: var(--ink-3);
            margin-bottom: 22px;
        }}
        .doc-meta-strip span strong {{ color: var(--ink-2); font-weight: 600; }}

        h2 {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
            font-size: 1.62rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink);
            text-wrap: balance;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--rule);
            margin-bottom: 16px;
        }}
        h2 .page-tag {{
            font-family: 'Cascadia Code', Consolas, monospace;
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
            line-height: 1.6;
            color: var(--ink-2);
            text-wrap: pretty;
        }}
        .hook-label {{
            font-size: 12px;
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
            letter-spacing: 0.06em;
            color: var(--ink-3);
            margin-bottom: 4px;
        }}
        .ledger-v {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, 'Helvetica Neue', Arial, sans-serif;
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
        .num {{ font-family: 'Cascadia Code', Consolas, monospace; font-size: 12.5px; }}
        .m-ok {{ color: var(--ok); font-weight: 700; }}
        .m-teal {{ color: var(--accent); font-weight: 700; }}
        .m-warn {{ color: var(--warn); font-weight: 700; }}
        .m-bad {{ color: var(--danger); font-weight: 700; }}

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
        .svg-frame-title {{ fill: var(--ink-3); font-size: 11px; font-weight: 700; letter-spacing: 0.06em; }}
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
        .svg-band-label {{ fill: var(--accent); font-size: 10.5px; font-weight: 700; letter-spacing: 0.05em; }}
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
            line-height: 1.45;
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
            font-family: 'Cascadia Code', Consolas, monospace;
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
                <span class="masthead-doc">6-Page Technical Monograph · antigravity (d2007cc)</span>
            </div>
            <div class="masthead-actions">
                <button class="action-btn" type="button" onclick="window.print()">
                    {ICON_PRINT} <span>Print / PDF</span>
                </button>
                <button class="action-btn" type="button" onclick="toggleTheme()" id="theme-btn">
                    <span id="theme-icon">{ICON_MOON}</span> <span id="theme-label">Dark</span>
                </button>
            </div>
        </div>
    </header>

    <div class="page-shell">
        <aside class="toc-rail" aria-label="Document Navigation">
            <div class="rail-label">Pages (1–6)</div>
            <ul class="toc-list">
                <li><a href="#page-1" class="toc-link active"><span class="toc-num">01</span> <span>Hook &amp; Live Demo</span></a></li>
                <li><a href="#page-2" class="toc-link"><span class="toc-num">02</span> <span>System Modules</span></a></li>
                <li><a href="#page-3" class="toc-link"><span class="toc-num">03</span> <span>RL Navigation V3</span></a></li>
                <li><a href="#page-4" class="toc-link"><span class="toc-num">04</span> <span>Vision &amp; Identity</span></a></li>
                <li><a href="#page-5" class="toc-link"><span class="toc-num">05</span> <span>Audio: ASR / NLU / TTS</span></a></li>
                <li><a href="#page-6" class="toc-link"><span class="toc-num">06</span> <span>3D Scanned Twins &amp; Sim</span></a></li>
            </ul>

            <div class="rail-label">Source Dossiers</div>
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
            <nav class="mobile-toc" aria-label="Mobile Navigation">
                <strong>Pages:</strong>
                <a href="#page-1">01 Hook</a> ·
                <a href="#page-2">02 Modules</a> ·
                <a href="#page-3">03 RL</a> ·
                <a href="#page-4">04 Vision</a> ·
                <a href="#page-5">05 Audio</a> ·
                <a href="#page-6">06 3D Twins</a>
            </nav>

            <!-- ========================================================= -->
            <!-- PAGE 1: HOOK & LIVE ROBOT DEMO                            -->
            <!-- ========================================================= -->
            <section id="page-1" class="page-spread">
                <h1>Robo-helper-in-Hospital</h1>
                <div class="doc-meta-strip">
                    <span><strong>Page 1 / 6</strong></span>
                    <span><strong>Simulator:</strong> Godot 4.7.2 Forward+</span>
                    <span><strong>Verification:</strong> 425 / 426 Pytest Pass</span>
                    <span><strong>Branch:</strong> antigravity (d2007cc)</span>
                </div>

                <div class="hook-grid">
                    <div class="hook-col">
                        <div class="hook-label">What the robot does</div>
                        <p>
                            Finds waiting visitors in crowded hospital lobbies without LiDAR, understands spontaneous Vietnamese requests under corridor noise, enrolls the caller's identity strictly in RAM, and guides them floor-to-floor while tracking them via its rear camera.
                        </p>
                    </div>
                    <div class="hook-col">
                        <div class="hook-label">Why this design matters</div>
                        <p>
                            Overwhelmed reception desks and complex wings disorient elderly patients. By pairing pure-vision RL with deterministic clinical routing and zero-storage biometrics, the robot prevents medical hallucinations and satisfies Decree 13/2023 privacy by design.
                        </p>
                    </div>
                </div>

                <div class="diptych">
                    <figure class="img-plate">
                        <img src="{b64_map['demo_lobby_listen']}" alt="Live Godot Lobby LISTEN Phase" class="report-img" onclick="openModal(this.src, 'Phase 1 — Lobby Engagement (LISTEN): RL Navigation (SEARCH_PATIENT, d_goal=1.85 m) + YOLO26n 17-class boxes + YuNet 92% face enrollment gate + 5-sector depth bar.')">
                        <figcaption>
                            <strong>Phase 1 — Lobby Engagement (<code>LISTEN</code>).</strong>
                            RL Navigation steers to the seated visitor (<code>d_goal = 1.85 m</code>), clears bystanders via <code>YOLO26n</code> and 5-sector depth, and locks the speaker's face via <code>YuNet</code> (<code>92%</code>) before starting Vietnamese dialogue.
                        </figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['demo_corridor_escort']}" alt="Live Godot Corridor ESCORT Phase" class="report-img" onclick="openModal(this.src, 'Phase 2 — Active Corridor Escort (ESCORT: thang_may): Front camera clears hallway while 10 Hz Rear Camera (CAMERA SAU) tracks enrolled patient (green) and separates bystanders and doctors.')">
                        <figcaption>
                            <strong>Phase 2 — Corridor Escort (<code>ESCORT: thang_may</code>).</strong>
                            While the front camera clears the hallway, the <code>10 Hz</code> rear camera continuously tracks the enrolled patient in green (<code>đang dẫn</code>) and separates bystanders (<code>bệnh nhân khác</code>) and clinical staff (<code>bác sĩ</code>).
                        </figcaption>
                    </figure>
                </div>

                <div class="ledger-grid" aria-label="Headline System Benchmarks">
                    <div class="ledger-cell">
                        <div class="ledger-k">RL Control (Godot R12)</div>
                        <div class="ledger-v teal">+25.9 Score</div>
                        <div class="ledger-note">Up from +0.4 Python-only; 2.83 helped/shift; +51.83 T0 transfer</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">Vision &amp; Escort Re-ID</div>
                        <div class="ledger-v teal">99% Rank-1</div>
                        <div class="ledger-note">YOLO26n 92.63% mAP@50 (5.38 ms) + 2-frame OSNet x0.25</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">Vietnamese Voice E2E</div>
                        <div class="ledger-v">562.8 ms</div>
                        <div class="ledger-note">99.62% policy acc clean; 11.05% WER @ 10 dB; 1–3 ms cached TTS</div>
                    </div>
                    <div class="ledger-cell">
                        <div class="ledger-k">Biometric Persistence</div>
                        <div class="ledger-v teal">0 Files</div>
                        <div class="ledger-note">512-D embeddings wiped on PatientIdentity.reset() (Decree 13/2023)</div>
                    </div>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- PAGE 2: SYSTEM MODULES OVERVIEW                           -->
            <!-- ========================================================= -->
            <section id="page-2" class="page-spread">
                <h2><span class="page-tag">Page 02</span> Robot Modules &amp; Runtime Architecture</h2>
                <p class="prose">
                    Four decoupled modules run across localhost (<code>127.0.0.1</code>) WebSocket servers synchronized with the Godot 4.7.2 Forward+ simulator. Separating processes isolates GPU vision/speech weights from torch-free ONNX speech synthesis and lets each modality run at its natural cadence.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Order / Module</th>
                                <th>Responsibility in Live Loop</th>
                                <th>Core Models &amp; Algorithms</th>
                                <th>Runtime Port &amp; Rate</th>
                                <th>Headline Verified Result</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>1. <a href="#page-3">RL Navigation V3</a></strong><br><span class="num">Page 03</span></td>
                                <td>Zero-LiDAR locomotion, active head pitch, doorway yielding &amp; lag recovery</td>
                                <td>PPO <code>59-D -&gt; 4-D</code> MLP, <code>local_memory.py</code>, 5-sector front depth</td>
                                <td class="num"><code>:8768</code> (5 Hz)<br><code>:8770</code> train · <code>:7860</code> UI</td>
                                <td><span class="m-ok">+25.9</span> R12 Godot score; <code>30-shot</code> T4 recovery + <span class="m-teal">+51.83</span> T0 transfer</td>
                            </tr>
                            <tr>
                                <td><strong>2. <a href="#page-4">Vision &amp; Identity</a></strong><br><span class="num">Page 04</span></td>
                                <td>17-class semantic hospital parsing, face enroll gate &amp; dual-cam patient lock</td>
                                <td><code>YOLO26n</code> v6 Golden, <code>YuNet</code> gate, <code>OSNet x0.25</code> (<code>SFace</code> eval-only)</td>
                                <td class="num"><code>:8765</code> (<code>:8781+</code> train)<br>5–30 Hz F / 10 Hz R</td>
                                <td><span class="m-ok">92.63%</span> mAP@50 (<code>5.38 ms</code>); <span class="m-ok">99%</span> escort Rank-1; <code>100%</code> <code>ha_v2</code> S-&gt;R</td>
                            </tr>
                            <tr>
                                <td><strong>3. <a href="#page-5">Audio Pipeline</a></strong><br><span class="num">Page 05</span></td>
                                <td>Noise-hardened Vietnamese ASR, clinical intent routing &amp; cached voice output</td>
                                <td><code>PhoASR</code> LoRA v2, <code>PhoBERT v2</code> (20 intents) + rules, <code>VieNeu-TTS v3</code> ONNX</td>
                                <td class="num"><code>:8766</code> STT+NLU<br><code>:8767</code> TTS (ONNX)</td>
                                <td><span class="m-ok">1.87%</span> clean / <span class="m-teal">11.05%</span> 10 dB WER; <code>99.62%</code> E2E acc; <code>1–3 ms</code> TTS hit</td>
                            </tr>
                            <tr>
                                <td><strong>4. <a href="#page-6">3D Twins &amp; Godot Sim</a></strong><br><span class="num">Page 06</span></td>
                                <td>Photorealistic Vietnamese human subjects, deterministic clock &amp; 3-floor testbeds</td>
                                <td>Apple Object Capture, <code>4.5 mm</code> SDF &#8745; VH, <code>20–52 bone</code> FK, <code>SimClock</code></td>
                                <td class="num">Godot 4.7.2 Forward+<br>30 FPS Lockstep</td>
                                <td><span class="m-ok">8 wired</span> lobby twins (+ <code>lam v8</code>); OOD <code>room_test.tscn</code></td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <figure class="plate">
                    <div class="svg-scroll">{SVG_RUNTIME_ARCH}</div>
                    <figcaption><strong>Unified Runtime Topology (<code>127.0.0.1</code>).</strong> Godot 4.7.2 owns the 3D scene, sensor rendering, and RAM-only <code>PatientIdentity</code> gallery while orchestrator-managed Python servers execute neural inference over localhost WebSockets.</figcaption>
                </figure>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Layered Deep-Dive: Single-Patient Interaction Sequence (13 Steps, Enroll -&gt; Escort -&gt; RAM Wipe) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Shows how RL search, YuNet enrollment gating, Vietnamese speech comprehension, dynamic crowd yielding (<code>excuse_me</code>), lagging-patient recovery, and ephemeral biometric reset interlock in one episode.</p>
                            <figure class="plate">
                                <div class="svg-scroll">{SVG_SEQUENCE}</div>
                                <figcaption><strong>End-to-End Episode Sequence.</strong> Every escort starts with speech-gated face+body enrollment in RAM and concludes with <code>PatientIdentity.reset()</code>.</figcaption>
                            </figure>
                        </div>
                    </details>

                    <details class="qa-row">
                        <summary>Layered Deep-Dive: Offline Data, Training &amp; Sim-to-Real Pipeline (3 Tracks) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Summarizes the offline data curation and model adaptation tracks feeding runtime deployment across CVAT golden frames, Medallion Gold speech, and 2D-to-3D lockstep RL.</p>
                            <figure class="plate">
                                <div class="svg-scroll">{SVG_OFFLINE_PIPELINE}</div>
                                <figcaption><strong>Offline Training &amp; Validation Pipeline.</strong> Three parallel engineering tracks feeding Godot runtime deployment.</figcaption>
                            </figure>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- PAGE 3: MODULE 1 — RL NAVIGATION & ENGAGEMENT             -->
            <!-- ========================================================= -->
            <section id="page-3" class="page-spread">
                <h2><span class="page-tag">Page 03</span> Module 1 · RL Navigation &amp; Engagement (Engage V3)</h2>
                <p class="prose">
                    Serving at <code>5 Hz</code> over <code>127.0.0.1:8768</code> (<code>rl_policy_server.py</code>), the navigation brain replaces expensive <code>200 deg</code> planar LiDAR with a compact <strong>59-D observation</strong> fused from 5 front-camera depth sectors (<code>86.4 deg</code> HFOV, <code>4.0 m</code>), <code>YOLO26n</code> / <code>YuNet</code> / <code>OSNet</code> detections, and short-horizon <code>local_memory.py</code> (<code>8.0 s</code> obstacle memory + patient tether). A 2-layer <code>128-&gt;128</code> Tanh PPO actor outputs continuous velocity, turning, neck tilt, and context-aware Vietnamese prompts (<code>[v, omega, head_pitch, ask]</code>).
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Checkpoint / Evaluation Tier</th>
                                <th>Environment</th>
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
                                <td><strong>EXP-01 Few-Shot: 5-shot / 15-shot on T4</strong></td>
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
                                <td><strong>EXP-01 Forgetting Audit (Post 30-shot)</strong></td>
                                <td>Seen <code>T0</code> (<code>--seed 100</code>)</td>
                                <td class="num m-ok">+14.17 ± 17.99</td>
                                <td class="num m-ok">2.33 ± 1.37</td>
                                <td class="num m-ok">2.17 ± 3.54</td>
                                <td class="num">2.83 ± 2.32</td>
                                <td class="num m-ok">3.00 (was 27.67)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['exp01_zeroshot']}" alt="EXP-01 Zero-Shot Generalization T0 vs T4" class="report-img" onclick="openModal(this.src, 'RL Figure 1: EXP-01 Zero-Shot Generalization (PPO-Sim 75% throughput retention vs PPO-Godot 43% on unseen T4)')">
                        <figcaption><strong>EXP-01 Zero-Shot Retention.</strong> Training solely on <code>T0</code> cost <code>PPO-Godot</code> <code>-57.1%</code> throughput on unseen <code>room_test.tscn</code> (<code>43%</code> retention vs <code>75%</code> for domain-randomized <code>PPO-Sim</code>).</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['exp01_fewshot']}" alt="EXP-01 Few-Shot Adaptation Curve on Unseen T4" class="report-img" onclick="openModal(this.src, 'RL Figure 2: EXP-01 Few-Shot Adaptation on Unseen T4 (0 -> 5 -> 15 -> 30-shot)')">
                        <figcaption><strong>EXP-01 Few-Shot Curve (T4).</strong> Adapting for <code>30 shifts</code> (<code>65.5k</code> steps) lifts <code>T4</code> score from <code>-5.00</code> to <code>+4.62</code> and cuts stagnation from <code>5.83</code> to <code>3.33</code>.</figcaption>
                    </figure>
                </div>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — Two-Stage RL Specialization vs. Multi-Layout Recovery</span>
                        <span class="compare-tag">EXP-01 Findings · --seed 100 · 6 x 480 s</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col bad-tint">
                            <div class="compare-k bad">Single-Layout Overfit &amp; Ask-Spam</div>
                            <div>Fine-tuning in one static building (<code>room.tscn</code>) caused brittle turn heuristics on unseen L-junctions (<code>-5.00</code>) and ask-spam loops (<code>27.67</code> wasted asks/ep) in <code>3/6</code> <code>T0</code> shifts under seed 100.</div>
                        </div>
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">30-Shot Positive Backward Transfer</div>
                            <div><code>30-shot</code> training on diverse <code>T4</code> layouts not only outperformed <code>PPO-Sim</code> on <code>T4</code> (<code>+4.62</code> vs <code>+0.64</code>), it pruned <code>T0</code> wasted asks (<code>27.67 -&gt; 3.00</code>) with <strong>+51.83 backward transfer</strong>.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Supporting Plate: Seen T0 Catastrophic Forgetting Audit (+51.83 Positive Backward Transfer) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Instead of forgetting the original hospital after adapting to <code>room_test.tscn</code>, multi-layout exposure cured brittle <code>T0</code> ask-spam loops.</p>
                            <figure class="img-plate" style="max-width:660px;">
                                <img src="{b64_map['exp01_forgetting']}" alt="EXP-01 T0 Forgetting Audit" class="report-img" onclick="openModal(this.src, 'EXP-01 T0 Catastrophic Forgetting Audit (+51.83 backward transfer)')">
                                <figcaption><strong>T0 Backward Transfer Audit.</strong> Post-adaptation evaluation on seen <code>T0</code> drops wasted asks from <code>27.67</code> to <code>3.00/ep</code>.</figcaption>
                            </figure>
                        </div>
                    </details>

                    <details class="qa-row">
                        <summary>Supervisor Q&amp;A: Why replace LiDAR with 5-sector depth, and can RL cheat with simulator ground truth? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Budget Sensor Realism:</strong> Five front sectors spanning <code>86.4 deg</code> (<code>4.0 m</code>) match a standard RGB-D depth camera footprint instead of costly <code>360 deg</code> LiDAR; rear awareness comes from <code>8 s</code> odometry-rotated <code>ObstacleMemory</code>.</li>
                                <li><strong>No Ground-Truth Leakage:</strong> Verified by <code>tests/test_disconnection_pure_vision.py</code>: Godot's <code>gt</code> dict feeds server-side reward calculation in <code>godot_reward.py</code> only, while <code>rl_policy_server.py</code> sees strictly camera detections, 5-sector depth, and odometry.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- PAGE 4: MODULE 2 — VISION & PATIENT IDENTITY              -->
            <!-- ========================================================= -->
            <section id="page-4" class="page-spread">
                <h2><span class="page-tag">Page 04</span> Module 2 · Vision &amp; Patient Identity (YOLO26n + OSNet)</h2>
                <p class="prose">
                    Serving dual Godot RGB streams (<code>640x480</code> front <code>5–30 Hz</code>, rear <code>10 Hz</code>) on <code>127.0.0.1:8765</code> (<code>yolo_server.py</code>), this module combines a custom <strong>17-class <code>YOLO26n</code> detector</strong> with a two-part re-identification design: <strong><code>YuNet</code></strong> gates frontal face enrollment on dialogue start, while <strong><code>OSNet x0.25</code></strong> generates <code>512-D</code> L2-normalized body embeddings held exclusively in Godot session RAM (<code>MAX_TEMPLATES = 8</code>) until <code>PatientIdentity.reset()</code>.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Component / Model</th>
                                <th>Eval Dataset / Protocol</th>
                                <th>Sim Performance</th>
                                <th>Real / Escort Performance</th>
                                <th>Deployment Role &amp; Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong><code>YOLO26n</code> v6 Golden</strong> (<code>5.45 MB</code>, 17 classes)</td>
                                <td><code>884</code> golden test frames (<code>3,082</code> CVAT boxes)</td>
                                <td class="num m-ok">92.63% mAP@50<br>(95.1% P / 87.6% R)</td>
                                <td class="num"><span class="m-bad">3.3%</span> (<code>ha_3a</code>) · <span class="m-bad">21.7%</span> (<code>nhat_3a</code>) · <span class="m-warn">53.3%</span> (<code>lac_3a</code>)</td>
                                <td>Active primary detector (<code>5.38 ms</code> RTX 3050; <code>YOLOv8n</code> fallback only)</td>
                            </tr>
                            <tr>
                                <td><strong><code>YOLO26n</code> COCO Pretrained</strong></td>
                                <td>Outdoor real sets (<code>ha_3a</code>, <code>nhat_3a</code>, <code>lac_3a</code>, 1–5 m)</td>
                                <td class="num m-ok">100.0% recall</td>
                                <td class="num m-ok">100.0% (<code>ha</code>, <code>nhat</code>) · 96.7% (<code>lac</code>)</td>
                                <td>Diagnostic proof that fine-tuning overfit indoor walls</td>
                            </tr>
                            <tr>
                                <td><strong><code>OSNet x0.25 MSMT17</code></strong> (<code>9.34 MB</code>, <code>512-D</code>)</td>
                                <td><code>10</code> NPCs + <code>5</code> live escorts + <code>ha_v2</code>/<code>lac</code>/<code>vuong</code>/<code>nhat</code></td>
                                <td class="num m-ok">99% (2f escort)<br>100% (<code>vuong</code> vs 28% m06)</td>
                                <td class="num m-ok">100% S-&gt;R (<code>ha_v2</code>, <code>lac</code>)<br>100% R-&gt;S (<code>lac</code>) · 82.6% (<code>v48</code>)</td>
                                <td>Active body Re-ID (cut wrong locks <code>1–49% -&gt; 0–9%</code>, <code>0%</code> FAR)</td>
                            </tr>
                            <tr>
                                <td><strong><code>YuNet</code> (<code>2023mar</code>, <code>0.23 MB</code>)</strong></td>
                                <td>Upper 50% of patient bbox (<code>score &gt;= 0.6</code>)</td>
                                <td class="num">~4 ms/frame</td>
                                <td class="num">100% (<code>manh</code>, <code>ha_v2</code> <code>&lt;=3 m</code>)</td>
                                <td>Active speech-start enrollment gate</td>
                            </tr>
                            <tr>
                                <td><strong><code>SFace</code> (<code>128-D</code> cosine, <code>38.7 MB</code>)</strong></td>
                                <td>11-way Sim&lt;-&gt;Real gallery + back-view eval</td>
                                <td class="num m-bad">0–1% back view<br>0.0% at 4–5 m</td>
                                <td class="num m-ok">100% S-&gt;R (<code>&lt;=3 m</code>)</td>
                                <td><strong>Eval-only</strong> (excluded from runtime; offline twin audit)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_gap_curves']}" alt="ha_v2 Sim-to-Real Gap Curves by Distance" class="report-img" onclick="openModal(this.src, 'Vision Figure 1: ha_v2 Sim-to-Real Gap Curves across 1–5 m camera distances')">
                        <figcaption><strong><code>ha_v2</code> Sim-to-Real Curves (1–5 m).</strong> <code>OSNet x0.25</code> holds <code>100.0% S-&gt;R</code> Rank-1 across all distances; <code>SFace</code> works within <code>&lt;=3 m</code> frontal view but fails beyond <code>3 m</code> or from behind.</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_yolo_diag']}" alt="YOLO26n Fine-Tuned vs COCO Pretrained Diagnosis" class="report-img" onclick="openModal(this.src, 'Vision Figure 2: YOLO26n Fine-Tuned (3.3% outdoor real recall) vs Pretrained (100% recall)')">
                        <figcaption><strong>Detector Domain-Overfit Diagnosis.</strong> Identical <code>YOLO26n</code> weights drop from <code>100%</code> Sim recall to <code>3.3% (2/60)</code> on outdoor <code>ha_3a</code> photos vs <code>100%</code> for COCO-pretrained weights.</figcaption>
                    </figure>
                </div>

                <figure class="img-plate">
                    <img src="{b64_map['nhat_v2_real_vs_sim_2m']}" alt="nhat_v2 Real vs Sim Vision Test Grid at 2m" class="report-img" onclick="openModal(this.src, 'Vision Figure 3: nhat_v2 Real vs. Sim 2m Multi-Angle Detection &amp; Re-ID Grid (YOLO26n FT vs Pretrained, OSNet, SFace)')">
                    <figcaption><strong>Real vs. Sim Multi-Angle Vision Example (<code>nhat_v2</code> at 2 m, 6 angles).</strong> On outdoor night photos (top row), hospital fine-tuned <code>YOLO26n FT</code> misses <code>4/6</code> views (<code>0°, ±90°, 180°</code>) while COCO-pretrained recovers them (<code>0.82–0.90</code>); inside Godot (bottom row), <code>YOLO26n FT</code> (<code>0.26–0.84</code>), <code>OSNet</code> (<code>0.49–0.60</code>), and <code>SFace</code> (<code>0.60–0.63</code> at <code>±45°</code>) fire consistently.</figcaption>
                </figure>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — Body Re-ID Transfer vs. Detector Background Overfit</span>
                        <span class="compare-tag">Confirmed across ha_v2, nhat_v2 &amp; lac Benchmarks</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Full-Body OSNet Transfers Cleanly</div>
                            <div><code>OSNet x0.25</code> achieves <code>99%</code> live 2-frame escort Rank-1 and <code>100% Sim-&gt;Real</code> Rank-1 on <code>ha_v2</code>, <code>vuong</code>, and <code>lac</code> (including <code>100%</code> rear <code>180 deg</code> &amp; <code>100% Real-&gt;Sim</code> on <code>lac</code>, <code>0.0%</code> FAR).</div>
                        </div>
                        <div class="compare-col bad-tint">
                            <div class="compare-k bad">Gap: Indoor-Only Detector Overfitting</div>
                            <div>Three outdoor sets (<code>ha_3a 3.3%</code>, <code>nhat_3a 21.7%</code>, <code>lac_3a 53.3%</code> with <code>0%</code> rear <code>180 deg</code>) confirm <code>YOLO26n FT</code> memorized indoor hallway backgrounds. Fix: mix COCO/CrowdHuman background replay in dataset v7.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Supervisor Q&amp;A: Why is SFace disabled during hospital runtime, and how is Decree 13/2023 privacy enforced? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Why Exclude SFace at Runtime:</strong> During escorting, the <code>10 Hz</code> rear camera sees the patient's back at <code>2–5 m</code>—where face recall drops to <code>0–1%</code> (<code>0.0%</code> beyond <code>3 m</code>). Full-body <code>OSNet x0.25</code> sustains <code>94–99%</code> accuracy across all view angles. <code>SFace</code> remains offline strictly to benchmark facial likeness of 3D scanned twins.</li>
                                <li><strong>Zero Biometric Storage:</strong> <code>yolo_server.py</code> never writes images or vectors to disk; Godot <code>PatientIdentity</code> keeps up to 8 session templates strictly in RAM and deletes them immediately via <code>reset()</code> at escort completion.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- PAGE 5: MODULE 3 — AUDIO PIPELINE (ASR, NLU & TTS)        -->
            <!-- ========================================================= -->
            <section id="page-5" class="page-spread">
                <h2><span class="page-tag">Page 05</span> Module 3 · Audio Pipeline (PhoASR, PhoBERT NLU &amp; VieNeu-TTS)</h2>
                <p class="prose">
                    Operating across two localhost microservices—<code>stt_server.py</code> (<code>:8766</code>) and torch-free <code>tts_server.py</code> (<code>:8767</code>, <code>.venv-tts</code>)—the spoken HRI stack pairs noise-hardened <strong><code>PhoASR-whisper-small</code> LoRA v2</strong> with a hybrid <strong><code>emergency_rule</code> + <code>PhoBERT-base-v2</code> 20-intent classifier</strong> (<code>underthesea</code> segmentation, <code>slots.py</code> grounding), and speaks strictly from <strong>83 closed clinical templates</strong> synthesized via <strong><code>VieNeu-TTS v3 Turbo</code> ONNX</strong> with deterministic SHA-1 audio caching.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Evaluation Tier (Gold Test <code>N=265</code>, 5 Unseen Spk)</th>
                                <th>ASR WER (Base -&gt; LoRA v2)</th>
                                <th>PhoBERT v2 NLU Acc</th>
                                <th>E2E Policy Acc</th>
                                <th>ASR + NLU Latency (FP16)</th>
                                <th>TTS Cache Hit</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong>Ground Truth Text (<code>gt_clean</code>)</strong></td>
                                <td class="num">0.00%</td>
                                <td class="num m-ok">99.25% (F1 99.35%)</td>
                                <td class="num m-ok">100.00%</td>
                                <td class="num">30.5 ms (NLU only)</td>
                                <td class="num" rowspan="4"><strong>1–3 ms</strong> hit<br>(<code>74</code> pre-cached WAVs;<br>2.2% norm RT WER)</td>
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
                        <img src="{b64_map['wer_vs_snr']}" alt="STT WER vs SNR Degradation" class="report-img" onclick="openModal(this.src, 'Audio Figure 1: STT WER vs SNR and Hospital Noise Type (motivating LoRA v2 2-stage dynamic augmentation)')">
                        <figcaption><strong>Acoustic WER vs. SNR.</strong> Phase-1 degradation under babble/white noise motivated LoRA v2 dynamic babble + distance + pitch training (cutting 10 dB WER from <code>40.78%</code> to <code>11.05%</code>).</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['nlu_f1_vs_snr']}" alt="NLU Macro-F1 vs SNR Comparison" class="report-img" onclick="openModal(this.src, 'Audio Figure 2: NLU Macro-F1 vs SNR across acoustic noise levels (Rule Engine vs PhoBERT)')">
                        <figcaption><strong>NLU Macro-F1 vs. SNR.</strong> Combining deterministic emergency rules with <code>PhoBERT v2</code> (<code>thr=0.35</code>) sustains <code>93.21%</code> intent accuracy under heavy corridor babble.</figcaption>
                    </figure>
                </div>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — Closed Clinical Safety vs. Pending Branch Sync</span>
                        <span class="compare-tag">policy.py (83 Responses) · feat/asr-v1-integration</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Zero-Hallucination Guardrails</div>
                            <div><code>emergency_rule</code> overrides neural weights on urgency cues (<code>cap_cuu</code>), <code>slots.py</code> rejects nonexistent room numbers, and closed templates guarantee <code>~100%</code> cached <code>1–3 ms</code> speech output.</div>
                        </div>
                        <div class="compare-col warn-tint">
                            <div class="compare-k warn">Open Sync &amp; Demographic Gaps</div>
                            <div>Local LoRA v2 weights exist on disk, while <code>voice/config.py</code> on <code>antigravity</code> still loads legacy Full-FT weights (LoRA v2 wiring lives on <code>feat/asr-v1-integration</code>); pediatric speech relies on pitch-shift augmentation.</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Supervisor Q&amp;A: Why use an 83-template closed policy instead of a Vietnamese LLM? And how is speech PII handled? {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>Zero Medical Hallucination:</strong> Generative LLMs risk inventing non-existent clinic rooms or giving unauthorized medical advice. Grounding PhoBERT outputs through <code>slots.py</code> against <code>hospital_map.json</code> (33 keys) guarantees clinical accuracy and enables offline <code>1–3 ms</code> WAV caching.</li>
                                <li><strong>Log Hygiene &amp; Resiliency:</strong> Neither <code>stt_server.py</code> nor <code>tts_server.py</code> logs raw patient transcripts/responses at <code>INFO</code> level; cold CPU VieNeu ONNX synthesis (<code>~2.0 s</code>) only fires on cache misses and falls back gracefully to Godot subtitles on timeout.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <!-- ========================================================= -->
            <!-- PAGE 6: MODULE 4 — 3D REAL-HUMAN DIGITAL TWINS & GODOT    -->
            <!-- ========================================================= -->
            <section id="page-6" class="page-spread">
                <h2><span class="page-tag">Page 06</span> Module 4 · 3D Real-Human Scanned Twins &amp; Godot 4.7.2</h2>
                <p class="prose">
                    Because stock Rocketbox NPCs lack realistic Vietnamese facial structure and clothing textures, teammates were scanned from two <code>360 deg</code> smartphone clips (<code>&lt;name&gt;_1.mp4</code> face + <code>&lt;name&gt;_2.mp4</code> full body) using Apple Object Capture, FaceScape TU head fitting, <strong><code>4.5 mm</code> <code>SDF &#8745; Visual Hull</code> gap carving</strong> (<code>reconstruct_gaps.py</code>), and <strong>20-bone Rocketbox anatomical FK skinning</strong> inside a deterministic <code>SimClock</code> Godot 4.7.2 testbed spanning seen (<code>room.tscn</code>) and unseen OOD (<code>room_test.tscn</code>) 3-floor hospitals.
                </p>

                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Twin ID / Scene</th>
                                <th>Subject &amp; Godot Node</th>
                                <th>Mesh Topology (Body / Head / Bones)</th>
                                <th>Verified Geometric &amp; Rig Gates</th>
                                <th>Sim-to-Real / Simulation Highlight</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td><strong><code>patient_m02</code></strong></td>
                                <td>Huy · <code>Main/Human</code> (legacy)</td>
                                <td class="num">115,746v / 27,349v / 51b</td>
                                <td>First prototype digital twin</td>
                                <td>Early lobby subject validation</td>
                            </tr>
                            <tr>
                                <td><strong><code>human_m06</code> (v48)</strong></td>
                                <td>Nhat Sgod · <code>Patient_07</code> (<code>#1031</code>)</td>
                                <td class="num">60,297v / 8,947v / 20b</td>
                                <td><code>neck_gap p95 7.156 mm</code> · 0% bleed</td>
                                <td><code>OSNet</code> <span class="m-ok">82.6% S-&gt;R</span> · <code>SFace</code> <span class="m-ok">94.1%</span> (1–3 m)</td>
                            </tr>
                            <tr>
                                <td><strong><code>tien_v2</code></strong></td>
                                <td>Tien · <code>Patient_06</code> (<code>#1030</code>)</td>
                                <td class="num">77,868v / 27,349v / 20b</td>
                                <td><code>neck_ratio [1.02, 1.16, 1.09]</code></td>
                                <td>Unified <code>@export twin_id</code> loader</td>
                            </tr>
                            <tr>
                                <td><strong><code>thuan</code> (v7)</strong></td>
                                <td>Thuan · <code>Patient_08</code> (<code>#1032</code>)</td>
                                <td class="num">55,723v / 27,813v / 20b</td>
                                <td>Neck gap p95 <span class="m-ok">0.402 mm</span>; glasses <code>12.0 mm</code></td>
                                <td><code>SFace</code> <span class="m-ok">100% S-&gt;R</span> / 92.3% R-&gt;S; 0 stray</td>
                            </tr>
                            <tr>
                                <td><strong><code>ha_v2</code></strong></td>
                                <td>Ha · <code>Patient_09</code> (<code>#1033</code>)</td>
                                <td class="num">59,036v / 27,349v / 20b</td>
                                <td>VH <span class="m-ok">1.70 px</span>; ICP <span class="m-ok">2.14 mm</span>; 0 leg-on-shirt</td>
                                <td><code>OSNet</code> <span class="m-ok">100% S-&gt;R</span>; <code>450/450</code> clean video</td>
                            </tr>
                            <tr>
                                <td><strong><code>vuong</code></strong></td>
                                <td>Vuong · <code>Patient_10</code> (<code>#1034</code>)</td>
                                <td class="num"><code>m06</code> body + 27,157v <code>ScanHead</code></td>
                                <td>3-bone skinned neck (<code>30/45 deg</code> flex PASS)</td>
                                <td><code>OSNet</code> <span class="m-ok">100% Rank-1</span> (vs <code>28%</code> bare <code>m06</code>)</td>
                            </tr>
                            <tr>
                                <td><strong><code>nhat_v2</code></strong></td>
                                <td>Nhat v2 · <code>Patient_11</code> (<code>#1035</code>)</td>
                                <td class="num">218,194v / 27,349v / <strong>52b</strong></td>
                                <td><strong>30 finger + 2 toe</strong> · <code>0.0000 m</code> floor</td>
                                <td><code>OSNet</code> 60% S-&gt;R (<code>100%</code> @ 3m) · <code>SFace</code> <code>0.614</code> @ 2m</td>
                            </tr>
                            <tr>
                                <td><strong><code>lac</code></strong></td>
                                <td>Lac · <code>Patient_12</code> (<code>#1036</code>)</td>
                                <td class="num">235,301v / 9,813v (4K) / <strong>52b</strong></td>
                                <td>Real sleeves + arms · <strong>30 finger + 2 toe</strong></td>
                                <td><code>OSNet</code> <span class="m-ok">100% S-&gt;R &amp; 100% R-&gt;S</span> (<code>0%</code> FAR)</td>
                            </tr>
                            <tr>
                                <td><strong><code>lam</code> (v8 showcase)</strong></td>
                                <td>Lam · <code>lam/v8</code> artifacts</td>
                                <td class="num">Watertight flank &amp; hem + 4K head</td>
                                <td><code>450/450</code> frames (<code>lam_3d_godot.mp4</code>)</td>
                                <td>New <code>v8</code> build; awaiting scene wiring &amp; Re-ID eval</td>
                            </tr>
                            <tr>
                                <td><strong><code>room.tscn</code> vs <code>room_test.tscn</code></strong></td>
                                <td>Seen <code>T0</code> vs Unseen OOD <code>T4</code></td>
                                <td class="num"><code>24x18 m</code> vs <code>26x22 m</code> (33 keys)</td>
                                <td><code>SimClock</code> lockstep (<code>30 s</code> timeout)</td>
                                <td>Straight corridor vs L/T-junction + 6 walkers</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <div class="plate-grid">
                    <figure class="img-plate">
                        <img src="{b64_map['ha_v2_preview']}" alt="ha_v2 10-Panel Digital Twin Preview" class="report-img" onclick="openModal(this.src, '3D Twin Figure 1: ha_v2 (Patient_09) multi-angle Godot preview — 1.70 px Visual Hull error, 2.14 mm ICP, zero shirt bleed')">
                        <figcaption><strong><code>ha_v2</code> Multi-Angle Audit (<code>Patient_09</code>).</strong> Reconstructed with <code>4.5 mm SDF &#8745; VH</code> carving, UV hem cleanup (0 dark bleed texels), and isolated Pelvis weights (<code>0.0000</code> thigh pull).</figcaption>
                    </figure>
                    <figure class="img-plate">
                        <img src="{b64_map['view_3d_sim']}" alt="Training Hospital 3D Lobby View" class="report-img" onclick="openModal(this.src, '3D Sim Figure 2: Training Hospital room.tscn (Seen T0, 5 wired real-human lobby twins + 3-floor straight corridor)')">
                        <figcaption><strong>Godot 4.7.2 Training Hospital (<code>room.tscn</code>).</strong> Hosts all 5 real-human lobby digital twins under deterministic <code>SimClock</code> lockstep across 3 floors.</figcaption>
                    </figure>
                </div>

                <h3>Additional AI Human Mesh Examples (6-Angle Real vs. Sim &amp; Rigged Front View)</h3>
                <figure class="img-plate">
                    <img src="{b64_map['twin_sim_vs_real_2m_grid']}" alt="Real 2m vs Sim v3.0 2m 6-Angle AI Human Mesh Comparison" class="report-img" onclick="openModal(this.src, 'AI Human Mesh Example 1: Real 2m reference photos (top) vs Sim v3.0 2m scanned digital twin in Godot corridor (bottom) across 0°, ±45°, ±90°, 180°')">
                    <figcaption><strong>Real <code>2 m</code> vs. <code>Sim v3.0 2 m</code> 6-Angle Digital Twin Comparison.</strong> Compares real capture subjects (top row) against the Godot-rigged AI human mesh across <code>v+0</code>, <code>±45°</code>, <code>±90°</code>, and <code>v+180°</code>.</figcaption>
                </figure>
                <figure class="img-plate" style="margin-top: 16px;">
                    <img src="{b64_map['twin_sim_rig_2m_front']}" alt="Sim rig 2m v+0 AI Human Mesh Front View" class="report-img" style="max-width: 340px; margin: 0 auto;" onclick="openModal(this.src, 'AI Human Mesh Example 2: Sim rig 2m v+0 front portrait inside the Godot hospital corridor')">
                    <figcaption><strong>Rigged AI Human Mesh Front Render (<code>Sim rig 2m v+0</code>).</strong> Close-up Godot corridor verification showing facial reconstruction, glasses standoff, and <code>20-bone</code> FK clothing silhouette alignment.</figcaption>
                </figure>

                <div class="compare-strip">
                    <div class="compare-head">
                        <span class="compare-title">Core Trade-Off — 4.5 mm SDF∩VH Texture Preservation vs. Voxel Remeshing</span>
                        <span class="compare-tag">reconstruct_gaps.py vs. remesh_body.py</span>
                    </div>
                    <div class="compare-cols">
                        <div class="compare-col warn-tint">
                            <div class="compare-k warn">Rejected: Full 7 mm Voxel Remeshing</div>
                            <div>Full-body Marching Cubes (<code>remesh_body.py</code>) sealed photogrammetry webbing in armpits/thighs cleanly, but blurred <code>4K</code> cloth UVs (stripes, pockets, collars) crucial to OSNet Re-ID.</div>
                        </div>
                        <div class="compare-col ok-tint">
                            <div class="compare-k ok">Selected: 4.5 mm SDF ∩ Visual Hull</div>
                            <div>Intersecting <code>SDF(M_OC) &#8745; Visual Hull</code> keeps <strong>~95%</strong> of original vertices and UV pixels intact while carving crisp silhouette gaps (<code>1.70 px</code> error on <code>ha_v2</code>).</div>
                        </div>
                    </div>
                </div>

                <div class="qa-stack">
                    <details class="qa-row">
                        <summary>Supporting Plate: Unseen OOD Test Hospital Top-Down Layout (room_test.tscn, T4) {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <p>Procedurally alters corridor topology (L-shape / T-junction + lobby island loop), relocates elevators, and deploys 6 dynamic walkers while keeping identical <code>hospital_map.json</code> keys.</p>
                            <figure class="img-plate" style="max-width:660px;">
                                <img src="{b64_map['view_3d_test_topdown']}" alt="Unseen Test Hospital Top-Down Layout" class="report-img" onclick="openModal(this.src, 'Unseen OOD Test Hospital room_test.tscn Top-Down Architectural Layout')">
                                <figcaption><strong>Unseen OOD Hospital (<code>T4</code> Top-Down).</strong> Used across all <code>EXP-01</code> zero-shot and few-shot generalization experiments.</figcaption>
                            </figure>
                        </div>
                    </details>

                    <details class="qa-row">
                        <summary>Supervisor Q&amp;A: Top 3 Engineering Gaps Before Physical Hospital Chassis Deployment {ICON_CHEVRON}</summary>
                        <div class="qa-body">
                            <ul>
                                <li><strong>1. Detector Background Replay:</strong> Mix COCO/CrowdHuman real human backgrounds into <code>YOLO26n/26s</code> (dataset v7) training to eliminate the <code>3.3%</code> outdoor <code>ha_3a</code> recall drop.</li>
                                <li><strong>2. Multi-Layout RL &amp; Physical RGB-D:</strong> Train <code>train_godot_v3.py</code> across multiple procedural hospital layouts simultaneously and connect physical RealSense / Depth Anything V2 sectors in place of Godot depth rays.</li>
                                <li><strong>3. Merge FP16 LoRA v2 STT &amp; Pediatric Audio:</strong> Merge <code>feat/asr-v1-integration</code> onto <code>antigravity</code> for <code>562.8 ms</code> CUDA FP16 voice latency and collect genuine child speech beyond pitch-shift augmentation.</li>
                            </ul>
                        </div>
                    </details>
                </div>
            </section>

            <footer class="doc-footer">
                <div>Generated by <code>scripts/report/build_end_to_end_html_report.py</code> · Sources: <code>docs/reports/00</code>–<code>05</code> &amp; live Godot captures</div>
                <div>100% Offline Standalone 6-Page Monograph · Impeccable Read-Mode</div>
            </footer>
        </article>
    </div>

    <!-- Interactive Lightbox Modal -->
    <div id="imageModal" class="modal" onclick="closeModal()">
        <button class="modal-close" type="button" onclick="closeModal()" aria-label="Close zoomed figure">{ICON_CLOSE}</button>
        <img class="modal-content" id="modalImg" alt="Zoomed visual plate">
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

    # 3. Craft-floor automated checks on CSS & chrome
    css_block = html_content.split("<style>", 1)[1].split("</style>", 1)[0]
    assert "-webkit-background-clip" not in css_block, "Craft floor ban: gradient text CSS present"
    assert "backdrop-filter" not in css_block, "Craft floor ban: decorative blur CSS present"
    thick_borders = re.findall(r"border-(?:left|right):\s*[2-9]\d*px", css_block)
    assert not thick_borders, f"Craft floor ban: thick colored left/right border found: {thick_borders}"
    assert html_content.count('class="diagram-svg"') == 3, "Expected 3 inline SVG diagrams"
    assert html_content.count('class="page-spread"') == 6, "Expected 6 page spreads"

    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_content, encoding="utf-8")
    size_mb = OUTPUT_HTML.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] 6-Page Monograph HTML generated: {OUTPUT_HTML}")
    print(
        f"File Size: {size_mb:.2f} MB | Data-URI Images: {len([s for s in validator.img_srcs if s])} "
        f"| Inline SVGs: 3 | Page Spreads: 6 | Craft Floor & Syntax: PASS"
    )


if __name__ == "__main__":
    build_executive_report()
