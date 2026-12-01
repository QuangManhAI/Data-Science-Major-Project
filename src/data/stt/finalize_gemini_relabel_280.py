"""Merge Neon->Carbon +1.0s-padded audit of 280 likely_clean clips (250 wer>0 + 30 zero-WER spot-check).

Outputs:
  - data/audio/artifacts/triage/gemini_relabel_280.json
  - data/audio/artifacts/triage/gemini_relabel_280.csv
  - data/audio/silver/manifests/silver_master_manifest.csv (updates ONLY the 280 audited rows)
  - data/audio/artifacts/triage/spotcheck_zero_wer_30.html

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/finalize_gemini_relabel_280.py
"""

from __future__ import annotations

import base64
import csv
import difflib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
TRIAGE_DIR = REPO / "data" / "audio" / "artifacts" / "triage"

DEFAULT_SCRATCH = Path(
    r"C:\Users\TDV\.gemini\antigravity-cli\brain\82a5ba25-8154-4703-993b-7823e57fcaf3\scratch"
)
INPUT_JSON = DEFAULT_SCRATCH / "relabel_280_input.json"
SHARD_DIR = DEFAULT_SCRATCH / "relabel_280_shards"
ESCALATION_JSON = DEFAULT_SCRATCH / "carbon_280_escalation_queue.json"

OUT_280_JSON = TRIAGE_DIR / "gemini_relabel_280.json"
OUT_280_CSV = TRIAGE_DIR / "gemini_relabel_280.csv"
OUT_SPOT30_HTML = TRIAGE_DIR / "spotcheck_zero_wer_30.html"


def norm_words(text: str) -> list[str]:
    """Normalize Vietnamese text into lowercase words stripped of punctuation."""
    s = (text or "").lower().strip()
    s = re.sub(r"[.,?!\"'()\[\]{}:;\-—–]+", " ", s)
    return s.split()


def norm_cmp(text: str) -> str:
    """Normalize Vietnamese text into a canonical comparable string."""
    return " ".join(norm_words(text))


def word_sim(a: str, b: str) -> float:
    """Compute word-level sequence similarity ratio between two strings."""
    wa, wb = norm_words(a), norm_words(b)
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return difflib.SequenceMatcher(None, wa, wb).ratio()


def load_shards(prefix: str) -> dict[str, dict]:
    """Load and deduplicate all shard JSON files for a given model prefix."""
    out: dict[str, dict] = {}
    for p in sorted(SHARD_DIR.glob(f"{prefix}_shard_*.json")):
        for obj in json.loads(p.read_text(encoding="utf-8")):
            out[obj["sample_id"]] = obj
    return out


def render_spotcheck_html(items: list[dict]) -> str:
    """Render standalone dark-mode HTML spot-checker for the 30 zero-WER consensus clips."""
    data_json = json.dumps(items, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Zero-WER Consensus Spot-Check 30 — Human Verification</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --card-2: #263449; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ position: sticky; top: 0; z-index: 20; background: rgba(15, 23, 42, 0.96); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 14px 20px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 1.22rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }}
  .rules {{ background: #172554; border: 1px solid #1d4ed8; border-radius: 10px; padding: 10px 14px; font-size: 0.87rem; margin: 8px 0; }}
  .rules strong {{ color: #93c5fd; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; }}
  button {{ cursor: pointer; border: 1px solid var(--border); background: var(--card-2); color: var(--text); padding: 7px 12px; border-radius: 8px; font-size: 0.85rem; font-weight: 600; transition: 0.15s; }}
  button:hover {{ filter: brightness(1.12); }}
  button.primary {{ background: #0284c7; border-color: #38bdf8; }}
  button.success {{ background: #15803d; border-color: #22c55e; }}
  button.danger {{ background: #b91c1c; border-color: #ef4444; }}
  button.active-tab {{ background: #334155; border-color: var(--accent); color: var(--accent); }}
  .progress-pill {{ background: var(--card-2); border: 1px solid var(--border); padding: 5px 12px; border-radius: 999px; font-size: 0.84rem; }}
  main {{ padding: 16px 20px 60px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
  .card.st-CONFIRMED {{ border-left: 5px solid var(--green); }}
  .card.st-EDITED {{ border-left: 5px solid var(--accent); }}
  .card.st-UNUSABLE_AUDIO {{ border-left: 5px solid var(--red); }}
  .card.st-PENDING {{ border-left: 5px solid var(--amber); }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; background: var(--card-2); color: var(--muted); border: 1px solid var(--border); }}
  .badge.model {{ color: var(--accent); border-color: #0369a1; background: #0c4a6e; }}
  .badge.st-CONFIRMED {{ color: #86efac; border-color: #22c55e; background: #14532d; }}
  .badge.st-EDITED {{ color: #7dd3fc; border-color: #38bdf8; background: #0c4a6e; }}
  .badge.st-UNUSABLE_AUDIO {{ color: #fca5a5; border-color: #ef4444; background: #7f1d1d; }}
  .badge.st-PENDING {{ color: #fde68a; border-color: #f59e0b; background: #78350f; }}
  .audio-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }}
  audio {{ flex: 1; min-width: 260px; height: 38px; }}
  .ref-box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin-bottom: 10px; font-size: 0.85rem; }}
  .ref-box div {{ margin: 3px 0; }}
  .lbl-tag {{ color: var(--muted); font-weight: 600; display: inline-block; min-width: 145px; }}
  textarea {{ width: 100%; min-height: 56px; padding: 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); font-size: 1rem; font-family: inherit; resize: vertical; }}
  textarea:focus {{ outline: 2px solid var(--accent); border-color: var(--accent); }}
  input[type="text"] {{ width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); font-size: 0.86rem; margin-top: 8px; }}
  .card-actions {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }}
  .muted {{ color: var(--muted); font-size: 0.81rem; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>
      <span>Zero-WER Consensus Spot-Check 30 — Human Verification</span>
      <span class="progress-pill" id="progPill">0 / 30 checked</span>
    </h1>
    <div class="rules">
      <strong>30-Sample Audit of the 730 Zero-WER Pool (Script == PhoASR == Gemini):</strong>
      Confirm whether the recording truly matches the script verbatim (no hidden fillers, spoken digit mismatches, or cut words). Click <strong>&#10003; Confirm</strong>, edit &amp; click <strong>&#9998; Edit</strong>, or click <strong>&#10005; Unusable Audio</strong>, then export <code>human_spotcheck_30.json</code>.
    </div>
    <div class="toolbar">
      <button class="active-tab" onclick="setFilter('ALL', this)">All (<span id="cntAll">30</span>)</button>
      <button onclick="setFilter('PENDING', this)">Pending (<span id="cntPend">30</span>)</button>
      <button onclick="setFilter('CONFIRMED', this)">Confirmed (<span id="cntConf">0</span>)</button>
      <button onclick="setFilter('EDITED', this)">Edited (<span id="cntEdit">0</span>)</button>
      <button onclick="setFilter('UNUSABLE_AUDIO', this)">Unusable (<span id="cntUn">0</span>)</button>
      <span style="flex:1"></span>
      <input type="file" id="importFile" accept=".json" style="display:none" onchange="importJSON(event)">
      <button onclick="document.getElementById('importFile').click()">Import JSON</button>
      <button class="primary" onclick="exportJSON()">Export human_spotcheck_30.json</button>
    </div>
  </div>
</header>
<main class="wrap" id="cards"></main>
<script>
const STORAGE_KEY = "robo_hospital_spotcheck_zero_wer_30_v1";
const ITEMS = {data_json};
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let currentFilter = "ALL";

function initState() {{
  for (const it of ITEMS) {{
    if (!state[it.spot_id]) {{
      state[it.spot_id] = {{
        human_label: it.gemini_label,
        qa_verdict: "PENDING",
        notes: ""
      }};
    }}
  }}
  saveState();
}}

function saveState() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateCounts();
}}

function updateCounts() {{
  let conf = 0, edit = 0, un = 0, pend = 0;
  for (const it of ITEMS) {{
    const st = state[it.spot_id]?.qa_verdict || "PENDING";
    if (st === "CONFIRMED") conf++;
    else if (st === "EDITED") edit++;
    else if (st === "UNUSABLE_AUDIO") un++;
    else pend++;
  }}
  const done = conf + edit + un;
  const pct = done ? ((conf / done) * 100).toFixed(1) : "0.0";
  document.getElementById("cntAll").textContent = ITEMS.length;
  document.getElementById("cntPend").textContent = pend;
  document.getElementById("cntConf").textContent = conf;
  document.getElementById("cntEdit").textContent = edit;
  document.getElementById("cntUn").textContent = un;
  document.getElementById("progPill").textContent =
    `${{done}} / ${{ITEMS.length}} checked | Agreement Rate: ${{conf}}/${{done}} (${{pct}}%)`;
}}

function setFilter(f, btn) {{
  currentFilter = f;
  document.querySelectorAll(".toolbar button").forEach(b => b.classList.remove("active-tab"));
  btn.classList.add("active-tab");
  render();
}}

function playClip(id, rate) {{
  const el = document.getElementById("aud_" + id);
  document.querySelectorAll("audio").forEach(a => {{ if (a !== el) a.pause(); }});
  el.playbackRate = rate;
  el.currentTime = 0;
  el.play();
}}

function onTextEdit(id, val) {{
  state[id].human_label = val;
  saveState();
}}

function onNoteEdit(id, val) {{
  state[id].notes = val;
  saveState();
}}

function setVerdict(id, verdict) {{
  const it = ITEMS.find(x => x.spot_id === id);
  const ta = document.getElementById("ta_" + id);
  if (verdict === "UNUSABLE_AUDIO") {{
    state[id].qa_verdict = "UNUSABLE_AUDIO";
    state[id].human_label = "";
    ta.value = "";
  }} else if (verdict === "CONFIRMED") {{
    ta.value = it.gemini_label;
    state[id].human_label = it.gemini_label;
    state[id].qa_verdict = "CONFIRMED";
  }} else {{
    const cur = ta.value.trim();
    state[id].human_label = cur;
    state[id].qa_verdict = (cur === it.gemini_label.trim()) ? "CONFIRMED" : "EDITED";
  }}
  saveState();
  render();
}}

function exportJSON() {{
  const out = ITEMS.map(it => {{
    const s = state[it.spot_id];
    return {{
      spot_id: it.spot_id,
      sample_id: it.sample_id,
      gemini_model: it.final_model,
      gemini_status: it.gemini_status,
      script_reference: it.script_reference,
      phoasr_prediction: it.phoasr_prediction,
      gemini_label: it.gemini_label,
      human_label: (s.human_label || "").trim(),
      qa_verdict: s.qa_verdict,
      notes: (s.notes || "").trim(),
      verified_at: new Date().toISOString()
    }};
  }});
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "human_spotcheck_30.json";
  a.click();
  URL.revokeObjectURL(url);
}}

function importJSON(evt) {{
  const file = evt.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const arr = JSON.parse(reader.result);
      for (const r of arr) {{
        if (r.spot_id && state[r.spot_id]) {{
          state[r.spot_id] = {{
            human_label: r.human_label ?? state[r.spot_id].human_label,
            qa_verdict: r.qa_verdict || "PENDING",
            notes: r.notes || ""
          }};
        }}
      }}
      saveState();
      render();
    }} catch (e) {{
      alert("Invalid JSON file: " + e.message);
    }}
  }};
  reader.readAsText(file, "utf-8");
}}

function escapeHtml(s) {{
  return String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}}

function render() {{
  const root = document.getElementById("cards");
  root.innerHTML = "";
  for (const it of ITEMS) {{
    const s = state[it.spot_id];
    if (currentFilter !== "ALL" && s.qa_verdict !== currentFilter) continue;
    const card = document.createElement("div");
    card.className = `card st-${{s.qa_verdict}}`;
    card.innerHTML = `
      <div class="card-head">
        <div>
          <strong>${{escapeHtml(it.spot_id)}}</strong>
          <span class="badge model">${{escapeHtml(it.final_model)}} | ${{escapeHtml(it.gemini_status)}} (conf=${{it.confidence}})</span>
          <span class="badge">mode=${{escapeHtml(it.recording_mode)}}</span>
          <span class="badge">${{escapeHtml(it.qa_flags || "no_flags")}}</span>
        </div>
        <span class="badge st-${{s.qa_verdict}}">${{escapeHtml(s.qa_verdict)}}</span>
      </div>
      <div class="audio-row">
        <audio id="aud_${{it.spot_id}}" controls preload="none" src="${{it.audio_b64}}"></audio>
        <button onclick="playClip('${{it.spot_id}}', 1.0)">Replay 1.0x</button>
        <button onclick="playClip('${{it.spot_id}}', 0.8)">Slow 0.8x</button>
      </div>
      <div class="ref-box">
        <div><span class="lbl-tag">Script Reference:</span> <strong>${{escapeHtml(it.script_reference)}}</strong></div>
        <div><span class="lbl-tag">PhoASR Prediction:</span> <span style="color:#93c5fd">${{escapeHtml(it.phoasr_prediction)}}</span></div>
      </div>
      <textarea id="ta_${{it.spot_id}}" oninput="onTextEdit('${{it.spot_id}}', this.value)">${{escapeHtml(s.human_label)}}</textarea>
      <input type="text" value="${{escapeHtml(s.notes)}}" oninput="onNoteEdit('${{it.spot_id}}', this.value)" placeholder="Optional notes...">
      <div class="card-actions">
        <button class="success" onclick="setVerdict('${{it.spot_id}}', 'CONFIRMED')">&#10003; Confirm</button>
        <button class="primary" onclick="setVerdict('${{it.spot_id}}', 'EDITED')">&#9998; Edit</button>
        <button class="danger" onclick="setVerdict('${{it.spot_id}}', 'UNUSABLE_AUDIO')">&#10005; Unusable Audio</button>
        <span class="muted" style="margin-left:auto">${{escapeHtml(it.sample_id)}}</span>
      </div>
    `;
    root.appendChild(card);
  }}
  updateCounts();
}}

initState();
render();
</script>
</body>
</html>
"""


def main() -> None:
    inputs = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    input_by_id = {it["sample_id"]: it for it in inputs}
    escalations = {
        r["sample_id"]: r["reasons"]
        for r in json.loads(ESCALATION_JSON.read_text(encoding="utf-8"))
    }

    neon = load_shards("neon")
    carbon = load_shards("carbon")
    assert set(neon) == set(input_by_id), f"Neon mismatch: {len(neon)} vs {len(input_by_id)}"
    assert set(carbon) == set(escalations), f"Carbon mismatch: {len(carbon)} vs {len(escalations)}"

    merged_list: list[dict] = []
    merged_by_id: dict[str, dict] = {}
    for it in inputs:
        sid = it["sample_id"]
        n = neon[sid]
        c = carbon.get(sid)
        chosen = c if c is not None else n
        final_model = "carbon_pad1s" if c is not None else "neon_pad1s"
        corr = "" if chosen["status"] == "UNUSABLE_AUDIO" else chosen["corrected_label"]
        sim_ph = round(word_sim(corr, it["phoasr_prediction"]), 4)
        sim_sc = round(word_sim(corr, it["script_reference"]), 4)

        rec = {
            "sample_id": sid,
            "pool": it["pool"],
            "audio_path": it["audio_path"],
            "recording_mode": it["recording_mode"],
            "qa_flags": it["qa_flags"],
            "auto_triage": it["auto_triage"],
            "wer_vs_script_phoasr": it["wer_vs_script"],
            "script_reference": it["script_reference"],
            "phoasr_prediction": it["phoasr_prediction"],
            "final_model": final_model,
            "detected_transcription": chosen["detected_transcription"],
            "corrected_label": corr,
            "has_mismatch": chosen["has_mismatch"],
            "status": chosen["status"],
            "confidence": chosen["confidence"],
            "errors": chosen.get("errors", []),
            "uncertain_segments": chosen.get("uncertain_segments", []),
            "word_sim_vs_phoasr": sim_ph,
            "word_sim_vs_script": sim_sc,
            "escalated_to_carbon": c is not None,
            "escalation_reasons": escalations.get(sid, []),
            "neon_corrected_label": n["corrected_label"],
            "neon_status": n["status"],
            "neon_confidence": n["confidence"],
            "carbon_corrected_label": c["corrected_label"] if c else "",
            "carbon_status": c["status"] if c else "",
            "carbon_confidence": c["confidence"] if c else "",
        }
        merged_list.append(rec)
        merged_by_id[sid] = rec

    assert len(merged_by_id) == 280
    TRIAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_280_JSON.write_text(json.dumps(merged_list, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_fields = [
        "sample_id", "pool", "audio_path", "recording_mode", "qa_flags", "auto_triage",
        "wer_vs_script_phoasr", "script_reference", "phoasr_prediction", "final_model",
        "detected_transcription", "corrected_label", "has_mismatch", "status", "confidence",
        "word_sim_vs_phoasr", "word_sim_vs_script", "escalated_to_carbon",
        "escalation_reasons_json", "errors_json", "uncertain_segments_json",
        "neon_corrected_label", "neon_status", "neon_confidence",
        "carbon_corrected_label", "carbon_status", "carbon_confidence",
    ]
    with OUT_280_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in merged_list:
            w.writerow({
                **{k: r[k] for k in csv_fields if k in r},
                "escalation_reasons_json": json.dumps(r["escalation_reasons"], ensure_ascii=False),
                "errors_json": json.dumps(r["errors"], ensure_ascii=False),
                "uncertain_segments_json": json.dumps(r["uncertain_segments"], ensure_ascii=False),
            })

    # Stage & promote ONLY the 280 newly audited rows in silver_master_manifest.csv
    with SILVER_MASTER_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        silver_fields = list(reader.fieldnames or [])
        silver_rows = list(reader)

    updated = 0
    for row in silver_rows:
        sid = row["sample_id"]
        if sid not in merged_by_id:
            continue
        assert row["human_verified"] == "0" and row["verification_status"] == "pending_review", (
            f"Unexpected pre-existing status for {sid}: {row['verification_status']}"
        )
        r = merged_by_id[sid]
        row["transcript_spoken_draft"] = r["corrected_label"]
        row["transcript_final"] = r["corrected_label"]
        row["verification_status"] = (
            "ai_flagged_unusable" if r["status"] == "UNUSABLE_AUDIO" else "ai_verified_silver"
        )
        row["reviewer_notes"] = (
            f"[{r['final_model']}:{r['status']} pool={r['pool']} conf={r['confidence']:.2f} sim_phoasr={r['word_sim_vs_phoasr']:.2f}]"
        )
        updated += 1
    assert updated == 280, f"Expected 280 updated Silver rows, got {updated}"

    with SILVER_MASTER_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=silver_fields)
        w.writeheader()
        w.writerows(silver_rows)

    # Build spotcheck_zero_wer_30.html
    spot_recs = [r for r in merged_list if r["pool"] == "zero_wer_spotcheck_30"]
    assert len(spot_recs) == 30
    html_items = []
    for idx, r in enumerate(spot_recs, 1):
        wav_path = REPO / r["audio_path"]
        b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        html_items.append({
            "spot_id": f"spot_{idx:02d}",
            "sample_id": r["sample_id"],
            "recording_mode": r["recording_mode"],
            "qa_flags": r["qa_flags"],
            "final_model": r["final_model"],
            "gemini_status": r["status"],
            "confidence": f"{r['confidence']:.2f}",
            "script_reference": r["script_reference"],
            "phoasr_prediction": r["phoasr_prediction"],
            "gemini_label": r["corrected_label"],
            "audio_b64": f"data:audio/wav;base64,{b64}",
        })
    OUT_SPOT30_HTML.write_text(render_spotcheck_html(html_items), encoding="utf-8")

    # Separate pool reports
    p250 = [r for r in merged_list if r["pool"] == "likely_clean_wer_gt0"]
    p30 = spot_recs
    print("=== POOL A: likely_clean wer_vs_script > 0 (250 clips) ===")
    print("  final_model:", dict(Counter(r["final_model"] for r in p250)))
    print("  status     :", dict(Counter(r["status"] for r in p250)))
    examples = [r for r in p250 if r["status"] in ("VERIFIED_CORRECTED", "NEEDS_REVIEW")]
    print(f"  changed vs script_reference: {len(examples)} / {len(p250)}")
    for ex in examples[:8]:
        print(f"    - {ex['sample_id']} [{ex['status']}]: {ex['script_reference']!r} -> {ex['corrected_label']!r}")

    print("\n=== POOL B: zero_wer_spotcheck_30 (30 random clips from 730 WER==0) ===")
    print("  final_model:", dict(Counter(r["final_model"] for r in p30)))
    print("  status     :", dict(Counter(r["status"] for r in p30)))
    exact_30 = sum(norm_cmp(r["corrected_label"]) == norm_cmp(r["script_reference"]) for r in p30)
    print(f"  exact match vs script_reference: {exact_30} / {len(p30)}")
    for r in p30:
        if norm_cmp(r["corrected_label"]) != norm_cmp(r["script_reference"]) or r["status"] != "VERIFIED_MATCH":
            print(f"    DIFF: {r['sample_id']} [{r['status']}]: {r['script_reference']!r} -> {r['corrected_label']!r}")

    print("\n=== UPDATED SILVER MANIFEST TOTALS (1,466) ===")
    print("  human_verified     :", dict(Counter(r["human_verified"] for r in silver_rows)))
    print("  verification_status:", dict(Counter(r["verification_status"] for r in silver_rows)))
    print("  non-empty transcript_final:", sum(1 for r in silver_rows if (r["transcript_final"] or "").strip()), "/ 1466")
    print(f"  HTML written: {OUT_SPOT30_HTML.name} ({OUT_SPOT30_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
