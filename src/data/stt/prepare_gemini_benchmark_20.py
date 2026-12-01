"""Build the standalone 20-sample Gemini relabeling benchmark folder and offline HTML labeler.

Outputs under `data/audio/artifacts/benchmarks/gemini_relabel_20/`:
  - `wav/bench_01.wav` .. `wav/bench_20.wav` (copied 16 kHz mono Silver WAVs)
  - `master_benchmark_20.csv` (full researcher metadata & reference columns)
  - `subagent_input_20.csv` (strictly 3 blind columns: bench_id, wav_path, original_label)
  - `label_20.html` (standalone Base64 offline audio reviewer for human gold labeling)
  - `predictions/.gitkeep`

Usage:
  .\\.venv\\Scripts\\python.exe src/data/stt/prepare_gemini_benchmark_20.py
"""

from __future__ import annotations

import base64
import csv
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC_BENCH_CSV = REPO / "data" / "audio" / "artifacts" / "triage" / "gemini_relabel_benchmark_20.csv"
SILVER_MASTER_CSV = REPO / "data" / "audio" / "silver" / "manifests" / "silver_master_manifest.csv"
SCRIPTS_JSON = REPO / "configs" / "voice_scripts.json"

OUT_DIR = REPO / "data" / "audio" / "artifacts" / "benchmarks" / "gemini_relabel_20"
WAV_DIR = OUT_DIR / "wav"
PRED_DIR = OUT_DIR / "predictions"
MASTER_OUT = OUT_DIR / "master_benchmark_20.csv"
BLIND_OUT = OUT_DIR / "subagent_input_20.csv"
HTML_OUT = OUT_DIR / "label_20.html"


def get_b09_text() -> str:
    data = json.loads(SCRIPTS_JSON.read_text(encoding="utf-8"))
    for item in data["scripts"]["B"]:
        if item["code"] == "B_09":
            return item["text"]
    raise RuntimeError("Could not find B_09 prompt in configs/voice_scripts.json")


def render_html(items: list[dict[str, str]]) -> str:
    data_json = json.dumps(items, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gemini Benchmark 20 — Human Gold Audio Labeler</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --card-2: #263449; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ position: sticky; top: 0; z-index: 20; background: rgba(15, 23, 42, 0.96); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 14px 20px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 1.25rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }}
  .rules {{ background: #172554; border: 1px solid #1d4ed8; border-radius: 10px; padding: 10px 14px; font-size: 0.88rem; margin: 10px 0; }}
  .rules strong {{ color: #93c5fd; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; }}
  button {{ cursor: pointer; border: 1px solid var(--border); background: var(--card-2); color: var(--text); padding: 7px 12px; border-radius: 8px; font-size: 0.86rem; font-weight: 600; transition: 0.15s; }}
  button:hover {{ filter: brightness(1.12); }}
  button.primary {{ background: #0284c7; border-color: #38bdf8; }}
  button.success {{ background: #15803d; border-color: #22c55e; }}
  button.danger {{ background: #b91c1c; border-color: #ef4444; }}
  button.active-tab {{ background: #334155; border-color: var(--accent); color: var(--accent); }}
  .progress-pill {{ background: var(--card-2); border: 1px solid var(--border); padding: 5px 12px; border-radius: 999px; font-size: 0.85rem; }}
  main {{ padding: 16px 20px 60px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
  .card.st-VERIFIED {{ border-left: 5px solid var(--green); }}
  .card.st-UNUSABLE_AUDIO {{ border-left: 5px solid var(--red); }}
  .card.st-PENDING {{ border-left: 5px solid var(--amber); }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.76rem; font-weight: 700; background: var(--card-2); color: var(--muted); border: 1px solid var(--border); }}
  .badge.cat {{ color: var(--accent); border-color: #0369a1; background: #0c4a6e; }}
  .badge.st-VERIFIED {{ color: #86efac; border-color: #22c55e; background: #14532d; }}
  .badge.st-UNUSABLE_AUDIO {{ color: #fca5a5; border-color: #ef4444; background: #7f1d1d; }}
  .badge.st-PENDING {{ color: #fde68a; border-color: #f59e0b; background: #78350f; }}
  .audio-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }}
  audio {{ flex: 1; min-width: 260px; height: 38px; }}
  .ref-box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin-bottom: 10px; font-size: 0.86rem; }}
  .ref-box div {{ margin: 3px 0; }}
  .lbl-tag {{ color: var(--muted); font-weight: 600; display: inline-block; min-width: 140px; }}
  textarea {{ width: 100%; min-height: 60px; padding: 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); font-size: 1rem; font-family: inherit; resize: vertical; }}
  textarea:focus {{ outline: 2px solid var(--accent); border-color: var(--accent); }}
  input[type="text"] {{ width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); font-size: 0.88rem; margin-top: 8px; }}
  .card-actions {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>
      <span>Gemini Benchmark 20 — Human Gold Audio Labeler</span>
      <span class="progress-pill" id="progPill">0 / 20 verified</span>
    </h1>
    <div class="rules">
      <strong>Verbatim Acoustic Vietnamese Standard (must match Gemini Subagent prompt):</strong>
      (1) Write spoken numbers & loanwords in Vietnamese words as uttered (e.g. <code>ba lẻ tư</code>, <code>ba không bốn</code>, <code>bốn một không</code>, <code>một một hai</code>, <code>robot</code> — never Arabic digits <code>304</code>/<code>410</code>/<code>112</code>).
      (2) Keep all audible fillers/particles (<code>dạ</code>, <code>ờ</code>, <code>bạn ơi</code>, <code>cho mình hỏi</code>, <code>nhé</code>, <code>ạ</code>).
      (3) On cut clips, transcribe <strong>only</strong> audible syllables.
      (4) Click <strong>Drop / Unusable</strong> if speech is unintelligible or corrupted.
    </div>
    <div class="toolbar">
      <button class="active-tab" onclick="setFilter('ALL', this)">All (<span id="cntAll">20</span>)</button>
      <button onclick="setFilter('PENDING', this)">Pending (<span id="cntPend">20</span>)</button>
      <button onclick="setFilter('VERIFIED', this)">Verified (<span id="cntVer">0</span>)</button>
      <button onclick="setFilter('UNUSABLE_AUDIO', this)">Dropped (<span id="cntDrop">0</span>)</button>
      <span style="flex:1"></span>
      <input type="file" id="importFile" accept=".json" style="display:none" onchange="importJSON(event)">
      <button onclick="document.getElementById('importFile').click()">Import JSON</button>
      <button class="primary" onclick="exportJSON()">Export human_gold_20.json</button>
      <button class="success" onclick="exportCSV()">Export master_benchmark_20_verified.csv</button>
    </div>
  </div>
</header>
<main class="wrap" id="cards"></main>
<script>
const STORAGE_KEY = "robo_hospital_gemini_bench20_v1";
const ITEMS = {data_json};
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let currentFilter = "ALL";

function initState() {{
  for (const it of ITEMS) {{
    if (!state[it.bench_id]) {{
      state[it.bench_id] = {{
        human_gold_label: it.default_label,
        human_status: "PENDING",
        human_notes: ""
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
  let ver = 0, drop = 0, pend = 0;
  for (const it of ITEMS) {{
    const st = state[it.bench_id]?.human_status || "PENDING";
    if (st === "VERIFIED") ver++;
    else if (st === "UNUSABLE_AUDIO") drop++;
    else pend++;
  }}
  document.getElementById("cntAll").textContent = ITEMS.length;
  document.getElementById("cntPend").textContent = pend;
  document.getElementById("cntVer").textContent = ver;
  document.getElementById("cntDrop").textContent = drop;
  document.getElementById("progPill").textContent = `${{ver + drop}} / ${{ITEMS.length}} done (${{ver}} verified, ${{drop}} dropped)`;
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
  state[id].human_gold_label = val;
  if (state[id].human_status === "UNUSABLE_AUDIO" && val.trim()) {{
    state[id].human_status = "VERIFIED";
  }}
  saveState();
}}

function onNoteEdit(id, val) {{
  state[id].human_notes = val;
  saveState();
}}

function setStatus(id, status) {{
  const ta = document.getElementById("ta_" + id);
  state[id].human_status = status;
  if (status === "UNUSABLE_AUDIO") {{
    state[id].human_gold_label = "";
    ta.value = "";
  }} else {{
    state[id].human_gold_label = ta.value.trim();
  }}
  saveState();
  render();
}}

function usePhoasr(id) {{
  const it = ITEMS.find(x => x.bench_id === id);
  const ta = document.getElementById("ta_" + id);
  ta.value = it.phoasr_prediction;
  state[id].human_gold_label = it.phoasr_prediction;
  state[id].human_status = "VERIFIED";
  saveState();
  render();
}}

function resetDefault(id) {{
  const it = ITEMS.find(x => x.bench_id === id);
  const ta = document.getElementById("ta_" + id);
  ta.value = it.default_label;
  state[id].human_gold_label = it.default_label;
  state[id].human_status = "VERIFIED";
  saveState();
  render();
}}

function downloadBlob(content, filename, mime) {{
  const blob = new Blob([content], {{ type: mime }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}}

function exportJSON() {{
  const out = ITEMS.map(it => {{
    const s = state[it.bench_id];
    return {{
      bench_id: it.bench_id,
      wav_path: it.wav_path,
      sample_id: it.sample_id,
      original_label: it.original_label,
      repaired_script_reference: it.repaired_script_reference,
      human_gold_label: (s.human_gold_label || "").trim(),
      human_status: s.human_status,
      human_notes: (s.human_notes || "").trim(),
      is_edited_vs_default: (s.human_gold_label || "").trim() !== it.default_label.trim(),
      verified_at: new Date().toISOString()
    }};
  }});
  downloadBlob(JSON.stringify(out, null, 2), "human_gold_20.json", "application/json;charset=utf-8");
}}

function csvEsc(v) {{
  const s = String(v ?? "");
  return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replaceAll('"', '""') + '"' : s;
}}

function exportCSV() {{
  const headers = [
    "bench_id", "wav_path", "sample_id", "silver_audio_path", "raw_path",
    "benchmark_category", "speaker_slug", "true_age", "region", "recording_mode",
    "prompt_code", "intent", "original_label", "repaired_script_reference",
    "phoasr_prediction", "word_sim_vs_script", "qa_flags",
    "human_gold_label", "human_status", "human_notes"
  ];
  const lines = [headers.join(",")];
  for (const it of ITEMS) {{
    const s = state[it.bench_id];
    const row = {{
      ...it,
      human_gold_label: (s.human_gold_label || "").trim(),
      human_status: s.human_status,
      human_notes: (s.human_notes || "").trim()
    }};
    lines.push(headers.map(h => csvEsc(row[h])).join(","));
  }}
  downloadBlob("\\uFEFF" + lines.join("\\n"), "master_benchmark_20_verified.csv", "text/csv;charset=utf-8");
}}

function importJSON(evt) {{
  const file = evt.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const arr = JSON.parse(reader.result);
      for (const r of arr) {{
        if (r.bench_id && state[r.bench_id]) {{
          state[r.bench_id] = {{
            human_gold_label: r.human_gold_label ?? state[r.bench_id].human_gold_label,
            human_status: r.human_status || "PENDING",
            human_notes: r.human_notes || ""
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
    const s = state[it.bench_id];
    if (currentFilter !== "ALL" && s.human_status !== currentFilter) continue;
    const editedFlag = (s.human_gold_label || "").trim() !== it.default_label.trim();
    const stLabel = s.human_status === "VERIFIED"
      ? (editedFlag ? "VERIFIED (Edited)" : "VERIFIED (Default Kept)")
      : s.human_status;
    const origDiffHtml = it.original_label !== it.repaired_script_reference
      ? `<div><span class="lbl-tag">Blind Original Label:</span> <span>${{escapeHtml(it.original_label)}}</span></div>`
      : "";
    const card = document.createElement("div");
    card.className = `card st-${{s.human_status}}`;
    card.innerHTML = `
      <div class="card-head">
        <div>
          <strong>${{escapeHtml(it.bench_id)}}</strong>
          <span class="badge cat">${{escapeHtml(it.benchmark_category)}}</span>
          <span class="badge">${{escapeHtml(it.speaker_slug)}} | age=${{it.true_age}} | mode=${{it.recording_mode}}</span>
          <span class="badge">${{escapeHtml(it.qa_flags || "no_flags")}}</span>
        </div>
        <span class="badge st-${{s.human_status}}">${{escapeHtml(stLabel)}}</span>
      </div>
      <div class="audio-row">
        <audio id="aud_${{it.bench_id}}" controls preload="none" src="${{it.audio_b64}}"></audio>
        <button onclick="playClip('${{it.bench_id}}', 1.0)">Replay 1.0x</button>
        <button onclick="playClip('${{it.bench_id}}', 0.8)">Slow 0.8x</button>
      </div>
      <div class="ref-box">
        <div><span class="lbl-tag">Current Silver Label:</span> <strong>${{escapeHtml(it.repaired_script_reference)}}</strong></div>
        ${{origDiffHtml}}
        <div><span class="lbl-tag">PhoASR Suggestion:</span> <span style="color:#93c5fd">${{escapeHtml(it.phoasr_prediction)}}</span> <span class="muted">(word_sim=${{it.word_sim_vs_script}})</span></div>
      </div>
      <textarea id="ta_${{it.bench_id}}" oninput="onTextEdit('${{it.bench_id}}', this.value)" placeholder="Type verbatim Vietnamese spoken words...">${{escapeHtml(s.human_gold_label)}}</textarea>
      <input type="text" value="${{escapeHtml(s.human_notes)}}" oninput="onNoteEdit('${{it.bench_id}}', this.value)" placeholder="Optional notes (accent, cut syllable, noise)...">
      <div class="card-actions">
        <button class="success" onclick="setStatus('${{it.bench_id}}', 'VERIFIED')">&#10003; Verified / Save Label</button>
        <button onclick="usePhoasr('${{it.bench_id}}')">&#8618; Use PhoASR Hint &amp; Verify</button>
        <button onclick="resetDefault('${{it.bench_id}}')">Reset to Current Label</button>
        <button class="danger" onclick="setStatus('${{it.bench_id}}', 'UNUSABLE_AUDIO')">&#10005; Drop / Unusable</button>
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
    bench_rows = list(csv.DictReader(SRC_BENCH_CSV.open("r", encoding="utf-8")))
    silver_by_id = {
        r["sample_id"]: r
        for r in csv.DictReader(SILVER_MASTER_CSV.open("r", encoding="utf-8"))
    }
    assert len(bench_rows) == 20, f"Expected 20 rows, found {len(bench_rows)}"
    b09_text = get_b09_text()

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    (PRED_DIR / ".gitkeep").write_text("", encoding="utf-8")

    master_rows: list[dict[str, str]] = []
    blind_rows: list[dict[str, str]] = []
    html_items: list[dict[str, str]] = []

    for idx, brow in enumerate(bench_rows, start=1):
        bench_id = f"bench_{idx:02d}"
        sid = brow["sample_id"]
        srow = silver_by_id[sid]

        src_wav = REPO / brow["audio_path"]
        assert src_wav.is_file(), f"Missing Silver WAV: {src_wav}"
        dst_wav = WAV_DIR / f"{bench_id}.wav"
        shutil.copy2(src_wav, dst_wav)

        wav_rel = f"data/audio/artifacts/benchmarks/gemini_relabel_20/wav/{bench_id}.wav"
        repaired_ref = brow["script_reference"]
        original_label = b09_text if sid == "Le_Ha_Nu_20_B8__B08_r_take2" else repaired_ref

        m = {
            "bench_id": bench_id,
            "wav_path": wav_rel,
            "sample_id": sid,
            "silver_audio_path": brow["audio_path"],
            "raw_path": brow["raw_path"],
            "benchmark_category": brow["benchmark_category"],
            "speaker_slug": brow["speaker_slug"],
            "true_age": brow["true_age"],
            "region": brow["region"],
            "recording_mode": brow["recording_mode"],
            "prompt_code": brow["prompt_code"],
            "intent": brow["intent"],
            "original_label": original_label,
            "repaired_script_reference": repaired_ref,
            "phoasr_prediction": brow["phoasr_prediction"],
            "word_sim_vs_script": brow["word_sim_vs_script"],
            "qa_flags": brow["qa_flags"],
            "human_gold_label": "",
            "human_status": "PENDING",
            "human_notes": "",
        }
        master_rows.append(m)
        blind_rows.append({
            "bench_id": bench_id,
            "wav_path": wav_rel,
            "original_label": original_label,
        })

        b64 = base64.b64encode(dst_wav.read_bytes()).decode("ascii")
        html_items.append({
            **m,
            "default_label": repaired_ref or srow["script_reference"],
            "audio_b64": f"data:audio/wav;base64,{b64}",
        })

    with MASTER_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader()
        w.writerows(master_rows)

    with BLIND_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bench_id", "wav_path", "original_label"])
        w.writeheader()
        w.writerows(blind_rows)

    HTML_OUT.write_text(render_html(html_items), encoding="utf-8")
    print(f"Built {OUT_DIR.relative_to(REPO)}:")
    print(f"  WAVs      : {len(list(WAV_DIR.glob('*.wav')))}")
    print(f"  Master CSV: {MASTER_OUT.name} ({len(master_rows)} rows)")
    print(f"  Blind CSV : {BLIND_OUT.name} ({len(blind_rows)} rows, cols={list(blind_rows[0].keys())})")
    print(f"  HTML      : {HTML_OUT.name} ({HTML_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
