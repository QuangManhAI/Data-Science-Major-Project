"""Fetch HSRD-100 manifest/README metadata + inspect Renderpeople free download links."""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

API_BASE = "https://huggingface.co/api/datasets/digitalrealitylab/HSRD-100/tree/main"
RAW_BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main"
OUT_DIR = Path("experiments/results/real_npc_bench")


def fetch_bytes(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. HSRD-100 manifest & README
    man_entries = json.loads(fetch_bytes(f"{API_BASE}/manifest").decode("utf-8"))
    print("HSRD_MANIFEST_FILES:", [e["path"] for e in man_entries])
    for e in man_entries:
        if e.get("type") == "file" and e.get("size", 0) < 5_000_000:
            content = fetch_bytes(f"{RAW_BASE}/{e['path']}")
            out_p = OUT_DIR / ("hsrd_" + Path(e["path"]).name)
            out_p.write_bytes(content)
            print(f"  Saved {out_p} ({len(content)} bytes)")

    readme = fetch_bytes(f"{RAW_BASE}/README.md").decode("utf-8", errors="ignore")
    (OUT_DIR / "hsrd_README.md").write_text(readme, encoding="utf-8")
    print(f"  Saved hsrd_README.md ({len(readme)} chars)")

    # Check sample pose metadata & files from hsrd100_catalog.json
    cat = json.loads((OUT_DIR / "hsrd100_catalog.json").read_text(encoding="utf-8"))
    for s in cat["subjects"]:
        p0 = s["poses"][0]
        print(f"  {s['subject_id']} sample pose={p0['pose_id']} files={list(p0['files'].keys())}")

    # 2. Check Renderpeople Free page for download URLs / product slugs / form requirements
    rp_html = fetch_bytes("https://renderpeople.com/free-3d-people/").decode("utf-8", errors="ignore")
    rp_links = sorted(set(re.findall(r'https://[^\s"\'<>]*(?:rp_|download|free)[^\s"\'<>]*', rp_html, re.I)))
    rp_names = sorted(set(re.findall(r'rp_[a-z0-9_]+', rp_html, re.I)))
    has_captcha = bool(re.search(r'recaptcha|turnstile|hcaptcha', rp_html, re.I))
    has_form = bool(re.search(r'<form[^>]+download|wpcf7|cf7|newsletter', rp_html, re.I))
    rp_info = {
        "rp_names": rp_names,
        "download_links": [u for u in rp_links if "download" in u.lower() or ".zip" in u.lower() or "free" in u.lower()][:50],
        "has_captcha": has_captcha,
        "has_form": has_form,
    }
    (OUT_DIR / "renderpeople_inspect.json").write_text(json.dumps(rp_info, indent=2), encoding="utf-8")
    print(f"RENDERPEOPLE: names={rp_names[:20]} | has_captcha={has_captcha} | has_form={has_form} | dl_links={len(rp_info['download_links'])}")
    for u in rp_info["download_links"][:15]:
        print("  RP_LINK:", u)


if __name__ == "__main__":
    main()
