"""Check public free 3D scanned people listings on Renderpeople Free (no login/CAPTCHA bypass)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

OUT_JSON = Path("experiments/results/real_npc_bench/renderpeople_free_catalog.json")


def fetch_html(url: str) -> str:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    url = "https://renderpeople.com/free-3d-people/"
    html = fetch_html(url)
    # Find product pages, zip downloads, and preview images
    zips = sorted(set(re.findall(r'https://[^\s"\'<>]+\.zip', html, re.I)))
    pages = sorted(set(re.findall(r'https://renderpeople\.com/3d-people/[^"\'<>#\s]+', html, re.I)))
    imgs = sorted(set(re.findall(r'https://[^\s"\'<>]+(?:mei|dennis|eric|sophia|nathan|claudia|carla|shawn|brian|free)[^\s"\'<>]*\.(?:jpg|jpeg|png|webp)', html, re.I)))
    info = {
        "source_url": url,
        "html_len": len(html),
        "direct_zips": zips[:40],
        "product_pages": pages[:40],
        "preview_images": imgs[:40],
    }
    OUT_JSON.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Renderpeople HTML={len(html)} bytes | zips={len(zips)} | pages={len(pages)} | imgs={len(imgs)}")
    for z in zips[:15]:
        print("  ZIP:", z)
    for p in pages[:15]:
        print("  PAGE:", p)


if __name__ == "__main__":
    main()
