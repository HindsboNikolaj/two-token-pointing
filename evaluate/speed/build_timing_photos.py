"""Rebuild the 40 timing photos (+2 warm-ups) of Table 4 from their public sources.

Every photo is letterboxed to exactly 1024x768 (grey 128 border, LANCZOS, JPEG quality 95), as when the sample
was frozen. Sources: COCO val2017 (`file` = COCO file name) and the PointArena release (`file` in its images/).
usage: python build_timing_photos.py --coco-val2017 <dir> --pointarena <dir with images/> --out payloads/
Then: sha256sum the outputs against MANIFEST.sha256 (JPEG encoders differ across Pillow builds; a mismatch with the same
pixels is possible, and the timing does not depend on the exact bytes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-val2017", type=pathlib.Path, required=True)
    ap.add_argument("--pointarena", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "payloads")
    a = ap.parse_args()
    sample = json.loads((HERE / "sample.json").read_text())
    want = dict(l.split("\t") for l in (HERE / "MANIFEST.sha256").read_text().split("\n") if l)
    W, H = sample["size"]
    a.out.mkdir(parents=True, exist_ok=True)
    same = 0
    for r in sample["rows"] + sample["warmup"]:
        src = (a.coco_val2017 if r["src"] == "coco" else a.pointarena / "images") / r["file"]
        im = Image.open(src).convert("RGB")
        s = min(W / im.width, H / im.height)
        nw, nh = round(im.width * s), round(im.height * s)
        can = Image.new("RGB", (W, H), (128, 128, 128))
        can.paste(im.resize((nw, nh), Image.LANCZOS), ((W - nw) // 2, (H - nh) // 2))
        name = r.get("payload") or (r.get("id", r["file"]) + ".jpg")
        can.save(a.out / name, quality=95)
        same += hashlib.sha256((a.out / name).read_bytes()).hexdigest() == want.get(name)
    print(f"wrote {len(sample['rows']) + len(sample['warmup'])} photos to {a.out}; {same} byte-identical to MANIFEST.sha256")


if __name__ == "__main__":
    main()
