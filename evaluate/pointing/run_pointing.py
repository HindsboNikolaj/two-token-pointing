#!/usr/bin/env python3
"""Collect pointing answers from an OpenAI-compatible vision endpoint.

Supply benchmark items as JSONL with id, image (local path), and prompt. The
source-specific item conversion is separate from this request runner.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
from pathlib import Path
from urllib.request import Request, urlopen

BENCHMARKS = ("pointarena", "pixmo-points", "coco-absent", "refcocog")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benchmark", choices=BENCHMARKS)
    ap.add_argument("--items", type=Path, required=True, help="benchmark JSONL with id, image and prompt")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint ending in /v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.items.open(encoding="utf-8") as reader, a.out.open("w", encoding="utf-8") as writer:
        for number, line in enumerate(reader, 1):
            item = json.loads(line)
            for field in ("id", "image", "prompt"):
                if field not in item:
                    raise ValueError(f"{a.items}:{number}: missing {field}")
            image_path = Path(item["image"])
            mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
            image = f"data:{mime};base64,{base64.b64encode(image_path.read_bytes()).decode()}"
            body = {"model": a.model, "temperature": 0.0, "max_tokens": a.max_tokens,
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": item["prompt"]},
                    ]}]}
            request = Request(a.base_url.rstrip("/") + "/chat/completions",
                              data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=600) as response:
                answer = json.load(response)
            choice = answer["choices"][0]
            writer.write(json.dumps({"benchmark": a.benchmark, "id": item["id"],
                                     "prompt": item["prompt"], "raw_text": choice["message"].get("content") or "",
                                     "finish_reason": choice.get("finish_reason"),
                                     "completion_tokens": answer.get("usage", {}).get("completion_tokens")}) + "\n")
            writer.flush()
    print(a.out)


if __name__ == "__main__":
    main()
