#!/usr/bin/env python3
"""Stage the three selected self-replay prompt batches from supplied JSONL files.

The public manifest records prompt identities, but not prompt text or photos. Obtain
those source records and images separately; this command validates and stages them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for batch in (1, 2, 3):
        parser.add_argument(f"--batch{batch}", type=Path, required=True, help=f"selected batch {batch} JSONL, including prompt text and image paths")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    total = 0
    seen: set[str] = set()
    for batch in (1, 2, 3):
        source = getattr(args, f"batch{batch}")
        dest = args.out / f"batch{batch}" / "prompts.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open(encoding="utf-8") as reader, dest.open("w", encoding="utf-8") as writer:
            count = 0
            for number, line in enumerate(reader, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or not row.get("prompt") or not row.get("dataset") or "image" not in row:
                    raise ValueError(f"{source}:{number}: expected dataset, prompt and image")
                identity = str(row.get("id", f"{batch}:{number}"))
                if identity in seen:
                    raise ValueError(f"duplicate prompt id: {identity}")
                seen.add(identity)
                if row["image"] and not Path(row["image"]).is_file():
                    raise FileNotFoundError(f"{source}:{number}: image {row['image']} is unavailable")
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        total += count
        print(f"batch {batch}: {count} prompts -> {dest}")
    if total != 17_205:
        raise ValueError(f"expected 17,205 selected prompts, got {total}")
    print(f"staged {total} prompts")


if __name__ == "__main__":
    main()
