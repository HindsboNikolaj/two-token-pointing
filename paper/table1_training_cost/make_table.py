#!/usr/bin/env python3
"""Print the eight first-stage training runs summarized by Table 1."""

import json
from pathlib import Path


def main():
    record = json.loads(Path(__file__).with_name("results.json").read_text())
    runs = [r for r in record["rows"] if r["epochs"] == 1 and r["arm"] in {"JSON", "coord"}]
    if len(runs) != 8:
        raise ValueError(f"expected eight first-stage runs, found {len(runs)}")
    print("| Model | Answer | H100s | Hours | Examples seen |")
    print("|---|---|---:|---:|---:|")
    for run in runs:
        answer = "Coord." if run["arm"] == "coord" else "JSON"
        print(f"| {run['model']} | {answer} | {run['gpus']} | {run['h100_h']:.1f} | {run['examples']:,} |")
    hours = [r["h100_h"] for r in runs]
    print(f"\nRange: {min(hours):.1f}–{max(hours):.1f} H100 hours per epoch.")


if __name__ == "__main__":
    main()
