#!/usr/bin/env python3
"""Run exact paired McNemar tests on two per-item correctness JSONL files."""
import argparse
import json
from math import comb
from pathlib import Path


def load(path: Path):
    out = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if "id" not in row or "right" not in row:
            raise ValueError(f"{path}:{number}: expected id and right")
        if row["id"] in out:
            raise ValueError(f"{path}:{number}: duplicate id {row['id']}")
        out[str(row["id"])] = bool(row["right"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    a = ap.parse_args()
    left, right = load(a.a), load(a.b)
    if left.keys() != right.keys():
        raise ValueError(f"paired item IDs differ: {len(left.keys() - right.keys())} only in A, {len(right.keys() - left.keys())} only in B")
    a_only = sum(left[k] and not right[k] for k in left)
    b_only = sum(right[k] and not left[k] for k in left)
    n = a_only + b_only
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n) if n else 1.0
    print(json.dumps({"paired_items": len(left), "a_only_right": a_only,
                      "b_only_right": b_only, "mcnemar_exact_two_sided_p": p}, indent=2))


if __name__ == "__main__":
    main()
