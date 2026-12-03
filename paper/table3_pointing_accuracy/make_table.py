"""CPU re-score of Table 3 (pointing accuracy) from the stored answers, checked against the stored table data.

For every run in paper/table3_pointing_accuracy/results.json whose answers are in
paper/stored_answers/pointing_answers.jsonl.xz, recompute from the packed answers:
  right           PointArena answers right under the official rule (evaluate/pointing/pointarena_rule.py), 782 items
  wrong_point_pa  PointArena answers with a point (or that hit the token limit) that are not right
  point_absent    COCO-absent answers with a point (or that hit the token limit), 500 photos
  recall = right / 782, precision = right / (right + wrong_point_pa + point_absent), F1
and compare with the stored values. Needs the PointArena release masks (POINTARENA_DIR, see evaluate/pointing/pointarena_rule.py).
usage: POINTARENA_DIR=<pointarena release> python paper/table3_pointing_accuracy/make_table.py
"""
from __future__ import annotations

import json
import lzma
import pathlib
import re
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate.pointing import pointarena_rule as OR  # noqa: E402

TABLE = ROOT / "paper/table3_pointing_accuracy/results.json"
RAW = ROOT / "paper/stored_answers/pointing_answers.jsonl.xz"


NO = re.compile(r"\b(no|none|not|cannot|can't|unable|nothing|isn't|aren't|absent)\b", re.I)
PAIR = re.compile(r"\d+\s*,\s*\d+")


def table_rule(r, arm):
    """COCO absent as the table prints it: per answer form (score_contract.py l.47-55 of the training code)."""
    t = (r.get("raw") or "").strip()
    if arm == "base":   # released models: an empty list, or a plain-language 'no' without coordinates
        return r.get("vk") == "hit" or (r.get("vk") == "not_a_location" and bool(NO.search(t)) and not PAIR.search(t) and "<point" not in t)
    if arm == "json":
        return r.get("vk") == "hit"
    return not t        # coordinate tokens: the end token alone


def first_per_id(rows):
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"]); out.append(r)
    return out


# Table 3 as printed (PointArena %, COCO absent %, F1); PixMo-Points comes from a separate scorer and is not re-scored here.
PRINTED = {
    "e2b": {"base": (45.9, 4.4, 35.2), "json": (62.0, 90.2, 60.2), "coord1": (54.7, 96.2, 56.4), "coord3": (64.3, 93.4, 63.2)},
    "e4b": {"base": (59.2, 51.0, 51.4), "json": (71.9, 87.6, 69.3), "coord1": (61.3, 94.0, 60.4), "coord3": (71.2, 90.4, 69.2)},
    "q2b": {"base": (57.2, 88.2, 57.0), "json": (71.0, 91.6, 69.2), "coord1": (68.0, 97.6, 67.7), "coord3": (70.1, 97.2, 69.5)},
    "q9b": {"base": (74.4, 59.6, 66.0), "json": (80.2, 86.2, 76.8), "coord1": (78.4, 92.4, 76.6), "coord3": (78.9, 92.2, 77.0)},
}
RUNS = {"base": "sft50k-base-{m}-preleased", "json": "contract-{m}-json", "coord1": "contract-{m}-compact-gtauA",
        "coord3": "contract-{m}-compact-ep3-gtauA"}


def run_name(m, arm):
    return "contract-q9b-compact-ep3-2gpu-gtauA" if (m, arm) == ("q9b", "coord3") else RUNS[arm].format(m=m)


def main() -> int:
    table = json.loads(TABLE.read_text())
    want = {pathlib.PurePosixPath(v["run"]).name: k for k, v in table.items() if isinstance(v, dict) and "run" in v}
    for m, arms in PRINTED.items():
        for arm in arms:
            want.setdefault(run_name(m, arm), f"{m}/{arm}")
    cells = defaultdict(list)
    with lzma.open(RAW, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["model"] in want and r["cell"] in ("point-pointarena-not-steerable", "point-coco-absent"):
                cells[(r["model"], r["cell"])].append(r)
    has_point = lambda r: bool(r.get("pts")) or r.get("stop") == "length"
    checked = bad = 0
    for run, key in sorted(want.items(), key=lambda x: x[1]):
        pa, ca = first_per_id(cells.get((run, "point-pointarena-not-steerable"), [])), first_per_id(cells.get((run, "point-coco-absent"), []))
        if not pa or not ca:
            print(f"{key:<16} {run:<40} answers not in paper/stored_answers (skipped)")
            continue
        right = sum(OR.official_right(r) for r in pa)
        wrong = sum(has_point(r) and not OR.official_right(r) for r in pa)
        pabs = sum(has_point(r) for r in ca)
        rec = 100 * right / len(pa); prec = 100 * right / max(1, right + wrong + pabs)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        t = dict(table.get(key, {}))
        m_, _, arm_ = key.partition("/")
        printed = PRINTED.get(m_, {}).get(arm_ if arm_ in RUNS else {"gtauA": "coord3"}.get(arm_, ""))
        if printed and run == run_name(m_, arm_ if arm_ in RUNS else "coord3"):
            arm_rule = "base" if arm_ == "base" else "json" if arm_ == "json" else "coord"
            coco = 100 * sum(table_rule(r, arm_rule) for r in ca) / len(ca)
            for name, v, pv in (("printed PA", rec, printed[0]), ("printed COCO abs", coco, printed[1]), ("printed F1", f1, printed[2])):
                if round(v, 1) != pv:
                    t[name] = pv; got_extra = True
                    print(f"  {key}: {name} {v:.2f} vs {pv}")
        got = dict(n_pos=len(pa), n_neg=len(ca), right=right, wrong_point_pa=wrong, point_absent=pabs)
        diff = {k: (v, t[k]) for k, v in got.items() if k in t and v != t[k]}
        diff.update({k: t[k] for k in t if k.startswith("printed")})
        diff.update({k: (round(v, 2), round(t[k], 2)) for k, v in (("precision", prec), ("recall", rec), ("f1", f1))
                     if k in t and abs(v - t[k]) > 0.05})
        checked += 1; bad += bool(diff)
        print(f"{key:<16} {run:<40} PA {rec:5.1f}  P {prec:5.1f}  F1 {f1:5.1f}  " + ("OK" if not diff else f"DIFF {diff}"))
    print(f"checked {checked} runs, {bad} with a difference")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
