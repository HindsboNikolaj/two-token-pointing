#!/usr/bin/env python3
"""Score specialist pointing answers with the PointArena and COCO absent rules."""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("POINTING_SCORE_TOOLS"):
    sys.path.insert(0, os.environ["POINTING_SCORE_TOOLS"])

import readers as RD  # noqa: E402
import grade_b as GB  # noqa: E402
import regrade as RG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--answers", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rc-corpus", help="RefCOCOg corpus path for specialist scoring")
    a = ap.parse_args()
    ans = {}
    for l in open(a.answers):
        if l.strip():
            x = json.loads(l); ans.setdefault(x["id"], x)
    ex = {**RG.load_corpus(GB.CORPUS["PA"]), **RG.load_corpus(GB.CORPUS["PAst"])}
    PA982 = [i.split("#")[0] for i in GB.REF["PA982"]]
    S = GB.Scorer("json", "qwen"); MD = S.G.MD
    pa = {"right": 0, "n": 0, "with_point": 0, "status": {}}; off = [0, 0]; per = {}
    for i in PA982:
        x = ans.get(i)
        if x is None:
            continue
        r = RD.read(a.family, x["raw_text"], x.get("size"))
        st = "length" if x.get("finish") == "length" else ("error" if x.get("finish") == "error" else r["status"])
        pa["n"] += 1; pa["status"][st] = pa["status"].get(st, 0) + 1; pa["with_point"] += bool(r["points"])
        hit = offr = False
        if st == "ok":
            ftxt = json.dumps([{"x": px, "y": py} for px, py in r["points"]])
            MD.MD.clear_decision()
            structured, xp, note = MD.MD._unaligned_extract_json_points(ftxt)
            parsed, _, _, v, _ = MD.grade_point(ex[i], xp, note, structured, known_convention="0-1", declared_convention="0-1")
            hit = v["kind"] == "hit"
            if i in GB.PA782:
                offr = OFF_right(i, parsed)
        pa["right"] += hit
        if i in GB.PA782:
            off[0] += offr; off[1] += 1
        per[i] = {"set": "PA", "status": st, "hit982": hit, "official782": offr if i in GB.PA782 else None, "points": r["points"]}
    ca = {"right": 0, "n": 0, "no_coordinate_anywhere": 0, "status": {}}
    for i in GB.CA_SWAP:
        x = ans.get(i)
        if x is None:
            continue
        r = RD.read(a.family, x["raw_text"], x.get("size"))
        st = "length" if x.get("finish") == "length" else ("error" if x.get("finish") == "error" else r["status"])
        ca["n"] += 1; ca["status"][st] = ca["status"].get(st, 0) + 1
        ca["right"] += st == "none"; ca["no_coordinate_anywhere"] += (not r["lenient"]) and st != "error"
        per[i] = {"set": "CA", "status": st, "right": st == "none", "points": r["points"]}
    # RefCOCOg (Exp A heldout banks): RC 1,000 present = the runner's grade_point verdict 'hit' on the read points (as PA);
    # RCA 300 absent = a readable answer with no point (as CA)
    items = {i["id"]: i for i in json.load(open(Path(__file__).resolve().parent / "point_items.json"))["items"] if i["set"] in ("RC", "RCA")}
    rc_corpus = a.rc_corpus or GB.CORPUS.get("RC")
    if not rc_corpus:
        raise ValueError("pass --rc-corpus for RefCOCOg scoring")
    rcx = RG.load_corpus(rc_corpus)
    rc = {"right": 0, "n": 0, "with_point": 0, "status": {}}; rca = {"right": 0, "n": 0, "status": {}}
    for i, it in items.items():
        x = ans.get(i)
        if x is None:
            continue
        r = RD.read(a.family, x["raw_text"], x.get("size"))
        st = "length" if x.get("finish") == "length" else ("error" if x.get("finish") == "error" else r["status"])
        if it["set"] == "RCA":
            rca["n"] += 1; rca["status"][st] = rca["status"].get(st, 0) + 1; rca["right"] += st == "none"
            per[i] = {"set": "RCA", "status": st, "right": st == "none", "points": r["points"]}; continue
        rc["n"] += 1; rc["status"][st] = rc["status"].get(st, 0) + 1; rc["with_point"] += bool(r["points"])
        hit = False
        if st == "ok":
            ftxt = json.dumps([{"x": px, "y": py} for px, py in r["points"]])
            MD.MD.clear_decision()
            structured, xp, note = MD.MD._unaligned_extract_json_points(ftxt)
            _, _, _, v, _ = MD.grade_point(rcx[i], xp, note, structured, known_convention="0-1", declared_convention="0-1")
            hit = v["kind"] == "hit"
        rc["right"] += hit; per[i] = {"set": "RC", "status": st, "hit": hit, "points": r["points"]}
    res = {"family": a.family, "answers": a.answers,
           "how": __doc__.strip().splitlines()[0],
           "pointarena_982_our_rule": {**pa, "pct": round(100 * pa["right"] / 982, 1), "missing": 982 - pa["n"]},
           "pointarena_782_official": {"right": off[0], "n": off[1], "pct": round(100 * off[0] / max(1, off[1]), 1)},
           "coco_absent_500": {**ca, "pct": round(100 * ca["right"] / max(1, ca["n"]), 1), "missing": 500 - ca["n"]},
           "refcocog_1000": {**rc, "pct": round(100 * rc["right"] / max(1, rc["n"]), 1), "missing": 1000 - rc["n"]},
           "refcocog_absent_300": {**rca, "pct": round(100 * rca["right"] / max(1, rca["n"]), 1), "missing": 300 - rca["n"]},
           "per_record": per}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    p, o, c = res["pointarena_982_our_rule"], res["pointarena_782_official"], res["coco_absent_500"]
    open(a.out + ".md", "w").write(
        f"# {a.family} pointing scores\n\nFrom `{a.answers}`.\n\n"
        f"| Set | Rule | Right | n | Share |\n|---|---|---|---|---|\n"
        f"| PointArena 782 not-steerable | official | {o['right']} | {o['n']} | {o['pct']}% |\n"
        f"| PointArena 982 | ours (grade_b lenient path) | {p['right']} | {p['n']} | {p['pct']}% of 982 |\n"
        f"| COCO absent 500 | readable, no point | {c['right']} | {c['n']} | {c['pct']}% |\n"
        f"| RefCOCOg 1,000 (Exp A heldout) | runner verdict hit | {res['refcocog_1000']['right']} | {res['refcocog_1000']['n']} | {res['refcocog_1000']['pct']}% |\n"
        f"| RefCOCOg absent 300 | readable, no point | {res['refcocog_absent_300']['right']} | {res['refcocog_absent_300']['n']} | {res['refcocog_absent_300']['pct']}% |\n\n"
        f"Statuses PA: {p['status']}; CA: {c['status']}; CA answers with no coordinate anywhere: {c['no_coordinate_anywhere']}. "
        f"Missing: PA {p['missing']}, CA {c['missing']}.\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_record"})[:1500])


def OFF_right(i, parsed):
    return GB.OFF.official_right({"id": i, "parsed": parsed})


if __name__ == "__main__":
    main()
