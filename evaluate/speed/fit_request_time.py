#!/usr/bin/env python3
"""Fit Table 4 request times from the stored timing records."""
import os, json, pathlib, re, statistics as stt, random, math, datetime as D
T = pathlib.Path(os.environ.get(
    "COORDPOINT_TIMINGS",
    pathlib.Path(__file__).resolve().parents[2] / "paper/table4_speed/stored_timings",
))
OUT = pathlib.Path(os.environ.get("COORDPOINT_OUT", "out/table4_speed"))  # never overwrite the stored record by default
STORED_NAMES = {
    "e2b": "gemma-4-e2b", "e4b": "gemma-4-e4b",
    "q2b": "qwen3.5-2b", "q9b": "qwen3.5-9b",
}
STORED_MOONDREAM = {"moondream-graph-bytes": "moondream-3.1"}
MODELS = [("e2b", "Gemma~4 E2B", "Gemma 4 E2B"), ("e4b", "Gemma~4 E4B", "Gemma 4 E4B"),
          ("q2b", "Qwen3.5-2B", "Qwen3.5-2B"), ("q9b", "Qwen3.5-9B", "Qwen3.5-9B")]
ARMS = [("base", "Base"), ("json", "JSON"), ("coord", "Coord.")]
NB = 2000
FENCE = re.compile(r"^\s*```(?:json|JSON)?[ \t]*\n?(.*?)\n?```\s*$", re.DOTALL)
G_PT = re.compile(r'"point"\s*:\s*\[\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\]')
Q_PT = re.compile(r'"point_2d"\s*:\s*\[\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\]')
def n_points(r):
    """points written, by the arm's reader; None = unreadable"""
    t = r.get("text") or ""
    if r["arm"] == "base":
        return len((G_PT if r["family"] == "gemma" else Q_PT).findall(t)) or None
    if r["arm"] == "json":
        s = t.strip(); m = FENCE.match(s); s = m.group(1).strip() if m else s
        try:
            v = json.loads(s)
        except ValueError:
            return None
        if not isinstance(v, list):
            return None
        for it in v:
            p = it.get("point") if isinstance(it, dict) else None
            if not (isinstance(p, list) and len(p) == 2 and all(isinstance(c, (int, float)) and 0 <= c <= 1000 for c in p)):
                return None
        return len(v) or None
    if r["arm"] == "coord":
        tok = re.compile(r"<loc(\d{4})>") if r["family"] == "qwen" else re.compile(r"<unused(\d+)>")
        first = 0 if r["family"] == "qwen" else 2968
        vals = [int(x) - first for x in tok.findall(t)]
        if tok.sub("", t).strip() or any(not 0 <= v <= 1000 for v in vals):
            return None
        return len(vals) // 2 or None
    return r.get("n") or None
def ols(xs, ys):
    mx, my = stt.fmean(xs), stt.fmean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys); r2 = 1 - sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)) / ss if ss else float("nan")
    return a, b, r2
def boot(rows, key, seed):
    """cluster bootstrap over photos: (slope, at1, at16) 2.5/97.5 percentiles"""
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    ids = sorted(by); rng = random.Random(seed); out = []
    for _ in range(NB):
        pick = [r for i in (rng.choice(ids) for _ in ids) for r in by[i]]
        xs = [r["N"] for r in pick]
        if len(set(xs)) < 2:
            continue
        a, b, _ = ols(xs, [key(r) for r in pick]); out.append((b, a + b, a + 16 * b))
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    return [[q([o[k] for o in out], 0.025), q([o[k] for o in out], 0.975)] for k in range(3)]
def comps_vllm(r):
    m = r["metrics"]
    # deltas of 0 are not stored; a histogram whose _count moved by 1 with no _sum line had a value of 0
    g = lambda k: m.get(f"vllm:{k}_seconds_sum", 0.0 if m.get(f"vllm:{k}_seconds_count") == 1 else None)
    e2e, qu, pf, dc, tt = g("e2e_request_latency"), g("request_queue_time"), g("request_prefill_time"), g("request_decode_time"), g("time_to_first_token")
    # vLLM V1: TTFT and e2e both run from the frontend's arrival time, so e2e = TTFT + (first to last token) = TTFT + decode.
    # The first three configs' client missed the e2e line (regex), so it is rebuilt that way; later configs check it.
    if e2e is None and tt is not None and dc is not None:
        e2e = tt + dc
    if None in (e2e, pf, dc) or m.get("vllm:request_decode_time_seconds_count", 0) != 1:
        return None
    qu = qu or 0.0
    return dict(http_server=r["total_ms"] - e2e * 1000, input_proc=(e2e - qu - pf - dc) * 1000, queue=qu * 1000,
                prefill=pf * 1000, decode=dc * 1000)
def comps_md(r):
    m = r["metrics"]; pf, tt, dc = m.get("prefill_time_ms"), m.get("ttft_ms"), m.get("decode_time_ms")
    if None in (pf, tt, dc):
        return None
    return dict(http_server=r["total_ms"] - tt - dc, input_proc=tt - pf, queue=0.0, prefill=pf, decode=dc)
def config(key, fam):
    if key in STORED_MOONDREAM:
        stored = STORED_MOONDREAM[key]
    else:
        model, arm = key.split("-", 1)
        stored = f"{STORED_NAMES[model]}-{'released' if arm == 'base' else arm}"
    p = T / f"{stored}.jsonl"
    if p.exists():
        text = p.read_text()
    elif p.with_suffix(".jsonl.xz").exists():          # the release stores the runs xz-compressed
        import lzma
        text = lzma.decompress(p.with_suffix(".jsonl.xz").read_bytes()).decode()
    else:
        return None
    raw = [json.loads(l) for l in text.splitlines() if l.strip()]
    timed = [r for r in raw if r["phase"] == "timed"]
    valid, excl = [], {"length": 0, "unreadable": 0}
    for r in timed:
        if fam != "moondream" and r.get("finish") != "stop":
            excl["length"] += 1; continue
        n = n_points(r)
        if not n:
            excl["unreadable"] += 1; continue
        r["N"] = n; valid.append(r)
    xs = [r["N"] for r in valid]; tot = [r["total_ms"] for r in valid]
    a, b, r2 = ols(xs, tot); ci = boot(valid, lambda r: r["total_ms"], 7)
    reps = {}
    for r in valid:
        reps.setdefault(r["id"], []).append(r["total_ms"])
    cv = stt.median([stt.pstdev(v) / stt.fmean(v) for v in reps.values() if len(v) >= 2])
    obs1 = [r["total_ms"] for r in valid if r["N"] == 1]; obs16 = [r["total_ms"] for r in valid if 14 <= r["N"] <= 18]
    cf = comps_md if fam == "moondream" else comps_vllm
    cr = [(r["N"], cf(r)) for r in valid]; cr = [(n, c) for n, c in cr if c]
    part_b = {}
    if len(cr) >= 10 and len({n for n, _ in cr}) >= 2:
        for k in ("http_server", "input_proc", "queue", "prefill", "decode"):
            ca, cb, _ = ols([n for n, _ in cr], [c[k] for _, c in cr]); part_b[k] = {"at1": ca + cb, "at16": ca + 16 * cb, "slope": cb}
    probes = {}
    for ph in ("probe_image", "probe_text"):
        pr = [comps_vllm(r) for r in raw if r["phase"] == ph]; pr = [c for c in pr if c]
        if pr:
            probes[ph] = {k: stt.median([c[k] for c in pr]) for k in ("prefill", "input_proc", "http_server")} | {"n": len(pr)}
    # cross-check: tokens per point (slope of output tokens on N) x median time per output token after the first
    if fam == "moondream":
        otok = [r["metrics"].get("output_tokens") for r in valid]; itl = [r["metrics"]["decode_time_ms"] / (r["metrics"]["output_tokens"] - 1) for r in valid if (r["metrics"].get("output_tokens") or 0) > 1]
    else:
        otok = [r["usage"].get("completion_tokens") for r in valid]
        itl = [1000 * r["metrics"]["vllm:inter_token_latency_seconds_sum"] / r["metrics"]["vllm:inter_token_latency_seconds_count"] for r in valid
               if r["metrics"].get("vllm:inter_token_latency_seconds_count")]   # engine's own time per output token
    tpp = ols(xs, otok)[1] if None not in otok else None
    xcheck = dict(tokens_per_point=tpp, tokens_intercept=ols(xs, otok)[0] if None not in otok else None, ms_per_token_median=stt.median(itl) if itl else None,
                  slope_from_tokens=(tpp * stt.median(itl)) if (tpp and itl) else None,
                  photos_with_N_gt1=len({r["id"] for r in valid if r["N"] > 1}), N_hist={str(k): xs.count(k) for k in sorted(set(xs))})
    ptoks = [r["usage"].get("prompt_tokens") for r in valid if r.get("usage")] if fam != "moondream" else [r["metrics"].get("input_tokens") for r in valid]
    return dict(key=key, timed=len(timed), valid=len(valid), excluded=excl, n_values=sorted(set(xs)), mean_N=stt.fmean(xs),
                slope_ms=b, slope_ci=ci[0], intercept_ms=a, r2=r2, at1_ms=a + b, at1_ci=ci[1], at16_ms=a + 16 * b, at16_ci=ci[2],
                obs_N1_median_ms=stt.median(obs1) if obs1 else None, obs_N1_n=len(obs1),
                obs_N14_18_median_ms=stt.median(obs16) if obs16 else None, obs_N14_18_n=len(obs16), obs_N14_18_meanN=stt.fmean([r["N"] for r in valid if 14 <= r["N"] <= 18]) if obs16 else None,
                repeat_cv_median=cv, xcheck=xcheck, part_b=part_b, probes=probes, prompt_tokens_median=stt.median([p for p in ptoks if p]) if any(ptoks) else None,
                rows=[dict(id=r["id"], rep=r["rep"], N=r["N"], total_ms=r["total_ms"], first_content_ms=r.get("first_content_ms"),
                           decode_ms=r.get("decode_ms"), comps=cf(r)) for r in valid])
def main():
    res = {"configs": {}}
    for m, _, _ in MODELS:
        for a, _ in ARMS:
            c = config(f"{m}-{a}", "qwen" if m.startswith("q") else "gemma")
            if c:
                res["configs"][c["key"]] = c
    for mk in STORED_MOONDREAM:
        c = config(mk, "moondream")
        if c:
            res["configs"][mk] = c
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "RESULT.json", "w"), indent=1)
    print("fitted", len(res["configs"]), "timing configurations")
if __name__ == "__main__":
    main()
