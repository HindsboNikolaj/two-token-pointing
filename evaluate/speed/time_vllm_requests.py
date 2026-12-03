#!/usr/bin/env python3
"""source timing client (client side; one vLLM server, concurrency 1).
Per config: 4 untimed warm-ups, 3 x 40 timed requests (sample orders), 40 image + 40 text-only one-token probes.
Each request: streamed, greedy, thinking off; client perf_counter stamps; vLLM /metrics histogram _sum/_count
deltas scraped before and after (concurrency 1, so the delta is that request's value).
usage: client.py <base url> <served name> <family gemma|qwen> <arm base|json|coord> <out jsonl> [SMOKE=n requests]"""
import base64, json, os, pathlib, re, sys, time
import requests
base, served, fam, arm, out = sys.argv[1:6]
SMOKE = int(os.environ.get("SMOKE", "0"))
T = pathlib.Path(os.environ["COORDPOINT_RUNS"])
S = json.load(open(T / "sample" / "sample.json"))
RELEASED = {"gemma": 'Point to <target> in the image.\nThe answer should follow the json format: [{"point": <point>}, ...].\n'
                     'The points are in [y, x] format normalized to 0-1000.',
            "qwen": "Locate <target> in this image. Output the point coordinates in JSON format."}
TPL = RELEASED[fam] if arm == "base" else "point: <target>"
MAXTOK = 1536
B64 = {}
def b64(p):
    if p not in B64:
        B64[p] = base64.b64encode((T / "payloads" / p).read_bytes()).decode()
    return B64[p]
MET = re.compile(r"^(vllm:[a-z0-9_]+(?:seconds|tokens)[a-z_]*_(?:sum|count))(\{[^}]*\})? ([0-9.eE+-]+)$")
def scrape():
    try:
        txt = requests.get(base + "/metrics", timeout=10).text
    except Exception:
        return {}
    d = {}
    for ln in txt.splitlines():
        m = MET.match(ln)
        if m:
            d[m.group(1)] = d.get(m.group(1), 0.0) + float(m.group(3))
    return d
def delta(a, b):
    return {k: round(b[k] - a.get(k, 0.0), 6) for k in b if abs(b[k] - a.get(k, 0.0)) > 0}
def one(row, phase, rep, image=True, max_tokens=MAXTOK):
    prompt = TPL.replace("<target>", row["target"])
    content = ([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(row["payload"])}}] if image else []) \
        + [{"type": "text", "text": prompt}]
    body = {"model": served, "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    m0 = scrape()
    t0 = time.perf_counter(); wall0 = time.time()
    t_first = t_fc = t_lc = None; parts, rparts, usage, finish = [], [], {}, None
    with requests.post(base + "/v1/chat/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for ln in r.iter_lines():
            if not ln or not ln.startswith(b"data: "):
                continue
            now = time.perf_counter()
            if ln == b"data: [DONE]":
                break
            j = json.loads(ln[6:])
            if t_first is None:
                t_first = now
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                if dl.get("content"):
                    parts.append(dl["content"]); t_lc = now
                    if t_fc is None:
                        t_fc = now
                rp = dl.get("reasoning_content") or dl.get("reasoning")
                if rp:
                    rparts.append(rp)
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
    t_end = time.perf_counter()
    time.sleep(0.05)
    m1 = scrape(); md = delta(m0, m1)
    for _ in range(5):        # the engine records its histograms on finish; wait until this request's count is in
        if md.get("vllm:e2e_request_latency_seconds_count", 0) >= 1 or md.get("vllm:request_decode_time_seconds_count", 0) >= 1:
            break
        time.sleep(0.1); m1 = scrape(); md = delta(m0, m1)
    ms = lambda a, b: None if a is None or b is None else round((b - a) * 1000, 3)
    return dict(phase=phase, rep=rep, id=row["id"], target=row["target"], count=row["count"], image=image, arm=arm, family=fam,
                served=served, prompt=prompt, text="".join(parts), reasoning="".join(rparts), finish=finish, usage=usage,
                total_ms=ms(t0, t_end), first_chunk_ms=ms(t0, t_first), first_content_ms=ms(t0, t_fc),
                last_content_ms=ms(t0, t_lc), decode_ms=ms(t_fc, t_lc), wall_start=round(wall0, 3), metrics=md)
rows = {r["id"]: r for r in S["rows"]}
n = 0
with open(out + ".part", "w") as f:
    def w(x):
        f.write(json.dumps(x) + "\n"); f.flush()
    for wr in S["warmup"]:
        for k in range(2):
            w(one(wr, "warmup", k))
    for y, order in enumerate(S["orders"]):
        for i in order:
            w(one(rows[i], "timed", y)); n += 1
            if SMOKE and n >= SMOKE:
                break
        if SMOKE and n >= SMOKE:
            break
        print(f"{served} repeat {y} done", flush=True)
    for i in (S["orders"][0] if not SMOKE else S["orders"][0][:2]):
        w(one(rows[i], "probe_image", 0, image=True, max_tokens=1))
        w(one(rows[i], "probe_text", 0, image=False, max_tokens=1))
pathlib.Path(out + ".part").rename(out)
print(f"{served} done: {n} timed", flush=True)
