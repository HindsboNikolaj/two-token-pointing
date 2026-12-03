"""Ask released pointing specialists through the supplied model server."""
import argparse, base64, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ITEMS = Path(__file__).resolve().parent / "point_items.json"


def prompt(family, it):
    if family == "rexomni":
        return f"Point to {it['phrase']}." + it["hint"]
    if family == "qwen25vl":   # Qwen2.5-VL cookbook spatial_understanding.ipynb @ f61c3cdc (Jan 2025), its English point example
        return f"point to {it['phrase']}, output its coordinates in XML format <points x y>object</points>"
    if family == "locate":   # the original native prompt (NPR LOCATE_PREFIX)
        return f"Point to: {it['phrase']}." + it["hint"]
    raise ValueError(f"unsupported specialist family: {family}")


def body(family, it, served):
    b64 = base64.b64encode(Path(it["native_png"]).read_bytes()).decode()
    user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                                        {"type": "text", "text": prompt(family, it)}]}
    if family == "qwen25vl":   # the cookbook's inference(): system "You are a helpful assistant", text BEFORE the image
        user = {"role": "user", "content": [user["content"][1], user["content"][0]]}
    msgs = ([{"role": "system", "content": "You are a helpful assistant"}] if family in ("rexomni", "qwen25vl") else []) + [user]
    return {"model": served, "messages": msgs, "temperature": 0.0, "top_p": 1.0, "max_tokens": 1024,
            "repetition_penalty": 1.0 if family in ("locate", "qwen25vl") else 1.05, "skip_special_tokens": False}


def ask(base, b):
    req = urllib.request.Request(base + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    err = None
    for attempt in range(3):
        try:
            t = time.time()
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            c = r["choices"][0]
            return {"raw_text": c["message"]["content"] or "", "finish": c["finish_reason"],
                    "completion_tokens": r["usage"]["completion_tokens"], "seconds": round(time.time() - t, 3)}
        except Exception as e:  # noqa: BLE001
            err = repr(e); time.sleep(5)
    return {"raw_text": "", "finish": "error", "error": err, "completion_tokens": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=("rexomni", "locate", "qwen25vl"))
    ap.add_argument("--base", required=True); ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--nonsteer", action="store_true")
    ap.add_argument("--sets", default="PA,CA", help="comma list of PA, CA, RC (RefCOCOg 1,000), RCA (RefCOCOg absent 300)")
    a = ap.parse_args()
    items = [i for i in json.load(open(ITEMS))["items"] if i["set"] in a.sets.split(",")]
    if a.nonsteer:   # PointArena 782 not-steerable only
        items = [i for i in items if not i["steerable"]]
    if a.limit:
        items = [i for i in items if i["set"] == "PA"][:a.limit // 2] + [i for i in items if i["set"] == "CA"][:a.limit - a.limit // 2]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [i for i in items if i["id"] not in done]
    print(f"{a.family}: {len(todo)} to ask, {len(done)} already answered", flush=True)
    t0 = time.time()
    with out.open("a") as f, ThreadPoolExecutor(a.concurrency) as ex:
        for it, r in zip(todo, ex.map(lambda it: ask(a.base, body(a.family, it, a.served_name)), todo)):
            f.write(json.dumps({"id": it["id"], "set": it["set"], "steerable": it["steerable"], "family": a.family,
                                "sent_prompt": prompt(a.family, it), "size": it["size"], **r}) + "\n"); f.flush()
    wall = time.time() - t0
    if todo:
        spr = wall / len(todo)
        print(json.dumps({"answered": len(todo), "wall_s": round(wall, 1), "s_per_request": round(spr, 3),
                          "projected_a100_h_all_1482": round(spr * 1482 / 3600, 3)}), flush=True)


if __name__ == "__main__":
    main()
