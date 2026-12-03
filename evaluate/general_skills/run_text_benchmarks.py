#!/usr/bin/env python3
"""Run text-question evaluation requests with the saved prompts and scoring rules."""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "source/drift")
import text_bench as TB  # his file (copy); only ask/num/gsm_pred are used

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--served-name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--gsm-subset", default=None); ap.add_argument("--concurrency", type=int, default=32)
ap.add_argument("--max-tokens", type=int, default=2048)
a = ap.parse_args()
his = json.load(open("source/drift/his/drift2-e2b-base/text.json"))["answers"]
jobs = [(x["task"], x["id"], x["sent_prompt"], x.get("gold")) for x in his]
if a.gsm_subset:
    keep = set(map(str, json.load(open(a.gsm_subset))["ids"]))
    jobs = [j for j in jobs if j[0] != "gsm8k" or str(j[1]) in keep]
if a.limit:
    jobs = [j for j in jobs if j[0] == "gsm8k"][:a.limit // 2] + [j for j in jobs if j[0] == "ifeval"][:a.limit - a.limit // 2]
t0 = time.time()
with ThreadPoolExecutor(a.concurrency) as ex:
    outs = list(ex.map(lambda j: TB.ask(a.base, a.served_name, j[2], a.max_tokens), jobs))
ans = []
for (task, rid, prompt, gold), o in zip(jobs, outs):
    x = {"task": task, "id": rid, "sent_prompt": prompt, **o}
    if task == "gsm8k":
        pred = TB.gsm_pred(o["raw_text"]); x.update(gold=gold, pred=pred, score=float(pred is not None and pred == gold))
    ans.append(x)
g = [x["score"] for x in ans if x["task"] == "gsm8k"] or [0]
json.dump({"served_name": a.served_name, "limit": a.limit, "gsm_subset": a.gsm_subset, "seconds": round(time.time() - t0), "summary": {"gsm8k": round(100 * sum(g) / len(g), 2)},
           "how": __doc__.strip().splitlines()[0], "answers": ans}, open(a.out, "w"), indent=0)
print(json.dumps({"gsm8k": round(100 * sum(g) / len(g), 2), "n": len(ans)}))
