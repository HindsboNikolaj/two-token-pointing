#!/usr/bin/env python3
"""Score Flickr30k captions with CIDEr-D and the standard caption-evaluation tokenizer."""
import json, os, sys
os.environ["PATH"] = "data/cache/env/jre/bin:" + os.environ.get("PATH", "")
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.cider.cider import Cider
refs = json.load(open("data/cache/images/drift-v3/flickr30k/references.json"))
ans = {x["id"]: (x.get("raw_text") or "").strip() for x in json.load(open(sys.argv[1]))["answers"] if x["task"] == "caption"}
ids = [i for i in refs if i in ans]
tok = PTBTokenizer()
gts = tok.tokenize({i: [{"caption": c} for c in refs[i]] for i in ids})
res = tok.tokenize({i: [{"caption": ans[i]}] for i in ids})
mean, per = Cider().compute_score(gts, res)
out = {"cider_d": round(100 * float(mean), 2), "n": len(ids), "missing": len(refs) - len(ids), "empty": sum(not ans[i] for i in ids),
       "scorer": "pycocoevalcap 1.2 PTBTokenizer + Cider (CIDEr-D), refs = Karpathy raw sentences",
       "per_image": {i: round(100 * float(s), 3) for i, s in zip(ids, per)}}
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=0)
print(json.dumps({k: v for k, v in out.items() if k != "per_image"}))
