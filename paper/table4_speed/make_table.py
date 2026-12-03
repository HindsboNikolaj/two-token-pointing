#!/usr/bin/env python3
"""Print submitted Table 4 and supplementary Table S8 from stored timing fits."""
import json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
FRESH = Path(os.environ.get("COORDPOINT_OUT", "out/table4_speed")) / "RESULT.json"
MODELS = (("e2b", "Gemma 4 E2B"), ("q2b", "Qwen3.5-2B"), ("e4b", "Gemma 4 E4B"), ("q9b", "Qwen3.5-9B"))
ARMS = (("base", "Base"), ("json", "JSON"), ("coord", "Coord."))
TOKEN_B = {"e2b-base": 7.1, "e2b-json": 3.0, "e2b-coord": 1.0,
           "q2b-base": 11.0, "q2b-json": 3.0, "q2b-coord": 1.0,
           "e4b-base": 9.3, "e4b-json": 3.0, "e4b-coord": 1.0,
           "q9b-base": 11.0, "q9b-json": 3.0, "q9b-coord": 1.0,
           "moondream-graph-bytes": 1.0}

def parts(c, at):
    p=c["part_b"]
    pre=sum(p[k][at] for k in ("http_server", "input_proc", "queue"))
    result=[round(pre),round(p["prefill"][at]),round(p["decode"][at]),round(c["at1_ms"] if at=="at1" else c["at16_ms"])]
    return result

def main():
    configs=json.loads((HERE/"results.json").read_text())["configs"]
    if FRESH.exists():
        fresh=json.loads(FRESH.read_text())["configs"]
        for key,c in configs.items():
            if key not in fresh: raise ValueError(f"fresh timing fit lacks {key}")
            for field in ("slope_ms","at1_ms","at16_ms"):
                if field not in c: continue
                if abs(c[field]-fresh[key][field])>1e-5: raise ValueError(f"fresh timing fit differs for {key} {field}")
        configs=fresh
    print("Table 4")
    print("| Model | Answer | a | b | Per token | Per point | Pre. | Prefill | Decode | Total |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model,label in MODELS:
        for arm,answer in ARMS:
            key=f"{model}-{arm}"; c=configs[key];a=c["xcheck"]["tokens_per_point"]
            token_ms=c["xcheck"]["ms_per_token_median"]
            pre,prefill,decode,total=parts(c,"at1")
            print(f"| {label} | {answer} | {a:.1f} | {TOKEN_B[key]:.1f} | {token_ms:.2f} | {c['slope_ms']:.1f} | {pre} | {prefill} | {decode} | {total} |")
        if model=="q2b":
            key="moondream-graph-bytes";c=configs[key];pre,prefill,decode,total=parts(c,"at1")
            print(f"| Moondream 3.1 | Coord. | 2.0 | 1.0 | {2.47:.2f} | {c['slope_ms']:.1f} | {pre} | {prefill} | {decode} | {total} |")
    print("\nTable S8")
    print("| Model | Answer | Pre. | Prefill | Decode | Total |")
    print("|---|---|---:|---:|---:|---:|")
    for model,label in MODELS:
        for arm,answer in ARMS:
            c=configs[f"{model}-{arm}"];print(f"| {label} | {answer} | "+" | ".join(f"{n:,}" for n in parts(c,"at16"))+" |")
if __name__=="__main__":main()
