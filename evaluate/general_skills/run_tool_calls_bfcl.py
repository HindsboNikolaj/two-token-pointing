#!/usr/bin/env python3
"""Run and score BFCL function-calling questions with the official evaluation package."""
import argparse, base64, copy, io, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bfcl_eval.constants.enums import Language, ModelStyle, ReturnFormat
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.model_handler.utils import convert_to_tool, default_decode_ast_prompting, system_prompt_pre_processing_chat_model
from bfcl_eval.utils import is_empty_output, is_function_calling_format_output, load_dataset_entry, load_ground_truth_entry

CATS = ("simple_python", "irrelevance")
FENCE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\s*\n?(.*?)\n?```\s*$", re.S)


def blank_png():
    from PIL import Image
    b = io.BytesIO(); Image.new("RGB", (448, 448), (255, 255, 255)).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def build(entry, mode, blank):
    msgs = copy.deepcopy(entry["question"][0])
    body = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}}
    if mode == "prompt":
        msgs = system_prompt_pre_processing_chat_model(msgs, entry["function"], entry["id"])
    else:
        body["tools"] = convert_to_tool(entry["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
        body["tool_choice"] = "auto"
    if blank:
        for m in msgs:
            if m["role"] == "user":
                m["content"] = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blank}"}},
                                {"type": "text", "text": m["content"]}]
                break
    body["messages"] = msgs
    return body


def ask(base, served, body):
    body = {**body, "model": served}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    err = None
    for _ in range(3):   # transport retries only; a model answer is never re-asked
        try:
            t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=1800)); c = r["choices"][0]
            return {"raw_text": c["message"].get("content") or "", "tool_calls": c["message"].get("tool_calls") or [],
                    "finish": c.get("finish_reason"), "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                    "seconds": round(time.time() - t, 3)}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300]!r}"; break     # a 4xx/5xx is that entry's answer, not retried
        except Exception as e:  # noqa: BLE001
            err = repr(e); time.sleep(5)
    return {"raw_text": "", "tool_calls": [], "finish": "error", "error": err, "completion_tokens": 0}


def decode(mode, a):
    """-> (decoded or None, error or None, fence_stripped)"""
    if mode == "fc":
        if not a["tool_calls"]:
            return [], None, False
        try:
            return [{c["function"]["name"]: json.loads(c["function"]["arguments"])} for c in a["tool_calls"]], None, False
        except Exception as e:  # noqa: BLE001
            return None, f"tool call arguments: {e}", False
    text, fs = a["raw_text"], False
    m = FENCE.match(text)
    if m:
        text, fs = m.group(1), True
    try:
        return default_decode_ast_prompting(text, ReturnFormat.PYTHON), None, fs
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}", fs


def score(cat, entry, gt, mode, dec, derr):
    if cat == "irrelevance":
        contain = dec is not None and not is_empty_output(dec)
        return {"right": not contain, "parse_failure": False}
    if dec is None:
        return {"right": False, "parse_failure": True, "error": derr}
    if not is_function_calling_format_output(dec):
        return {"right": False, "parse_failure": True, "error": "not function-call format"}
    r = ast_checker(entry["function"], dec, gt["ground_truth"], Language.PYTHON, cat,
                    "gpt-4o-2024-11-20-FC" if mode == "fc" else "gpt-4o-2024-11-20")
    return {"right": bool(r["valid"]), "parse_failure": False, "error": r.get("error"), "error_type": r.get("error_type")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("prompt", "fc")); ap.add_argument("--base", required=True)
    ap.add_argument("--served-name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--blank-image", action="store_true")
    ap.add_argument("--reread", action="store_true",
                    help="After a complete run, also write Python/JSON re-read counts to OUT.reread.json")
    a = ap.parse_args()
    import threading
    blank = blank_png() if a.blank_image else None
    jobs = []
    for cat in CATS:
        ents = load_dataset_entry(cat)
        gts = {g["id"]: g for g in load_ground_truth_entry(cat)} if cat != "irrelevance" else {}
        if a.limit:
            ents = ents[:a.limit // 2]
        jobs += [(cat, e, gts.get(e["id"])) for e in ents]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # incremental + resumable: each scored row is appended as it lands; a restart skips ids already in the file
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [j for j in jobs if j[1]["id"] not in done]
    lock = threading.Lock(); f = open(a.out, "a")
    t0 = time.time()

    def one(j):
        cat, e, gt = j
        o = ask(a.base, a.served_name, build(e, a.mode, blank))
        dec, derr, fs = decode(a.mode, o)
        s = score(cat, e, gt, a.mode, dec, derr)
        row = {"id": e["id"], "category": cat, "mode": a.mode, "blank_image": bool(blank), **o,
               "decoded": dec, "decode_error": derr, "fence_stripped": fs, **s}
        with lock:
            f.write(json.dumps(row, default=str) + "\n"); f.flush()
    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(one, todo))
    f.close()
    want = {j[1]["id"] for j in jobs}
    rows = {}
    for l in open(a.out):
        if l.strip():
            r = json.loads(l)
            if r["id"] in want:
                rows.setdefault(r["id"], r)
    summ = {c: {"n": 0, "right": 0, "parse_failures": 0, "transport_errors": 0} for c in CATS}
    for r in rows.values():
        su = summ[r["category"]]; su["n"] += 1; su["right"] += r["right"]; su["parse_failures"] += r["parse_failure"]
        su["transport_errors"] += r["finish"] == "error"
    for su in summ.values():
        su["accuracy"] = round(100 * su["right"] / max(1, su["n"]), 2)
        su["parse_failure_rate"] = round(100 * su["parse_failures"] / max(1, su["n"]), 2)
    meta = {"mode": a.mode, "served_name": a.served_name, "limit": a.limit, "blank_image": bool(blank), "seconds": round(time.time() - t0, 1),
            "answered_this_call": len(todo), "resumed_from": len(done), "complete": len(rows) == len(want),
            "package": "bfcl-eval==2026.3.23", "summary": summ, "how": __doc__.strip().splitlines()[0]}
    json.dump(meta, open(a.out.replace(".jsonl", "") + ".summary.json", "w"), indent=1)
    print(json.dumps(meta))
    if a.reread:
        from bfcl_reread import rescore_file, write_counts
        write_counts({a.served_name: rescore_file(a.out)},
                     str(Path(a.out).with_suffix(".reread.json")))


if __name__ == "__main__":
    main()
