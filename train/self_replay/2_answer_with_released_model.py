#!/usr/bin/env python3
"""Answer self-replay prompts with the released model.

The paper's prompt sources are selected separately for each batch. This command
keeps their original sampling seeds and writes one prompts.jsonl per batch.
"""
import argparse
from pathlib import Path

def regular(a):
    import argparse, base64, glob, hashlib, json, os, random, shutil, sys, time, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[2]
    SEED = 20261113
    COORDS = ROOT / "data/cache/pointing-corpus/train_v3.jsonl"
    CONTRACT = ROOT / "data/cache/training-50k/train.jsonl"
    BREADTH = ROOT / "data/cache/nonpointing-corpus/canonical/train.jsonl"
    GSM = glob.glob(os.environ.get("TWO_TOKEN_POINTING_GSM8K_ARROW", str(ROOT / "data/sources/gsm8k-train.arrow")))
    GUA = glob.glob(os.environ.get("TWO_TOKEN_POINTING_GUANACO_ARROW", str(ROOT / "data/sources/openassistant-guanaco-train.arrow")))


    def arrow(path):
        import pyarrow as pa   # Only prompt construction reads Arrow files.
        try:
            return pa.ipc.open_stream(open(path, "rb")).read_all().to_pylist()
        except Exception:  # noqa: BLE001
            return pa.ipc.open_file(open(path, "rb")).read_all().to_pylist()


    def prompts(a):
        rng = random.Random(SEED)
        rows, seen = [], set()
        corpus = json.load(open(os.environ.get("TWO_TOKEN_POINTING_METHOD_EXAMPLES", ROOT / "data/sources/method_examples.json")))
        corpus = corpus["examples"] if isinstance(corpus, dict) else corpus
        tv_val = {str(r.get("frame_url", "")).rsplit("/", 1)[-1].split(".")[0] for r in corpus if r.get("dataset") == "textvqa-val"}
        breadth = [json.loads(l) for l in open(BREADTH)]
        ocr = {}
        for r in breadth:
            if r["task"] == "ocr" and r["group"].split(":", 1)[-1] not in tv_val:
                ocr.setdefault(r["image"], r)
        READ = ("Read the text in this image.", "What is written in this image?", "What words can you see in this image?")
        for img in rng.sample(sorted(ocr), 1235):
            rows.append({"id": f"replay:ocr-{ocr[img]['id'].split(':')[-1]}", "skill": "replay_ocr", "dataset": "textocr-train",
                         "image": img, "prompt": rng.choice(READ)})
        qa = sorted((r for r in breadth if r["task"] == "query"), key=lambda r: r["id"])
        for r in rng.sample(qa, 1235):
            rows.append({"id": f"replay:qa-{r['id'].split(':')[-1]}", "skill": "replay_qa", "dataset": r["source"],
                         "image": r["image"], "prompt": r["prompt"]})
        for line in open(COORDS):
            r = json.loads(line)
            if r.get("skill") != "replay_vqa" or (r["image"], r["prompt"]) in seen:
                continue
            seen.add((r["image"], r["prompt"]))
            rows.append({"id": f"replay:{r['id']}", "skill": r["skill"], "dataset": r["dataset"], "image": r["image"], "prompt": r["prompt"]})
        coco = sorted({r["image"] for r in rows if r["dataset"] == "vqav2-coco"})
        for p in rng.sample(coco, min(1500, len(coco))):
            rows.append({"id": f"replay:cap-{Path(p).stem}", "skill": "replay_caption", "dataset": "coco-train2014",
                         "image": p, "prompt": "Describe this image."})
        gsm = arrow(GSM[0])
        for i in sorted(rng.sample(range(len(gsm)), 2000)):
            rows.append({"id": f"replay:gsm8k-train-{i}", "skill": "replay_math", "dataset": "gsm8k-train", "image": None,
                         "prompt": gsm[i]["question"]})
        gua = [g["text"].split("### Human: ", 1)[1].split("### Assistant:", 1)[0].strip() for g in arrow(GUA[0])
               if g["text"].startswith("### Human: ")]
        gua = [(i, t) for i, t in enumerate(gua) if 20 <= len(t) <= 1500]
        for i, t in sorted(rng.sample(gua, 1000)):
            rows.append({"id": f"replay:guanaco-train-{i}", "skill": "replay_chat", "dataset": "openassistant-guanaco", "image": None,
                         "prompt": t})
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        with open(out / "prompts.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print({s: sum(r["skill"] == s for r in rows) for s in sorted({r["skill"] for r in rows})}, "->", out / "prompts.jsonl")


    def ask(base, model, rec, max_tokens):
        content = [{"type": "text", "text": rec["prompt"]}]
        if rec["image"]:
            b64 = base64.b64encode(open(rec["image"], "rb").read()).decode()
            content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}] + content
        body = {"model": model, "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]}
        req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for _ in range(3):
            try:
                r = json.load(urllib.request.urlopen(req, timeout=600))
                c = r["choices"][0]
                return {"answer_text": (c["message"]["content"] or "").strip(), "finish_reason": c["finish_reason"],
                        "completion_tokens": r["usage"]["completion_tokens"]}
            except Exception as e:  # noqa: BLE001
                err = repr(e); time.sleep(5)
        return {"answer_text": "", "finish_reason": "error", "error": err}


    def generate(a):
        out = Path(a.out)
        rows = [json.loads(l) for l in open(out / "prompts.jsonl") if json.loads(l).get("skill") != "replay_tool"]
        t0 = time.time()
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(lambda r: ask(a.base, a.served_name, r, a.max_tokens), rows))
        kept = 0
        with open(out / "answers.jsonl", "w") as f:
            for r, o in zip(rows, res):
                r.update(o, answered_by=a.served_name)
                r["keep"] = o["finish_reason"] == "stop" and bool(o["answer_text"])
                kept += r["keep"]
                f.write(json.dumps(r) + "\n")
        print(f"{kept}/{len(rows)} kept (finished, non-empty) in {time.time() - t0:.0f}s -> {out / 'answers.jsonl'}")


    def stage(a):
        """Reuse prompts for another model, copying images by SHA-256 into the output folder."""
        out = Path(a.out); img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True)
        vm = str(Path(os.environ.get("TWO_TOKEN_POINTING_IMAGE_ROOT", out)).resolve() / "images"); n = 0
        with open(out / "prompts.jsonl", "w") as f:
            for l in open(Path(a.src) / "prompts.jsonl"):
                r = json.loads(l)
                if r["image"]:
                    src = Path(r["image"]); h = hashlib.sha256(src.read_bytes()).hexdigest()
                    dst = img_dir / h[:2] / f"{h}{src.suffix}"
                    if not dst.exists():
                        dst.parent.mkdir(exist_ok=True); shutil.copy(src, dst)
                    r["image"] = f"{vm}/{h[:2]}/{h}{src.suffix}"
                f.write(json.dumps(r) + "\n"); n += 1
        print(f"{n} prompts staged -> {out / 'prompts.jsonl'} (images for {vm})")


    def mix(a):
        out = Path(a.out); rng = random.Random(SEED)
        rep = [json.loads(l) for l in open(out / "answers.jsonl")]
        rep = [r for r in rep if r["keep"]]
        contract = Path(a.contract) if a.contract else CONTRACT
        img_dir = out / "images"; img_dir.mkdir(exist_ok=True)
        vm = str(Path(os.environ.get("TWO_TOKEN_POINTING_IMAGE_ROOT", out)).resolve() / "images")
        for r in rep:
            if r["image"]:
                src = Path(r["image"]); h = hashlib.sha256(src.read_bytes()).hexdigest()
                dst = img_dir / h[:2] / f"{h}{src.suffix}"
                if not dst.exists():
                    dst.parent.mkdir(exist_ok=True); shutil.copy(src, dst)
                r["image"] = f"{vm}/{h[:2]}/{h}{src.suffix}"
            r.update(absent=False, contract="v1-replay")
            for k in ("finish_reason", "completion_tokens", "keep", "error"):
                r.pop(k, None)
        rng.shuffle(rep)
        val_rep, rep = rep[:200], rep[200:]
        val_rep += [json.loads(l) for _, l in zip(range(200), open(contract.with_name("val.jsonl")))]   # + 200 pointing val rows
        point = [json.loads(l) for l in open(contract)]
        point = rng.sample(point, len(rep))
        train = rep + point; rng.shuffle(train)
        for name, rows in (("train", train), ("val", val_rep)):
            with open(out / f"{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        card = {"name": a.name, "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "seed": SEED,
                "train": len(train), "val": len(val_rep), "replay_train": len(rep), "point_train": len(point),
                "by_skill": {s: sum(r["skill"] == s for r in train) for s in sorted({r["skill"] for r in train})},
                "answered_by": sorted({r.get("answered_by") for r in rep if r.get("answered_by")}),
                "images_vm": vm, "how": __doc__.strip().splitlines()[0]}
        (out / "datacard.json").write_text(json.dumps(card, indent=1))
        print(json.dumps(card, indent=1))


    generate(a)

def tool_calls(a):
    import argparse, json, time, urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoProcessor


    def main(a):
        p = AutoProcessor.from_pretrained(a.model)
        rows = [json.loads(l) for l in open(a.prompts)]
        rows = [r for r in rows if r["skill"] == "replay_tool"]

        def ids(r):
            msgs = [{"role": "user", "content": [{"type": "text", "text": r["prompt"]}]}]
            text = p.apply_chat_template(msgs, tools=r["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            x = p(text=[text])["input_ids"][0]
            return [int(t) for t in x]   # a list (Qwen) or a tensor row (Gemma)

        def ask(r):
            body = {"model": a.served_name, "prompt": ids(r), "max_tokens": a.max_tokens, "temperature": 0.0, "top_p": 1.0,
                    "skip_special_tokens": False}
            req = urllib.request.Request(a.base + "/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            err = ""
            for _ in range(3):
                try:
                    o = json.load(urllib.request.urlopen(req, timeout=600))
                    c = o["choices"][0]
                    return {"answer_text": c["text"].strip(), "finish_reason": c["finish_reason"],
                            "completion_tokens": o["usage"]["completion_tokens"]}
                except Exception as e:  # noqa: BLE001
                    err = repr(e); time.sleep(5)
            return {"answer_text": "", "finish_reason": "error", "error": err}

        t0 = time.time()
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(ask, rows))
        kept = 0
        with open(a.out, "w") as f:
            for r, o in zip(rows, res):
                r.update(o, answered_by=a.served_name)
                r["keep"] = o["finish_reason"] == "stop" and bool(o["answer_text"])
                kept += r["keep"]
                f.write(json.dumps(r) + "\n")
        calls = sum(1 for r in rows if r["keep"] and ("<tool_call>" in r["answer_text"] or "call:" in r["answer_text"]))
        print(f"{kept}/{len(rows)} kept (finished, non-empty), {calls} with a tool call, in {time.time() - t0:.0f}s -> {a.out}")


    main(a)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=("regular","tool-calls"),default="regular")
    ap.add_argument("--out",required=True)
    ap.add_argument("--prompts",help="prompt JSONL for tool calls")
    ap.add_argument("--model",help="released model or local snapshot for tool calls")
    ap.add_argument("--base",required=True)
    ap.add_argument("--served-name",required=True)
    ap.add_argument("--max-tokens",type=int,default=1024)
    ap.add_argument("--concurrency",type=int,default=32)
    args=ap.parse_args()
    (regular if args.mode=="regular" else tool_calls)(args)
