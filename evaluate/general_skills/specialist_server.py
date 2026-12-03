#!/usr/bin/env python3
"""OpenAI-style chat server for models with no vLLM path (Rex-Omni slow tokenizer, LocateAnything-3B,
Moondream 3.1 query skill). Stdlib only, so it runs in any of their environments.

The unchanged drift runner (source/repo core/accuracy/run_vllm_accuracy.py, streamed) and mytext.py (non-streamed),
and the pointing client ask_model.py, talk to it exactly as they talk to vLLM:
  GET  /v1/models                     -> {"data": [{"id": <served name>, "max_model_len": ...}]}
  POST /v1/chat/completions           -> chat.completion, or SSE chunks + usage + [DONE] when "stream": true
  anything else (/tokenize, /metrics) -> 404 (the runner records the probe as failed and carries on)
A request carrying "thinking_token_budget" (the runner's capability probe) is answered 200 at once with no generation,
which tells the runner the engine does not know the field (true).

Backends (specialist_backends.py) run in K worker processes (--workers, spawn), each holding one model replica on the visible GPU.
A worker takes one request, then drains up to --batch - 1 more that are already queued (20 ms window), and calls
backend.generate(batch). Greedy always; repetition_penalty = the backend's documented default unless the request sets
one. Per-request max_tokens is honoured (a batch generates to its largest cap, then each answer is cut to its own cap
and marked "length" if cut). Each batch is logged to --log (jsonl: size, seconds, tokens) for the pilot's s/request.

usage: python specialist_server.py --backend rexomni|locate|moondream|fake --model PATH --served-name N
                            --port P [--workers K] [--batch B] [--device cuda] [--log batches.jsonl]
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def worker_main(wid, args, inq, outq):
    sys.path.insert(0, HERE)
    import specialist_backends as backends
    be = backends.make(args["backend"], args["model"], args["device"])
    outq.put(("ready", wid, be.note))
    while True:
        first = inq.get()
        if first is None:
            return
        batch = [first]
        t_end = time.time() + 0.02
        while len(batch) < args["batch"]:
            try:
                batch.append(inq.get(timeout=max(0.0, t_end - time.time())))
            except queue.Empty:
                break
            if batch[-1] is None:
                batch.pop(); inq.put(None); break
        t0 = time.time()
        try:
            res = be.generate([r["req"] for r in batch])
            err = None
        except Exception as exc:  # noqa: BLE001  one batch's failure is that batch's answer, not the server's
            import traceback
            err = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            res = [None] * len(batch)
        dt = time.time() - t0
        for r, o in zip(batch, res):
            outq.put(("done", r["rid"], o, err))
        outq.put(("batch", wid, {"size": len(batch), "seconds": round(dt, 3), "t0": round(t0, 3), "error": err,
                                 "completion_tokens": sum((o or {}).get("completion_tokens", 0) for o in res),
                                 "max_tokens": [r["req"]["max_tokens"] for r in batch]}))


class Hub:
    def __init__(self, a):
        ctx = mp.get_context("spawn")
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.waiting, self.lock = {}, threading.Lock()
        self.log = open(a.log, "a") if a.log else None
        self.notes = {}
        self.procs = [ctx.Process(target=worker_main, daemon=True,
                                  args=(k, {"backend": a.backend, "model": a.model, "device": a.device,
                                            "batch": a.batch}, self.inq, self.outq)) for k in range(a.workers)]
        for p in self.procs:
            p.start()
        while len(self.notes) < a.workers:
            try:
                kind, wid, note = self.outq.get(timeout=10)
            except queue.Empty:
                dead = [k for k, p in enumerate(self.procs) if not p.is_alive()]
                if dead:   # a replica failed to load: exit non-zero so the driver sees a failed start, not a hang
                    print(f"worker(s) {dead} died while loading; exiting", flush=True)
                    for p in self.procs:
                        p.kill()
                    sys.exit(3)
                continue
            if kind == "ready":
                self.notes[wid] = note
                print(f"worker {wid} ready: {json.dumps(note)[:300]}", flush=True)
        threading.Thread(target=self.route, daemon=True).start()

    def route(self):
        while True:
            msg = self.outq.get()
            if msg[0] == "done":
                _, rid, out, err = msg
                with self.lock:
                    slot = self.waiting.pop(rid, None)
                if slot:
                    slot["out"], slot["err"] = out, err
                    slot["ev"].set()
            elif msg[0] == "batch" and self.log:
                self.log.write(json.dumps({"worker": msg[1], **msg[2]}) + "\n"); self.log.flush()

    def ask(self, req):
        rid = uuid.uuid4().hex
        slot = {"ev": threading.Event()}
        with self.lock:
            self.waiting[rid] = slot
        self.inq.put({"rid": rid, "req": req})
        slot["ev"].wait()
        return slot["out"], slot["err"]


def parse_request(body, default_max):
    msgs = []
    for m in body.get("messages") or []:
        c = m.get("content")
        parts = []
        if isinstance(c, str):
            parts.append({"type": "text", "text": c})
        else:
            for p in c or []:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif p.get("type") == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    if not url.startswith("data:"):
                        raise ValueError("only data: image URLs are accepted")
                    parts.append({"type": "image", "b64": url.split(",", 1)[1]})
        msgs.append({"role": m.get("role", "user"), "content": parts})
    return {"messages": msgs, "max_tokens": int(body.get("max_tokens") or default_max),
            "repetition_penalty": body.get("repetition_penalty")}


def make_handler(hub, a):
    created = int(time.time())

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *x):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [{
                    "id": a.served_name, "object": "model", "created": created, "owned_by": "source-shim",
                    "max_model_len": a.max_model_len, "root": a.model,
                    "shim": {"backend": a.backend, "workers": a.workers, "batch": a.batch,
                             "notes": hub.notes.get(0)}}]})
            if self.path.rstrip("/") == "/health":
                return self._json(200, {"ok": True})
            return self._json(404, {"error": "not here"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": "bad json"})
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._json(404, {"error": "not here"})
            cid = "chatcmpl-" + uuid.uuid4().hex[:16]
            if "thinking_token_budget" in body:     # the runner's capability probe: we do not know this field
                out, err = {"text": "", "finish": "stop", "completion_tokens": 0, "prompt_tokens": 0}, None
            else:
                try:
                    req = parse_request(body, a.default_max_tokens)
                except Exception as exc:  # noqa: BLE001
                    return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
                out, err = hub.ask(req)
            if err or out is None:
                return self._json(500, {"error": err or "no answer"})
            usage = {"prompt_tokens": out.get("prompt_tokens", 0), "completion_tokens": out["completion_tokens"],
                     "total_tokens": out.get("prompt_tokens", 0) + out["completion_tokens"]}
            if not body.get("stream"):
                return self._json(200, {"id": cid, "object": "chat.completion", "created": int(time.time()),
                                        "model": a.served_name, "usage": usage, "choices": [{
                                            "index": 0, "finish_reason": out["finish"],
                                            "message": {"role": "assistant", "content": out["text"]}}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def ev(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            base = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": a.served_name}
            ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            if out["text"]:
                ev({**base, "choices": [{"index": 0, "delta": {"content": out["text"]}, "finish_reason": None}]})
            ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": out["finish"]}]})
            ev({**base, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", required=True, choices=("rexomni", "locate", "moondream", "fake"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--default-max-tokens", type=int, default=1024)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    hub = Hub(a)
    import signal

    def bye(*_):   # SIGTERM/SIGINT: take the GPU workers down with the server (spawned children are not killed otherwise)
        for p in hub.procs:
            p.kill()
        os._exit(0)
    signal.signal(signal.SIGTERM, bye); signal.signal(signal.SIGINT, bye)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(hub, a))
    srv.daemon_threads = True
    print(f"shim up: backend {a.backend} served-name {a.served_name} on {a.host}:{a.port} "
          f"workers {a.workers} batch {a.batch}", flush=True)
    try:
        srv.serve_forever()
    finally:
        for _ in hub.procs:
            hub.inq.put(None)


if __name__ == "__main__":
    main()
