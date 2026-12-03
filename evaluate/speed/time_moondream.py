#!/usr/bin/env python3
"""source Moondream 3.1 point call (kestrel in-process; adapted from decode-v2 md_point.py, A100).
Same sample and payloads as the vLLM configs: 4 untimed warm-ups, then 3 x 40 timed requests in the sample orders.
Times: perf_counter around eng.point (total), plus kestrel metrics (prefill_time_ms, ttft_ms, decode_time_ms, tokens).
usage: CUDA_VISIBLE_DEVICES=<uuid> python3.13 md_point.py <out jsonl>"""
import asyncio, json, os, pathlib, sys, time
T = pathlib.Path(os.environ["COORDPOINT_RUNS"])
out = sys.argv[1]
SMOKE = int(os.environ.get("SMOKE", "0"))
S = json.load(open(T / "sample" / "sample.json"))
def img(p):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(T / "payloads" / p).convert("RGB"))
async def main():
    import torch
    from kestrel import InferenceEngine
    from kestrel.config import RuntimeConfig
    cfg = RuntimeConfig(model="moondream3.1-9B-A2B", device="cuda", dtype=torch.bfloat16, max_batch_size=8, enable_prefix_cache=False, **({"model_path": os.environ["MD_MODEL_PATH"]} if os.environ.get("MD_MODEL_PATH") else {}), page_size=int(os.environ.get("MD_PAGE_SIZE", "1")), **({"kv_cache_pages": int(os.environ["MD_KV_PAGES"])} if os.environ.get("MD_KV_PAGES") else {}))
    if os.environ.get("MD_NO_MEGAKERNEL"):
        # reproduce the A100's decode path on the H100 (no Moondream megakernel ships for SM80, so the A100
        # decodes natively with CUDA graphs). Harness-level: Kestrel resolves its megakernel target through this
        # function once at load (kestrel/models/moondream/runtime.py:853-861); None -> no megakernel buckets -> native + graphs.
        import kestrel_kernels.megakernel as _mk
        _mk.deploy_target = lambda *a, **k: None
    eng = await InferenceEngine.create(cfg)
    # log what Kestrel actually runs (weights dtypes, KV cache dtype, page size, decode megakernel eligibility)
    try:
        import collections
        rt = eng.runtime
        pd = collections.Counter(str(p.dtype) for p in rt.model.parameters())
        pb = collections.Counter(str(b.dtype) for b in rt.model.buffers())
        pbytes = collections.Counter()
        for p in rt.model.parameters(): pbytes[str(p.dtype)] += p.numel() * p.element_size()
        moe = {n: str(t.dtype) for n, t in list(rt.model.named_parameters()) + list(rt.model.named_buffers()) if "experts" in n}
        from kestrel_kernels import megakernel as mk
        info = dict(kestrel_load_info=True, device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    model_path=str(getattr(cfg, "model_path", None)), kv_cache_dtype=str(getattr(rt, "kv_cache_dtype", None)),
                    page_size=getattr(rt, "page_size", None), kv_scales_loaded=getattr(rt, "_kv_layer_k_scales", None) is not None,
                    megakernel_target=str(mk.deploy_target(rt.model_name, rt.device)), megakernel_buckets=sorted(getattr(rt, "_megakernel_buckets", [])),
                    cuda_graphs=getattr(rt, "_use_cuda_graphs", None), param_dtypes=dict(pd), buffer_dtypes=dict(pb),
                    param_gb_by_dtype={k: round(v / 1e9, 3) for k, v in pbytes.items()}, expert_tensors_sample=dict(list(moe.items())[:6]), n_expert_tensors=len(moe))
        print("KESTREL_LOAD_INFO " + json.dumps(info), flush=True)
        json.dump(info, open(out + ".loadinfo.json", "w"), indent=1)
    except Exception as e:
        print("KESTREL_LOAD_INFO failed:", repr(e), flush=True)
    settings = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512, "max_objects": 50}
    rows = {r["id"]: r for r in S["rows"]}
    async def one(r, phase, rep):
        # MD_BYTES=1 passes the JPEG bytes and Kestrel decodes them inside the clock (as vLLM decodes inside the timed request);
        # file read stays outside (the vLLM client also builds its request body before its clock starts).
        im = (T / "payloads" / r["payload"]).read_bytes() if os.environ.get("MD_BYTES") == "1" else img(r["payload"]); wall0 = time.time(); t = time.perf_counter()
        res = await eng.point(im, r["target"], settings=settings)
        total = (time.perf_counter() - t) * 1000
        m = getattr(res, "metrics", None)
        md = {k: getattr(m, k) for k in dir(m) if not k.startswith("_") and isinstance(getattr(m, k, None), (int, float, str))} if m is not None else {}
        pts = (dict(getattr(res, "output", None) or {})).get("points") or []
        return dict(phase=phase, rep=rep, id=r["id"], target=r["target"], count=r["count"], arm="point", family="moondream",
                    n=len(pts), points=pts, metrics=md, total_ms=round(total, 3), wall_start=round(wall0, 3))
    n = 0
    with open(out + ".part", "w") as f:
        for w in S["warmup"]:
            for k in range(2):
                f.write(json.dumps(await one(w, "warmup", k), default=str) + "\n")
        for y, order in enumerate(S["orders"]):
            for i in order:
                f.write(json.dumps(await one(rows[i], "timed", y), default=str) + "\n"); f.flush(); n += 1
                if SMOKE and n >= SMOKE:
                    break
            if SMOKE and n >= SMOKE:
                break
            print("moondream repeat", y, "done", flush=True)
    try:
        from kestrel_kernels import megakernel as _mk2
        li = json.load(open(out + ".loadinfo.json")); li["megakernel_launch_count_after_run"] = _mk2.launch_count(); li["no_megakernel_switch"] = bool(os.environ.get("MD_NO_MEGAKERNEL"))
        json.dump(li, open(out + ".loadinfo.json", "w"), indent=1); print("MEGAKERNEL_LAUNCHES", li["megakernel_launch_count_after_run"], flush=True)
    except Exception as e:
        print("launch_count failed", repr(e), flush=True)
    pathlib.Path(out + ".part").rename(out)
    print("moondream done", n, flush=True)
asyncio.run(main())
