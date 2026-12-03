"""Specialist model server backends. Each: __init__(model_path, device) loads one replica; generate(reqs) -> list of
{"text", "finish": "stop"|"length", "completion_tokens", "prompt_tokens"}; .note = what was loaded (versions, settings).
A request = {"messages": [{"role", "content": [{"type": "text", "text"} | {"type": "image", "b64"}]}],
             "max_tokens": int, "repetition_penalty": float|None}. Decoding is greedy everywhere.

rexomni   Transformers path of NATIVE_POINT_MODELS.md / rexomni_decoder.py: vendor SLOW tokenizer (refuses the fast one),
          min/max pixels 12544 / 2007040, FlashAttention 2 on GPU, left-padded batches, repetition penalty 1.05
          (vendor default), special tokens kept in the text (coordinate tokens <0>..<999> stay visible).
locate    LocateAnything-3B exactly as locate_absent.py (the stored slow-greedy answers): trust_remote_code, text SDPA,
          vision FlashAttention 2, generation_mode "slow", greedy, repetition penalty 1.0, one request at a time.
          Text-only requests: LOCATE_TEXT_ONLY=blank (default; a 448x448 white image, labelled: its generate() requires pixel_values).
moondream kestrel 0.7.0 InferenceEngine (Photon), query(image, text, reasoning=False), temperature 0, top_p 1; requests
          with no image get a blank white 448x448 image (labelled in the note).
fake      CPU test double: canned answers, no model.
"""
from __future__ import annotations

import base64
import io
import os
import sys

BLANK = (448, 448)


def pil(b64):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def blank():
    from PIL import Image
    return Image.new("RGB", BLANK, (255, 255, 255))


def text_of(msg):
    return "".join(p["text"] for p in msg["content"] if p["type"] == "text")


def cut(tokens, eos, cap):
    """First eos ends the answer (eos dropped); else the answer is cut at its own cap."""
    for k, t in enumerate(tokens[:cap]):
        if t in eos:
            return tokens[:k], "stop"
    return tokens[:cap], "length"


class Fake:
    def __init__(self, model, device):
        self.note = {"engine": "fake", "model": model}

    def generate(self, reqs):
        out = []
        for r in reqs:
            u = [m for m in r["messages"] if m["role"] == "user"][-1]
            q = text_of(u)
            n_img = sum(p["type"] == "image" for p in u["content"])
            if "Point to" in q or "Type: point" in q:
                t = "<|0.25,0.75|>" if "Type: point" in q else \
                    "<|object_ref_start|>x<|object_ref_end|><|box_start|><250><750><|box_end|>"
            elif "answer is" in q:
                t = "Step one. The answer is 42."
            else:
                t = f"fake answer ({n_img} image)"
            out.append({"text": t, "finish": "stop", "completion_tokens": len(t.split()), "prompt_tokens": len(q.split())})
        return out


class Rex:
    def __init__(self, model, device):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch, self.device = torch, device
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        attention = "sdpa" if device == "cpu" else "flash_attention_2"
        self.proc = AutoProcessor.from_pretrained(model, min_pixels=12544, max_pixels=2007040, use_fast=False)
        tok = self.proc.tokenizer
        if tok.is_fast or tok.encode("<0>", add_special_tokens=False) != [150643]:
            raise ValueError("RexOmni requires the vendor slow tokenizer with its original token IDs.")
        tok.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=dtype, attn_implementation=attention, device_map=device, trust_remote_code=True).eval()
        if max(tok.get_vocab().values()) >= self.model.get_input_embeddings().num_embeddings:
            raise ValueError("The tokenizer contains IDs outside the embedding table.")
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
        self.note = {"engine": "Transformers", "transformers": transformers.__version__, "torch": torch.__version__,
                     "dtype": str(dtype), "attention": attention, "tokenizer_class": type(tok).__name__,
                     "use_fast": False, "model_snapshot": model, "min_pixels": 12544, "max_pixels": 2007040,
                     "do_sample": False, "repetition_penalty_default": 1.05, "eos": sorted(self.eos)}

    def generate(self, reqs):
        torch, tok = self.torch, self.proc.tokenizer
        texts, images = [], []
        sysp = os.environ.get("REX_SYSTEM")   # mode check: the vendor wrapper's system prompt, verbatim
        for r in reqs:
            msgs = []
            if sysp and not any(m["role"] == "system" for m in r["messages"]):
                msgs.append({"role": "system", "content": sysp})
            for m in r["messages"]:
                if m["role"] == "system":
                    msgs.append({"role": "system", "content": text_of(m)}); continue
                content = []
                for p in m["content"]:
                    if p["type"] == "image":
                        im = pil(p["b64"]); images.append(im); content.append({"type": "image", "image": im})
                    else:
                        content.append({"type": "text", "text": p["text"]})
                msgs.append({"role": m["role"], "content": content})
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = self.proc(text=texts, images=images or None, padding=True, return_tensors="pt").to(self.device)
        rp = next((r["repetition_penalty"] for r in reqs if r.get("repetition_penalty")), 1.05)
        mx = max(r["max_tokens"] for r in reqs)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=mx, do_sample=False, repetition_penalty=rp,
                                      pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:].tolist()
        n_prompt = int(inputs["attention_mask"].sum(1).max())
        res = []
        for r, toks, am in zip(reqs, gen, inputs["attention_mask"]):
            toks, fin = cut(toks, self.eos, r["max_tokens"])
            res.append({"text": tok.decode(toks, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                        "finish": fin, "completion_tokens": len(toks) + (fin == "stop"), "prompt_tokens": int(am.sum())})
        return res


class Locate:
    MODEL_DEFAULT = ("hub/models--nvidia--LocateAnything-3B/snapshots/"
                     "c32291ca5e996f5a7a485845b4f57a233936bba0")

    def __init__(self, model, device):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
        self.torch, self.device = torch, device
        self.dtype = torch.bfloat16 if device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
        cfg.text_config._attn_implementation = "sdpa"
        cfg.vision_config._attn_implementation = "flash_attention_2" if device != "cpu" else "sdpa"
        self.model = AutoModel.from_pretrained(model, config=cfg, torch_dtype=self.dtype,
                                               trust_remote_code=True).to(device).eval()
        self.text_only = os.environ.get("LOCATE_TEXT_ONLY", "blank")  # its generate() requires pixel_values (CPU smoke check)
        self.note = {"engine": "Transformers (locate_absent.py path)", "transformers": transformers.__version__,
                     "torch": torch.__version__, "model_snapshot": model, "generation_mode": "slow",
                     "sampling": "greedy", "repetition_penalty": 1.0, "text_only_input": self.text_only,
                     "attention": {"text": "sdpa", "vision": cfg.vision_config._attn_implementation}}

    def one(self, r):
        import contextlib
        import re
        torch = self.torch
        msgs, ims = [], []
        for m in r["messages"]:
            content = []
            for p in m["content"]:
                if p["type"] == "image":
                    im = pil(p["b64"]); ims.append(im); content.append({"type": "image", "image": im})
                else:
                    content.append({"type": "text", "text": p["text"]})
            msgs.append({"role": m["role"], "content": content})
        if not ims and self.text_only == "blank":
            u = [m for m in msgs if m["role"] == "user"][-1]
            u["content"].insert(0, {"type": "image", "image": blank()})
        chat = self.proc.py_apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = self.proc.process_vision_info(msgs)
        inputs = self.proc(text=[chat], images=images, videos=videos, return_tensors="pt").to(self.device)
        pv = inputs.get("pixel_values")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            resp = self.model.generate(pixel_values=pv.to(self.dtype) if pv is not None else None,
                                       input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                       image_grid_hws=inputs.get("image_grid_hws", None), tokenizer=self.tok,
                                       max_new_tokens=r["max_tokens"], use_cache=True, generation_mode="slow",
                                       verbose=True, temperature=0, top_p=1.0, repetition_penalty=1.0)
        answer, _hist, info = resp if isinstance(resp, tuple) else (resp, None, "")
        stats = {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.]+)", info or "")}
        answer = answer or ""
        stopped = "<|im_end|>" in answer
        text = answer.split("<|im_end|>")[0]
        n = int(stats.get("num_tokens") or len(self.tok.encode(answer, add_special_tokens=False)))
        return {"text": text, "finish": "stop" if stopped or n < r["max_tokens"] else "length",
                "completion_tokens": n, "prompt_tokens": int(inputs["input_ids"].shape[1])}

    def generate(self, reqs):
        return [self.one(r) for r in reqs]


class Moondream:
    def __init__(self, model, device):
        import asyncio
        import torch
        from importlib.metadata import version
        from kestrel import InferenceEngine
        from kestrel.config import RuntimeConfig
        self.loop = asyncio.new_event_loop()
        mb = int(os.environ.get("MD_MAX_BATCH", "16"))
        self.text_only = os.environ.get("MD_TEXT_ONLY", "blank")   # blank (plan default, labelled) | none (query(image=None))
        cfg = RuntimeConfig(model="moondream3.1-9B-A2B", device=device, dtype=torch.bfloat16, max_batch_size=mb,
                            enable_prefix_cache=False)
        self.eng = self.loop.run_until_complete(InferenceEngine.create(cfg))
        self.note = {"engine": "kestrel InferenceEngine (Photon)", "kestrel": version("kestrel"),
                     "torch": torch.__version__, "model": "moondream3.1-9B-A2B", "skill": "query(reasoning=False)",
                     "settings": {"temperature": 0.0, "top_p": 1.0}, "max_batch_size": mb,
                     "enable_prefix_cache": False, "text_only_input": f"blank white image {BLANK[0]}x{BLANK[1]}" if self.text_only == "blank" else "no image (query(image=None))"}

    def generate(self, reqs):
        import asyncio
        import numpy as np

        async def one(r):
            u = [m for m in r["messages"] if m["role"] == "user"][-1]
            ims = [pil(p["b64"]) for p in u["content"] if p["type"] == "image"]
            im = ims[0] if ims else (None if self.text_only == "none" else blank())
            sys_txt = "\n\n".join(text_of(m) for m in r["messages"] if m["role"] == "system")   # e.g. BFCL's function list
            q = (sys_txt + "\n\n" + text_of(u)) if sys_txt else text_of(u)
            res = await self.eng.query(None if im is None else np.asarray(im), q, reasoning=False,
                                       settings={"temperature": 0.0, "top_p": 1.0, "max_tokens": r["max_tokens"]})
            out = dict(getattr(res, "output", None) or {})
            text = out.get("answer") if isinstance(out.get("answer"), str) else (out.get("text") or "")
            m = getattr(res, "metrics", None)
            n = int(getattr(m, "output_tokens", 0) or getattr(m, "decode_tokens", 0) or getattr(m, "tokens", 0) or 0)
            fin = getattr(res, "finish_reason", None) or ("length" if n and n >= r["max_tokens"] else "stop")
            return {"text": text, "finish": fin, "completion_tokens": n,
                    "prompt_tokens": int(getattr(m, "input_tokens", 0) or 0)}
        async def all_():   # gather inside the engine's own loop (a gather built outside it binds another loop)
            return await asyncio.gather(*[one(r) for r in reqs])
        return self.loop.run_until_complete(all_())


def make(name, model, device):
    return {"fake": Fake, "rexomni": Rex, "locate": Locate, "moondream": Moondream}[name](model, device)
