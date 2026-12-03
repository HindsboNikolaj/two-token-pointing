#!/usr/bin/env python3
"""Train a coordinate-token or JSON adapter using the paper's answer-only LoRA recipe.

Pass --model, --arm, --train, --val and --out. The coordinate arm uses
1,001 bins and a Gaussian target when --coord-sigma 2 is selected.
GPU execution requires compatible model weights and training dependencies.
"""
from __future__ import annotations
# Coordinate-token training (train/train.py): a copy of the same recipe as train/train.py
# with 1,001 coordinate tokens (0-1000, x first) for Gemma and Qwen, and coord answers from the rows' answer_bins.
# Data: data/training (data/build.py). JSON arm: --arm text (answer_text = contract JSON).

import argparse, hashlib, json, math, os, random, re, sys, time
import importlib.metadata
import platform
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.training_log import TrainingProgress, dataset_inventory, file_sha256, timing_summary
DATA = ROOT / "data/training"
# Both families use 1,001 coordinate bins on a 0-1000 grid, x first.
NB = 1001
COORD_IDS = list(range(258_885, 258_885 + NB))  # Gemma: unused rows <unused2968>.. (ids 258,885-259,885)
# Intent tokens come before the user's text.
INTENT_IDS = {"point": 259_909, "detect": 259_910, "count": 259_911}
INTENT_WORDS = {"point": "point", "detect": "detect", "count": "count"}   # their starting rows
END_ID = 106                                # <turn|>
END_ID_GEMMA = 106                          # gemma_compact rows end with it (Qwen derives its rows from them)

GEMMA = ""  # Pass --model with a local model directory or model identifier.
# LoRA goes on every attention and MLP projection of the 48 decoder layers and on
# nothing else. The patch embedder (model.embed_vision), the audio embedder, the
# token embeddings, the norms and the tied output layer stay frozen.
TARGET = (r"model\.language_model\.layers\.\d+\."
          r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))")
END_OF_TURN = "<turn|>"
IGNORE = -100

# Qwen has too few unused rows for 1,024 bins. Append <loc0000>..<loc1023>
# without changing existing token ids. Its answers use x-y order and <|im_end|>.
# Train attention, MLP and MoE shared-expert LoRA; freeze the vision tower,
# MTP head, norms and routed experts. Use the processor's native image limit.
QWEN_TYPES = ("qwen3_5", "qwen3_5_moe")
QWEN_TARGET = (r"model\.language_model\.layers\.\d+\."
               r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
               r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
               r"|mlp\.(gate_proj|up_proj|down_proj)"
               r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))")
GEMMA_FIRST_BIN = 258_885
FAMILY = "gemma"


def model_family(path):
    t = json.load(open(Path(path) / "config.json")).get("model_type", "")
    return "qwen" if t in QWEN_TYPES else "gemma"


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=["coord", "text"], required=True,
                    help="coord: coordinate-token answers + trainable coordinate rows; text: compact text control")
    ap.add_argument("--train", default=str(DATA / "train.jsonl"))
    ap.add_argument("--val", default=str(DATA / "val_split.jsonl"))
    ap.add_argument("--test", default=str(DATA / "test.jsonl"), help="scored once, after training")
    ap.add_argument("--init", choices=["sinusoid", "digits"], default="sinusoid",
                    help="coord rows start: digit mean + sinusoid, or the digits of the bin's number")
    ap.add_argument("--init-pos-scale", type=float, default=0.5, help="coord rows: sinusoid share at init")
    ap.add_argument("--row-lr", type=float, default=0.0,
                    help="coord rows: their own peak learning rate (0: same as --lr); same schedule")
    ap.add_argument("--init-adapter", default="",
                    help="self-replay: start from a finished adapter (LoRA + coordinate rows), fresh schedule")
    ap.add_argument("--init-lora", default="",
                    help="coord v3: start the LoRA from this adapter (the text arm's), coord rows still new")
    ap.add_argument("--coord-sigma", type=float, default=0.0,
                    help="coord v3: Gaussian bin targets with this sigma in bins (0 = one-hot)")
    ap.add_argument("--shuffle-items", action="store_true",
                    help="coord v3: random point/box order per record instead of sorted")
    ap.add_argument("--intent-token", action="store_true",
                    help="phase B: put the record's intent token (<unused3992..3994>) before the prompt; "
                         "its rows train with the coord rows")
    ap.add_argument("--coord-softmax", choices=["full", "restricted"], default="full",
                    help="phase B: on point/detect answers, normalise over the 1,024 bins + <turn|> only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="train on this prefix of the shuffled order (0.25, 0.5, 1.0)")
    ap.add_argument("--epochs", type=int, default=1,
                    help="repeat complete data passes, reshuffling within skills after the first pass")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--global-batch", type=int, default=16)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--weighting", choices=["sqrt", "token", "sample"], default="sqrt")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-soft-tokens", type=int, default=280)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    ap.add_argument("--eval-every", type=int, default=0, help="0 means at 25/50/75/100%%")
    ap.add_argument("--val-per-skill", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20260928)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gen-per-skill", type=int, default=0,
                    help="at each checkpoint, decode this many validation rows per skill (0: off)")
    ap.add_argument("--path-frame", choices=["box", "image", "image_yx"], default="box",
                    help="the frame of the segment paths in the targets, for the generation checks")
    ap.add_argument("--stop-on-alarm", action="store_true",
                    help="stop when a generation check fails twice running after 50%% of the steps")
    ap.add_argument("--show-masks", type=int, default=0,
                    help="print the loss-visible tokens of the first N records, then continue")
    ap.add_argument("--resume-adapter", default="",
                    help="an adapter-step<N> folder; training continues from step N with the same order")
    ap.add_argument("--rewarm", type=int, default=20,
                    help="on resume, steps over which the learning rate climbs back to its schedule")
    ap.add_argument("--profile-flops-steps", type=int, default=0,
                    help="profile this many optimizer steps for partial operator FLOP estimates (0: disabled)")
    ap.add_argument("--profile-flops-warmup", type=int, default=2,
                    help="completed steps in this invocation before FLOP profiling starts")
    return ap.parse_args()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def training_order(rows, fraction, epochs, batch, seed):
    """Preserve the original one-pass order and reshuffle additional complete passes."""
    if epochs < 1 or batch < 1 or not 0 < fraction <= 1:
        raise ValueError("Epochs and batch size must be positive, and fraction must be in (0, 1].")
    rows = rows[:int(round(len(rows) * fraction))]
    if epochs > 1 and len(rows) % batch:   # drop the last partial batch (1 pass drops it too: steps = rows // batch)
        rows = rows[:len(rows) - len(rows) % batch]
    if len(rows) < batch:
        raise ValueError("The training set must contain at least one complete batch.")
    order = list(rows)
    for epoch in range(1, epochs):  # coord pilot: plain reshuffle per extra pass
        extra = list(rows)
        random.Random(seed + epoch).shuffle(extra)
        order.extend(extra)
    return order


class Encoder:
    """Turn one record into the exact token sequence the served model sees.

    The prompt comes from the chat template's generation prompt with thinking
    off, which ends in an empty thought channel. The template's own rendering of
    an assistant turn leaves that channel out, so training on the two-turn
    rendering would teach the model a prompt that vLLM never sends.
    """

    def __init__(self, processor, max_soft_tokens, arm, shuffle_items=False, intent=False):
        self.arm = arm
        self.intent = intent
        if intent:
            # The unused rows are plain vocab, so "<unused3992>" in text splits into pieces. As added
            # special tokens they keep their ids; merge.py registers them the same way for vLLM.
            from tokenizers import AddedToken
            processor.tokenizer.add_tokens([AddedToken(processor.tokenizer.convert_ids_to_tokens(i),
                                                       special=True, normalized=False)
                                            for i in INTENT_IDS.values()])
        self.shuffle_items = shuffle_items
        self.p = processor
        self.tok = processor.tokenizer
        self.mst = max_soft_tokens
        self.eot = self.tok.convert_tokens_to_ids(END_OF_TURN)
        self.qwen = FAMILY == "qwen"

    def prompt_text(self, prompt, image=True, tools=None):
        # image=False: text-only replay rows (GSM8K and chat prompts have no photo)
        # tool calls: tool-call replay rows carry OpenAI-style tools; the model's own chat template
        # renders them, exactly as gen_tools.py rendered the prompt the released model answered.
        msgs = [{"role": "user", "content": ([{"type": "image"}] if image else []) + [{"type": "text", "text": prompt}]}]
        kw = {"tools": tools} if tools else {}
        return self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False, **kw)

    def answer_ids(self, rec):
        """coord pilot: the answer tokens of one record, ending in <turn|>."""
        if self.arm == "coord" and "answer_bins" in rec:   # contract rows: bins 0-1000, x first, both families
            assert all(0 <= b < NB for b in rec["answer_bins"]), rec["id"]
            return [COORD_IDS[b] for b in rec["answer_bins"]] + [self.eot]
        if "answer_text" in rec:  # replay rows / contract JSON arm: the base model's own answer, in text
            text = rec["answer_text"]
        elif self.arm == "coord" and self.qwen:
            # Qwen: the Gemma compact row's bins (y first), re-ordered x first, as Qwen <locNNNN> ids
            g = rec["answer_ids"]
            assert g[-1] == END_ID_GEMMA, "Qwen compact rows are derived from gemma_compact rows"
            bins = [i - GEMMA_FIRST_BIN for i in g[:-1]]
            k = 2 if rec["skill"] == "point" else 4
            items = [bins[i:i + k] for i in range(0, len(bins), k)]
            items = [[it[1], it[0]] if k == 2 else [it[1], it[0], it[3], it[2]] for it in items]
            return [COORD_IDS[b] for it in items for b in it] + [self.eot]
        elif self.arm == "coord":
            assert rec["answer_ids"][-1] == self.eot
            ids = list(rec["answer_ids"])
            if self.shuffle_items and rec["skill"] in ("point", "detect"):
                # coord v3: points in a random order, not sorted top-down. A model trained on one
                # fixed scan order can learn to keep scanning and repeat itself without end.
                # Seeded by record id, so a record keeps one order (val loss stays comparable).
                k = 2 if rec["skill"] == "point" else 4
                items = [ids[i:i + k] for i in range(0, len(ids) - 1, k)]
                random.Random(f"order:{rec['id']}").shuffle(items)
                ids = [t for it in items for t in it] + [self.eot]
            return ids
        else:
            text = rec["answer_compact"]
        return self.tok(text, add_special_tokens=False)["input_ids"] + [self.eot]

    def __call__(self, rec):
        import torch
        from PIL import Image
        prompt = rec["prompt"]
        if self.intent and rec["skill"] in INTENT_IDS:
            prompt = self.tok.convert_ids_to_tokens(INTENT_IDS[rec["skill"]]) + prompt
        if not rec.get("image"):   # text-only replay row
            enc = self.p(text=[self.prompt_text(prompt, image=False, tools=rec.get("tools"))], return_tensors="pt")
        elif self.qwen:   # native processor maximum (dynamic resolution); no soft-token cap
            img = Image.open(rec["image"]).convert("RGB")
            enc = self.p(text=[self.prompt_text(prompt)], images=[img], return_tensors="pt")
        else:
            img = Image.open(rec["image"]).convert("RGB")
            enc = self.p(text=[self.prompt_text(prompt)], images=[[img]], return_tensors="pt",
                         images_kwargs={"max_soft_tokens": self.mst})
        ans = torch.tensor(self.answer_ids(rec), dtype=torch.long)
        ids = torch.cat([enc["input_ids"][0], ans])
        labels = torch.cat([torch.full_like(enc["input_ids"][0], IGNORE), ans])
        out = {"input_ids": ids, "labels": labels, "pixel_values": enc.get("pixel_values"),
               "skill": rec["skill"], "id": rec["id"]}
        if "mm_token_type_ids" in enc:
            out["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0], torch.zeros_like(ans)])
        for key in ("image_position_ids", "image_grid_thw"):
            if key in enc:
                out[key] = enc[key]
        return out


class Records:
    def __init__(self, recs, encoder):
        self.recs, self.enc = recs, encoder

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return self.enc(self.recs[i])


def collate(batch):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    def pad(key, value):
        out = torch.full((len(batch), n), value, dtype=torch.long)
        for i, b in enumerate(batch):
            out[i, :len(b[key])] = b[key]
        return out
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        att[i, :len(b["input_ids"])] = 1
    out = {"input_ids": pad("input_ids", 0), "labels": pad("labels", IGNORE), "attention_mask": att,
           "pixel_values": (torch.cat([b["pixel_values"] for b in batch])
                            if all(b["pixel_values"] is not None for b in batch) else None),
           "skill": [b["skill"] for b in batch], "id": [b["id"] for b in batch]}
    if "mm_token_type_ids" in batch[0]:
        out["mm_token_type_ids"] = pad("mm_token_type_ids", 0)
    for key in ("image_position_ids", "image_grid_thw"):
        if key in batch[0]:
            out[key] = torch.cat([b[key] for b in batch])
    return out


def weight(n, how):
    """The weight of each answer token of an answer with n loss tokens."""
    if how == "token":
        return 1.0
    if how == "sample":
        return 1.0 / n
    return 1.0 / math.sqrt(n)            # InternVL 2.5 square averaging


def token_losses(model, batch, dev, kernel=None, restricted=False):
    """Cross-entropy of every loss-visible token, computing logits only where needed.

    With a kernel (coord v3), also return the training loss with Gaussian bin targets."""
    import torch
    labels = batch["labels"].to(dev)
    assert labels.shape[0] == 1, "micro-batch must be 1 so logits can be sliced by position"
    tgt_pos = (labels[0, 1:] != IGNORE).nonzero().squeeze(-1)       # positions t predicting t+1
    extra = {k: batch[k].to(dev) for k in ("mm_token_type_ids", "image_position_ids", "image_grid_thw") if k in batch}
    out = model(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev),
                pixel_values=None if batch["pixel_values"] is None else batch["pixel_values"].to(dev, torch.bfloat16),
                logits_to_keep=tgt_pos, use_cache=False, **extra)
    logits = out.logits[0].float()                                  # (n_tgt, vocab), soft-capped
    tgt = labels[0, tgt_pos + 1]
    ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    if restricted and batch["skill"][0] in ("point", "detect"):
        # phase B: the answer is bins and <turn|> only, as vLLM decodes it, so the loss compares
        # bins with each other and with stopping. Logged ce stays the full-vocab loss.
        cols = torch.tensor(COORD_IDS + [END_ID], device=logits.device)
        logp = torch.log_softmax(logits[:, cols], dim=-1)
        is_coord = (tgt >= COORD_IDS[0]) & (tgt <= COORD_IDS[-1])
        assert bool(((tgt == END_ID) | is_coord).all()), "point/detect answer outside bins + <turn|>"
        idx = torch.where(is_coord, tgt - COORD_IDS[0], len(COORD_IDS))
        train = -logp.gather(1, idx[:, None]).squeeze(1)
        if kernel is not None and is_coord.any():
            train[is_coord] = -(kernel[tgt[is_coord] - COORD_IDS[0]] * logp[is_coord, :-1]).sum(-1)
        return ce, train
    if kernel is None:
        return (ce, ce) if restricted else ce
    # coord v3: a coordinate target is a Gaussian over its neighbouring bins (rows of kernel)
    # instead of one bin, so a near miss costs less than a far one. Other tokens stay one-hot.
    # The returned ce stays the plain one-hot loss, so logged losses compare with the pilot.
    is_coord = (tgt >= COORD_IDS[0]) & (tgt <= COORD_IDS[-1])
    train = ce.clone()
    if is_coord.any():
        logp = torch.log_softmax(logits[is_coord], dim=-1)[:, COORD_IDS[0]:COORD_IDS[-1] + 1]
        train[is_coord] = -(kernel[tgt[is_coord] - COORD_IDS[0]] * logp).sum(-1)
    return ce, train


def main():
    invocation_t0 = time.perf_counter()
    a = parse()
    if a.profile_flops_steps < 0 or a.profile_flops_warmup < 0:
        raise ValueError("FLOP profiling step counts cannot be negative")
    import torch, torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model

    # The generation checks decode greedily on each rank, and one runaway answer can keep a
    # rank busy for minutes while the others wait to gather. NCCL's 10-minute default would
    # then end the run, so the timeout is two hours.
    import datetime
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size()
    lrank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lrank)
    dev = torch.device("cuda", lrank)
    run_id = uuid.uuid4().hex[:12] if rank == 0 else None
    run_ids = [run_id]
    dist.broadcast_object_list(run_ids, src=0)
    run_id = run_ids[0]
    props = torch.cuda.get_device_properties(dev)
    hardware = [None] * world
    dist.all_gather_object(hardware, {"rank": rank, "hostname": platform.node(),
        "local_rank": lrank, "gpu_name": props.name, "gpu_memory_bytes": props.total_memory,
        "compute_capability": [props.major, props.minor]})
    progress = TrainingProgress()
    step_seconds, ordinary_step_seconds = [], []
    torch.manual_seed(a.seed)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = (out / "log.jsonl").open("a") if rank == 0 else None
    def say(**kv):
        if rank == 0:
            kv["t"] = round(time.time(), 1)
            kv["run_id"] = run_id
            log.write(json.dumps(kv) + "\n"); log.flush()
            print(json.dumps(kv), flush=True)

    global FAMILY, COORD_IDS, END_ID, END_OF_TURN, TARGET
    FAMILY = model_family(a.model)
    proc = AutoProcessor.from_pretrained(a.model)
    if FAMILY == "qwen":
        # coordinate-token: Gaussian bin targets (--coord-sigma) on the compact arm for both families;
        # the kernel only needs the coordinate ids to be contiguous, which the appended <locNNNN> tokens are.
        assert not (a.intent_token or a.coord_softmax != "full" or a.init_lora), \
            "Qwen path: intent tokens, restricted softmax and --init-lora are Gemma-only"
        END_ID, END_OF_TURN, TARGET = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), "<|im_end|>", QWEN_TARGET
        if a.arm == "coord":
            from tokenizers import AddedToken
            n0 = len(proc.tokenizer)
            proc.tokenizer.add_tokens([AddedToken(f"<loc{b:04d}>", special=True, normalized=False)
                                       for b in range(NB)])
            COORD_IDS = proc.tokenizer.convert_tokens_to_ids([f"<loc{b:04d}>" for b in range(NB)])
            assert COORD_IDS == list(range(n0, n0 + NB)), "new bin tokens must be contiguous"
    enc = Encoder(proc, a.max_soft_tokens, a.arm, a.shuffle_items, a.intent_token)
    train_file_rows = load_jsonl(a.train)       # already in the shuffled, skill-balanced order
    train = training_order(train_file_rows, a.fraction, a.epochs, a.global_batch, a.seed)
    per_step = a.global_batch
    assert per_step % world == 0, "global batch must divide by the number of GPUs"
    accum = per_step // world
    steps = len(train) // per_step
    if a.max_steps:
        steps = min(steps, a.max_steps)
    train = train[:steps * per_step]
    order_bytes = ("\n".join(r["id"] for r in train) + "\n").encode()
    if rank == 0:
        (out / "training_ids.txt").write_bytes(order_bytes)
    val_all = load_jsonl(a.val)
    test = load_jsonl(a.test) if a.test else []
    val, seen = [], {}
    for r in val_all:
        if seen.get(r["skill"], 0) < a.val_per_skill:
            val.append(r); seen[r["skill"]] = seen.get(r["skill"], 0) + 1

    # Every answer's loss-token count, known before training, so each optimizer
    # step's normaliser is exact across ranks and accumulation.
    ntok = [len(enc.answer_ids(r)) for r in train]
    denom = [sum(ntok[i] * weight(ntok[i], a.weighting)
                 for i in range(s * per_step, (s + 1) * per_step)) for s in range(steps)]
    say(event="plan", arm=a.arm, records=len(train), steps=steps, global_batch=per_step, world=world,
        accum=accum, fraction=a.fraction, lr=a.lr, row_lr=a.row_lr or a.lr, init=a.init, rank=a.rank, alpha=a.alpha,
        weighting=a.weighting, schedule=a.schedule, val=len(val),
        init_lora=a.init_lora, coord_sigma=a.coord_sigma, shuffle_items=a.shuffle_items,
        intent_token=a.intent_token, coord_softmax=a.coord_softmax,
        skills={k: sum(1 for r in train if r["skill"] == k) for k in sorted({r["skill"] for r in train})},
        answer_tokens=sum(ntok), epochs=a.epochs,
        unique_records=len({r["id"] for r in train}),
        order_sha256=hashlib.sha256(order_bytes).hexdigest())
    if rank == 0:
        metadata = {"run_id": run_id, "args": vars(a), "hardware": hardware,
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in ("transformers", "peft")},
            "data_files": {key: {"path": str(path), "sha256": file_sha256(path)}
                           for key, path in {"train": a.train, "validation": a.val, "test": a.test}.items() if path},
            "trainer_sha256": file_sha256(__file__),
            "telemetry_sha256": file_sha256(ROOT / "train/training_log.py"),
            "dtype": "bfloat16", "gradient_checkpointing": True,
            "parallelism": "DDP; replicated model; microbatch 1", "family": FAMILY,
            "image_budget": ({"max_pixels": getattr(proc.image_processor, "max_pixels", None),
                              "size": dict(getattr(proc.image_processor, "size", None) or {})} if FAMILY == "qwen"
                             else {"max_soft_tokens": a.max_soft_tokens}),
            "prompt_policy": {"explicit_system_message": False, "enable_thinking": False, "tools": "per row (replay_tool)"},
            "flops_profile": {"steps": a.profile_flops_steps, "warmup": a.profile_flops_warmup,
                "coverage": "selected matmul/conv operators only; sampled steps, not full-run FLOPs"}}
        (out / f"run_metadata-{run_id}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        inventory = {"train_file": dataset_inventory(train_file_rows),
            "scheduled_train": dataset_inventory(train, ntok),
            "validation_file": dataset_inventory(val_all), "validation_selected": dataset_inventory(val),
            "test": dataset_inventory(test)}
        (out / f"dataset_stats-{run_id}.json").write_text(json.dumps(inventory, indent=2) + "\n")
        say(event="dataset_stats", path=str(out / f"dataset_stats-{run_id}.json"),
            scheduled=inventory["scheduled_train"])

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa")
    model.config.use_cache = False
    extra = {}
    qwen_rows = {}
    if FAMILY == "qwen" and a.arm == "coord":
        # Grow the vocab to hold the 1,024 new bins (mean-initialised by transformers), then give the input
        # rows the same digit-mean + sinusoid start as Gemma. Untied checkpoints (9B and up) also get their
        # output rows from that start, scaled to the output matrix's typical row norm, and train both sides.
        from two_token_pointing.tokens import init_coord_rows
        model.resize_token_embeddings(len(proc.tokenizer), pad_to_multiple_of=64)
        digit_ids = proc.tokenizer.convert_tokens_to_ids([str(d) for d in range(10)])
        emb_w = model.get_input_embeddings().weight
        init_coord_rows(emb_w, COORD_IDS, digit_ids, a.init_pos_scale)
        tied = model.get_output_embeddings().weight.data_ptr() == emb_w.data_ptr()
        targets = {"embed_tokens": list(COORD_IDS)}
        if not tied:
            head = model.get_output_embeddings().weight
            with torch.no_grad():
                scale = head[:COORD_IDS[0]].norm(dim=-1).median() / emb_w[COORD_IDS].norm(dim=-1).mean()
                head[COORD_IDS] = emb_w[COORD_IDS] * scale
            targets["lm_head"] = list(COORD_IDS)
        extra["trainable_token_indices"] = targets
        qwen_rows = {"tied": tied, "first_id": COORD_IDS[0], "vocab_rows": int(emb_w.shape[0]),
                     "tokens": f"<loc0000>..<loc{NB - 1:04d}>", "order": "x first (points x,y; boxes x1,y1,x2,y2)"}
        say(event="qwen_vocab", **qwen_rows)
    elif a.arm == "coord":
        # coord pilot: distinct starting rows for the bins, then train exactly those rows. The
        # matrix is tied, so PEFT's one delta serves both the input and the output side.
        from two_token_pointing.tokens import init_coord_rows, init_coord_rows_digits
        digit_ids = proc.tokenizer.convert_tokens_to_ids([str(d) for d in range(10)])
        if a.init == "digits":
            init_coord_rows_digits(model.get_input_embeddings().weight, COORD_IDS, digit_ids)
        else:
            init_coord_rows(model.get_input_embeddings().weight, COORD_IDS, digit_ids, a.init_pos_scale)
        row_ids = list(COORD_IDS)
        if a.intent_token:
            # Intent rows start as the task word's embedding, then train with the bins.
            emb = model.get_input_embeddings().weight
            with torch.no_grad():
                for k, i in INTENT_IDS.items():
                    emb[i] = emb[proc.tokenizer(INTENT_WORDS[k], add_special_tokens=False)["input_ids"][0]]
            row_ids += list(INTENT_IDS.values())
        extra["trainable_token_indices"] = {"embed_tokens": row_ids}
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
                     target_modules=TARGET, task_type="CAUSAL_LM", **extra)
    model = get_peft_model(model, cfg)
    start = 0
    if a.resume_adapter:
        # The optimizer state was not saved, so AdamW starts fresh, and the learning rate
        # climbs back to its schedule over --rewarm steps. The data order and the schedule
        # are unchanged, so step N here is step N of the interrupted run.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        start = int(re.search(r"step(\d+)$", a.resume_adapter.rstrip("/")).group(1))
        res = set_peft_model_state_dict(model, load_file(str(Path(a.resume_adapter) / "adapter_model.safetensors")))
        assert not res.unexpected_keys, f"adapter keys the model lacks: {res.unexpected_keys[:3]}"
    if a.init_adapter and not a.resume_adapter:   # self-replay: continue a finished run on new data from step 0
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(Path(a.init_adapter) / "adapter_model.safetensors"))
        assert set(sd) == set(get_peft_model_state_dict(model)), "--init-adapter keys differ from this model's adapter"
        res = set_peft_model_state_dict(model, sd)
        assert not res.unexpected_keys, f"adapter keys the model lacks: {res.unexpected_keys[:3]}"
        say(event="init_adapter", adapter=a.init_adapter, tensors=len(sd))
    if a.init_lora and not a.resume_adapter:   # on resume the saved adapter already holds the LoRA
        # coord v3: the text arm already learned where to point; reuse its LoRA and learn only
        # the new vocabulary on top. Its adapter has no coord rows, so only LoRA keys load.
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(Path(a.init_lora) / "adapter_model.safetensors"))
        cur = get_peft_model_state_dict(model)          # holds the fresh coord rows as well
        lora = [k for k in cur if "lora_" in k]
        assert set(sd) == set(lora), f"--init-lora keys differ: {sorted(set(sd) ^ set(lora))[:3]}"
        cur.update(sd)
        res = set_peft_model_state_dict(model, cur)
        assert not res.unexpected_keys, f"adapter keys the model lacks: {res.unexpected_keys[:3]}"
        say(event="init_lora", adapter=a.init_lora, tensors=len(sd))
    if start > steps:
        raise ValueError(f"Resume step {start} exceeds the scheduled {steps} steps")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev)
    kernel = None
    if a.coord_sigma > 0:
        b = torch.arange(len(COORD_IDS), device=dev, dtype=torch.float32)
        kernel = torch.exp(-0.5 * ((b[:, None] - b[None, :]) / a.coord_sigma) ** 2)
        kernel = kernel * (kernel >= 1e-4)
        kernel = kernel / kernel.sum(-1, keepdim=True)          # row i: target distribution for bin i
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n, _ in trainable if not ("lora_" in n and "language_model.layers." in n)
           and not (a.arm == "coord" and "trainable_tokens_delta" in n)]
    assert not bad, f"parameters outside the decoder LoRA (and coord rows) would train: {bad[:5]}"
    if a.arm == "coord":
        deltas = [p for n, p in trainable if "trainable_tokens_delta" in n]
        n_sides = 1 if FAMILY == "gemma" or qwen_rows.get("tied") else 2
        assert len(deltas) == n_sides and all(d.shape[0] == len(COORD_IDS) + 3 * a.intent_token for d in deltas), \
            [p.shape for p in deltas]
    say(event="params", trainable=sum(p.numel() for _, p in trainable),
        total=sum(p.numel() for p in model.parameters()), tensors=len(trainable),
        frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        lora=sum(p.numel() for n, p in trainable if "lora_" in n),
        coordinate_rows=sum(p.numel() for n, p in trainable if "trainable_tokens_delta" in n))
    if rank == 0:
        (out / f"model_config-{run_id}.json").write_text(model.config.to_json_string())
        (out / f"trainable_parameters-{run_id}.json").write_text(json.dumps(
            [{"name": n, "shape": list(p.shape), "numel": p.numel()} for n, p in trainable], indent=2) + "\n")
    # E2B/E4B: the KV-shared layers never use their own k_proj/v_proj, so those LoRA weights get no grad.
    shared = getattr(model.config.get_text_config(), "num_kv_shared_layers", 0) or 0
    ddp = DDP(model, device_ids=[lrank], find_unused_parameters=shared > 0)
    # coord pilot: the new rows start with no meaning, so they may take a higher peak rate.
    rows = [p for n, p in trainable if "trainable_tokens_delta" in n]
    rest = [p for n, p in trainable if "trainable_tokens_delta" not in n]
    lr_scale = [1.0] + ([a.row_lr / a.lr] if rows else [])
    groups = [{"params": rest}] + ([{"params": rows}] if rows else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    if rows and not a.row_lr:
        lr_scale[1] = 1.0
    warm = max(1, int(round(steps * a.warmup)))
    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        if a.schedule == "constant":
            lr = a.lr
        else:
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        if start and s - start < a.rewarm:
            lr *= (s - start + 1) / a.rewarm
        return lr

    # Rank r takes positions r, r+world, ... of each step's slice of the order.
    order = [s * per_step + k * world + rank for s in range(start, steps) for k in range(accum)]
    loader = torch.utils.data.DataLoader(Records(train, enc), batch_size=1, sampler=order,
                                         collate_fn=collate, num_workers=a.workers,
                                         prefetch_factor=4, persistent_workers=True)

    if a.show_masks and rank == 0:
        for r in train[:a.show_masks]:
            e = enc(r)
            vis = e["labels"][e["labels"] != IGNORE].tolist()
            say(event="mask", id=r["id"], skill=r["skill"], seq=len(e["input_ids"]),
                image_tokens=int((e["mm_token_type_ids"] == 1).sum()), loss_tokens=len(vis),
                visible=proc.tokenizer.decode(vis), prompt_tail=proc.tokenizer.decode(
                    e["input_ids"][(e["labels"] == IGNORE)][-12:].tolist()))

    def evaluate(tag, rows=None, event="val"):
        """Loss per skill, split across ranks: token mean (loss) and, comparable across arms
        whose answers differ in length, the summed loss of a whole answer (answer_nll)."""
        torch.cuda.synchronize(dev)
        evaluation_t0 = time.perf_counter()
        rows = val if rows is None else rows
        ddp.eval()
        sums, counts, n = {}, {}, {}
        with torch.no_grad():
            for i in range(rank, len(rows), world):
                b = collate([enc(rows[i])])
                ce = token_losses(ddp.module, b, dev)
                k = rows[i]["skill"]
                sums[k] = sums.get(k, 0.0) + float(ce.sum()); counts[k] = counts.get(k, 0) + ce.numel()
                n[k] = n.get(k, 0) + 1
        skills = sorted({r["skill"] for r in rows})
        t = torch.tensor([[sums.get(k, 0.0), counts.get(k, 0), n.get(k, 0)] for k in skills],
                         device=dev, dtype=torch.float64)
        dist.all_reduce(t)
        torch.cuda.synchronize(dev)
        duration = torch.tensor(time.perf_counter() - evaluation_t0, device=dev, dtype=torch.float64)
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        evaluation_s = float(duration)
        progress.evaluation_s += evaluation_s
        res = {k: round(float(t[i, 0] / max(t[i, 1], 1)), 4) for i, k in enumerate(skills)}
        nll = {k: round(float(t[i, 0] / max(t[i, 2], 1)), 4) for i, k in enumerate(skills)}
        tot = t.sum(0)
        say(event=event, tag=tag, loss=res, answer_nll=nll, loss_all=round(float(tot[0] / tot[1]), 4),
            rows=int(tot[2]), elapsed_s=evaluation_s, answer_tokens=int(tot[1]))
        ddp.train()
        return res

    gen_rows = []
    if a.gen_per_skill:  # coord pilot: the authors' text-format checks don't apply; not ported
        raise SystemExit("--gen-per-skill is not supported in the coord pilot")
        import gen_checks as GC
        GC.FRAME = a.path_frame
        gen_rows = GC.slice_of(val_all, a.gen_per_skill)
        say(event="gen_plan", rows=len(gen_rows),
            skills={k: sum(1 for r in gen_rows if r["skill"] == k) for k in GC.SKILLS},
            absent={k: sum(1 for r in gen_rows if r["skill"] == k and r.get("absent")) for k in GC.SKILLS})
    gen_log, alarm_streak = [], 0

    def gen_check(step):
        """Decode the fixed slice, log what the adapter answers, and return True to stop."""
        nonlocal alarm_streak
        summary, outs = GC.run(ddp, proc, enc, gen_rows, rank, world, dev)
        stop = torch.zeros(1, device=dev)
        if rank == 0:
            bad = GC.alarms(summary)
            say(event="gen", step=step, summary=summary, alarms=bad)
            gen_log.append({"step": step, "summary": summary, "alarms": bad})
            with open(out / f"gen-step{step}.jsonl", "w") as f:
                for o in outs:
                    f.write(json.dumps(o) + "\n")
            alarm_streak = alarm_streak + 1 if bad else 0
            if a.stop_on_alarm and alarm_streak >= 2 and step >= steps // 2:
                stop[0] = 1
        dist.all_reduce(stop)
        return bool(stop.item())

    marks = sorted({max(1, int(round(steps * f))) for f in (0.25, 0.5, 0.75, 1.0)})
    if a.eval_every:
        marks = sorted(set(range(a.eval_every, steps + 1, a.eval_every)) | {steps})
    setup_s = time.perf_counter() - invocation_t0
    say(event="ready", setup_s=setup_s, start_step=start, planned_steps=steps)
    evaluate(f"step{start}")
    ddp.train()
    t0, it = time.time(), iter(loader)
    skill_names = sorted({r["skill"] for r in train})
    skill_index = {name: i for i, name in enumerate(skill_names)}
    last_step = start
    if start:
        say(event="resumed", step=start, adapter=a.resume_adapter, rewarm=a.rewarm,
            skipped_samples=start * per_step, optimizer_state_restored=False,
            accounting_scope="current invocation only; prior work not inferred from skipped steps")
    for s in range(start, steps):
        torch.cuda.synchronize(dev)
        step_t0, data_wait_s = time.perf_counter(), 0.0
        for g, sc in zip(opt.param_groups, lr_scale):
            g["lr"] = lr_at(s) * sc
        # ce sum, answer tokens, examples, sequence tokens, image tokens, then CE/tokens by raw skill.
        stats = torch.zeros(5 + 2 * len(skill_names), device=dev, dtype=torch.float64)
        profile_step = a.profile_flops_warmup <= s - start < a.profile_flops_warmup + a.profile_flops_steps
        profiler = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True, with_flops=True)
                    if profile_step else None)
        with profiler if profiler is not None else _null():
            for k in range(accum):
                data_t0 = time.perf_counter()
                b = next(it)
                data_wait_s += time.perf_counter() - data_t0
                idx = s * per_step + k * world + rank
                ctx = ddp.no_sync() if k < accum - 1 else _null()
                with ctx:
                    ce = token_losses(ddp, b, dev, kernel, a.coord_softmax == "restricted")
                    ce, tl = ce if isinstance(ce, tuple) else (ce, ce)
                    w = weight(ce.numel(), a.weighting)
                    loss = tl.sum() * w / denom[s] * world          # DDP averages over ranks
                    loss.backward()
                ce = ce.detach()
                ce_sum = float(ce.sum())
                stats[:5] += torch.tensor([ce_sum, ce.numel(), 1, b["attention_mask"].sum().item(),
                    (b["mm_token_type_ids"] == 1).sum().item()], device=dev, dtype=torch.float64)
                offset = 5 + 2 * skill_index[b["skill"][0]]
                stats[offset] += ce_sum
                stats[offset + 1] += ce.numel()
                assert ce.numel() == ntok[idx], f"loss tokens {ce.numel()} != planned {ntok[idx]}"
            gn = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], a.clip)
            opt.step(); opt.zero_grad(set_to_none=True)
        dist.all_reduce(stats)
        torch.cuda.synchronize(dev)
        timing = torch.tensor([time.perf_counter() - step_t0, data_wait_s], device=dev, dtype=torch.float64)
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        seconds, data_wait_s = timing.tolist()
        operator_flops = None
        if profiler is not None:
            # Includes recomputation captured in this step, but not unsupported/fused kernel FLOPs.
            count = torch.tensor(sum(event.flops or 0 for event in profiler.key_averages()),
                                 device=dev, dtype=torch.float64)
            dist.all_reduce(count)
            operator_flops = int(count)
            say(event="flops_profile", step=s + 1, operator_flops=operator_flops,
                operator_tflops=operator_flops / 1e12, profiled_step_s=seconds,
                operator_tflops_per_s=operator_flops / 1e12 / seconds if seconds else None,
                coverage="selected matmul/conv only; sampled global step, not total-run FLOPs or MFU")
        last_step = s + 1
        if rank == 0:
            values = stats.tolist()
            step_rows = train[s * per_step:(s + 1) * per_step]
            assert int(values[2]) == len(step_rows), "Global observed batch differs from scheduled exposure"
            progress.add_step(rows=step_rows, total_tokens=int(values[3]), image_tokens=int(values[4]),
                              answer_tokens=int(values[1]), seconds=seconds, data_wait_s=data_wait_s,
                              operator_flops=operator_flops)
            step_seconds.append(seconds)
            if not profile_step:
                ordinary_step_seconds.append(seconds)
            el = time.time() - t0
            eta_training_s = progress.training_s / progress.steps * (steps - s - 1)
            say(event="step", step=s + 1, of=steps, lr=round(lr_at(s), 8),
                ce=round(values[0] / values[1], 4), grad_norm=round(float(gn), 4),
                tokens=int(values[1]), seq_mean=round(values[3] / values[2], 1),
                samples=int(values[2]), sequence_tokens=int(values[3]), image_tokens=int(values[4]),
                prompt_tokens=int(values[3] - values[1]),
                prompt_text_and_special_tokens=int(values[3] - values[1] - values[4]),
                skill_ce={k: round(values[5 + 2 * i] / values[6 + 2 * i], 3)
                          for i, k in enumerate(skill_names) if values[6 + 2 * i]},
                task_samples=dataset_inventory(step_rows)["by_task"],
                step_s=seconds, data_wait_s_max_rank=data_wait_s, flops_profiled=profile_step,
                samples_per_s=values[2] / seconds, sequence_tokens_per_s=values[3] / seconds,
                cumulative=progress.summary(world), elapsed_s=round(el, 1),
                eta_s=round(eta_training_s, 1), eta_scope="training steps only; excludes future eval/saves")
        if (s + 1) in marks:
            evaluate(f"step{s + 1}")
            save_t0 = time.perf_counter()
            if rank == 0:
                d = out / f"adapter-step{s + 1}"
                ddp.module.save_pretrained(d)
            dist.barrier()
            progress.checkpoint_s += time.perf_counter() - save_t0
            say(event="saved", path=str(out / f"adapter-step{s + 1}"), step=s + 1,
                elapsed_s=time.perf_counter() - save_t0)
            if gen_rows and gen_check(s + 1):
                say(event="stopped", step=s + 1, why="a generation check failed twice running")
                break
    if test:
        evaluate(f"step{last_step}", test, event="test")
    dist.barrier()
    if rank == 0 and gen_log:
        # The checkpoint to serve: the best mean balanced score over the skills, among the
        # checkpoints that raised no alarm. Loss alone does not choose it, and neither does
        # accuracy, which an arm that always guesses can raise.
        ok = [g for g in gen_log if not g["alarms"]] or gen_log
        best = max(ok, key=lambda g: GC.mean_balanced(g["summary"]))
        (out / "best.json").write_text(json.dumps({"step": best["step"], "adapter": f"adapter-step{best['step']}",
                                                   "mean_balanced": round(GC.mean_balanced(best["summary"]), 4),
                                                   "summary": best["summary"], "alarms": best["alarms"],
                                                   "rule": "best mean balanced score among checkpoints with no alarm"},
                                                  indent=1))
        say(event="best", step=best["step"])
    save_t0 = time.perf_counter()
    if rank == 0:
        ddp.module.save_pretrained(out / "adapter")
        if FAMILY == "qwen" and a.arm == "coord":   # the merged model needs the grown tokenizer
            proc.save_pretrained(out / "adapter")
            (out / "adapter" / "coord_tokens.json").write_text(json.dumps({"coord_ids": COORD_IDS, **qwen_rows}))
    dist.barrier()
    progress.checkpoint_s += time.perf_counter() - save_t0
    memory = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)],
                          device=dev, dtype=torch.float64)
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    if rank == 0:
        wall_s = time.perf_counter() - invocation_t0
        summary = {"run_id": run_id, "arm": a.arm, "planned_steps": steps,
            "start_step": start, "last_completed_step": last_step, "resumed": bool(a.resume_adapter),
            "optimizer_state_restored": False if a.resume_adapter else None,
            "setup_s": setup_s, "invocation_wall_s": wall_s, "allocated_gpu_hours": wall_s * world / 3600,
            "peak_allocated_gib_max_rank": float(memory[0]) / 2**30,
            "peak_reserved_gib_max_rank": float(memory[1]) / 2**30,
            "progress": progress.summary(world),
            "step_timing": timing_summary(step_seconds, remaining_steps=max(0, steps - last_step)),
            "unprofiled_step_timing": timing_summary(ordinary_step_seconds, remaining_steps=max(0, steps - last_step)),
            "consumed_data": dataset_inventory(train[start * per_step:last_step * per_step],
                                               ntok[start * per_step:last_step * per_step])}
        for name in (f"summary-{run_id}.json", "summary.json"):
            (out / name).write_text(json.dumps(summary, indent=2) + "\n")
        say(event="done", steps=last_step, steps_this_invocation=last_step - start,
            elapsed_s=round(time.time() - t0, 1), invocation_wall_s=wall_s,
            peak_mem_gb=round(float(memory[0]) / 2**30, 1),
            summary_path=str(out / f"summary-{run_id}.json"))
    dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
