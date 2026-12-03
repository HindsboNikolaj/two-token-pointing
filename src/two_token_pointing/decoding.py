"""vLLM logits processor for coordinate tokens.

At the start of each item, compare the end-token logit with the coordinate
bins' total log mass. Greedy comparison with one bin can stop too early
because the coordinate probability is spread across bins. Other slots allow
only coordinate tokens. PERIOD is 2 for points and 4 for boxes.

COORD_STOP selects the stop test after the first item: mass compares with all
bins, first compares with the strongest bin, margin subtracts COORD_MARGIN
from log mass, and gauss compares with the strongest Gaussian-smoothed bin.
COORD_TAU=t stops only if P(end) / (P(end) + P(all bins)) > t, the paper's
stop rule; COORD_MAX_ITEMS caps the item count.
Serve one task per server because every request shares this rule.
"""
from __future__ import annotations

import os

import torch
try:
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor, process_dict_updates
except ImportError:  # CPU-only analysis can import the rule; serving still requires vLLM.
    BatchUpdate = object
    class LogitsProcessor:
        pass
    def process_dict_updates(*args, **kwargs):
        raise RuntimeError("vLLM is required for serving")

# Gemma 4 bins 258,885-259,908, end <turn|> 106 (vlmout.format.GEMMA4). Qwen sft50k: COORD_FIRST=248077 COORD_END=248046
# (<loc0000>, <|im_end|>; serve_vm.sh sets them for FAMILY=qwen). Order (y-x or x-y) does not matter to this rule.
FIRST = int(os.environ.get("COORD_FIRST", "258885"))
END = int(os.environ.get("COORD_END", "106"))
N_BINS = int(os.environ.get("COORD_N_BINS", "1024"))   # 1001: 0-1000 grid run
PERIOD = int(os.environ.get("COORD_PERIOD", "2"))
STOP = os.environ.get("COORD_STOP", "mass")
MARGIN = float(os.environ.get("COORD_MARGIN", "2.0"))
MAX_ITEMS = int(os.environ.get("COORD_MAX_ITEMS", "0"))
TAU = float(os.environ.get("COORD_TAU", "0.5"))
import math
TAU_OFF = math.log(TAU / (1 - TAU))
SIGMA = float(os.environ.get("COORD_SIGMA", "2"))
assert STOP in ("mass", "first", "margin", "gauss", "noop"), STOP
# COORD_IMPL=fast: one host->device copy per step, no
# boolean-mask indexing (that forces a GPU sync every step and kills CPU/GPU concurrency), in-place writes on a row slice when
# the live rows are 0..B-1. Same decisions as the default path (checked by tests in the decoder tests).
# COORD_STOP=noop: register the processor but leave the logits alone (measures vLLM's own cost of having a processor).
IMPL = os.environ.get("COORD_IMPL", "v1")
# COORD_STEP0=greedy: at the first answer step (no item yet), stop as plain greedy would,
# logit(end) >= max raw coord logit; COORD_STOP decides every later boundary. CPU sim: the CPU decoder.
STEP0 = os.environ.get("COORD_STEP0", "rule")
assert STEP0 in ("rule", "greedy", "gauss"), STEP0   # gauss: first step stops iff end >= best smoothed coord
# COORD_SMOOTH=1: write the smoothed-peak coordinate (as
# COORD_STOP=gauss does) while COORD_STOP (e.g. mass + tau) still decides the stops from the raw probabilities.
SMOOTH = STOP == "gauss" or os.environ.get("COORD_SMOOTH", "0") == "1"
_W = int(math.ceil(3 * SIGMA))
KERNEL = torch.exp(-torch.arange(-_W, _W + 1, dtype=torch.float32) ** 2 / (2 * SIGMA ** 2)).view(1, 1, -1)


_BAND = {}


def smooth_log(coords: torch.Tensor) -> torch.Tensor:
    """Return log Gaussian-smoothed bin mass, shifted by each row's maximum
    for stability. A cached banded matmul per device; conv1d of this shape took
    about 2 ms per step on an A100."""
    c = coords.float()
    n = c.shape[-1]
    key = (c.device, n)
    if key not in _BAND:
        k = torch.arange(n, dtype=torch.float32)
        d = k[:, None] - k[None, :]
        _BAND[key] = torch.where(d.abs() <= _W, torch.exp(-d ** 2 / (2 * SIGMA ** 2)), torch.zeros(())).to(c.device)
    m = c.amax(dim=-1, keepdim=True)
    s = torch.exp(c - m) @ _BAND[key]
    return torch.log(s.clamp_min(1e-30)) + m


class CoordRule(LogitsProcessor):
    def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
        self.out: dict[int, list[int]] = {}    # batch index -> live output token list

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None):
        process_dict_updates(self.out, batch_update, lambda params, _prompt, out_ids: out_ids)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.out or STOP == "noop":
            return logits
        if IMPL == "fast":
            return self._apply_fast(logits)
        idx = list(self.out)
        rows = torch.tensor(idx, device=logits.device)
        n = [len(self.out[i]) for i in idx]
        start = torch.tensor([k % PERIOD == 0 for k in n], device=logits.device)
        later = torch.tensor([k >= PERIOD for k in n], device=logits.device)
        full = torch.tensor([MAX_ITEMS > 0 and k >= MAX_ITEMS * PERIOD for k in n], device=logits.device)
        sub = logits[rows]
        coords = sub[:, FIRST:FIRST + N_BINS]
        end = sub[:, END].float()
        mass = torch.logsumexp(coords.float(), dim=-1)
        raw_max = coords.float().amax(dim=-1)
        sm = smooth_log(coords) if (SMOOTH or STEP0 == "gauss") else None
        if STOP == "gauss":
            bar = sm.amax(dim=-1)
        elif STOP == "first":
            bar = torch.where(later, coords.float().amax(dim=-1), mass)
        elif STOP == "margin":
            bar = torch.where(later, mass - MARGIN, mass)
        else:
            bar = mass + TAU_OFF
        if STEP0 != "rule":
            bar = torch.where(torch.tensor([k == 0 for k in n], device=logits.device),
                              raw_max if STEP0 == "greedy" else sm.amax(dim=-1), bar)
        if SMOOTH:
            coords = sm
        stop = start & ((end >= bar) | full)
        new = torch.full_like(sub, float("-inf"))
        new[:, FIRST:FIRST + N_BINS] = torch.where(stop[:, None], float("-inf"), coords.to(new.dtype))
        new[stop, END] = 0.0
        logits[rows] = new
        return logits

    def _apply_fast(self, logits: torch.Tensor) -> torch.Tensor:
        idx = list(self.out)
        lens = [len(self.out[i]) for i in idx]
        if (idx == list(range(len(idx))) and MAX_ITEMS == 0 and len({k % PERIOD == 0 for k in lens}) == 1
                and len({k < PERIOD for k in lens}) == 1):
            self._n0 = lens[0] < PERIOD
            return self._apply_uniform(logits, len(idx), lens[0] % PERIOD == 0)
        meta = torch.tensor([(i, len(self.out[i])) for i in idx], dtype=torch.long).to(logits.device, non_blocking=True)
        contiguous = idx == list(range(len(idx)))
        n = meta[:, 1]
        start = n % PERIOD == 0
        later = n >= PERIOD
        full = (n >= MAX_ITEMS * PERIOD) if MAX_ITEMS > 0 else torch.zeros_like(start)
        sub = logits[:len(idx)] if contiguous else logits[meta[:, 0]]
        coords = sub[:, FIRST:FIRST + N_BINS].float()
        end = sub[:, END].float()
        raw_max = coords.amax(dim=-1) if STEP0 == "greedy" else None
        sm = smooth_log(coords) if (SMOOTH or STEP0 == "gauss") else None
        if STOP == "gauss":
            bar = sm.amax(dim=-1)
        elif STOP == "first":
            bar = torch.where(later, coords.amax(dim=-1), torch.logsumexp(coords, dim=-1))
        elif STOP == "margin":
            m = torch.logsumexp(coords, dim=-1)
            bar = torch.where(later, m - MARGIN, m)
        else:
            bar = torch.logsumexp(coords, dim=-1) + TAU_OFF
        if STEP0 != "rule":
            bar = torch.where(n == 0, raw_max if STEP0 == "greedy" else sm.amax(dim=-1), bar)
        if SMOOTH:
            coords = sm
        stop = start & ((end >= bar) | full)
        ninf = torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype)
        cnew = torch.where(stop[:, None], ninf, coords.to(logits.dtype))
        enew = torch.where(stop, torch.zeros((), device=logits.device, dtype=logits.dtype), ninf)
        if contiguous:
            sub.fill_(float("-inf"))
            sub[:, FIRST:FIRST + N_BINS] = cnew
            sub[:, END] = enew
        else:
            new = torch.full_like(sub, float("-inf"))
            new[:, FIRST:FIRST + N_BINS] = cnew
            new[:, END] = enew
            logits[meta[:, 0]] = new
        return logits

    def _apply_uniform(self, logits: torch.Tensor, b: int, start: bool) -> torch.Tensor:
        """Rows 0..b-1 all at a point boundary (start) or all inside a point: the slot type is a Python bool, so no
        host->device copy and no GPU sync at all (the one-user latency runs are always this case)."""
        sub = logits[:b]
        coords = sub[:, FIRST:FIRST + N_BINS].float()
        raw_max = coords.amax(dim=-1) if (STEP0 == "greedy" and start and self._n0) else None
        sm = smooth_log(coords) if (SMOOTH or (STEP0 == "gauss" and start and self._n0)) else None
        ninf = float("-inf")
        if not start:   # inside a point: coordinates only (copy first: .float() of float32 logits is a view)
            c = (sm if SMOOTH else coords).to(logits.dtype, copy=True)
            sub.fill_(ninf)
            sub[:, FIRST:FIRST + N_BINS] = c
            return logits
        end = sub[:, END].float()
        if STOP == "gauss":
            bar = sm.amax(dim=-1)
        elif STOP == "first":   # first item (n == 0 is the only start slot with n < PERIOD)
            bar = torch.logsumexp(coords, dim=-1) if self._n0 else coords.amax(dim=-1)
        elif STOP == "margin":
            bar = torch.logsumexp(coords, dim=-1) - (0.0 if self._n0 else MARGIN)
        else:
            bar = torch.logsumexp(coords, dim=-1) + TAU_OFF
        if raw_max is not None:   # every row is at n == 0
            bar = raw_max
        elif STEP0 == "gauss" and self._n0:
            bar = sm.amax(dim=-1)
        if SMOOTH:
            coords = sm
        stop = end >= bar
        ninf_t = torch.full((), ninf, device=logits.device, dtype=logits.dtype)
        c = torch.where(stop[:, None], ninf_t, coords.to(logits.dtype))
        e = torch.where(stop, torch.zeros((), device=logits.device, dtype=logits.dtype), ninf_t)
        sub.fill_(ninf)
        sub[:, FIRST:FIRST + N_BINS] = c
        sub[:, END] = e
        return logits
