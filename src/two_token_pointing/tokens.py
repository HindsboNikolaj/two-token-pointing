"""Add the compact-format tokens to a tokenizer and initialize their embeddings."""

from __future__ import annotations

import math

import torch

from .answer_format import END_TOKEN, NUM_BINS, TASK_TOKENS, loc_tokens, new_special_tokens


def add_format_tokens(tokenizer) -> dict[str, int]:
    """Register every format token as a special token. Existing IDs are unchanged.

    Returns {token: id} for the added tokens.
    """
    tokenizer.add_tokens(new_special_tokens(), special_tokens=True)
    return {t: tokenizer.convert_tokens_to_ids(t) for t in new_special_tokens()}


def _sinusoid(n: int, dim: int) -> torch.Tensor:
    """[n, dim] sinusoidal position code over bin index, unit RMS."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    out = torch.zeros(n, dim)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq[: out[:, 1::2].shape[1]])
    return out


@torch.no_grad()
def init_format_embeddings(model, tokenizer, ids: dict[str, int], pos_scale: float = 0.5) -> None:
    """Resize embeddings and give the new rows a sensible start.

    <loc> rows: mean digit embedding + a sinusoidal code over the bin index, scaled to
    the digit rows' norm, so neighboring bins start out similar.
    Task and end tokens: mean of all existing rows.
    Done for both input embeddings and the (untied) LM head.
    """
    old_n = model.get_input_embeddings().weight.shape[0]
    need = max(ids.values()) + 1
    if need > old_n:
        model.resize_token_embeddings(need)

    digit_ids = tokenizer.convert_tokens_to_ids([str(d) for d in range(10)])
    loc_ids = [ids[t] for t in loc_tokens()]
    other_ids = [ids[t] for t in list(TASK_TOKENS.values()) + [END_TOKEN]]

    mats = [model.get_input_embeddings().weight]
    head = model.get_output_embeddings()
    if head is not None and head.weight.data_ptr() != mats[0].data_ptr():
        mats.append(head.weight)

    for w in mats:
        base = w[: min(old_n, len(tokenizer) - len(ids))].float()
        digits = w[digit_ids].float()
        digit_mean = digits.mean(0)
        code = _sinusoid(NUM_BINS, w.shape[1]).to(w.device)
        code = code * (digits.norm(dim=1).mean() * pos_scale / code.norm(dim=1, keepdim=True))
        w[loc_ids] = (digit_mean + code).to(w.dtype)
        w[other_ids] = base.mean(0).to(w.dtype)


def init_coord_rows_digits(weight, coord_ids, digit_ids, mix=(1.0, 0.35, 0.1)) -> None:
    """Start each coordinate bin from the digit rows of the number it stands for, in place.

    Bin b stands for v = (b + 0.5) / n * 1000 on Gemma's 0-1000 grid, written with three digits
    (065 for 65). Its row is mix[0] * E[hundreds] + mix[1] * E[tens] + mix[2] * E[ones], scaled to
    the digit rows' mean norm. The matrix is tied, so a hidden state that already favours writing
    "5" as the first digit of a coordinate also favours bins 512-614 from the first step: Gemma's
    coarse sense of where things are carries over instead of being learned from the initial model.
    """
    import torch

    n = len(coord_ids)
    with torch.no_grad():
        digits = weight[digit_ids].float()
        rows = []
        for b in range(n):
            v = min(999, int((b + 0.5) / n * 1000))
            d = [int(c) for c in f"{v:03d}"]
            rows.append(sum(m * digits[k] for m, k in zip(mix, d)))
        rows = torch.stack(rows)
        rows = rows * (digits.norm(dim=1).mean() / rows.norm(dim=1, keepdim=True))
        weight[coord_ids] = rows.to(weight.dtype)


def init_coord_rows(weight, coord_ids, digit_ids, pos_scale: float = 0.5) -> None:
    """Give reserved vocab rows (Gemma's <unusedN>) a start as coordinate bins, in place.

    Gemma's unused rows are near-identical (cosine 0.999 to each other), so the model could not
    tell bins apart. Row b becomes mean digit embedding + a sinusoid over b, scaled to pos_scale
    of the digit rows' norm, so neighboring bins start out similar. `weight` is the (tied)
    embedding matrix; works for any id range, no resize.
    """
    import torch

    with torch.no_grad():
        digits = weight[digit_ids].float()
        code = _sinusoid(len(coord_ids), weight.shape[1]).to(weight.device)
        code = code * (digits.norm(dim=1).mean() * pos_scale / code.norm(dim=1, keepdim=True))
        weight[coord_ids] = (digits.mean(0) + code).to(weight.dtype)


def add_two_token_pointing(tokenizer, model, family: str):
    """Install the 1,001 paper coordinates for a supported model family."""
    if family.lower() in {"gemma", "gemma4", "gemma-4"}:
        from .answer_format import GEMMA4
        return GEMMA4
    if family.lower() in {"qwen", "qwen3.5", "qwen3.5-2b", "qwen3.5-9b"}:
        tokens = loc_tokens()
        tokenizer.add_tokens(tokens, special_tokens=True)
        ids = tokenizer.convert_tokens_to_ids(tokens)
        if ids != list(range(ids[0], ids[0] + len(tokens))):
            raise ValueError("coordinate token IDs must be contiguous")
        model.resize_token_embeddings(len(tokenizer))
        from .answer_format import CoordIds
        return CoordIds(first_id=ids[0], end_id=tokenizer.eos_token_id, num_bins=len(tokens))
    raise ValueError(f"unsupported family: {family}")
