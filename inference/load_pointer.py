"""Load a pointing adapter and apply the paper's coordinate decoding rule.

The returned processor is passed to ``model.generate(logits_processor=[rule])``.
Set its prompt length from the tokenized inputs before each generation call.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from two_token_pointing.answer_format import CoordIds, GEMMA4, loc_tokens


class CoordinateLogitsProcessor:
    """Two coordinate tokens per point with smoothed bins and a stop decision."""

    def __init__(self, spec: CoordIds, prompt_length: int, *, tau: float = 0.4,
                 sigma: float = 2.0, max_points: int = 0):
        if not 0 < tau < 1 or sigma <= 0 or prompt_length < 0 or max_points < 0:
            raise ValueError('invalid decoding configuration')
        self.spec = spec
        self.prompt_length = prompt_length
        self.threshold = math.log(tau / (1 - tau))
        self.sigma = sigma
        self.max_points = max_points

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        step = input_ids.shape[1] - self.prompt_length
        if step < 0:
            raise ValueError('prompt_length exceeds the input length')
        first = self.spec.first_id
        last = first + self.spec.num_bins
        if last > scores.shape[1] or self.spec.end_id >= scores.shape[1]:
            raise ValueError('coordinate or end token outside model vocabulary')

        bins = scores[:, first:last].float()
        stop_score = scores[:, self.spec.end_id].float()
        radius = math.ceil(3 * self.sigma)
        offsets = torch.arange(-radius, radius + 1, device=scores.device, dtype=torch.float32)
        kernel = torch.exp(-offsets.square() / (2 * self.sigma * self.sigma)).view(1, 1, -1)
        shifted = bins - bins.amax(dim=1, keepdim=True)
        smoothed = torch.nn.functional.conv1d(
            torch.nn.functional.pad(shifted.exp()[:, None, :], (radius, radius)), kernel
        )[:, 0, :]
        smoothed = smoothed.clamp_min(1e-30).log() + bins.amax(dim=1, keepdim=True)

        boundary = step % 2 == 0
        if boundary:
            if self.max_points and step >= self.max_points * 2:
                stop = torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
            elif step == 0:
                stop = stop_score >= bins.amax(dim=1)
            else:
                stop = stop_score >= torch.logsumexp(bins, dim=1) + self.threshold
        else:
            stop = torch.zeros(scores.shape[0], device=scores.device, dtype=torch.bool)

        result = torch.full_like(scores, float('-inf'))
        result[:, first:last] = torch.where(stop[:, None], float('-inf'), smoothed).to(scores.dtype)
        result[stop, self.spec.end_id] = 0.0
        return result


@dataclass
class Pointer:
    model: object
    processor: object
    coord_ids: CoordIds

    def logits_processor(self, prompt_length: int, **options) -> CoordinateLogitsProcessor:
        return CoordinateLogitsProcessor(self.coord_ids, prompt_length, **options)


def load_pointer(base_model: str, adapter: str, *, family: str, device_map: str = 'auto') -> Pointer:
    """Load a base VLM and pointing adapter for Transformers generation.

    The caller supplies model identifiers or local directories and is responsible
    for access to any gated base model. Adapter files are supplied separately.
    """
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(adapter)
    model = AutoModelForImageTextToText.from_pretrained(base_model, device_map=device_map)
    family_name = family.lower()
    if family_name.startswith('gemma'):
        spec = GEMMA4
    elif family_name.startswith('qwen'):
        tokenizer = processor.tokenizer
        ids = tokenizer.convert_tokens_to_ids(loc_tokens())
        if (len(ids) != 1001 or not isinstance(ids[0], int)
                or ids != list(range(ids[0], ids[0] + len(ids)))):
            raise ValueError('adapter tokenizer must contain consecutive coordinate tokens')
        spec = CoordIds(first_id=ids[0], end_id=tokenizer.eos_token_id, num_bins=len(ids))
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)
    else:
        raise ValueError(f'unsupported model family: {family}')
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return Pointer(model, processor, spec)
