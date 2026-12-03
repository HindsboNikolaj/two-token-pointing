"""Compact point/box answer format: one token per coordinate.

A pointing answer with N points is written as

    <loc0512><loc0384><loc0100><loc0900><pend>

which is 2N + 1 decode steps, the same count Moondream uses (x, y, ..., end).
Coordinates are normalized to [0, 1] and quantized to NUM_BINS bins. The task
token (<point>, <detect>, ...) goes in the prompt, not the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

NUM_BINS = 1001

TASK_TOKENS = {
    "point": "<point>",
    "detect": "<detect>",
    "count": "<count>",
    "caption": "<caption>",
}
END_TOKEN = "<pend>"

_LOC_RE = re.compile(r"<loc(\d{4})>")

Point = tuple[float, float]
Box = tuple[float, float, float, float]


def loc_token(bin_index: int) -> str:
    if not 0 <= bin_index < NUM_BINS:
        raise ValueError(f"bin {bin_index} outside [0, {NUM_BINS})")
    return f"<loc{bin_index:04d}>"


def loc_tokens() -> list[str]:
    return [loc_token(i) for i in range(NUM_BINS)]


def new_special_tokens() -> list[str]:
    """Every token this format adds to a tokenizer, in a fixed order."""
    return list(TASK_TOKENS.values()) + [END_TOKEN] + loc_tokens()


def quantize(v: float) -> int:
    """Normalized coordinate in [0, 1] -> bin index. Values outside are clamped."""
    return min(max(int(v * NUM_BINS), 0), NUM_BINS - 1)


def dequantize(bin_index: int) -> float:
    """Bin index -> normalized coordinate at the bin center."""
    return (bin_index + 0.5) / NUM_BINS


def encode_points(points: Iterable[Point]) -> str:
    return "".join(loc_token(quantize(x)) + loc_token(quantize(y)) for x, y in points) + END_TOKEN


def decode_points(text: str) -> list[Point]:
    """Parse model output into normalized points.

    Reads <loc> tokens up to the first END_TOKEN. A trailing unpaired x is dropped,
    and anything that is not a <loc> token is ignored, so a partly malformed answer
    still yields its complete points.
    """
    text = text.split(END_TOKEN, 1)[0]
    vals = [dequantize(int(m)) for m in _LOC_RE.findall(text)]
    return [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]


def encode_boxes(boxes: Iterable[Box]) -> str:
    """Boxes as (x1, y1, x2, y2) normalized; 4 tokens per box, then END_TOKEN."""
    return (
        "".join("".join(loc_token(quantize(v)) for v in box) for box in boxes) + END_TOKEN
    )


def decode_boxes(text: str) -> list[Box]:
    text = text.split(END_TOKEN, 1)[0]
    vals = [dequantize(int(m)) for m in _LOC_RE.findall(text)]
    return [tuple(vals[i : i + 4]) for i in range(0, len(vals) - 3, 4)]


def normalize_pixels(points: Iterable[Sequence[float]], width: int, height: int) -> list[Point]:
    return [(x / width, y / height) for x, y in points]


def to_pixels(points: Iterable[Point], width: int, height: int) -> list[Point]:
    return [(x * width, y * height) for x, y in points]


def decode_steps(n_points: int) -> int:
    """Decode steps for an N-point answer in this format: 2N + 1."""
    return 2 * n_points + 1


# --- Token-id form, for models whose coordinate tokens are reused vocab rows ---
# Reused rows (e.g. Gemma's <unusedN>) cannot be produced by tokenizing their names,
# so training data and readers work on ids directly.


@dataclass(frozen=True)
class CoordIds:
    first_id: int  # id of bin 0; bins occupy first_id .. first_id + num_bins - 1
    end_id: int  # token that ends the list (and the turn)
    yx: bool = False  # True: y before x, as Gemma writes points natively
    num_bins: int = NUM_BINS
    task_ids: dict[str, int] = field(default_factory=dict)

    def is_coord(self, i: int) -> bool:
        return self.first_id <= i < self.first_id + self.num_bins


# Gemma 4: bins are <unused2968>..<unused3991> (ids 258,885-259,908), untrained rows in
# the 3,259-long unused run; <turn|> (106) ends the model turn. Task tokens follow the bins.
GEMMA4 = CoordIds(
    first_id=258_885,
    end_id=106,
    yx=True,
    task_ids={"point": 259_909, "detect": 259_910, "count": 259_911},
)


def _q(spec: CoordIds, v: float) -> int:
    return spec.first_id + min(max(int(v * spec.num_bins), 0), spec.num_bins - 1)


def _dq(spec: CoordIds, i: int) -> float:
    return (i - spec.first_id + 0.5) / spec.num_bins


def points_to_ids(points: Iterable[Point], spec: CoordIds) -> list[int]:
    """Normalized (x, y) points -> coordinate ids + end id: 2N + 1 tokens."""
    out = []
    for x, y in points:
        out += [_q(spec, y), _q(spec, x)] if spec.yx else [_q(spec, x), _q(spec, y)]
    return out + [spec.end_id]


def ids_to_points(ids: Iterable[int], spec: CoordIds) -> list[Point]:
    """Inverse of points_to_ids. Stops at end_id, skips non-coordinate ids, drops an unpaired value."""
    vals = []
    for i in ids:
        if i == spec.end_id:
            break
        if spec.is_coord(i):
            vals.append(_dq(spec, i))
    pairs = [(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)]
    return [(b, a) for a, b in pairs] if spec.yx else pairs


def boxes_to_ids(boxes: Iterable[Box], spec: CoordIds) -> list[int]:
    """Normalized (x1, y1, x2, y2) boxes -> 4 ids each (y1 x1 y2 x2 when yx) + end id."""
    out = []
    for x1, y1, x2, y2 in boxes:
        vals = (y1, x1, y2, x2) if spec.yx else (x1, y1, x2, y2)
        out += [_q(spec, v) for v in vals]
    return out + [spec.end_id]


def ids_to_boxes(ids: Iterable[int], spec: CoordIds) -> list[Box]:
    vals = []
    for i in ids:
        if i == spec.end_id:
            break
        if spec.is_coord(i):
            vals.append(_dq(spec, i))
    boxes = [tuple(vals[k : k + 4]) for k in range(0, len(vals) - 3, 4)]
    return [(b[1], b[0], b[3], b[2]) for b in boxes] if spec.yx else boxes
