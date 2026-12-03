"""Small CPU checks of the integrated method source."""
import random

import torch

from two_token_pointing import decoding as decode, answer_format as fmt, gaussian_target as loss, tokens
from data import build as build_data


class TinyTokenizer:
    eos_token_id = 1

    def __init__(self):
        self.ids = {}

    def add_tokens(self, values, special_tokens=False):
        for value in values:
            self.ids.setdefault(value, len(self.ids) + 10)

    def convert_tokens_to_ids(self, values):
        if isinstance(values, str):
            return self.ids[values]
        return [self.ids[v] for v in values]

    def __len__(self):
        return len(self.ids) + 10


class TinyModel:
    def __init__(self):
        self.size = None

    def resize_token_embeddings(self, size):
        self.size = size


def test_tokens_and_round_trip():
    tokenizer, model = TinyTokenizer(), TinyModel()
    spec = tokens.add_two_token_pointing(tokenizer, model, "qwen")
    assert spec.num_bins == 1001
    assert model.size == len(tokenizer)
    assert tokenizer.convert_tokens_to_ids(fmt.loc_tokens()) == list(range(spec.first_id, spec.first_id + 1001))
    point = (0.291, 0.611)
    decoded = fmt.ids_to_points(fmt.points_to_ids([point], spec), spec)
    assert all(abs(a - b) <= 0.0005 for a, b in zip(point, decoded[0]))
    gemma = tokens.add_two_token_pointing(tokenizer, model, "gemma")
    assert gemma.yx and gemma.num_bins == 1001


def test_gaussian_target():
    row = loss.gaussian_target(291, num_bins=1001, sigma=2)
    assert torch.isclose(row.sum(), torch.tensor(1.0), atol=1e-6)
    assert int(row.argmax()) == 291
    assert row[290] > row[286]


def test_stop_threshold_after_complete_point(monkeypatch):
    monkeypatch.setattr(decode, "FIRST", 4)
    monkeypatch.setattr(decode, "END", 1)
    monkeypatch.setattr(decode, "N_BINS", 3)
    monkeypatch.setattr(decode, "PERIOD", 2)
    monkeypatch.setattr(decode, "STOP", "mass")
    monkeypatch.setattr(decode, "TAU_OFF", __import__("math").log(0.4 / 0.6))
    monkeypatch.setattr(decode, "STEP0", "greedy")
    monkeypatch.setattr(decode, "SMOOTH", False)
    monkeypatch.setattr(decode, "IMPL", "v1")
    rule = decode.CoordRule.__new__(decode.CoordRule)
    logits = torch.full((1, 8), -10.0)
    logits[0, 4:7] = 0.0
    logits[0, 1] = 0.5
    rule.out = {0: []}
    first = rule.apply(logits.clone())
    assert first[0, 1].isfinite() and torch.isneginf(first[0, 4:7]).all()
    rule.out = {0: [4, 5]}
    later = rule.apply(logits.clone())
    assert later[0, 4:7].isfinite().all() and torch.isneginf(later[0, 1])
    logits[0, 1] = 0.8
    stop = rule.apply(logits.clone())
    assert stop[0, 1].isfinite() and torch.isneginf(stop[0, 4:7]).all()


def test_builder_three_fixture_rows_without_images():
    rows = [
        ("pixmo/points", {"objects": [{"image": 0, "label": "coin", "points": [0.25, 0.75]}], "images": []}),
        ("pixmo/points", {"objects": [{"image": 0, "label": "key", "points": [0.4, 0.6]}], "images": []}),
        ("coco2017/unified", {"objects": [], "images": []}),
    ]
    output = []
    for index, (source, row) in enumerate(rows):
        candidate = build_data.candidates(source, row, random.Random(index), {"coin"})[0]
        kind, target, items, absent = candidate
        output.append(build_data.render({"id": f"fixture-{index}", "source": source,
                                         "image": "fixture.jpg", "kind": kind,
                                         "target": target, "items": items, "absent": absent}))
    assert len(output) == 3
    assert output[0]["answer_bins"] == [250, 750]
    assert output[1]["answer_bins"] == [400, 600]
    assert output[2]["answer_bins"] == [] and output[2]["answer_text"] == "[]"
