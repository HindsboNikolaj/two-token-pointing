"""Check a local rebuild against the published data card and source manifests."""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def _id_sha256(rows):
    ids = sorted(row["id"] for row in rows)
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def test_rebuild_counts_and_ids():
    source_root = Path(os.environ.get("COORDPOINT_CORPUS", DATA / "sources"))
    output = os.environ.get("POINTING_BUILD_OUT")
    if not source_root.exists() and not output:
        pytest.skip("Training sources are not downloaded; set COORDPOINT_CORPUS to rebuild the data.")
    if not output:
        pytest.skip("Set POINTING_BUILD_OUT to a completed build directory for the full data check.")
    built = Path(output)
    if not all((built / f"{split}.canonical.jsonl").exists() for split in ("train", "val")):
        pytest.skip("The complete training sources or rebuilt rows are not available locally.")

    expected = json.loads((DATA / "datacard.json").read_text())
    rows = {split: _rows(built / f"{split}.canonical.jsonl") for split in ("train", "val")}
    assert {split: len(rows[split]) for split in rows} == {
        split: expected[split] for split in rows
    }
    assert {split: dict(Counter(row["source"] for row in rows[split])) for split in rows} == expected["by_split_source"]
    assert {split: _id_sha256(rows[split]) for split in rows} | {
        "all": _id_sha256(rows["train"] + rows["val"])
    } == expected["id_list_sha256"]

    names = {"pixmo/points": "pixmo_points", "refcoco/refcoco_unc": "refcoco",
             "refcoco/refcocoplus_unc": "refcoco_plus", "refcoco/refcocog_umd": "refcocog",
             "cocount/train": "cocount", "fsc147/train": "fsc147",
             "coco2017/unified": "coco2017_absent"}
    for source, stem in names.items():
        with (DATA / "manifests" / f"{stem}.tsv").open(newline="") as f:
            manifest = list(csv.DictReader(f, delimiter="\t"))
        expected_keys = Counter((r["split"], r["record_id"], r["image_sha256"])
                                for split in rows for r in rows[split] if r["source"] == source)
        actual_keys = Counter((r["split"], r["record_id"], r["image_sha256"])
                              for r in manifest)
        assert actual_keys == expected_keys, source
