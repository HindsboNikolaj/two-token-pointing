#!/usr/bin/env python3
"""Re-score stored BFCL answers without a server (bfcl-eval==2026.3.23).

Read structured calls first, then Python answer text, then JSON call objects.
Only whole JSON answers or exclusively <tool_call> blocks are accepted. The
official argument checker and no-call emptiness rule are unchanged.
"""
import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

from bfcl_eval.constants.enums import Language, ReturnFormat
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.model_handler.utils import default_decode_ast_prompting
from bfcl_eval.utils import (
    is_empty_output, is_function_calling_format_output,
    load_dataset_entry, load_ground_truth_entry,
)

CATS = ("simple_python", "irrelevance")
FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.S)
TOOLCALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def json_calls(text):
    """Return BFCL's decoded call list, or None for unsupported JSON/prose."""
    blocks = TOOLCALL.findall(text)
    sources = blocks if blocks and not TOOLCALL.sub("", text).strip() else [text]
    calls = []
    for source in sources:
        try:
            value = json.loads(source)
        except ValueError:
            return None
        for call in value if isinstance(value, list) else [value]:
            if not (isinstance(call, dict) and isinstance(call.get("name"), str)):
                return None
            args = next((call[k] for k in ("params", "parameters", "arguments") if k in call), {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            if not isinstance(args, dict):
                return None
            calls.append({call["name"]: args})
    return calls


def decode(answer):
    """Return (calls, reader); structured FC calls take precedence over text."""
    if answer["mode"] == "fc" and answer["tool_calls"]:
        # Invalid structured arguments remain an input error, as in the original
        # re-read; never substitute a different answer from the text field.
        return [{c["function"]["name"]: json.loads(c["function"]["arguments"])}
                for c in answer["tool_calls"]], "fc"
    text = answer["raw_text"] or ""
    fence = FENCE.match(text)
    if fence:
        text = fence.group(1)
    if text.strip():
        try:
            calls = default_decode_ast_prompting(text, ReturnFormat.PYTHON)
            if not is_empty_output(calls):
                return calls, "py"
        except Exception:  # BFCL raises several parser exception types.
            pass
        calls = json_calls(text)
        if calls is not None:
            return calls, "json"
    return ([] if answer["mode"] == "fc" else None), None


def grade(answer, calls, reader, entry, ground_truth):
    """Use BFCL's call checker; any recognised call is wrong on no-call items."""
    if answer["category"] == "irrelevance":
        return calls is None or is_empty_output(calls)
    if calls is None or not is_function_calling_format_output(calls) or is_empty_output(calls):
        return False
    result = ast_checker(
        entry["function"], calls, ground_truth["ground_truth"], Language.PYTHON,
        "simple_python", "gpt-4o-2024-11-20-FC" if reader == "fc" else "gpt-4o-2024-11-20",
    )
    return bool(result["valid"])


def rescore_file(path):
    """Score a complete 400-call/240-no-call JSONL run; keep the first of any resumed IDs."""
    path = Path(path)
    entries = {c: {e["id"]: e for e in load_dataset_entry(c)} for c in CATS}
    truths = {g["id"]: g for g in load_ground_truth_entry("simple_python")}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows.setdefault(row["id"], row)
    expected = {key for category in entries.values() for key in category}
    if set(rows) != expected:
        raise ValueError("Expected the complete BFCL simple_python and irrelevance ID sets")
    counts = {c: {"right": 0, "n": 0, "stored_right": 0} for c in CATS}
    for answer in rows.values():
        category = answer["category"]
        if category not in entries or answer["id"] not in entries[category]:
            raise ValueError(f"Incorrect category for {answer['id']}")
        if answer["mode"] not in ("fc", "prompt"):
            raise ValueError(f"Unknown answer mode: {answer['mode']}")
        calls, reader = decode(answer)
        count = counts[category]
        count["n"] += 1
        count["stored_right"] += bool(answer["right"])
        count["right"] += grade(answer, calls, reader, entries[category][answer["id"]], truths.get(answer["id"]))
    return {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **counts}


def write_counts(rows, out):
    """Write counts and input hashes without embedding local source paths."""
    result = {
        "provenance": "Re-scored original stored answers with evaluate/general_skills/bfcl_reread.py; "
                      "raw BFCL answers are not bundled. stored_right is the original verdict count. "
                      "source_sha256 identifies the input JSONL bytes.",
        "package": f"bfcl-eval=={version('bfcl-eval')}",
        "rows": rows,
    }
    Path(out).write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="append", required=True, metavar="MODEL=FILE",
                        help="Stored answers.jsonl; repeat for multiple table model keys")
    parser.add_argument("--out", required=True, help="Output counts JSON")
    args = parser.parse_args()
    rows = {}
    for source in args.answers:
        key, separator, path = source.partition("=")
        if not separator or not key or not path or key in rows:
            parser.error("Each --answers must have a unique MODEL=FILE key")
        rows[key] = rescore_file(path)
    write_counts(rows, args.out)


if __name__ == "__main__":
    main()
