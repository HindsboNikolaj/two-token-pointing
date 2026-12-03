"""CPU-only bookkeeping for training exposure, tokens, time and sampled FLOPs.

Counts are global across ranks. Resume summaries cover only the current invocation;
the skipped prefix is described separately rather than counted as executed work.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path


TASK_ALIASES = {
    "point": "point", "pointing": "point", "spatial": "point", "click": "point",
    "detect": "detect", "detection": "detect", "refer": "detect",
    "ocr": "ocr", "textocr": "ocr",
    "replay_ocr": "ocr",
    "caption": "caption", "captioning": "caption",
    "replay_caption": "caption", "replay_detail": "caption",
    "query": "query", "qa": "query", "vqa": "query",
    "replay_vqa": "query", "replay_query": "query",
    "count": "count", "counting": "count",
}


def task_type(row):
    """Honor explicit task metadata; never infer caption versus QA from a dataset name."""
    value = str(row.get("task_type") or row.get("task") or row.get("skill") or "unknown").lower()
    return TASK_ALIASES.get(value, value)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution(counts):
    total = sum(counts.values())
    return {key: {"samples": count, "fraction": count / total if total else 0.0}
            for key, count in sorted(counts.items())}


def dataset_inventory(rows, answer_counts=None):
    """Count rendered rows/exposures, distinct IDs and image paths separately."""
    if answer_counts is not None and len(answer_counts) != len(rows):
        raise ValueError("Answer-token counts must align with the selected rows.")
    tasks = Counter(task_type(row) for row in rows)
    skills = Counter(str(row.get("skill", "unknown")) for row in rows)
    sources = Counter(str(row.get("dataset") or row.get("source") or "unknown") for row in rows)
    domains = Counter(str(row.get("domain") or "unknown") for row in rows)
    images = set()
    for row in rows:
        image = row.get("image")
        if image:
            images.add(str(image))
        images.update(str(value) for value in (row.get("images") or []) if isinstance(value, str))
    tokens = Counter()
    if answer_counts is not None:
        for row, count in zip(rows, answer_counts):
            tokens[task_type(row)] += count
    return {
        "samples": len(rows),
        "unique_record_ids": len({str(row["id"]) for row in rows if "id" in row}),
        "records_missing_id": sum("id" not in row for row in rows),
        "unique_image_paths": len(images),
        "unique_image_note": "Path identity only; not content-hash deduplication.",
        "by_task": _distribution(tasks), "by_raw_skill": _distribution(skills),
        "by_source": _distribution(sources), "by_domain": _distribution(domains),
        "supervised_answer_tokens": sum(answer_counts) if answer_counts is not None else None,
        "supervised_answer_tokens_by_task": dict(sorted(tokens.items())) if answer_counts is not None else None,
        "token_note": "Answer counts include supervised EOS; full input/image tokens are counted as batches execute.",
    }


@dataclass
class TrainingProgress:
    samples: int = 0
    steps: int = 0
    total_tokens: int = 0
    image_tokens: int = 0
    answer_tokens: int = 0
    training_s: float = 0.0
    data_wait_s: float = 0.0
    evaluation_s: float = 0.0
    checkpoint_s: float = 0.0
    profiled_operator_flops: int = 0
    profiled_steps: int = 0
    profiled_step_s: float = 0.0
    task_samples: Counter = field(default_factory=Counter)
    source_samples: Counter = field(default_factory=Counter)
    domain_samples: Counter = field(default_factory=Counter)

    def add_step(self, *, rows, total_tokens, image_tokens, answer_tokens, seconds,
                 data_wait_s=0.0, operator_flops=None):
        if not 0 <= image_tokens <= total_tokens - answer_tokens or answer_tokens < 0:
            raise ValueError("Token totals must partition into prompt text, image and answer tokens.")
        if seconds < 0 or data_wait_s < 0:
            raise ValueError("Durations cannot be negative.")
        self.samples += len(rows)
        self.steps += 1
        self.total_tokens += total_tokens
        self.image_tokens += image_tokens
        self.answer_tokens += answer_tokens
        self.training_s += seconds
        self.data_wait_s += data_wait_s
        self.task_samples.update(task_type(row) for row in rows)
        self.source_samples.update(str(row.get("dataset") or row.get("source") or "unknown") for row in rows)
        self.domain_samples.update(str(row.get("domain") or "unknown") for row in rows)
        if operator_flops is not None:
            self.profiled_operator_flops += int(operator_flops)
            self.profiled_steps += 1
            self.profiled_step_s += seconds

    def summary(self, world):
        return {
            "scope": "current_invocation_only; counts globally summed across ranks",
            "optimizer_steps": self.steps, "samples_processed": self.samples,
            "total_sequence_tokens": self.total_tokens,
            "image_tokens": self.image_tokens,
            "supervised_answer_tokens": self.answer_tokens,
            "prompt_tokens_including_images": self.total_tokens - self.answer_tokens,
            "prompt_text_and_special_tokens": self.total_tokens - self.answer_tokens - self.image_tokens,
            "training_step_s": round(self.training_s, 6),
            "data_wait_s_max_rank_sum": round(self.data_wait_s, 6),
            "evaluation_s": round(self.evaluation_s, 6),
            "checkpoint_s": round(self.checkpoint_s, 6),
            "training_gpu_hours": self.training_s * world / 3600,
            "samples_per_training_s": self.samples / self.training_s if self.training_s else None,
            "sequence_tokens_per_training_s": self.total_tokens / self.training_s if self.training_s else None,
            "answer_tokens_per_training_s": self.answer_tokens / self.training_s if self.training_s else None,
            "by_task": _distribution(self.task_samples),
            "by_source": _distribution(self.source_samples),
            "by_domain": _distribution(self.domain_samples),
            "profiled_steps": self.profiled_steps,
            "flops_status": ("not_profiled" if not self.profiled_steps else
                             "profiled_selected_operators" if self.profiled_operator_flops else
                             "profiled_but_no_supported_flops_counted"),
            "profiled_operator_tflops": self.profiled_operator_flops / 1e12 if self.profiled_steps else None,
            "profiled_operator_tflops_per_training_s": (
                self.profiled_operator_flops / 1e12 / self.profiled_step_s
                if self.profiled_steps and self.profiled_step_s else None),
            "flops_scope": "Sampled training steps only; PyTorch operator FLOP estimates, not total-run FLOPs or hardware peak.",
            "flops_coverage": "Profiler supports selected matrix multiply/conv operators; fused attention and other kernels may be uncounted. No full-run extrapolation or MFU claim.",
        }


def timing_summary(step_seconds, *, remaining_steps):
    """Per-invocation rates and ETA; resumed absolute step IDs are not a denominator."""
    values = sorted(step_seconds)
    if not values:
        return {"step_mean_s": None, "step_p50_s": None, "step_p95_s": None, "eta_training_s": None}
    def percentile(q):
        position = (len(values) - 1) * q
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)
    mean = sum(values) / len(values)
    return {"step_mean_s": mean, "step_p50_s": percentile(0.5), "step_p95_s": percentile(0.95),
            "eta_training_s": mean * remaining_steps}
