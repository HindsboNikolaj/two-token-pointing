#!/usr/bin/env python3
"""Print the 12 released-model fit cells behind Table S7."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / 'released_model_cells.json').read_text())
assert len(rows) == 12
print('Table S7: released-model answer length fits (982 PointArena items)')
print('| Model | Answer form | Answers used | a, tokens/point | b, tokens/answer |')
print('|---|---|---:|---:|---:|')
for model in ('gemma-4-e2b', 'gemma-4-e4b', 'qwen3.5-2b', 'qwen3.5-9b'):
    for form, label in (('json_label', 'JSON + label'), ('json', 'JSON'), ('list', 'Bare list')):
        row = rows[f'{model}|{form}']
        print(f"| {model} | {label} | {row['n_used']:,} | {row['a']:.1f} | {row['b']:.1f} |")
