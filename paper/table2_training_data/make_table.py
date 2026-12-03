#!/usr/bin/env python3
"""Print Figure S1 source counts and the Table 2 training-set groups."""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    record = json.loads((HERE / 'results.json').read_text())
    sets = record['sets']
    train, val = (v for v in sets.values() if 'per_source_empty_nonempty' in v)
    assert train['rows'] == 49990 and val['rows'] == 5555
    counts = train['per_source_empty_nonempty']
    print('Figure S1: pointing-set source counts')
    print('| Source | Train | Validation |')
    print('|---|---:|---:|')
    for source in sorted(counts):
        n_train = sum(counts[source]); n_val = sum(val['per_source_empty_nonempty'].get(source, [0, 0]))
        print(f'| {source} | {n_train:,} | {n_val:,} |')
    print(f"| **Total** | **{train['rows']:,}** | **{val['rows']:,}** |")

    groups = [
        ('PixMo-Points train', ['pixmo/points'], 32032),
        ('RefCOCO, RefCOCO+, RefCOCOg', ['refcoco/refcoco_unc', 'refcoco/refcocoplus_unc', 'refcoco/refcocog_umd'], 9000),
        ('CoCount, FSC-147', ['cocount/train', 'fsc147/train'], 3965),
        ('COCO 2017, absent class', ['coco2017/unified'], 4993),
    ]
    print('\nTable 2: pointing set')
    print('| Source | Examples |\n|---|---:|')
    for label, sources, expected in groups:
        n = sum(sum(counts[s]) for s in sources)
        assert n == expected, (label, n)
        print(f'| {label} | {n:,} |')
    print(f"| **Total** | **{train['rows']:,}** |")

    with (ROOT / 'data/manifests/self_replay_prompts.tsv').open() as fh:
        prompts = Counter(row['dataset'] for row in csv.DictReader(fh, delimiter='\t'))
    replay_groups = [
        ('Pointing-set photos', ['pixmo/points', 'refcoco/refcoco_unc', 'refcoco/refcocoplus_unc', 'refcoco/refcocog_umd', 'fsc147/train', 'cocount/train'], 5000),
        ('VCR, PlotQA, AI2D', ['vcr/v1', 'plotqa/train', 'ai2d/train'], 2500),
        ('VQAv2', ['vqav2-coco'], 1235),
        ('COCO train2014', ['coco-train2014'], 1235),
        ('TextOCR train', ['textocr-train'], 1235),
        ('Open Images v7 train', ['openimages/v7'], 2000),
        ('GSM8K train', ['gsm8k-train'], 2000),
        ('OpenAssistant Guanaco', ['openassistant-guanaco'], 1000),
        ('glaive-function-calling-v2', ['glaive-function-calling-v2'], 1000),
    ]
    print('\nTable 2: self-replay prompts')
    print('| Source | Examples |\n|---|---:|')
    for label, sources, expected in replay_groups:
        n = sum(prompts[s] for s in sources)
        assert n == expected, (label, n)
        print(f'| {label} | {n:,} |')
    assert sum(prompts.values()) == 17205
    print('| **Total** | **17,205** |')


if __name__ == '__main__':
    main()
