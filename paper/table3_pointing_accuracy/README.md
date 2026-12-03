# Table 3: pointing accuracy

`make_table.py` is a CPU check of saved answers, not a typeset Table 3 builder. It checks the 16 released, JSON and coordinate-token rows against `results.json` using 782 PointArena items and 500 COCO absent photographs. It reports PointArena, COCO absent, precision, recall and F1. The PixMo-Points column needs its separate scorer. The additional saved entries record the reported decoding comparison and specialists' PointArena scores.

From the repository root, download the pinned PointArena masks and run:

```bash
python data/download.py --table3-masks-only --out data
POINTARENA_DIR=data/raw/pointarena python paper/table3_pointing_accuracy/make_table.py
```

The check reads `paper/stored_answers/pointing_answers.jsonl.xz`. It requires the public PointArena release masks.
