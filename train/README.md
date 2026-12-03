# Train

`train.py` is the first stage: fine-tune a base VLM on the pointing set using JSON answers or coordinate tokens. From `public/`, run `python train/train.py --model MODEL --format coord --out OUTPUT`. Use `--format json` for the JSON arm. The default train and validation inputs are `data/output/training-50k/{train,val}.jsonl`; override them with `--train` and `--val`.

`self_replay/` is the optional second stage. It uses the base model's answers to retain general skills. See [SETUP.md](../SETUP.md) for hardware and dependencies, and [self_replay/README.md](self_replay/README.md) for its inputs.
