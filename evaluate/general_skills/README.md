# General-skill evaluation

The evaluation uses RealWorldQA (762), TextVQA (1,000), Flickr30k (1,000), GSM8K (1,319), IFEval (541), BFCL call (400) and no-call (240), PointArena (782), and RefCOCOg (1,000).

From the repository root, `queue.sh` and `run_general_skills.sh` orchestrate per-model runs. `common.sh` contains shared serving and run helpers. `run_vision_benchmarks.py`, `run_text_benchmarks.py`, and `run_tool_calls_bfcl.py` are the evaluation clients; `score_captions_cider.py` scores captions. `specialist_server.py` and `specialist_backends.py` serve the listed specialists. Some evaluation modules and model weights must be supplied separately, as described in the setup notes.

`python paper/table5_general_skills/make_table.py` prints the stored results.

`bfcl_reread.py` re-scores stored BFCL answers with `bfcl-eval==2026.3.23`, reading structured calls first, then Python text, then whole-answer JSON call objects or `<tool_call>` blocks.
With the official call checker unchanged, recognising calls on no-call questions lowers Moondream 3.1 from 50.0% to 47.7%, Qwen3.5-2B JSON from 61.3% to 28.5%, and Qwen3.5-9B JSON from 85.8% to 82.0%.
Supply raw BFCL answers separately, repeat `--answers MODEL=FILE` for more models, or add `--reread` to a complete `run_tool_calls_bfcl.py` run to write the same counts beside its output.

```sh
python evaluate/general_skills/bfcl_reread.py --answers moondream=answers.jsonl --out bfcl_counts.json
```

The fixed Table 5 samples are in `samples/refcocog.json` and `samples/textvqa.json`. Each RefCOCOg item gives a referring-expression `ref_id` and its COCO `ann_id`; each TextVQA item is a `question_id`. The draws use seeds 20261015 and 20261113, respectively. Use these IDs to select the matching evaluation records when supplying a benchmark corpus.
