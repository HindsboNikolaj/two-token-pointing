# Two-token pointing

Code and stored results for *Low-Cost Post-Training for Faster Pointing in Generalist VLMs*.

<!-- RELEASE DRAFT: fill every <PLACEHOLDER> and delete this comment before launch (PLAN.md, launch steps). -->

**Authors:** Nikolaj Hindsbo, Tony Lei, Sina Ehsani, Bhanu Pallakonda, Dakshi Goel, Prag Mishra · **Paper:** [arXiv:<ARXIV_ID>](https://arxiv.org/abs/<ARXIV_ID>) · [Citation](#citation)

The method teaches a vision-language model to write a point as two dedicated coordinate tokens on a 0–1000 grid, one token per axis. It uses a low-rank adapter and a Gaussian training target. A decoding rule smooths coordinate probabilities and decides when to stop. Self-replay adds one more training epoch on the released model's own answers to restore general skills after pointing fine-tuning.

![One point represented as JSON and coordinate tokens](assets/one-point-two-ways.svg)

Trained adapters are not part of this release yet. <!-- ADAPTERS: Hugging Face links go here once their release is approved (PLAN.md). -->

## Which models can you train?

Any vision-language model that already points. Most current generalists locate objects well; they just spell each coordinate out in digits inside JSON. The adapter does not teach pointing. It teaches a shorter way to write a point the model already knows.

**Tested:** Gemma 4 E2B and E4B, Qwen3.5-2B and 9B.

**Check a new model in two minutes:** run the base model with `point: <object>` on a few of your images. If the coordinates land on the objects, it is a good candidate.

**What the model needs:**
- a tokenizer you can extend with 1,001 new tokens (one per grid value, 0–1000)
- LoRA support in Hugging Face `transformers` / `peft`
- a chat template (the prompt is always `point: <target>`)

**If your model uses another scale** (0–1, 0–100 or pixels), you may need a different conversion. Converting the training targets to the 0–1000 grid is the simplest option; the adapter then also learns the rescaling. Pixel coordinates are unlikely in 2026 models, but if yours uses them, work out how its pixels map to the grid first (image resizing and padding change it). We have not tested these cases.

## Set up

```bash
python3.12 -m venv .venv
. .venv/bin/activate && pip install -e '.[test]'
python -m pytest -q
```

[SETUP.md](SETUP.md) covers GPU requirements, gated models, disk space and the paper's exact model-run versions. `requirements.txt` pins the model-run stack; `pyproject.toml` gives loose development ranges.

## Read the repository in paper order

| Step | Folder | Contents |
|---|---|---|
| 1 | `data/` | source instructions, the seeded training-set builder, selected-id manifests and data card |
| 2 | `train/` | first-stage LoRA trainer and four numbered self-replay steps |
| 3 | `inference/` | a trained adapter's loader and serving command |
| 4 | `evaluate/` | pointing, general-skills and speed evaluation |
| 5 | `paper/` | one folder per table or figure, with its script and stored values |
| | `tests/` | automatic code and data checks |
| | `src/` | the method as importable code (tokens, Gaussian target, decoding rule, answer format), used by `train/`, `inference/` and `evaluate/` |

## Build the training set

The data builder samples each source with seed 20261111 and splits train and validation by image. Evaluation photos are excluded from training by image id and file hash; excluded rows are replaced. The resulting set has 49,990 train and 5,555 validation rows. `data/manifests/` lists the rows `data/build.py` selects; per-source counts match Table 2 and Figure S1. `data/datacard.json` records counts and id-list hashes. See [data/README.md](data/README.md) for source locations and the build command.

Training-source download automation is still being ported. The public builder runs on a CPU once its source inputs are present. The first-stage trainer accepts a base model, a format (`coord` or `json`), and the builder's train and validation JSONL files; self-replay additionally needs a released-model endpoint and a first-stage adapter. See [train/README.md](train/README.md) and [train/self_replay/README.md](train/self_replay/README.md).

## Point at an image

With an adapter you trained, `load_pointer` provides the model, image processor and coordinate decoding rule. Run this Qwen example from the repository root on a GPU; it returns grid coordinates from 0 to 1000:

```python
from PIL import Image
from inference import load_pointer

pointer = load_pointer("Qwen/Qwen3.5-2B", "runs/qwen3.5-2b-coord", family="qwen")
image = Image.open("photo.jpg").convert("RGB")
message = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "point: coins"}
]}]
prompt = pointer.processor.apply_chat_template(
    message, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = pointer.processor(text=[prompt], images=[image], return_tensors="pt")
inputs = inputs.to(pointer.model.device)
length = inputs["input_ids"].shape[1]
output = pointer.model.generate(
    **inputs, do_sample=False, max_new_tokens=33,
    logits_processor=[pointer.logits_processor(length, max_points=16)],
)
ids = output[0, length:].tolist()
ids = ids[:ids.index(pointer.coord_ids.end_id)] if pointer.coord_ids.end_id in ids else ids
bins = [token - pointer.coord_ids.first_id for token in ids]
points = list(zip(bins[::2], bins[1::2]))
print(points)
```

The image path and adapter directory are your own. Each coordinate pair is `(x, y)` on the model's 0–1000 grid; multiply by `(image.width - 1) / 1000` and `(image.height - 1) / 1000` for pixel positions.

## Reproduce the paper

Run from this folder after installation. The table and figure commands use stored files on a CPU. The Table 3 check additionally needs the public PointArena masks; drawing Figure 1 needs a photograph that is not included. Training and live evaluation need a GPU and model weights.

| Paper item | Command | Reads and limits |
|---|---|---|
| Table 1. Training cost | `python paper/table1_training_cost/make_table.py` | Stored run values. |
| Table 2. Training data | `python paper/table2_training_data/make_table.py` | Stored source counts, including self-replay. |
| Table 3. Pointing accuracy | `POINTARENA_DIR=data/raw/pointarena python paper/table3_pointing_accuracy/make_table.py` | Stored answers; requires the public PointArena masks from `python data/download.py --table3-masks-only --out data`. Checks 16 rows, including PointArena, precision and F1. |
| Table 4. Output tokens and request time | `python paper/table4_speed/make_table.py` | Stored timing fit; prints Table 4. |
| Table 5. General skills | `python paper/table5_general_skills/make_table.py` | Stored scores; prints Table 5. Four specialist Detect cells and two JSON Tool-calls readings are copied from the paper's tables because their per-answer sources are not included. |
| Figure 1. Four answers | `python -m json.tool paper/figure1_four_answers/answers.json` | The stored answers and token counts behind Figure 1; drawing it needs the photograph, which is not included. |
| Figure 2. Examples seen | `python paper/figure2_examples_seen/make_figure.py` | Stored scores; draws Figure 2. |
| Figure S1. Training source counts | `python paper/table2_training_data/make_table.py` | Stored source counts. |
| Table S7. Answer length | `python paper/supplement/answer_length/make_tables.py` | Stored released-model cells. |
| Table S8. Request-time split | `python paper/table4_speed/make_table.py` | Stored timing fit. |
| Table S9. Examples seen | `python paper/figure2_examples_seen/make_supplement_table.py` | Stored PointArena scores. |
| Table S13. General skills | `python paper/table5_general_skills/make_table.py` | Stored scores, with the same source limits as Table 5. |

The stored-answer re-score does not need a model. Section 6 self-replay runs on a GPU using `train/self_replay/`; see its [README](train/self_replay/README.md). Model training, serving and live evaluation need GPU resources; [SETUP.md](SETUP.md) details the division.

## More detail

The paper's supplementary material gives the full training recipe, benchmark grading and prompting study.

## Citation

```bibtex
@misc{<CITE_KEY>,
  title         = {Low-Cost Post-Training for Faster Pointing in Generalist VLMs},
  author        = {Hindsbo, Nikolaj and Lei, Tony and Ehsani, Sina and Pallakonda, Bhanu and Goel, Dakshi and Mishra, Prag},
  year          = {<YEAR>},
  eprint        = {<ARXIV_ID>},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Licence

The code is released under <LICENCE: proposed Apache-2.0, not yet decided; see LICENSE>. Source datasets and base models keep their own terms; check each before use.
