# Setup

## What you need

| | CPU only: rebuild tables, run tests | GPU: train, serve, evaluate |
|---|---|---|
| Python | 3.10 or newer | 3.12 (the version the paper's models were trained with) |
| Hardware | any machine | one NVIDIA H100 80 GB per run (the Qwen3.5-9B three-epoch run used two); one training epoch takes 7.9 to 13.0 hours |
| CUDA | not needed | an NVIDIA driver that supports CUDA 13.0 (the paper's PyTorch build is `torch 2.13.0+cu130`) |
| Serving | not needed | vLLM 0.30.0, installed by `requirements.txt` |
| Disk | a few GB (the PointArena masks and this repository) | roughly 250 GB if you download every source in full, plus the released models (4.6 to 19.3 GB each) and your checkpoints |

## Install

CPU only:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'
```

GPU, with the exact versions the paper ran:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
pip install -e . --no-deps
```

`pyproject.toml` gives loose version ranges, so `pip install -e ".[gpu]"` also works with newer releases; `requirements.txt` pins what the paper used.

## Hugging Face

The Gemma 4 models are gated: accept their licence on the Hugging Face model pages, then log in once.

```bash
hf auth login
```

Qwen3.5 models and the datasets `data/download.py` fetches need no login. Two sources need a sign-up on their own sites (VCR and the Flickr30k photos); `data/README.md` says where to put the files.

## Check your install

```bash
python -m pytest -q tests/                       # CPU: small checks of the code
python -c "import torch, vllm; print(torch.__version__, torch.cuda.is_available(), vllm.__version__)"
```

On a GPU machine the second line should print `2.13.0+cu130 True 0.30.0`.

If you have not installed the package, run the CPU checks with `PYTHONPATH=src python -m pytest -q tests/`. The Table 3 check also needs the public PointArena masks in `data/raw/pointarena/masks/`; fetch them with `python data/download.py --table3-masks-only --out data`.
