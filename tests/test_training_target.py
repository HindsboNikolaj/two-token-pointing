"""Check the public target helper against the training loop on CPU."""

import importlib.util
from pathlib import Path

import torch

from two_token_pointing.gaussian_target import gaussian_target


def test_training_kernel_matches_public_target():
    path = Path(__file__).resolve().parents[1] / "train/train.py"
    spec = importlib.util.spec_from_file_location("two_token_pointing_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = torch.Generator().manual_seed(20261120)
    bins = 41
    centers = torch.randint(bins, (8,), generator=generator)
    kernel = module.gaussian_kernel(bins, 2, "cpu")
    for center in centers:
        torch.testing.assert_close(kernel[center], gaussian_target(int(center), bins, 2))
