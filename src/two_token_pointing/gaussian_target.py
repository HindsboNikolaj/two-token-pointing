"""Gaussian targets for coordinate-token training."""


def gaussian_target(center, num_bins=1001, sigma=2, *, device=None):
    """Normalized, truncated Gaussian over coordinate bins, matching the trainer."""
    import torch
    b = torch.arange(num_bins, device=device, dtype=torch.float32)
    row = torch.exp(-0.5 * ((b - center) / sigma) ** 2)
    row = row * (row >= 1e-4)
    return row / row.sum()


def coordinate_loss(logits, coordinates, sigma=2):
    """Cross entropy against normalized Gaussian coordinate targets."""
    import torch
    logp = torch.log_softmax(logits, dim=-1)
    targets = torch.stack([gaussian_target(int(c), logits.shape[-1], sigma, device=logits.device) for c in coordinates])
    return -(targets * logp).sum(-1).mean()
