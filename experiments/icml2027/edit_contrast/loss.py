"""Auxiliary binary contrast among training histories with the same query."""

import torch
from torch.nn.functional import softplus

VARIANTS = ("unit", "scaled")


def contrast(logits, labels, variant):
    """Return mean auxiliary loss and detached diagnostics. Use only in training."""
    if (variant not in VARIANTS or logits.ndim != 2 or logits.shape[0] != 4
            or logits.device.type != "cpu" or logits.dtype not in (torch.float32, torch.float64)
            or labels.device != logits.device or labels.dtype != torch.long
            or labels.shape != (4,) or not torch.isfinite(logits).all()):
        raise ValueError("expected one finite CPU quartet")
    keys, counts = torch.unique(labels, sorted=True, return_counts=True)
    if (keys.numel() != 2 or not counts.eq(2).all() or keys[0] < 0
            or keys[1] >= logits.shape[1]):
        raise ValueError("two examples of each target are required")
    s = torch.where(labels == keys[1], 1, -1).to(logits)
    d = logits[:, keys[1]] - logits[:, keys[0]]
    u = d - d.mean()
    rms = u.detach().square().mean().sqrt()
    scale = rms.clamp_min(1e-3) if variant == "scaled" else rms.new_ones(())
    value = softplus(-s * u / scale).mean()
    diagnostics = dict(temperature=scale.item(), spread=rms.item(),
                       signed=(s * d.detach()).mean().item(), auxiliary=value.detach().item())
    return value, diagnostics
