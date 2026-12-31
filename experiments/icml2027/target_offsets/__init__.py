"""Opt-in streamed AR target indexing for the cycle-four readers.

The paired input adapter and model share no mutable state. Each row owns its
indices, including across non-reentrant segment and group checkpoint replay.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from stream_cast.candidate import require
from training import objective


class _Selection(NamedTuple):
    # Let the existing checkpoint pytree flatten the two tensor views.
    weight: torch.Tensor
    index: torch.Tensor
    offset: int


@dataclass(frozen=True, slots=True, eq=False)
class _Row:
    """Native weights with one device index and immutable CPU segment bounds."""

    weight: torch.Tensor
    segment: int
    bounds: tuple[int, ...]
    index: torch.Tensor
    versions: tuple[int, int]

    @property
    def shape(self):
        return self.weight.shape

    def __getitem__(self, key):
        # Model.forward slices the second axis in units of 32-token blocks.
        batch, blocks = key
        require(
            batch == slice(None)
            and type(blocks) is slice
            and blocks.step is None
            and type(blocks.start) is type(blocks.stop) is int,
            "expected a whole aligned segment",
        )
        start, end = blocks.start * 32, blocks.stop * 32
        width = self.weight.numel()
        require(
            0 <= start < width
            and start % self.segment == 0
            and end == min(start + self.segment, width)
            and (self.weight._version, self.index._version) == self.versions,
            "changed weights, index or segment geometry",
        )
        if self.bounds:
            k = start // self.segment
            selected = self.index[self.bounds[k] : self.bounds[k + 1]]
        else:
            selected = self.index[: end - start]
        return _Selection(self.weight[key], selected, start)


def _plan(active, weight, segment):
    """Consume only the original CPU boolean mask. Never inspect device values."""
    require(
        type(active) is np.ndarray
        and active.dtype == np.bool_
        and active.ndim == 1
        and active.size > 0
        and active.size % 32 == 0
        and type(segment) is int
        and segment > 0
        and segment % 32 == 0
        and weight.shape == (1, active.size // 32, 32)
        and weight.dtype == torch.float32
        and not weight.requires_grad,
        "expected one block-aligned AR row",
    )
    if active.any():
        # Use the union of the true slots, even for overlapping or unordered
        # annotations. Ascending absolute offsets match flattened nonzero.
        flat = np.flatnonzero(active)
        cuts = np.arange(0, active.size, segment, dtype=np.int64)
        bounds = (*flat.searchsorted(cuts).tolist(), len(flat))
        local = (flat % segment).astype(np.int64, copy=False)
        index = torch.from_numpy(local).to(weight.device, non_blocking=True)
    else:
        bounds = ()
        index = torch.arange(min(active.size, segment), device=weight.device)
    return _Row(weight, segment, bounds, index, (weight._version, index._version))


class _Capture:
    """Use the same Bundle.get row for both the CPU plan and native tensors."""

    __slots__ = ("bundle", "active")

    def __init__(self, bundle):
        self.bundle = bundle

    def get(self, index):
        ids, self.active = self.bundle.get(index)
        return ids, self.active


def inputs(bundle, begin, indices, step, device, recipe):
    """Drop-in objective.inputs for use with make(). Preserve the native AR labels."""
    if (
        len(indices) != 1
        or recipe.model != "research"
        or recipe.architecture.get("decoder") != "ar"
    ):
        return objective.inputs(bundle, begin, indices, step, device, recipe)

    sample = _Capture(bundle)
    rows, linked, seeds = objective.inputs(sample, begin, indices, step, device, recipe)
    ids, mask, t, weight = rows
    segment, _ = recipe.stream.get(str(ids.size(1)), [4096, 16])
    plan = _plan(sample.active, weight, segment)
    return (ids, mask, t, plan), linked, seeds
