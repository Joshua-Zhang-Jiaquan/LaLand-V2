"""Per-request state for the H/L family. Batched streams share a slot offset."""

from dataclasses import dataclass, replace

import torch


def transform(x, fn):
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, (list, tuple)):
        return type(x)(transform(t, fn) for t in x)
    return x


@dataclass
class Stream:
    documents: tuple
    offsets: tuple
    variant: str
    history: bool
    stride: int
    seed: int
    draw: int = 0
    position: int = 0
    early: tuple = ()
    late: tuple = ()
    high: tuple = ()
    keys: object = None
    values: object = None
    pending: object = None
    guide: object = None
    selected: object = None
    anchors: int = 0
    pending_count: int = 0

    @property
    def slot(self):
        return self.position % self.stride

    def reset(self, documents=None, offsets=None):
        names = self.documents if documents is None else tuple(documents)
        return Stream(
            names,
            tuple(offsets) if offsets is not None else (0,) * len(names),
            self.variant,
            self.history,
            self.stride,
            self.seed,
            self.draw,
        )

    def _map(self, fn):
        return replace(
            self,
            **{
                k: transform(v, fn)
                for k, v in vars(self).items()
                if k not in ("documents", "offsets")
            },
        )

    def fork(self):
        return self._map(torch.clone)

    def detach(self):
        return self._map(torch.Tensor.detach)

    def boundary(self, device, *, gradients=False):
        """Copy a replay boundary without retaining the graph or diagnostic page IDs."""
        return replace(self, selected=None)._map(
            lambda t: t.detach().to(device).requires_grad_(gradients)
        )

    def tensors(self):
        """Stable ordering for passing all recurrent and archive derivatives backward."""
        layers = (*self.early, *self.late, *self.high)
        return tuple(t for layer in layers for t in layer) + tuple(
            t for t in (self.keys, self.values, self.pending, self.guide) if t is not None
        )

    def select(self, indices):
        indices = list(map(int, indices))
        out = self._map(
            lambda t: t.index_select(0, torch.tensor(indices, device=t.device, dtype=torch.long))
        )
        out.documents = tuple(self.documents[i] for i in indices)
        out.offsets = tuple(self.offsets[i] for i in indices)
        return out

    reorder = select
