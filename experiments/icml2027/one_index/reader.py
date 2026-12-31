"""Opt-in cycle-four address variant, with exactly the same tensor schema and writer."""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch

import architecture
from confirmation_training.binding import bind
from cycle_three import model as aligned
from cycle_four import model as standard
from cycle_four.reader import ResidualReader

from .lookup import lookup


VERSION = "lexical-46-16-v1"


@dataclass(frozen=True)
class DirectConfig(aligned.Config):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION or not self.alignment or self.rounds != 1:
            raise ValueError("wrong one-read variant")


@dataclass(frozen=True)
class CorrectionConfig(standard.ResidualConfig):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION:
            raise ValueError("wrong correction variant")


class _Network(architecture.Model):
    # This is a private copy of the parent's entry point. The aligned and
    # residual layers retain their ordinary cooperative super() dispatch.
    prepare = bind(architecture.Model.prepare, lexical=SimpleNamespace(lookup=lookup))


class Reader(aligned.Model, _Network):
    def __init__(self, c):
        if type(c) not in (DirectConfig, CorrectionConfig):
            raise ValueError("unregistered configuration")
        super().__init__(c)
        if isinstance(c, CorrectionConfig):
            self.refiner = ResidualReader(self.refiner)


def config(c):
    cls = CorrectionConfig if type(c) is standard.ResidualConfig else DirectConfig
    if type(c) not in (aligned.Config, standard.ResidualConfig):
        raise ValueError("expected an unmodified cycle-four configuration")
    return cls(**asdict(c))


def make(arm, size="200m"):
    return Reader(config(standard.preset(arm, size))).float()


def view(net):
    """Read-only intervention. Both objects refer to the very same parameters."""
    if net.training or type(net) is not aligned.Model:
        raise ValueError("expected native eval-mode aligned model")
    if isinstance(net.refiner, ResidualReader) != (net.cfg.rounds == 2):
        raise ValueError("incompatible residual reader")
    with torch.device("meta"):
        other = Reader(config(net.cfg))
    other.load_state_dict(net.state_dict(), strict=True, assign=True)
    if any(
        a.data_ptr() != b.data_ptr() or a.device != b.device or a.dtype != b.dtype
        for a, b in zip(
            net.state_dict().values(), other.state_dict().values(), strict=True
        )
    ):
        raise ValueError("expected shared checkpoint")
    other.requires_grad_(False)
    return other.eval()
