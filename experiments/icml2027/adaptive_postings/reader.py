"""Opt-in cycle-four reader sharing the frozen architecture and tensor schema."""

from dataclasses import dataclass
from types import SimpleNamespace

import architecture
from confirmation_training.binding import bind
from cycle_four import model as standard
from cycle_four.reader import ResidualReader
from cycle_three import model as aligned
from one_index import reader as base

from . import VERSION
from .lookup import lookup


@dataclass(frozen=True)
class DirectConfig(aligned.Config):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION or not self.alignment or self.rounds != 1:
            raise ValueError("wrong adaptive direct reader")


@dataclass(frozen=True)
class CorrectionConfig(standard.ResidualConfig):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION:
            raise ValueError("wrong adaptive correction reader")


class _Network(architecture.Model):
    prepare = bind(architecture.Model.prepare, lexical=SimpleNamespace(lookup=lookup))


class Reader(aligned.Model, _Network):
    def __init__(self, c):
        if type(c) not in (DirectConfig, CorrectionConfig):
            raise ValueError("unregistered adaptive configuration")
        super().__init__(c)
        if isinstance(c, CorrectionConfig):
            self.refiner = ResidualReader(self.refiner)


# Keep the existing shape, dtype, pointer, and native eval-mode checks.
config = bind(base.config, DirectConfig=DirectConfig, CorrectionConfig=CorrectionConfig)
make = bind(base.make, Reader=Reader, config=config)
view = bind(base.view, Reader=Reader, config=config)
