"""Read-only cycle-four views with continuation-ordered bigram allocation."""

from dataclasses import dataclass
from types import SimpleNamespace

import architecture
from confirmation_training.binding import bind
from cycle_four import model as standard
from cycle_four.reader import ResidualReader
from cycle_three import model as aligned
from one_index import reader as base

from . import VERSION, lookup


@dataclass(frozen=True)
class DirectConfig(aligned.Config):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION or not self.alignment or self.rounds != 1:
            raise ValueError("unregistered direct reader")


@dataclass(frozen=True)
class CorrectionConfig(standard.ResidualConfig):
    address_policy: str = VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.address_policy != VERSION:
            raise ValueError("unregistered correction reader")


class Network(architecture.Model):
    prepare = bind(architecture.Model.prepare, lexical=SimpleNamespace(lookup=lookup))


class Reader(aligned.Model, Network):
    def __init__(self, c):
        if type(c) not in (DirectConfig, CorrectionConfig):
            raise ValueError("wrong reader")
        super().__init__(c)
        if isinstance(c, CorrectionConfig):
            self.refiner = ResidualReader(self.refiner)


config = bind(base.config, DirectConfig=DirectConfig, CorrectionConfig=CorrectionConfig)
view = bind(base.view, Reader=Reader, config=config)
