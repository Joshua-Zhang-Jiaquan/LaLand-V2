"""Final development cycle. Keep the cost and evidence checks from the earlier screen."""

from dataclasses import asdict, dataclass

from confirmation_training.binding import bind
from cycle_two import campaign as previous
from evaluation.long_context import digest
from training import config
from . import layout, model

from .transfer import VERSION

ROSTER = ("FB", "F1", "F2", "FF", "HB", "H1", "H2", "HF")
CONTROLS = {"FB": "F2", "HB": "H2"}
require = previous.require
identity = bind(previous.identity, __file__=__file__, first=previous, VERSION=VERSION)


def preset(arm, size="200m"):
    require(arm in ROSTER, "unregistered reader")
    return model.preset(CONTROLS.get(arm, arm), size, alignment=arm not in CONTROLS)


def make(arm, size="200m"):
    return model.Model(preset(arm, size)).float()


def design(arm, steps=512):
    require(arm in ROSTER, "unregistered screen")
    parent = CONTROLS.get(arm, arm)
    base = previous.design("F2" if parent == "FF" else parent, steps)
    return dict(base, id=f"{VERSION}-c3-{arm.lower()}-s42", arm=arm, cycle=3, pin_hours=[2.0, 6.0])


@dataclass(frozen=True)
class Recipe(config.Recipe):
    arm: str = ""
    cycle: int = 3

    def __post_init__(self):
        super().__post_init__()
        require(digest(asdict(self)) == digest(design(self.arm, self.steps)), "changed recipe")

    def build(self):
        return make(self.arm)


registry = bind(
    previous.registry,
    VERSION=VERSION,
    ROSTER=ROSTER,
    BASELINE=None,
    make=make,
    identity=identity,
    layout=layout,
)
endpoint = bind(previous.endpoint, BASELINE=None, preset=preset, identity=identity, layout=layout)
