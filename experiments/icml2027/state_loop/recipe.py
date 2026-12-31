"""Direct state comparison. No independent submission path or seed sweep."""

from dataclasses import asdict, dataclass

from cycle_four import campaign as schedule
from cycle_two import campaign as earlier
from evaluation.long_context import digest
from training import config

from .model import ARMS, make, preset


def design(arm, steps=schedule.STOPS[-1], seed=schedule.SEED):
    schedule.require(type(seed) is int and seed == 42, "fixed training seed")
    schedule.require(
        arm in ARMS and type(steps) is int and steps in schedule.STOPS,
        "unregistered arm or stop",
    )
    base = earlier.design("HT", 120)
    c = preset(arm)
    return dict(
        base,
        id=f"state-loop-{arm.lower()}-s42",
        arm=arm,
        cycle=5,
        steps=steps,
        architecture=dict(base["architecture"], hierarchy=False, rounds=c.rounds),
        dynamics=c.dynamics,
        pin_steps=schedule.PINS.copy(),
        pin_hours=[24.0],
    )


@dataclass(frozen=True)
class Recipe(config.Recipe):
    arm: str = ""
    dynamics: str = ""
    cycle: int = 5

    def __post_init__(self):
        super().__post_init__()
        schedule.require(
            digest(asdict(self)) == digest(design(self.arm, self.steps)),
            "changed predictive state training",
        )

    def build(self):
        return make(self.arm)


VERSION = "state-loop"
ROSTER = ARMS


def identity(model):
    from pathlib import Path
    from data import sha

    here = Path(__file__).resolve().parent
    return digest(
        dict(
            version=VERSION,
            base=schedule.identity(model),
            files={
                p.name: sha(p)
                for p in here.iterdir()
                if p.suffix in (".py", ".sh") and p.is_file()
            },
        )
    )


def spec_for(config, minutes):
    from campaign.matrix import TEACHER

    cfg = Recipe(**config)
    schedule.require(
        type(minutes) is int and 15 <= minutes <= 2880 and cfg.teacher_sha256,
        "missing teacher or invalid reservation",
    )
    return dict(
        id=cfg.id,
        kind="train",
        phase=schedule.phase(cfg.steps),
        config=config,
        minutes=minutes,
        teacher=TEACHER,
    )


def validate(spec):
    schedule.require(
        spec == spec_for(spec["config"], spec["minutes"]), "unexpected state job"
    )
    return spec["id"]
