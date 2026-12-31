"""Register the exact 10B curriculum separately from the small historical screens."""

from dataclasses import asdict, dataclass
from pathlib import Path

from data import sha
from evaluation.long_context import digest
from iterative.campaign import check_calendar, require
from cycle_three import campaign as previous
from training import config

VERSION = "iterative-v4"
ROSTER = ("F1", "F2", "H1", "H2")
SEED = 42
MINIMUM_HOURS = 500
TARGET = 10_000_000_000
STAGES = tuple(zip(config.STARTS, config.ENDS, strict=True))
STOPS = tuple(n for start, end in STAGES for n in (start + 119, end))
PINS = sorted({*STOPS, 128, 2048, 4096, 6144})
POSITIONS = tuple(n * b for _, n, b in config.STEPS)
require(sum(POSITIONS) == TARGET and STOPS[-1] == 11778, "changed training curriculum")


def identity(model):
    src = Path(__file__).parent
    return digest(
        dict(
            version=VERSION,
            base=previous.identity(model),
            files={p.name: sha(p) for p in src.iterdir() if p.suffix in (".py", ".sh")},
        )
    )


def design(arm, steps=STOPS[-1], seed=SEED):
    require(type(seed) is int and seed == SEED and arm in ROSTER, "one fixed seed per reader")
    require(type(steps) is int and steps in STOPS, "unregistered training stop")
    return dict(
        previous.design(arm, 120),
        cycle=4,
        id=f"{VERSION}-{arm.lower()}-s{seed}",
        steps=steps,
        seed=seed,
        pin_steps=PINS.copy(),
        pin_hours=[24.0],
    )


@dataclass(frozen=True)
class Recipe(config.Recipe):
    arm: str = ""
    cycle: int = 4

    def __post_init__(self):
        super().__post_init__()
        require(
            digest(asdict(self)) == digest(design(self.arm, self.steps, self.seed)),
            "changed registered training",
        )

    def build(self):
        from .model import make

        return make(self.arm).float()


def phase(steps):
    require(steps in STOPS, "unregistered budget boundary")
    if steps <= config.ENDS[1]:
        return "screen"
    if steps <= config.ENDS[3]:
        return "finalist"
    return "reserve"


def validate(spec):
    cfg = spec["config"]
    require(
        spec["kind"] == "train"
        and spec["phase"] == phase(cfg["steps"])
        and type(spec["minutes"]) is int
        and 15 <= spec["minutes"] <= 2880
        and set(spec) == {"kind", "phase", "id", "config", "minutes"}
        and Recipe(**cfg).id == spec["id"],
        "invalid cycle four request",
    )
    return spec["id"]


def counted_hours(rows):
    """Count only synchronized, credited optimizer updates, once per global step."""
    import math

    seconds = []
    for i, r in enumerate(rows):
        stage, width, batch = config.STEPS[i]
        value = r["seconds"]
        require(
            r["step"] == i + 1
            and r["width"] == width
            and r["batch"] == batch
            and r["stage"] == stage
            and 0 < value < math.inf
            and math.isclose(value * r["throughput"], POSITIONS[i], rel_tol=1e-6)
            and math.isfinite(r["objective"])
            and math.isfinite(r["grad"])
            and 0 < r["peak_board_fraction"] < 0.99,
            "invalid update evidence",
        )
        seconds.append(value)
    return math.fsum(seconds) * 8 / 3600


def decision(records):
    """A spend floor cannot grant promotion or substitute for a missing endpoint."""
    import math

    require(set(records) <= set(ROSTER), "unknown reader")
    hours = math.fsum(r["update_hours"] for r in records.values())
    require(
        all(
            0 < r["update_hours"] <= r["scheduler_hours"] < math.inf
            and 0 < r["step"] <= STOPS[-1]
            and r["positions"] == sum(POSITIONS[: r["step"]])
            for r in records.values()
        ),
        "inconsistent round costs",
    )
    complete = set(records) == set(ROSTER) and all(
        r["positions"] == TARGET and r["passed"] for r in records.values()
    )
    return dict(
        update_hours=hours,
        minimum_hours=MINIMUM_HOURS,
        completed=complete,
        ready_for_development_review=complete and hours >= MINIMUM_HOURS,
        promotion=False,
    )
