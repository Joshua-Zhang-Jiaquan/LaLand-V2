"""Register matched 16K development runs. Scale models have no dispatch route here."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from campaign.matrix import experiment
from data import read, sha
from evaluation.long_context import digest
from iterative import campaign as first
from iterative import model as prior
from training import config
from . import layout
from .model import Model, preset, ARMS

VERSION = "iterative-v2"
BASELINE = "B0"
ROSTER = (BASELINE, "F1", "F2", "H1", "H2", "HF", "HT", "HD")
require = first.require
check_calendar = first.check_calendar


def identity(model):
    here = Path(__file__).resolve().parent
    return digest(
        dict(
            base=first.identity(model),
            version=VERSION,
            files={
                p.name: sha(p) for p in here.iterdir() if p.suffix in (".py", ".sh") and p.is_file()
            },
        )
    )


def make(arm, size="200m"):
    if arm == BASELINE:
        require(size == "200m", "cycle one anchor is a small control")
        return prior.Model(prior.preset("A4", repair="local")).float()
    return Model(preset(arm, size)).float()


def design(arm, steps=512):
    require(
        arm in ROSTER and type(steps) is int and steps in (120, 512, 2048), "unregistered screen"
    )
    options = ARMS[arm] if arm != BASELINE else ARMS["F2"]
    cfg = dict(
        size="200m",
        memory="additive",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        adjusted=True,
        correction="surviving",
        decoder="ar",
        hierarchy=options["hierarchy"],
        rounds=options["rounds"],
        refinement="diffusion" if options.get("teacher_supervision") else "deterministic",
    )
    base = experiment("30-flat-ar-loop", cfg, "a1r1-w5")["config"]
    return {
        **asdict(config.Recipe(**base)),
        "arm": arm,
        "cycle": 2,
        "id": f"{VERSION}-c2-{arm.lower()}-s42",
        "steps": steps,
        "pin_steps": [120, 128, 512],
    }


@dataclass(frozen=True)
class Recipe(config.Recipe):
    arm: str = ""
    cycle: int = 2

    def __post_init__(self):
        super().__post_init__()
        require(
            digest(asdict(self)) == digest(design(self.arm, self.steps)),
            "changed development recipe",
        )

    def build(self):
        return make(self.arm)


def registry():
    counts = {}
    with torch.device("meta"):
        for size in ("200m", "1b"):
            sizes = {}
            for arm in ROSTER:
                if size == "1b" and arm == BASELINE:
                    continue
                sizes[arm] = sum(p.numel() for p in make(arm, size).parameters())
                limit = 2_000_000_000 if arm.startswith("H") else 1_000_000_000
                require(0 < sizes[arm] <= limit, "model budget")
            require(max(sizes.values()) <= 1.02 * min(sizes.values()), "parameter mismatch")
            counts[size] = sizes
    return dict(
        version=VERSION,
        source=identity("research"),
        parameters=counts,
        layout=layout.PANEL,
        seed=42,
        steps=[120, 512, 2048],
        extensions=4,
        reference="Qwen/Qwen3.5-4B",
    )


def endpoint(folder, recipe, pin):
    n = recipe.steps
    record = read(folder / f"step-{n:06d}.json")
    result = read(folder / f"dev-{n}.json")
    cfg = prior.preset("A4", repair="local") if recipe.arm == BASELINE else preset(recipe.arm)
    require(
        record["step"] == n
        and record["tokens"] == n * 524288
        and record["source"] == identity("research")
        and record["seed"] == 42
        and record["recipe"] == recipe.fixed()
        and record["inventory"] == config.INVENTORY
        and record["config"] == asdict(cfg)
        and record["sha256"] == sha(folder / f"step-{n:06d}.pt")
        and record["hours"] == result["hours"]
        and result["decoder"] == "ar"
        and result["retrieve"] is True
        and result["world"] == 8
        and layout.cases(result) == pin
        and not record.get("blocked"),
        "ineligible endpoint",
    )
    layout.summary(result)
    return result
