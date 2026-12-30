"""Versioned development design and evidence checks, independent of the 38-run registry."""

from dataclasses import asdict, dataclass
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import math

import torch
from data import read, sha
from evaluate import DOMAINS
from evaluation import development
from evaluation.long_context import digest, is_hash
from campaign.matrix import TEACHER_DIGEST, catalog, experiment
from phase_c_handoff.contract import cases
from training import config
from .model import ARMS, REPAIRS, Model, preset

VERSION = "iterative-v1"
S30 = "30-flat-ar-loop"
SCORE_PLAN = "d017407e4d0d877ad208b01dfbddfe7e137743fcddac19927b1f2f23d4d6ba5a"
FINALISTS = {"s27-flat-s42", "s28-flat-loop-s42", "s30-flat-ar-loop-s42", "s37-sparse-s42"}


def require(test, message):
    if not test:
        raise ValueError(message)


def check_calendar(minutes):
    end = datetime(2026, 12, 29, tzinfo=timezone.utc) + timedelta(weeks=4)
    require(datetime.now(timezone.utc) + timedelta(minutes=minutes) <= end, "campaign closed")


def identity(model):
    require(model == "research", "iterative research only")
    root = Path(__file__).parent
    return digest(
        dict(
            version=VERSION,
            base=config.identity("controls"),
            files={p.name: sha(p) for p in root.glob("*.py")},
            registry=sha(root.parent / "campaign/matrix.py"),
            binding=sha(root.parent / "confirmation_training/binding.py"),
        )
    )


@dataclass(frozen=True)
class Recipe(config.Recipe):
    arm: str = "A0"
    repair: str | None = None
    cycle: int = 1

    def __post_init__(self):
        super().__post_init__()
        require(
            self.arm in ARMS and (self.repair is None or self.repair in REPAIRS), "unregistered arm"
        )
        require(type(self.cycle) is int and 1 <= self.cycle <= 3, "development cycle limit")
        require(self.steps in (120, 512, 2048), "use qualification, screen or extension")
        preset(self.arm, repair=self.repair)
        expected = design(self.arm, self.steps, self.repair, self.cycle)
        require(digest(asdict(self)) == digest(expected), "changed development recipe")

    def build(self):
        return Model(preset(self.arm, repair=self.repair)).float()


def design(arm, steps=512, repair=None, cycle=1):
    cfg = catalog("17-lexical")[S30]
    cfg.update({k: v for k, v in ARMS[arm].items() if k in ("rounds", "refinement", "tied")})
    base = experiment(S30, cfg, "a1r1-w5")["config"]
    name = f"{VERSION}-c{cycle}-{arm.lower()}" + (f"-{repair}" if repair else "")
    return dict(
        **{**asdict(config.Recipe(**base)), "id": name + "-s42", "steps": steps},
        arm=arm,
        repair=repair,
        cycle=cycle,
    )


def registry():
    arms = {}
    for name in ARMS:
        recipe = Recipe(**design(name))
        with torch.device("meta"):
            model = recipe.build()
        arms[name] = dict(
            recipe=asdict(recipe),
            parameters=sum(p.numel() for p in model.parameters()),
            config=asdict(model.cfg),
            conditional=name == "A5",
        )
    counts = [v["parameters"] for v in arms.values()]
    require(max(counts) <= 1.02 * min(counts), "parameter mismatch")
    return dict(
        version=VERSION,
        source=identity("research"),
        arms=arms,
        score_plan=SCORE_PLAN,
        positions=512 * 524288,
        extensions_per_cycle=4,
        max_cycles=3,
        teacher=TEACHER_DIGEST,
    )


def scored(packet, operation, expected):
    """Require the reviewed outcome from the original worker, including all terminals."""
    require(
        is_hash(expected)
        and digest(packet) == expected
        and packet["operation"] == digest(operation)
        and packet["status"] == "development_review_only"
        and packet["consistent"] is True
        and packet["split"] == "development"
        and all(is_hash(packet[k]) for k in ("receipt", "bridge_sha256", "worker_index_sha256"))
        and packet["evidence_sha256"]
        == digest(
            {k: v for k, v in packet.items() if k not in ("status", "outcome", "evidence_sha256")}
        )
        and "outcome" in packet
        and packet["shortlist"] == operation["shortlist"]
        and set(packet["terminal"]) == FINALISTS
        and not operation["exceptions"]
        and len(operation["inputs"]) == 8
        and operation["spec"]["finalist_plan"] == SCORE_PLAN
        and all(
            x["consistent"] is True
            and x["max_abs_nll"] <= 1e-6
            and all(n == 0 for row in x["count_delta"].values() for n in row.values())
            for x in packet["terminal"].values()
        ),
        "unresolved finalist scoring",
    )


def endpoint(folder, recipe):
    """Read an eligible automatic development endpoint with its training identity."""
    n = recipe.steps
    record = read(folder / f"step-{n:06d}.json")
    result = read(folder / f"dev-{n}.json")
    require(
        record["step"] == n
        and record["tokens"] == n * 524288
        and record["source"] == identity("research")
        and record["seed"] == 42
        and record["recipe"] == recipe.fixed()
        and record["inventory"] == config.INVENTORY
        and record["config"] == asdict(preset(recipe.arm, repair=recipe.repair))
        and record["sha256"] == sha(folder / f"step-{n:06d}.pt")
        and record["hours"] == result["hours"]
        and result["span"] == 16384
        and result["decoder"] == "ar"
        and result["retrieve"] is True
        and result["world"] == 8
        and not record.get("blocked"),
        "ineligible endpoint",
    )
    return result


def improves(candidate, control):
    """Prospective A5 gate at equal positions. Require both metrics to improve."""
    development._paired(candidate, control)
    require(cases(candidate) == cases(control), "different development queries")

    def metrics(row):
        loss = row["causal"]
        net = sum(row["domains"][d]["net"] for d in DOMAINS[:2])
        require(
            math.isfinite(loss) and loss > 0 and type(net) is int and -40 <= net <= 40,
            "invalid score",
        )
        return loss, net

    a, b = metrics(candidate), metrics(control)
    return a[0] < b[0] and a[1] > b[1]


def cycle_plan(layouts, extensions):
    """Review a complete cycle history. Layout digests bind additional development probes."""
    require(
        1 <= len(layouts) <= 3
        and len(set(layouts)) == len(layouts)
        and all(map(is_hash, layouts))
        and len(extensions) == len(layouts),
        "missing or reused layout",
    )
    for cycle, arms in enumerate(extensions, 1):
        require(len(arms) <= 4 and len(set(map(tuple, arms))) == len(arms), "extension limit")
        for arm, repair in arms:
            Recipe(**design(arm, 2048, repair, cycle))
    return digest(dict(version=VERSION, layouts=layouts, extensions=extensions))


if __name__ == "__main__":
    print(json.dumps(registry(), indent=2, sort_keys=True))
