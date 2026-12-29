"""Immutable run identity, optimizer horizon and audited Nex release commitments."""

import hashlib
import inspect
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import data
import model
from data import TOTAL, bundle_path, bundles, check, schedule, sha

STEPS = tuple(schedule())
ENDS = tuple(i for i, x in enumerate(STEPS, 1) if i == len(STEPS) or x[0] != STEPS[i][0])
INVENTORY = "bf70033b4fef221b14537149dc092c686fe650ccf1ccb6ab592c8001d003486e"
LONG_DEV = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
LINKS = "ce5f40bada0c30243343b51031c2bed2377f432defb86e87526a76c39f6fb75d"


def releases(root):
    verified = {
        bundle_path(root, i).name: sha(bundle_path(root, i) / "release.json") for i, *_ in bundles()
    }
    check(
        hashlib.sha256("".join(verified.values()).encode()).hexdigest() == INVENTORY,
        "unexpected Nex inventory",
    )
    check(sha(root / "long-dev/release.json") == LONG_DEV, "unexpected long development release")
    return verified


def identity(model="legacy_b"):
    """Bind training to its source, not to a moving checkout or test tree."""
    import evaluate
    from model import LaLaLanD

    here = Path(__file__).parent
    files = {f"training/{p.name}": p for p in here.glob("*.py")}
    for mod in (data, LaLaLanD, evaluate):
        p = Path(inspect.getfile(mod))
        files[f"hl-block200/{p.name}"] = p
    if model == "research":
        import architecture
        import evaluation.development

        for group in (architecture, evaluation.development):
            src = Path(inspect.getfile(group)).parent
            for p in sorted(src.rglob("*.py")):
                if "tests" not in p.relative_to(src).parts:
                    files[f"{src.name}/{p.relative_to(src)}"] = p
    return hashlib.sha256(
        "".join(k + sha(p) for k, p in sorted(files.items())).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Recipe:
    id: str
    steps: int
    seed: int = 42
    model: str = "legacy_b"
    architecture: dict = field(default_factory=dict)
    answer_norm: bool = True
    router_norm: bool = True
    answer_weight: float = 0.01
    router_weight: float = 0.05
    state_weight: float = 0.01
    policy: list | None = field(default_factory=lambda: [12, 1536, 64])
    pin_steps: list = field(default_factory=list)
    pin_hours: list = field(default_factory=list)
    teacher_sha256: str | None = None

    def __post_init__(self):
        check(
            isinstance(self.id, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", self.id),
            "invalid run id",
        )
        check(type(self.seed) is int and 0 <= self.seed < 2**31, "invalid seed")
        check(type(self.steps) is int and 1 <= self.steps <= len(STEPS), "invalid stop step")
        check(self.model in ("legacy_b", "research"), "unknown model")
        check(
            isinstance(self.architecture, dict)
            and (self.model == "research" or not self.architecture),
            "model config",
        )
        check(
            type(self.answer_norm) is bool and type(self.router_norm) is bool, "normalization flags"
        )
        for w in (self.answer_weight, self.router_weight, self.state_weight):
            check(type(w) in (float, int) and 0 <= w < 1, "invalid loss coefficient")
        if self.policy is not None:
            check(
                len(self.policy) == 3
                and all(type(v) is int and v >= 0 for v in self.policy)
                and self.policy[1] > 0,
                "invalid packed policy",
            )
        check(
            all(type(i) is int and 1 <= i <= len(STEPS) for i in self.pin_steps), "invalid pin step"
        )
        check(
            all(type(h) in (float, int) and math.isfinite(h) and h > 0 for h in self.pin_hours),
            "invalid cost milestone",
        )
        if self.architecture.get("refinement") == "diffusion":
            check(
                self.teacher_sha256 and re.fullmatch("[0-9a-f]{64}", self.teacher_sha256),
                "missing pinned teacher",
            )
        else:
            check(self.teacher_sha256 is None, "unexpected teacher")

    def fixed(self):
        stable = asdict(self)
        # Extend from screen to finalist without changing the LR horizon.
        stable.pop("steps")
        return stable

    def lr(self, step, tokens):
        peak = 0.0002 if self.architecture.get("size") == "1b" else 0.0003
        if step <= 64:
            return peak * step / 64
        t = (tokens - 64 * 524288) / (TOTAL - 64 * 524288)
        return peak * (0.55 + 0.45 * math.cos(math.pi * t))

    def build(self):
        if self.model == "legacy_b":
            return model.LaLaLanD(model.pilot(True)).float()
        import architecture

        return architecture.build_model(
            architecture.preset(**{"size": "200m", **self.architecture})
        ).float()
