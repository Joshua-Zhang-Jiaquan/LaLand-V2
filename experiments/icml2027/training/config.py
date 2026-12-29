"""Immutable run identity, optimizer horizon and audited Nex release commitments."""

import hashlib
import inspect
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import data
import model
from data import TOTAL, bundle_path, bundles, check, schedule, sha

STEPS = tuple(schedule())
ENDS = tuple(i for i, x in enumerate(STEPS, 1) if i == len(STEPS) or x[0] != STEPS[i][0])
STARTS = (1, *(s + 1 for s in ENDS[:-1]))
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


def archive_digest():
    """The scheduler verifies this whole-release file before starting ranks."""
    manifest = Path(__file__).resolve().parents[3] / "files.sha256"
    return sha(manifest) if manifest.is_file() else None


def identity(model="legacy_b"):
    """Bind training to its source, not to a moving checkout or test tree."""
    import evaluate
    from model import LaLaLanD

    here = Path(__file__).parent
    files = {f"training/{p.name}": p for p in here.glob("*.py") if p.name != "audit.py"}
    for mod in (data, LaLaLanD, evaluate):
        p = Path(inspect.getfile(mod))
        files[f"hl-block200/{p.name}"] = p
    if model in ("research", "controls"):
        import architecture
        import evaluation
        import evaluation.development
        import evaluation.linked
        import links

        files["hl-block200/links.py"] = Path(inspect.getfile(links))
        groups = [architecture]
        scorers = [evaluation, evaluation.development, evaluation.linked]
        if model == "controls":
            import controls
            import evaluation.controls

            scorers.append(evaluation.controls)
            groups.append(controls)
        for mod in scorers:
            p = Path(inspect.getfile(mod))
            files[f"evaluation/{p.name}"] = p
        for group in groups:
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
    policy: list | None | Literal["auto"] = "auto"
    stream: dict = field(default_factory=dict)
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
        check(self.model in ("legacy_b", "research", "controls"), "unknown model")
        check(
            isinstance(self.architecture, dict)
            and (self.model != "legacy_b" or not self.architecture),
            "model config",
        )
        check(
            type(self.answer_norm) is bool and type(self.router_norm) is bool, "normalization flags"
        )
        for w in (self.answer_weight, self.router_weight, self.state_weight):
            check(type(w) in (float, int) and 0 <= w < 1, "invalid loss coefficient")
        if self.policy == "auto":
            # The 200M retention setting exhausts an 80 GB H100 before CE at 1B.
            # Resolve once so checkpoint receipts bind a concrete policy.
            larger = self.architecture.get("size") == "1b"
            object.__setattr__(self, "policy", [1, 1024, 60] if larger else [12, 1536, 64])
        if self.policy is not None:
            check(
                isinstance(self.policy, (list, tuple))
                and len(self.policy) == 3
                and all(type(v) is int and v >= 0 for v in self.policy)
                and self.policy[1] > 0,
                "invalid packed policy",
            )
        widths = {str(n) for _, n, _ in STEPS}
        check(
            isinstance(self.stream, dict) and self.stream.keys() <= widths,
            "invalid streamed length",
        )
        for stage in self.stream.values():
            check(
                isinstance(stage, list)
                and len(stage) == 2
                and all(type(v) is int and v > 0 for v in stage)
                and stage[0] % 32 == 0,
                "invalid stream policy",
            )
        allowed = {
            "size",
            "memory",
            "copy_dim",
            "retrieval",
            "correction",
            "supervision",
            "refinement",
            "location",
            "rounds",
            "tied",
            "hierarchy",
            "decoder",
            "teacher_dim",
            "archive",
            "index_seed",
            "resident_pages",
            "latent_width",
            "adjusted",
        }
        copy_dim = self.architecture.get("copy_dim", 0)
        check(type(copy_dim) is int and copy_dim in (0, 64), "copy_dim must be integer 0 or 64")
        check(
            not copy_dim or self.architecture.get("retrieval", "exhaustive") != "none",
            "copy needs retrieved pages",
        )
        if self.model == "controls":
            family = self.architecture.get("family")
            check(family in ("dense", "window", "linear", "sparse", "hybrid"), "control family")
            check(
                self.architecture.get("decoder", "ar") == "ar"
                and self.architecture.get("supervision", "none") == "none"
                and self.architecture.get("refinement", "none") == "none",
                "single pass control",
            )
            allowed = {"size", "family", "decoder", "supervision", "refinement"}
            if family == "window":
                allowed.update({"window", "tile"})
            if family in ("sparse", "hybrid"):
                allowed.add("index_seed")
            if family == "hybrid":
                allowed.add("adjusted")
        check(
            self.architecture.keys() <= allowed
            and self.architecture.get("size", "200m") in ("200m", "1b"),
            "architecture outside protocol",
        )
        check(
            self.architecture.get("archive", "device") == "device", "host archive is inference only"
        )
        check(type(self.architecture.get("adjusted", True)) is bool, "adjusted must be boolean")
        check(
            all(type(i) is int and 1 <= i <= len(STEPS) for i in self.pin_steps), "invalid pin step"
        )
        check(
            all(type(h) in (float, int) and math.isfinite(h) and h > 0 for h in self.pin_hours),
            "invalid cost milestone",
        )
        if self.architecture.get("refinement") == "diffusion":
            check(
                self.state_weight > 0
                and self.teacher_sha256
                and re.fullmatch("[0-9a-f]{64}", self.teacher_sha256),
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
        if self.model == "controls":
            import controls as library
        else:
            import architecture as library

        return library.build_model(library.preset(**{"size": "200m", **self.architecture})).float()
