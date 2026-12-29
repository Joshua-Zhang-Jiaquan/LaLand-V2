"""Case-free six-run registration and immutable execution identity."""

from dataclasses import dataclass
from pathlib import Path
import sys

from data import check, sha
from confirmation import contract
from confirmation_schedule import plan
from long_training import contract as c
from phase_d_parent import roster
from staged_training import contract as ct
from training import config

from .binding import bind

VERSION = "paired-training-v1"
GROUPS = (
    "phase_d_parent",
    "long_dev131",
    "staged_training",
    "confirmation_schedule",
    "confirmation_training",
)
REVIEWER = "fad967e717ce1eab08ff56fe940738060454ca82784dc62fca9a244aeb8ee87d"
SCHEDULE = "f7bb39eac9a24f26628092ec23f85168a1fc242c8cee4613f85c4446e19d39f9"
STAGED = "62ce0332da9e14c03acb433039e2515406ba7db11781ee4a646ea55fc4bed210"
OBSERVER = "5df5efae0973660995cae11be9dfb9ca485d317294f713944c5a4094d560a705"


def files():
    root = Path(__file__).resolve().parents[1]
    for key, module in tuple(sys.modules.items()):
        name = key.split(".")[0]
        if name in GROUPS and "tests" not in key.split(".") and getattr(module, "__file__", None):
            check(Path(module.__file__).resolve().parent == root / name, "mixed runtime source")
    return {
        str(path.relative_to(root.parents[1])): sha(path)
        for name in GROUPS
        for path in sorted((root / name).glob("*.py"))
    }


def sources():
    """Check transitive worker and review dependencies, including on a Git-free worker."""
    stage = ct.sources()
    check(
        stage["staged_training"] == STAGED
        and stage["long_dev131"] == OBSERVER
        and roster.source() == REVIEWER
        and plan.source() == SCHEDULE,
        "unapproved confirmation dependencies",
    )
    return c.digest(dict(packages=files(), parents=roster.FROZEN, stages=stage))


def described(release):
    check(c.is_hash(release), "release SHA required")
    plan.guard()
    ct.schedule_guard()
    return dict(
        protocol=VERSION,
        runtime=sources(),
        release_sha256=release,
        schedules={
            str(seed): plan.receipt(plan.Schedule("confirmation", seed)) for seed in roster.SEEDS
        },
    )


def manifest(operations):
    roster.release_manifest(operations)
    expected = files()
    entries = {
        name: pin
        for pin, name in (line.split("  ", 1) for line in operations["manifest"].splitlines())
    }
    prefixes = tuple(f"experiments/icml2027/{name}/" for name in GROUPS)
    actual = {k: v for k, v in entries.items() if k.startswith(prefixes) and k.endswith(".py")}
    check(actual == expected, "incomplete or changed runtime release")


def order(seed):
    return plan.order_id(plan.Schedule("confirmation", seed))


def proposed(packet, *, registered, expected):
    """Replay every frozen selection and cost check with an actual physical permutation."""
    check(
        packet["protocol"] == VERSION and c.is_hash(expected) and c.digest(packet) == expected,
        "changed registration",
    )
    intent = packet["intent"]
    check(
        intent["stage"] == "confirmation" and not set(contract.PRIVATE_PINS).intersection(intent),
        "case-free confirmation only",
    )
    manifest(packet["operations"])
    execution = described(packet["operations"]["release_sha256"])
    check(
        c.digest(intent["execution"]) == c.digest(execution),
        "unexpected runtime or seed families",
    )
    propose = bind(roster.proposed, VERSION=VERSION, order_id=order)
    lock = propose(packet, registered=registered, expected=expected)
    for spec in lock["approved"]:
        owner = lock["owners"][spec["id"]]
        recipe = config.Recipe(**spec["config"])
        schedule = plan.Schedule("confirmation", owner["seed"])
        schedule_receipt = execution["schedules"][str(owner["seed"])]
        plan.bind(schedule, recipe, intent, owner["role"], schedule_receipt)
        model = lock["models"][owner["role"]]
        check(
            recipe.teacher_sha256 == model["teacher"] and recipe.id == spec["id"],
            "teacher or run mismatch",
        )
    return dict(**lock, execution=execution, trainer="confirmation_training")


@dataclass(frozen=True)
class Registration:
    packet: dict
    lock: dict
    registered: str
    expected: str
    approved: str

    def verify(self):
        check(
            c.is_hash(self.approved) and c.digest(self.lock) == self.approved, "unapproved roster"
        )
        rebuilt = proposed(self.packet, registered=self.registered, expected=self.expected)
        check(c.digest(rebuilt) == self.approved, "unreproducible roster")
        return self

    def run(self, run_id):
        spec = roster.spec_for(self.lock, run_id)
        recipe = config.Recipe(**spec["config"])
        owner = self.lock["owners"][run_id]
        schedule = plan.Schedule("confirmation", owner["seed"])
        record = plan.bind(
            schedule,
            recipe,
            self.packet["intent"],
            owner["role"],
            self.lock["execution"]["schedules"][str(schedule.label)],
        )
        pair = self.packet["intent"]["runs"][str(schedule.label)]
        binding = dict(
            protocol=VERSION,
            runtime=self.lock["execution"]["runtime"],
            registered=self.registered,
            registration=self.expected,
            approved=self.approved,
            release_sha256=self.lock["release_sha256"],
            run_id=run_id,
            pair=pair,
            role=owner["role"],
            variant=owner["variant"],
            schedule=record,
            teacher_sha256=recipe.teacher_sha256,
        )
        return Run(self, spec, recipe, schedule, binding)


@dataclass(frozen=True)
class Run:
    registration: Registration
    spec: dict
    recipe: config.Recipe
    schedule: plan.Schedule
    binding: dict

    @property
    def name(self):
        return self.recipe.id

    @property
    def release(self):
        return self.binding["release_sha256"]

    @property
    def model(self):
        return self.registration.lock["models"][self.binding["role"]]

    @property
    def releases(self):
        return self.registration.packet["releases"]

    def check_meta(self, meta):
        check(
            meta["confirmation"] == self.binding
            and meta["order"] == self.binding["schedule"]["order"]
            and meta["source"] == self.model["source"]
            and meta["release_sha256"] == self.release
            and meta["seed"] == self.schedule.label
            and meta["inventory"] == config.INVENTORY
            and meta["long_dev"] == config.LONG_DEV
            and meta["screen"] == self.releases["screen"]
            and meta["world"] == c.WORLD
            and c.digest(meta["recipe"]) == c.digest(self.recipe.fixed())
            and c.digest(meta["config"]) == self.model["config_sha256"]
            and meta["annotations"]
            == (config.LINKS if meta["config"]["supervision"] in ("both", "evidence") else None),
            "mismatched confirmation checkpoint",
        )
