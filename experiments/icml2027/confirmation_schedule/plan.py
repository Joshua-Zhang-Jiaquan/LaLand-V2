"""A training-only permutation of immutable parent batches and their row slots."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
from struct import pack

from data import TOTAL, bundles, bundle_path, check, schedule, sha
from training.config import INVENTORY, STARTS, ENDS

VERSION = "paired-row-order-v1"
# All keys fit in 31 bits, including on generators that use only the low 32 bits.
FAMILIES = ("initialization", "permutation", "corruption", "latent")
PHASES = {"confirmation": (42, 43, 44), "transfer": (45,)}
STRIDE = 1 << 20
BASE = 1 << 30
STEPS = tuple(schedule())
PARTS = tuple(bundles())
BUNDLES = {start: (width, batch, count) for start, width, batch, count in PARTS}


def guard():
    check(
        tuple(ENDS) == (8834, 10882, 11394, 11650, 11778)
        and tuple(STARTS) == (1, 8835, 10883, 11395, 11651)
        and len(PARTS) == 111
        and len(BUNDLES) == 111
        and STEPS[8833] == (0, 15936, 16)
        and sum(width * rows for _, width, rows in STEPS) == TOTAL == 10**10
        and sum(rows for _, _, rows in STEPS) == 329776,
        "changed 10B training schedule",
    )
    cursor = 1
    for start, width, batch, count in PARTS:
        check(
            cursor == start
            and all(STEPS[s - 1][1:] == (width, batch) for s in range(start, start + count))
            and batch in (16, 32)
            and width % 32 == 0,
            "noncontiguous source",
        )
        cursor += count
    check(
        cursor == 11779 and cursor * 64 < STRIDE and BASE + 16 * STRIDE < 2**31,
        "namespace exhausted",
    )


@dataclass(frozen=True)
class Schedule:
    phase: str
    label: int

    def __post_init__(self):
        check(
            self.phase in PHASES and type(self.label) is int and self.label in PHASES[self.phase],
            "confirmation 42–44 or transfer 45 required",
        )

    def accepts(self, recipe):
        prefix, size = ("c", "200m") if self.phase == "confirmation" else ("t", "1b")
        return (
            recipe.model in ("research", "controls")
            and recipe.seed == self.label
            and recipe.id.startswith(prefix)
            and recipe.id.endswith(f"-s{self.label}")
            and recipe.architecture.get("size", "200m") == size
        )

    def root(self, family):
        check(family in FAMILIES, "unknown stochastic family")
        return BASE + (4 * (self.label - 42) + FAMILIES.index(family)) * STRIDE

    def row_key(self, family, step, j):
        check(
            family in ("corruption", "latent")
            and type(step) is int
            and type(j) is int
            and 1 <= step <= len(STEPS)
            and 0 <= j < STEPS[step - 1][2],
            "invalid training address",
        )
        return self.root(family) + 64 * step + j

    def bundle(self, start):
        check(type(start) is int and start in BUNDLES, "unknown training release")
        width, batch, count = BUNDLES[start]
        # One isolated MT19937 instance per release. The full realized permutation
        # is registered so a runtime changing shuffle order cannot pass replay.
        generator = Random(self.root("permutation") + start)
        steps = list(range(count))
        generator.shuffle(steps)
        order = []
        for original in steps:
            slots = list(range(batch))
            generator.shuffle(slots)
            order.extend(original * batch + j for j in slots)
        return Permutation(start, width, batch, count, tuple(order))


@dataclass(frozen=True)
class Permutation:
    start: int
    width: int
    batch: int
    count: int
    indices: tuple

    def __post_init__(self):
        check(
            BUNDLES.get(self.start) == (self.width, self.batch, self.count)
            and len(self.indices) == self.count * self.batch,
            "bad batch shape",
        )
        owners = set()
        for i in range(0, len(self.indices), self.batch):
            group = self.indices[i : i + self.batch]
            source = group[0] // self.batch
            check(
                0 <= source < self.count
                and source not in owners
                and sorted(group) == list(range(source * self.batch, (source + 1) * self.batch)),
                "mixed or repeated physical batch",
            )
            owners.add(source)

    @property
    def name(self):
        return bundle_path(Path("."), self.start).name

    def bytes(self):
        return pack("<4I", self.start, self.width, self.batch, self.count) + pack(
            f"<{len(self.indices)}I", *self.indices
        )


def order_hash(inventory, parts):
    """A hash of actual input order only. No phase or seed strings are mixed in."""
    h = sha256(b"paired-physical-inputs-v1\0" + bytes.fromhex(inventory))
    count = 0
    for expected, part in zip(PARTS, parts, strict=True):
        check(expected == (part.start, part.width, part.batch, part.count), "release ordering")
        h.update(part.bytes())
        count += len(part.indices)
    check(count == 329776, "missing physical rows")
    return h.hexdigest()


def source():
    root = Path(__file__).resolve().parent
    h = sha256()
    for name in ("__init__.py", "plan.py", "runtime.py", "latent.py"):
        h.update(name.encode() + bytes.fromhex(sha(root / name)))
    return h.hexdigest()


@lru_cache(maxsize=4)
def order_id(schedule):
    guard()
    return order_hash(INVENTORY, (schedule.bundle(start) for start, *_ in PARTS))


def receipt(schedule):
    """Embed this complete description in every new checkpoint and qualification plan."""
    from .latent import TRAINING_KEY

    return dict(
        protocol=VERSION,
        phase=schedule.phase,
        seed=schedule.label,
        order=order_id(schedule),
        inventory=INVENTORY,
        source=source(),
        generators={f: schedule.root(f) for f in FAMILIES},
        latent=dict(
            engine="Philox4x32-10",
            key_hex=f"{TRAINING_KEY:016x}",
            subsequence="latent + 64 * step + global_slot",
            offset="absolute_latent_element // 4",
        ),
        rows=329776,
        steps=11778,
        positions=TOTAL,
    )


def bind(schedule, recipe, intent, role, expected):
    """An additional check after independent intent review. No dispatch authority."""
    actual = receipt(schedule)
    check(
        role in ("candidate", "control")
        and schedule.accepts(recipe)
        and intent["stage"] == schedule.phase
        and intent["inventory"] == INVENTORY
        and intent["runs"][str(schedule.label)][role] == recipe.id
        and intent["runs"][str(schedule.label)]["order"] == actual["order"]
        and actual == expected,
        "wrong stochastic schedule or run",
    )
    return actual
