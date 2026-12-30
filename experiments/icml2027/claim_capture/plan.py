"""Verify the complete private measurement roster before any case-level reads."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from claim_audit import protocol
from confirmation import contract
from confirmation_training import binding
from data import check
from evaluation import decision, long_context as memory
from evaluation.long_context import digest, is_hash

VERSION = "blind-capture-v1"
FILES = {"__init__.py", "plan.py", "archive.py", "serving.py", "distance.py", "custody.py"}


def source_id():
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    check(files.keys() == FILES, "unreviewed capture source")
    return digest(
        dict(
            capture=files,
            audit=protocol.analysis_id(),
            binding=sha256(Path(binding.__file__).read_bytes()).hexdigest(),
        )
    )


def assignments(roster, seeds, lock):
    """A checkpoint can represent both exposure bases for one model of one seed."""
    protocol.keys(roster, (*decision.BASES, "efficient"))
    names = tuple(str(s) for s in seeds)
    roles = {}
    for basis in decision.BASES:
        protocol.keys(roster[basis], names)
        for seed, group in roster[basis].items():
            protocol.keys(group, contract.ROLES)
            for role, cp in group.items():
                check(
                    is_hash(cp) and roles.setdefault(cp, (seed, role)) == (seed, role),
                    "checkpoint reused across arms or seeds",
                )
    side = lock["serving"]
    extra = side["efficient"] != lock["control"]
    protocol.keys(roster["efficient"], names if extra else ())
    service = {}
    for seed in names:
        pair = roster[side["basis"]][seed]
        control = roster["efficient"][seed] if extra else pair["control"]
        if extra:
            check(is_hash(control) and control not in roles, "independent control required")
        for cp in (pair["candidate"], control):
            check(cp not in service, "repeated serving checkpoint")
            service[cp] = seed
    return roles, service


def prepare(
    intent,
    *,
    published,
    registered,
    lock,
    expected,
    handoff,
    seal,
    sealed,
    inventory,
    prompt_digests,
    roster,
):
    """Inputs contain identities only. The returned *private* plan requires an external pin.

    The custodian supplies the sealed schedule, source commitments and prompt digests.
    The authorized training review supplies the eligible checkpoint roster. The final
    paired review separately verifies its run lineage, history and cost crossings.
    """
    upstream = {k: v for k, v in lock.items() if k not in contract.PRIVATE_PINS}
    seeds = protocol.verify_intent(
        intent, published=published, upstream=upstream, registered=registered, handoff=handoff
    )
    check(
        contract.verify_lock(lock, registered=registered, expected=expected) == seeds,
        "different release",
    )
    protocol.keys(seal, ("published", "lock", "sealed_at", "custodian", "targets_sha256"))
    check(
        digest(seal) == sealed
        and seal["published"] == published
        and seal["lock"] == expected
        and is_hash(seal["custodian"])
        and is_hash(seal["targets_sha256"])
        and seal["custodian"] != intent["operator"]
        and protocol.utc(intent["declared_at"]) < protocol.utc(seal["sealed_at"]),
        "invalid pre-measurement seal",
    )
    roles, service = assignments(roster, seeds, lock)
    manifest, locations, _ = contract.memory_design(inventory, lock)
    protocol.keys(prompt_digests, locations)
    rows = {}
    for spec in manifest["rows"]:
        s = spec["source"]
        gap, latest_gap = locations[s]
        pin = prompt_digests[s]
        check(is_hash(pin), "invalid prompt identity")
        rows[s] = dict(**spec, prompt=pin, gap=gap, latest_gap=latest_gap)
    check(contract.prompt_id(rows.values()) == lock["prompts"], "unpaired memory prompts")
    far = [s for s, row in rows.items() if row["gap"] > memory.FAR]
    check(
        len(far) == 200 and all(rows[s]["span"] == 524288 and rows[s]["depth"] >= 5 for s in far),
        "wrong distant cohort",
    )
    grids = {}
    for cp, seed in service.items():
        grid = {protocol.workload(spec): deepcopy(spec) for spec in intent["workloads"][seed]}
        check(len(grid) == len(protocol.GRID), "duplicate serving workload")
        grids[cp] = grid
    return dict(
        version=VERSION,
        source=source_id(),
        published=published,
        registered=registered,
        lock=expected,
        sealed=sealed,
        sealed_at=seal["sealed_at"],
        stage=lock["stage"],
        operator=intent["operator"],
        hardware=intent["hardware"],
        custodian=seal["custodian"],
        targets_sha256=seal["targets_sha256"],
        fixture=intent["fixture"],
        roster=deepcopy(roster),
        memory=rows,
        far=sorted(far),
        routes={cp: lock["models"][role]["region_metric"] for cp, (_, role) in roles.items()},
        grids=grids,
    )


def check_plan(plan, pinned):
    check(
        digest(plan) == pinned and plan["version"] == VERSION and plan["source"] == source_id(),
        "unexpected capture plan",
    )
    return deepcopy(plan)
