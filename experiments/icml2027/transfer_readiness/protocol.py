"""Derived schedule and model checks for public preregistrations and aggregate reviews."""

import math

from campaign import matrix
from confirmation import contract, stages
from confirmation_schedule import plan
from confirmation_training import gates, registration
from data import check
from evaluation import decision
from evaluation.long_context import digest, is_hash
from staged_training import contract as staged
from training import config

from . import capacity, cost

RUNTIME = "e8eecec02fe951e0bd278d72d2b1f88bd12eb9580e2dd58b051e0d07287a622d"
ORDER = "6e3b12498b23b83846a88f6db3c15990c5ae6a1afe0e7b002ef57d69e1c2bd96"
ROLES = contract.ROLES
SEEDS = (42, 43, 44)
STATIC_BLOCKERS = (
    "confirmation_training and phase_d_parent accept six 200M runs only",
    "seed-45 history and matched-clock replay are not admitted",
    "confirmation_ops recognizes confirmation names and budget only",
    "transfer execution release, teacher lineage and registered clock pins require independent review",
    "eight-card transfer profiles, replay, stage clearance and current budget are unverified",
)


def curriculum():
    """Regenerate the full physical order and all exact stage boundaries without token data."""
    plan.guard()
    check(registration.sources() == RUNTIME, "changed training implementation")
    schedule_id = staged.schedule_guard()
    item = plan.receipt(capacity.SCHEDULE)
    order = plan.order_hash(
        config.INVENTORY, (capacity.SCHEDULE.bundle(start) for start, *_ in plan.PARTS)
    )
    check(
        order == item["order"] == ORDER
        and item["inventory"] == config.INVENTORY
        and config.STEPS == plan.STEPS == decision.STEPS
        and len(plan.PARTS) == 111
        and decision.SEEDS == {"confirmation": SEEDS, "transfer": (45,)}
        and item["rows"] == 329776
        and item["positions"] == 10**10
        and item["generators"]
        == dict(
            zip(plan.FAMILIES, (1086324736, 1087373312, 1088421888, 1089470464), strict=True)
        ),
        "unrecognized input order or training seeds",
    )
    _, recipe = capacity.recipes("21-local")
    for i, n in enumerate(cost.POSITIONS, 1):
        ratio = (n - 64 * 524288) / (10**10 - 64 * 524288)
        wanted = 0.0002 * (i / 64 if i <= 64 else 0.55 + 0.45 * math.cos(math.pi * ratio))
        check(math.isclose(recipe.lr(i, n), wanted, rel_tol=1e-14), "learning rate horizon")
    rows = []
    for cap in stages.CAPS:
        s = gates.Stage(cap)
        position = cost.POSITIONS[s.last - 1]
        check(
            s.first < s.replay < s.profile < s.last
            and plan.STEPS[s.first - 1][1] == cap
            and position == decision.exposure(s.last)["positions"],
            "wrong training boundary",
        )
        rows.append(
            dict(
                width=cap,
                first=s.first,
                replay=s.replay,
                profile=s.profile,
                end=s.last,
                positions=position,
                check_131072=cap in (65536, 262144),
            )
        )
    return dict(
        execution_source=RUNTIME,
        schedule_id=schedule_id,
        **item,
        stages=rows,
        releases=111,
        expected_plain_rows=3 * item["rows"] // 4,
        expected_linked_rows=item["rows"] // 4,
        alignment_step=8834,
        alignment_width=15936,
        alignment_rows=16,
        alignment_packed=False,
        fresh=True,
        world=8,
        precision="bf16",
        peak_lr=0.0002,
    )


def _summary(arms, timeline, extra):
    checks = capacity.pair(arms)
    blockers = [*STATIC_BLOCKERS, *extra]
    if not checks["parameter_gate"]:
        blockers.append("parameter mismatch exceeds 2%")
    if timeline["target_alone_exceeds_phase"]:
        blockers.append(
            "two registered trainer targets exceed 1600 H100-hours even without overhead"
        )
    concerns = []
    if not timeline["forecast_within_phase"]:
        concerns.append("projected pair exceeds phase allocation")
    if not timeline["forecast_within_five_days"]:
        concerns.append("projected wall time exceeds five days even with concurrent nodes")
    if timeline["projected_524k_band_possible_within_target_ceiling"] is False:
        concerns.append("no projected common 524K band within the target ceiling")
    if timeline["projected_match"] and not timeline["projected_match"]["matched"]:
        concerns.append("registered target misses comparable projected 524K exposure")
    return dict(
        dry_only=True,
        ready_to_train=False,
        blockers=blockers,
        scenario_warnings=concerns,
        curriculum=curriculum(),
        arms=arms,
        pair=checks,
        cost=timeline,
    )


def catalog():
    """Before selection, quantify feasibility over the catalog without ranking any variant."""
    cases = [capacity.arm(label) for label in matrix.catalog(capacity.ANCHOR)]
    many = [a for a in cases if a["model"]["rounds"] > 1]
    one = [a for a in cases if a["model"]["rounds"] == 1]
    gaps = [capacity.pair(dict(candidate=a, control=b)) for a in many for b in one]
    counts = [a["model"]["parameters"] for a in cases]
    return dict(
        dry_only=True,
        ready_to_train=False,
        blockers=[*STATIC_BLOCKERS, "no independently registered pair supplied"],
        curriculum=curriculum(),
        cost=cost.project(),
        models=cases,
        parameter_range=[min(counts), max(counts)],
        looped=len(many),
        single=len(one),
        possible_combinations=len(gaps),
        pairs_passing_size=sum(g["parameter_gate"] for g in gaps),
        maximum_pair_gap=max(g["relative_parameter_gap"] for g in gaps),
        impossible_native_batch8_on_80_gib=[
            a["label"] for a in cases if a["prefill_kv_floor"]["batch8_exceeds_80_gib"]
        ],
    )


def _registered(reg):
    check(type(reg) is registration.Registration, "independent six-run registration required")
    # This reconstructs the already committed roster in memory. It never edits or issues a lock.
    reg.verify()
    old = reg.packet["intent"]
    check(
        old["stage"] == "confirmation"
        and reg.lock["execution"]["runtime"] == RUNTIME
        and len(reg.lock["owners"]) == 6
        and all(registration.order(s) != ORDER for s in SEEDS),
        "invalid confirmation source or order",
    )
    arms = {}
    for role in ROLES:
        selected = reg.lock["qualification"][role]
        arm = capacity.arm(selected["label"])
        check(
            old[role] == arm["confirmation_variant"]
            and arm["model"]["source"] == old["models"][role]["source"]
            and selected["teacher"] == arm["teacher"] == reg.lock["models"][role]["teacher"],
            "changed confirmation variant or teacher",
        )
        arms[role] = arm
    return arms


def before(reg, *, speeds=None, reserve=0.2):
    """Review the chosen pair before any confirmation outcomes exist."""
    arms = _registered(reg)
    report = _summary(
        arms,
        cost.project(speeds=speeds, reserve=reserve),
        ["confirmation outcomes, decision and transfer intent outstanding"],
    )
    report["confirmation_registration"] = reg.registered
    return report


def _intent(reg, arms, handoff, future, approved_sha256, transfer_sha256):
    old = reg.packet["intent"]
    check(
        not set(contract.PRIVATE_PINS).intersection(future)
        and "execution" not in future
        and future["stage"] == "transfer"
        and contract.verify_intent(future, registered=transfer_sha256) == (45,),
        "only a public, pre-execution transfer intent is supported",
    )
    variants = {k: arms[k]["transfer_variant"] for k in ROLES}
    check(
        set(handoff)
        == {
            "protocol",
            "selection",
            "approved_for_transfer",
            "stage",
            "transfer",
            "review_sha256",
        }
        and approved_sha256 == digest(handoff) == future["previous"]
        and handoff["stage"] == "confirmation"
        and handoff["approved_for_transfer"] is True
        and handoff["transfer"] == variants
        and handoff["selection"] == old["selection"] == future["selection"]
        and old["shortlist"] == future["shortlist"],
        "unrelated decision or post-hoc variant mapping",
    )
    check(
        future["models"] == {k: arms[k]["model"] for k in ROLES}
        and all(future[k] == variants[k] for k in ROLES)
        and future["runs"]["45"] == dict(order=ORDER, **{k: arms[k]["run_id"] for k in ROLES}),
        "wrong scaled model, run identity or physical order",
    )
    actual = plan.receipt(capacity.SCHEDULE)
    for role in ROLES:
        _, recipe = capacity.recipes(arms[role]["label"])
        plan.bind(capacity.SCHEDULE, recipe, future, role, actual)
    return actual


def after(
    reg, review, handoff, future, *, approved_sha256, transfer_sha256, speeds=None, reserve=0.2
):
    """Check an external transfer decision, public intent and committed confirmation aggregate."""
    from . import evidence

    arms = _registered(reg)
    _intent(reg, arms, handoff, future, approved_sha256, transfer_sha256)
    evidence.verify(reg, review, handoff)
    timeline = cost.project(
        speeds=speeds,
        reserve=reserve,
        target=future["trainer_hours"],
        bands=future["bands"],
        tolerance=future["hour_tolerance"],
    )
    extra = []
    if future["serving"]["efficient"] != future["control"]:
        extra.append(
            "separate efficient control needs independently matched exposure and funding"
        )
    elif arms["control"]["prefill_kv_floor"]["batch8_exceeds_80_gib"]:
        extra.append("native single-H100 batch-eight control K/V alone exceeds 80 GiB")
    if future["trainer_hours"] != 1.0:
        extra.append("campaign default hour pins omit the registered crossing")
    report = _summary(arms, timeline, extra)
    report.update(
        confirmation_registration=reg.registered,
        confirmation_review=handoff["review_sha256"],
        transfer_registration=transfer_sha256,
        external_decision=approved_sha256,
        confirmation_position_flags_passed=review["observations"]["primary_passed"]["positions"],
        transfer_uncertainty="one training seed, documents only",
    )
    return report
