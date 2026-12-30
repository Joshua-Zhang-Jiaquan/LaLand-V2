"""Reconcile six independently witnessed endpoints without reading a held-out panel."""

from dataclasses import dataclass, field
import math

from confirmation import contract, stages
from confirmation_training import gates, receipts, registration
from data import check
from evaluation import decision
from long_training import contract as c

from .history import terminal

VERSION = "paired-closure-v1"
SEEDS = decision.SEEDS["confirmation"]
END = stages.EXPECTED_ENDS[-1]


@dataclass(frozen=True)
class Closure:
    # Only the report is exportable. Frozen history review needs native development rows.
    report: dict
    histories: dict = field(repr=False)


def _artifact(vault, pin):
    check(c.is_hash(pin), "invalid artifact pin")
    path = vault / (pin + ".json")
    check(path.is_file() and path.resolve() == path, "missing or redirected artifact")
    return c.checked_plan(path, pin)


def _work(paths, run, step):
    from confirmation_ops.work_totals import reviewed

    return reviewed(paths, run, step)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _point(intent, seed, role, step, hours, checkpoint, work, flops):
    model = intent["models"][role]
    pair = intent["runs"][str(seed)]
    check(c.is_hash(checkpoint) and _positive(hours), "invalid training point")
    return dict(
        seed=seed,
        run_id=pair[role],
        order=pair["order"],
        variant=intent[role],
        inventory=intent["inventory"],
        world=8,
        precision="bf16",
        step=step,
        positions=decision.exposure(step)["positions"],
        checkpoint=checkpoint,
        hours=hours,
        executed_flops=flops,
        cost_trace=work["cost_trace"],
        **{k: model[k] for k in ("source", "parameters", "decoder", "rounds")},
    )


def _training(intent, seed, role, checkpoint, hours, crossing, work):
    step = crossing["step"]
    check(
        type(step) is int
        and 1 <= step <= END
        and crossing["id"] == intent["runs"][str(seed)][role]
        and c.is_hash(work["cost_trace"])
        and type(work["proof"]) is dict
        and all(type(work[k]) is int and work[k] > 0 for k in ("crossing", "final")),
        "invalid clock or matrix work",
    )
    final = _point(intent, seed, role, END, hours, checkpoint, work, work["final"])
    cost = _point(
        intent, seed, role, step, crossing["hours"], crossing["sha256"], work, work["crossing"]
    )
    check(
        (step == END and cost == final)
        or (
            step < END
            and cost["checkpoint"] != checkpoint
            and cost["hours"] < hours
            and work["crossing"] < work["final"]
        ),
        "inconsistent cumulative training work",
    )
    return final, cost


def _witness(reg, seed, witness):
    check(
        set(witness) == {"lock", "seed", "arms"}
        and witness["lock"] == reg.approved
        and type(witness["seed"]) is int
        and witness["seed"] == seed
        and set(witness["arms"]) == set(contract.ROLES),
        "wrong pair witness",
    )
    for arm in witness["arms"].values():
        check(
            set(arm) == {"step", "sha256", "crossing_sha256", "release"}
            and arm["step"] == END
            and c.is_hash(arm["sha256"])
            and c.is_hash(arm["crossing_sha256"])
            and arm["release"]
            == dict.fromkeys(("parent16", "parent65", "staged"), reg.lock["release_sha256"]),
            "terminal crossing witness required",
        )


def _matched(comparisons, intent, histories):
    qualification = contract.histories(comparisons, intent, histories)
    check(
        tuple(row["seed"] for row in qualification) == SEEDS
        and all(
            r[role]["complete"] is r[role]["passed"] is True
            for r in qualification
            for role in contract.ROLES
        ),
        "incomplete or failed qualification",
    )
    matched = {}
    for basis in decision.BASES:
        pairs = comparisons[basis]
        check(
            tuple(p["seed"] for p in pairs) == SEEDS
            and len({p[r]["training"]["checkpoint"] for p in pairs for r in contract.ROLES}) == 6,
            "missing pair or reused checkpoint",
        )
        matched[basis] = [
            dict(
                seed=p["seed"],
                **decision.training_match(
                    p["candidate"]["training"],
                    p["control"]["training"],
                    basis,
                    intent["bands"],
                    intent["hour_tolerance"],
                ),
            )
            for p in pairs
        ]
    return dict(
        qualification_sha256=c.digest(qualification),
        matches=matched,
        all_matched={k: all(v["matched"] for v in group) for k, group in matched.items()},
        target_by_seed={str(r["seed"]): r["cost"] for r in qualification},
        within_cost_target=all(r["cost"]["within_target"] for r in qualification),
        matched_524k_exposure=all(r["cost"]["both_exposed_524k"] for r in qualification),
    )


def replay(vault, results, review, *, expected):
    """Validate a separately pinned closure manifest and retain histories only for local use."""
    check(
        c.is_hash(expected)
        and c.digest(review) == expected
        and set(review)
        == {"version", "registered", "registration", "approved", "runs", "crossings"}
        and review["version"] == VERSION
        and c.is_hash(review["registered"])
        and set(review["crossings"]) == {str(s) for s in SEEDS},
        "invalid closure review",
    )
    reg = registration.Registration(
        _artifact(vault, review["registration"]),
        _artifact(vault, review["approved"]),
        review["registered"],
        review["registration"],
        review["approved"],
    ).verify()
    intent = reg.packet["intent"]
    check(
        set(review["runs"]) == set(reg.lock["owners"])
        and all(
            set(r) == {"permit", "boundary"} and all(map(c.is_hash, r.values()))
            for r in review["runs"].values()
        ),
        "unmatched terminal approvals",
    )
    histories, totals = {}, {}
    comparisons = {key: [] for key in decision.BASES}
    for seed in SEEDS:
        key = str(seed)
        witness = review["crossings"][key]
        _witness(reg, seed, witness)
        crossing = receipts.crossing(reg, results, witness, c.digest(witness))
        points = {r["id"]: r for r in crossing["checkpoints"]}
        histories[key] = dict(crossing=crossing)
        for pairs in comparisons.values():
            pairs.append(dict(seed=seed))
        for role in contract.ROLES:
            name = intent["runs"][key][role]
            run = reg.run(name)
            paths = gates.layout(results, run)
            pins = review["runs"][name]
            permit = _artifact(vault, pins["permit"])
            arm = witness["arms"][role]
            point = points[name]
            check(point["sha256"] == arm["crossing_sha256"], "wrong crossing checkpoint")
            packet, hours, billed = terminal(paths, run, permit, pins, arm["sha256"])
            work = _work(paths, run, point["step"])
            final, cost = _training(intent, seed, role, arm["sha256"], hours, point, work)
            comparisons["positions"][-1][role] = dict(training=final)
            comparisons["gpu_hours"][-1][role] = dict(training=cost)
            histories[key][role] = dict(packet, cost_trace=work["cost_trace"])
            totals[name] = dict(
                history_sha256=c.digest(packet),
                work_proof_sha256=c.digest(work["proof"]),
                trainer_exit_hours=billed,
            )
    report = dict(
        version=VERSION,
        review_sha256=expected,
        registered=reg.registered,
        approved=reg.approved,
        training_only=True,
        review_required=True,
        histories_sha256=c.digest(histories),
        runs=totals,
        comparisons=comparisons,
        **_matched(comparisons, intent, histories),
    )
    return Closure(report, histories)
