"""Read-only transfer segment and paired-endpoint verification against original worker files."""

from bisect import bisect_right
from types import SimpleNamespace

from confirmation import stages
from confirmation_schedule import plan
from confirmation_training import admission as base, gates, receipts
from confirmation_training.binding import bind
from data import check, read, sha
from evaluation import decision
from long_training import contract as c
from phase_d_parent import replay
from staged_training import contract as ct
from training import config
from transfer_readiness import capacity, cost

from .registration import VERSION, Run, Registration, SCHEDULE
from . import calibration


def order(seed):
    check(type(seed) is int and seed == SCHEDULE.label, "transfer seed only")
    return plan.order_id(SCHEDULE)


class History(gates.History):
    """Keep the original boundary builder with the paired physical transfer order."""

    packet = bind(gates.History.packet, order=order)


# Adapt only the phase, protocol and physical input family. Never replace a global
# dependency in an already-imported implementation.
_chain = bind(gates.chain_for, History=History)
_gate_api = SimpleNamespace(
    parent_plan=gates.parent_plan, prior_boundary=gates.prior_boundary, chain_for=_chain
)
_stage = bind(base.stage_plan, gates=_gate_api)
_validate_chain = bind(base.validate_grants, VERSION=VERSION)


def _validate(paths, run, state):
    """A reissued old-release grant cannot authorize an otherwise valid recovery."""
    last = _validate_chain(paths, run, state)
    for step, pin in state["grants"].items():
        home = paths.home(config.STEPS[int(step) - 1][0])
        grant = c.checked_plan(home / f"grant-{int(step):06d}.json", pin)
        check(
            grant["release_sha256"] == run.release
            and (grant["width"] != 65536 or grant["plan"]["policy"] == {"mode": "stream"}),
            "historical transfer release or stream policy changed",
        )
    return last


_prior = bind(base.prior, validate_grants=_validate)
_pack = bind(base.pack, VERSION=VERSION, stage_plan=_stage, prior=_prior)
_verify = bind(base.verify, pack=_pack)
_inspect = bind(receipts.inspect, admission=SimpleNamespace(prior=_prior, stage_plan=_stage))
_crossing = bind(replay.crossing, SEEDS=(45,))


def _identity(run, grant, pin):
    check(
        type(run) is Run
        and type(run.registration) is Registration
        and run.schedule == SCHEDULE
        and run == run.registration.verify()._bound(run.name)
        and c.is_hash(pin)
        and c.digest(grant) == pin
        and grant["protocol"] == VERSION
        and grant["run_sha256"] == c.digest(run.binding)
        and grant["approved"] == run.registration.approved
        and grant["release_sha256"] == run.release
        and grant["run_id"] == run.name
        and (grant["width"] != 65536 or grant["plan"]["policy"] == {"mode": "stream"}),
        "unverified transfer arm, grant or stream policy",
    )


def _path_bytes(out, run, width):
    """Bind real measured payloads and restart samples to the same 1B topology."""
    name = run.name[1:-4]
    arm = capacity.arm(name)
    _, logical, gradients, values = calibration._topology(arm)
    work = read(out / f"execution-{width}.json")
    record = read(out / f"replay-{width}.json")
    check(
        record["execution_sha256"] == sha(out / f"execution-{width}.json")
        and len(work["workers"]) == len(record["checks"]) == 8
        and work["width"] == width
        and all(x["logical_bytes"] == logical for x in work["workers"])
        and all(
            x["gradient_values"] == gradients
            and x["values"] == values
            and 0 <= x["tolerance_used"] <= 1.000001
            for x in record["checks"]
        ),
        "wrong executed topology or gradient sample",
    )


def verify(paths, run, grant, pin):
    """Validate one independently issued permit before a future worker can consume it."""
    paths.protect()
    _identity(run, grant, pin)
    chain = _verify(paths, run, grant, pin)
    completed = grant["start"] - 1
    for index, width in enumerate(stages.CAPS):
        if completed >= gates.Stage(width).profile:
            _path_bytes(paths.home(index), run, width)
    return chain


def inspect(paths, run, grant, pin):
    """Verify the status, measured profile, checkpoint and clearance after an interval."""
    paths.protect()
    _identity(run, grant, pin)
    result = _inspect(paths, run, grant, pin)
    if result["step"] >= gates.Stage(grant["width"]).profile:
        stage = gates.Stage(grant["width"])
        out = paths.home(stage.index)
        _path_bytes(out, run, stage.width)
        observed = read(out / f"profile-{stage.width}.json")
        role = run.binding["role"]
        speeds = run.registration.lock["resource_envelope"]["projected_pair"]["role"][role][
            "rates"
        ]
        baseline = speeds[stage.index + 1 if stage.index else 0]
        result.update(
            profile_sha256=sha(out / f"profile-{stage.width}.json"),
            measured_positions_per_second=observed["training_throughput"],
            assumed_positions_per_second=baseline,
            rate_ratio=observed["training_throughput"] / baseline,
        )
    return result


def _first_crossing(out, point, target):
    """The worker samples before development, while its ledger includes that evaluation."""
    from finalist_dev.records import _json

    with (out / "training.jsonl").open("rb") as f:
        for step, raw in enumerate(f, 1):
            row = _json(raw)
            if row["hours"] >= target:
                if step + 1 == point["step"] and row.get("dev") is not None:
                    row = _json(f.readline())
                break
        else:
            raise ValueError("trainer target was never reached")
    check(
        row["step"] == point["step"]
        and row["hours"] == point["hours"]
        and row["tokens"] == point["positions"],
        "late, skipped or inconsistent trainer crossing",
    )


def _terminal(paths, run, witness, point):
    check(
        set(witness)
        == {
            "step",
            "sha256",
            "crossing_sha256",
            "release",
            "grants",
            "profiles",
            "boundaries",
            "preflight_sha256",
        }
        and witness["step"] == 11778
        and point["id"] == run.name
        and point["stage"] == 4
        and witness["release"] == dict.fromkeys(("parent16", "parent65", "staged"), run.release)
        and set(witness["profiles"])
        == set(witness["boundaries"])
        == {str(w) for w in stages.CAPS},
        "incomplete terminal evidence or incorrect worker release",
    )
    state = ct.cursor(paths.out, 11778, witness["sha256"])
    run.check_meta(state)
    check(
        state["grants"] == witness["grants"]
        and state["long_execution"]["policy"] == {"mode": "stream"}
        and state["preflight_sha256"] == witness["preflight_sha256"]
        and state["preflight_sha256"] == sha(paths.preflight / "complete.json")
        and not state.get("pending")
        and not state.get("blocked"),
        "unconfirmed preflight, pending work or grant history",
    )
    last = _validate(paths, run, state)
    result = _inspect(paths, run, last, c.digest(last))
    check(
        result["status"] == "complete"
        and result["step"] == 11778
        and result["checkpoint_sha256"] == witness["sha256"]
        and result["receipt_sha256"] == witness["boundaries"]["524288"],
        "missing terminal clearance",
    )
    check(
        state["pins"] == sorted(set(state["pins"]))
        and all(type(i) is int and 1 <= i <= state["step"] for i in state["pins"])
        and set(state["cost_steps"]) == {str(h) for h in run.recipe.pin_hours},
        "missing or invalid protected transfer pins",
    )
    for index, width in enumerate(stages.CAPS):
        home = paths.home(index)
        _path_bytes(home, run, width)
        q = witness["profiles"][str(width)]
        receipt = c.checked_plan(
            home / f"boundary-{width}.json", witness["boundaries"][str(width)]
        )
        check(
            q == sha(home / f"qualification-{width}.json") == receipt["qualification_sha256"]
            and receipt["width"] == width
            and receipt["passed"] is True
            and receipt["step"] == config.ENDS[index],
            "unapproved training boundary",
        )
        protected = {i for i in state["pins"] if config.STEPS[i - 1][0] == index}
        check(set(gates.Stage(width).pins) <= protected, "missing protected stage step")
        for step in sorted(protected):
            file = home / f"step-{step:06d}.pt"
            check(file.is_file() and not file.is_symlink(), "absent protected checkpoint")
            meta = read(file.with_suffix(".json"))
            run.check_meta(meta)
            check(
                step in meta["pins"]
                and meta["step"] == step
                and meta["sha256"] == sha(file)
                and (
                    step != config.ENDS[index] or meta["sha256"] == receipt["checkpoint_sha256"]
                ),
                "missing protected checkpoint",
            )
    check(
        receipt["complete"] is True
        and receipt["ordered_review"]["passed"] is True
        and receipt["ordered_review"]["complete"] is True,
        "incomplete final ordered replay",
    )
    selected = ct.cursor(paths.out, point["step"], point["sha256"])
    run.check_meta(selected)
    _validate(paths, run, selected)
    _first_crossing(paths.out, point, run.registration.lock["trainer_hours"])
    preflight = receipt["accounting"]["separate_preflight_gpu_hours"]
    check(
        preflight > 0
        and result["trainer_gpu_hours"] >= receipt["accounting"]["trainer_gpu_hours"],
        "incomplete trainer or preflight bill",
    )
    return dict(
        run_id=run.name,
        variant=run.binding["variant"],
        checkpoint_sha256=witness["sha256"],
        cost_checkpoint_sha256=point["sha256"],
        boundary_sha256=result["receipt_sha256"],
        ordered_packet_sha256=receipt["packet_sha256"],
        trainer_gpu_hours=result["trainer_gpu_hours"],
        separate_preflight_gpu_hours=preflight,
    )


def _band(rows, bands, tol):
    values = []
    for point in rows:
        e = decision.exposure(point["step"])
        check(
            e["stage"] == point["stage"] == 4 and e["positions"] == point["positions"],
            "both arms must reach 524K at matched cost",
        )
        values.append(min(len(bands) - 2, bisect_right(bands, e["stage_fraction"]) - 1))
    lo, hi = sorted(row["hours"] for row in rows)
    check(
        len(set(values)) == 1 and hi / lo - 1 <= tol + 1e-12,
        "unmatched 524K exposure or trainer hours",
    )
    return values[0]


def completed(reg, root, witness, *, expected):
    """Verify both 10B paths and the first matched-hour crossing. No inference or clearance."""
    check(
        type(reg) is Registration
        and reg.verify() is reg
        and set(witness) == {"lock", "seed", "arms"},
        "registered terminal roster required",
    )
    roots = {k: root / k for k in ("parent16", "parent65", "staged")}
    lock = reg.lock
    match = _crossing(lock, reg.prior.packet["releases"], witness, expected=expected, roots=roots)
    check(match["within_tolerance"] is True, "missed requested trainer target")
    band = _band(match["checkpoints"], lock["bands"], lock["hour_tolerance"])
    results = {}
    for point in match["checkpoints"]:
        run = reg._bound(point["id"])
        role = run.binding["role"]
        paths = gates.layout(root, run)
        results[role] = _terminal(paths, run, witness["arms"][role], point)
    for k in ("checkpoint_sha256", "cost_checkpoint_sha256"):
        check(len({row[k] for row in results.values()}) == 2, "reused pair checkpoint")
    charge = lock["resource_envelope"]["prior_transfer_hours"] + sum(
        row["trainer_gpu_hours"] + row["separate_preflight_gpu_hours"] for row in results.values()
    )
    return dict(
        registration=reg.approved,
        completed_evidence=expected,
        order=order(45),
        seed=45,
        positions_per_arm=10**10,
        crossing=match,
        band=band,
        arms=results,
        accounted_transfer_h100_hours=charge,
        within_accounted_phase_limit=charge <= cost.PHASE_LIMIT,
        scheduler_reconciliation_required=True,
        terminal_quality_pending=True,
        terminal_serving_pending=True,
        review_required=True,
    )
