"""The scheduler request commits the manifest, which commits the operation and predecessor."""

from dataclasses import dataclass
import shlex
import re

from confirmation_ops import ledger, policy
from confirmation_ops.mission import confined
from data import check
from long_training import contract as c
from ops import controller as ops
from transfer_qualify import protocol as producer

from . import account, protocol as p
from .campaign import PREFIX


def request(ctx, pilot, work, spec):
    req = ledger.request(ctx.template, ctx.src, work, ctx.private, pilot, spec)
    req["command"] = shlex.join(
        [
            "bash",
            str(ctx.src / PREFIX / "worker.sh"),
            str(work),
            str(ctx.private),
            str(pilot),
            ops.digest(work / "manifest.json"),
        ]
    )
    return req


def stored(work, name):
    return p.owner(confined(work, name, file=True))


def attempt(ctx, pilot, work, *, submitted=True):
    p.owner(work, folder=True)
    m = ops.read(stored(work, "manifest.json"))
    seq = int(work.name)
    check(
        set(m)
        == {
            "name",
            "commit",
            "release",
            "spec",
            "phase",
            "sequence",
            "operation",
            "approval",
            "command_sha256",
            "before",
            "reserved_h100_hours",
            "created",
        }
        and re.fullmatch(r"[0-9]{3}", work.name)
        and 0 < seq == m["sequence"]
        and m["name"] == work.parent.name + "/" + work.name
        and m["phase"] == "transfer"
        and c.is_hash(m["command_sha256"])
        and m["commit"] == ctx.auth["commit"]
        and m["release"] == ctx.auth["release"]
        and type(m["created"]) is int,
        "wrong ledger identity",
    )
    pin = m["operation"]
    current = p.pinned(ctx.private, pin)
    calibration = current["kind"] == p.PROFILE
    auth = ctx.calibration_id if calibration else ctx.approval
    op = p.operation(
        current,
        pin,
        auth,
        {
            "kind": p.PROFILE if calibration else p.PAIR,
            "calibration_permit": ctx.auth["calibration_permit"],
        },
    )
    spec = p.spec(op)
    check(
        m["approval"] == auth
        and spec["id"] == work.parent.name
        and m["spec"] == ops.digest(stored(work, "spec.json"))
        and ops.read(work / "spec.json") == spec
        and m["reserved_h100_hours"] == account.balance(m["before"], spec["minutes"])
        and ops.read(stored(work, "request.json")) == request(ctx, pilot, work, spec),
        "wrong operation, scheduler request or reservation",
    )
    bounds = ctx.reservation["window"] if calibration else ctx.bounds
    check(
        bounds[0] <= m["created"] and m["created"] + spec["minutes"] * 60 <= bounds[1],
        "outside independent authorization window",
    )
    if submitted:
        check(ops.read(stored(work, "receipt.json"))["job_id"], "missing scheduler job")
    return op, m


def witness(work):
    """Immutable bytes observed at the independent scheduler inspection."""
    ledger.complete(work)
    closed = ops.read(stored(work, "closed.json"))
    exit_epoch = int(stored(work, "exit").read_text().split()[1])
    amount = account.duration(closed)
    check(
        0 < amount <= int(ops.read(work / "request.json")["max_running_time_ms"]),
        "unbounded or zero scheduler charge",
    )
    return dict(
        job=closed["job_id"],
        running_time_ms=amount,
        exit_epoch=exit_epoch,
        files={
            name: ops.digest(stored(work, name))
            for name in (
                "request.json",
                "receipt.json",
                "closed.json",
                "manifest.json",
                "spec.json",
                "exit",
            )
        },
    )


def saved(work, op):
    path = stored(work, "inspection.json")
    row = ops.read(path)
    pin = c.digest(row)
    check(
        c.checked_plan(path, pin) == row
        and set(row) == {"operation", "approval", "scheduler", "outcome"}
        and row["operation"] == c.digest(op)
        and row["approval"] == op["approval"]
        and row["scheduler"] == witness(work)
        and row["outcome"]["run_id"] == op["run"],
        "changed scheduler inspection",
    )
    return pin, row


def training_step(ctx, op, prior):
    permit = p.pinned(ctx.private, op["permit"])
    if op["kind"] == p.TRAIN:
        check(
            permit["run_id"] == op["run"]
            and permit["approved"] == ctx.auth["approved"]
            and permit["release_sha256"] == ctx.auth["release"],
            "wrong transfer permit",
        )
        p.resume(permit, prior)
    else:
        policy.observer(op["run"], prior, permit)
    return permit


def next_slot(ctx, op, i, previous):
    check(
        i < len(producer.SLOTS)
        and op["slot"] == producer.SLOTS[i]
        and op["run"] == ctx.reservation["runs"][op["slot"].split("-")[0]]
        and op["minutes"] == ctx.reservation["minutes"]
        and op["prior"] == previous,
        "wrong calibration sequence, budget or predecessor",
    )


@dataclass(frozen=True)
class Prefix:
    prior: object
    sequence: int
    records: dict
    trainer_hours: float


def history(ctx, pilot, op, *, ignore=None, inspecting=False):
    """Require a complete contiguous history for this arm and a common paid calibration."""
    previous = None
    prior = None
    trainer_hours = 0.0
    records = {}
    calibration_pins = {}
    seen = set()
    spent = 0
    seq = 1
    last = None
    ids = ctx.reservation["runs"]
    check(op["run"] in ids.values(), "unknown scientific run")
    for role in producer.ROLES:
        name = ids[role]
        folder = confined(ctx.private, "ledger", name)
        if not folder.exists():
            continue
        entries = sorted(x for x in folder.iterdir() if x != ignore and x.name != "worker.lock")
        for i, work in enumerate(entries, 1):
            check(work.name == f"{i:03d}", "unaccounted attempt or fork")
            earlier, m = attempt(ctx, pilot, work)
            check(
                m["operation"] not in seen and m["operation"] != c.digest(op),
                "duplicate operation",
            )
            seen.add(m["operation"])
            if name == op["run"]:
                seq = i + 1
            if earlier["kind"] == p.PROFILE:
                check(i in (1, 2), "late calibration")
                next_slot(ctx, earlier, len(records), previous)
                previous, row = saved(work, earlier)
                outcome = row["outcome"]
                slot = earlier["slot"]
                receipt = stored(ctx.scratch / slot, "receipt.json")
                check(
                    outcome["status"] == "calibrated"
                    and outcome["slot"] == slot
                    and outcome["receipt_sha256"] == ops.digest(receipt),
                    "calibration job and producer receipt disagree",
                )
                calibration_pins[slot] = previous
                records[slot] = outcome["receipt_sha256"]
                spent += row["scheduler"]["running_time_ms"]
                continue
            check(i > 2 and ctx.roster is not None, "training without prior calibration")
            if name != op["run"]:
                # Two jobs can both be awaiting inspection. Their measurements
                # must be recordable independently before either advances.
                if inspecting:
                    continue
                # A peer may be live. Never consume its incomplete state as a predecessor.
                if not (work / "inspection.json").exists():
                    check(
                        i == len(entries)
                        and not (work / "closed.json").exists()
                        and not (work / "exit").exists(),
                        "unresolved peer job",
                    )
                    continue
                _, row = saved(work, earlier)
                check(row["outcome"]["status"] != "blocked", "peer failed its gate")
                continue
            check(earlier["prior"] == last, "broken predecessor chain")
            training_step(ctx, earlier, prior if last else None)
            last, row = saved(work, earlier)
            prior = row["outcome"]
            check(prior["status"] not in ("blocked", "complete"), "terminal or failed run")
            if earlier["kind"] == p.TRAIN:
                trainer_hours = trainer_bill(trainer_hours, prior, row["scheduler"])
    if op["kind"] == p.PROFILE:
        next_slot(ctx, op, len(records), previous)
        prior = None
    else:
        check(
            ctx.auth["inspections"] == calibration_pins and op["prior"] == last,
            "unapproved calibration or preceding operation",
        )
        ctx.confirm(records, spent)
        if not last:
            prior = None
    check(seq <= 999, "attempt identifier exhausted")
    return Prefix(prior, seq, records, trainer_hours)


def trainer_bill(previous, outcome, bill):
    observed = outcome["trainer_gpu_hours"]
    check(
        type(observed) in (int, float)
        and previous < observed <= previous + 8 * bill["running_time_ms"] / p.HOUR + 1e-5,
        "unfunded or non-advancing trainer clock",
    )
    return observed
