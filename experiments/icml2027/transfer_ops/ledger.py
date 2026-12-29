"""One request, one reservation and one reconciled inspection. No automatic retries."""

import fcntl
import re
import time

from confirmation_ops import ledger as shared
from confirmation_ops.mission import confined
from data import check
from long_training import contract as c
from ops import controller as ops
from transfer_qualify import scratch

from . import account, campaign, journal, protocol as p
from .mission import Mission


def ack(work):
    """Pin the specific scheduler response independently from its later outcome."""
    return c.digest(
        {
            k: ops.digest(journal.stored(work, k))
            for k in ("manifest.json", "request.json", "receipt.json")
        }
    )


def submit(ctx, pilot, pin, *, dispatch=False):
    """Caller holds the shared dispatch lease. No mutation of state during a dry run."""
    private = ctx.private
    shared.safe(private, pilot)
    task = Mission.load(ctx, pilot, pin)
    command = task.prepare()
    spec = p.spec(task.op)
    work = task.work
    check(not work.exists(), "attempt exists")
    ops.phase_inventory(private, spec)
    for path in (private / "ledger").glob("*/*/manifest.json"):
        if ops.read(path)["phase"] == "transfer":
            check(
                path.parent.parent.name in ctx.reservation["runs"].values(),
                "unregistered transfer charges",
            )
    state = account.snapshot(private, ctx.template, pilot, ctx.auth["release"], persist=dispatch)
    funds = account.admit(state, spec)
    p.fresh(ctx.bounds, spec["minutes"])
    summary = dict(
        run=spec["id"],
        attempt=work.name,
        operation=pin,
        release=ctx.auth["release"],
        kind=task.op["kind"],
        minutes=spec["minutes"],
        **funds,
    )
    if not dispatch:
        return dict(**summary, dry_run=True)
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    p.owner(work, folder=True)
    ops.save(work / "spec.json", spec, True)
    m = dict(
        name=spec["id"] + "/" + work.name,
        commit=ctx.auth["commit"],
        release=ctx.auth["release"],
        spec=ops.digest(work / "spec.json"),
        phase="transfer",
        sequence=task.prefix.sequence,
        operation=pin,
        approval=ctx.approval,
        command_sha256=c.digest(command),
        created=int(time.time()),
        **funds,
    )
    ops.save(work / "manifest.json", m, True)
    req = journal.request(ctx, pilot, work, spec)
    ops.save(work / "request.json", req, True)
    journal.attempt(ctx, pilot, work, submitted=False)
    shared.safe(private, pilot)
    p.fresh(ctx.bounds, spec["minutes"])
    result = ops.q("CreateJob", work / "request.json")
    ops.save(work / "receipt.json", result, True)
    job = account.job_for(work)
    return dict(
        **summary,
        dry_run=False,
        job=job["job_id"],
        status=job["status"],
        acknowledgement_sha256=ack(work),
    )


def inspect(ctx, pilot, pin, attempt, acknowledgement, external):
    op = p.operation(p.pinned(ctx.private, pin), pin, ctx.approval, ctx.auth)
    check(re.fullmatch(r"[0-9]{3}", attempt) and c.is_hash(acknowledgement), "unknown attempt")
    work = confined(ctx.private, "ledger", op["run"], attempt)
    check(ack(work) == acknowledgement, "unverified dispatch acknowledgement")
    task = Mission.load(ctx, pilot, pin, ignore=work, inspecting=True)
    earlier, m = journal.attempt(ctx, pilot, work)
    check(task.work == work and earlier == op, "wrong scheduler operation")
    job = account.job_for(work)
    check(job["status"] == "job_succeeded", "failed or active operation")
    closed = work / "closed.json"
    if not closed.exists():
        ops.save(closed, account.terminal(job), True)
    bill = journal.witness(work)
    outcome = task.inspect(external, bill, m)
    result = dict(operation=pin, approval=ctx.approval, scheduler=bill, outcome=outcome)
    path = work / "inspection.json"
    if not path.exists():
        scratch.publish(path, result)
    digest, stored = journal.saved(work, op)
    check(result == stored, "changed inspection")
    return dict(inspection_sha256=digest, running_time_ms=bill["running_time_ms"], **outcome)


def dispatch(args):
    """The same lock, project template and ledger as all other campaign operators."""
    private, pilot = args.private, args.pilot
    check(
        all(d.is_absolute() and d.resolve() == d and d.is_dir() for d in (private, pilot)),
        "canonical private paths required",
    )
    for name in ("ledger", "release", "results"):
        check(confined(private, name).is_dir(), "existing campaign required")
    with confined(private, "dispatch.lock", file=True).open("r+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        template = ops.read(confined(pilot, "request-003.json", file=True))
        ref = ops.read(confined(pilot, "receipt-003.json", file=True))["Result"]["job_id"]
        reference = ops.q("GetJob", dict(job_id=ref))
        check(reference["job_id"] == ref, "wrong template source")
        ops.validate_template(template, reference)
        account.full_node(reference)
        src, pin = campaign.release(private, args.commit)
        ctx = campaign.Campaign.load(private, src, pin, template, args.authorization, pilot=pilot)
        if args.action == "inspect":
            return inspect(
                ctx, pilot, args.operation, args.attempt, args.acknowledgement, args.evidence
            )
        return submit(ctx, pilot, args.operation, dispatch=args.submit)
