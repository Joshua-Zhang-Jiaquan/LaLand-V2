"""A single reviewed score allocation, with no scheduler access during dry checks or replay."""

import fcntl
from pathlib import Path

from confirmation_training.binding import bind
from data import check
from dispatch_guard import admission as guard
from evaluation.long_context import digest
from ops import controller as ops
from phase_c_intake import evidence as intake, operator as admission, review as r

from . import contract as c


def binding(op):
    return dict(
        operation=digest(op),
        review=op["review"],
        shortlist=op["shortlist"],
        version=c.VERSION,
        implementation=op["implementation"],
    )


def state(private, op, *, replay):
    name = op["spec"]["id"]
    directory = private / "ledger" / name
    result = private / "results" / name
    check(
        directory.resolve() == directory and result.resolve() == result, "redirected score output"
    )
    marker = private / "locks/phase-c/score-active.json"
    previous = set()
    for path in (private / "ledger").glob("*/*/spec.json"):
        spec = r.load(path)
        if "finalist_plan" in spec or spec["id"].startswith(c.SCORE):
            previous.add(path)
    if replay:
        work = directory / "001"
        check(
            r.load(marker) == binding(op)
            and previous == {work / "spec.json"}
            and {x.name for x in directory.iterdir() if x.is_dir()} == {"001"}
            and result.is_dir(),
            "different allocation or duplicate measurement",
        )
    else:
        check(
            not previous
            and not directory.exists()
            and not result.exists()
            and not marker.exists()
            and not marker.is_symlink(),
            "score attempt already exists or requires reconciliation",
        )
    return marker


def ready(private, pilot, op):
    check(
        r.load(private / "locks/phase-c/active.json")["shortlist"] == op["shortlist"],
        "different active shortlist",
    )
    check(
        not (private / "pause").exists()
        and not (private / "pause").is_symlink()
        and (pilot.parent / "hl-next16/hold").is_file(),
        "dispatch held or required hold missing",
    )
    state(private, op, replay=False)


def capacity(private, template, pilot):
    snapshot = admission.account(private, template, pilot)
    # The guard persisted the active list and recovered omitted peers under this lease.
    # A cached terminal row must never displace a listed restart.
    path = private / "observed-commitments.json"
    seen = r.load(path) if path.exists() else {}
    covered = dict(seen)
    for item in snapshot["states"].values():
        jid = item["id"]
        check(
            jid not in seen or item["status"] in guard.ACTIVE,
            "active peer conflicts with cached closure",
        )
        if item["status"] in guard.ACTIVE:
            covered.setdefault(jid, 8)
    check(snapshot["committed"] >= sum(covered.values()), "scheduler accounting lost a peer")
    return snapshot


def settled_cohort(snapshot, op):
    """A held or completed arm cannot be omitted while it has a live attempt."""
    roster = set(op["terminals"]) | set(op["exceptions"])
    for key, state in snapshot["states"].items():
        if key.split("/", 1)[0] in roster:
            check(state["status"] in guard.TERMINAL, "shortlisted training is still active")


def dispatch(private, pilot, op, template):
    """Called only by execute after exact operation comparison and explicit dispatch."""
    spec = op["spec"]
    root = private / "locks/phase-c"
    work = private / "ledger" / spec["id"] / "001"
    job = r.load(pilot / "receipt-003.json")["Result"]["job_id"]
    parent = ops.q("GetJob", dict(job_id=job))
    ops.validate_template(template, parent)
    check(
        parent["job_id"] == job and parent["status"] in guard.TERMINAL,
        "reference allocation must be closed",
    )
    marker = root / "score-active.json"

    def frozen(base, commit):
        check(base == private and commit == op["commit"], "different reader")
        return c.score_release(base, op)

    def eligible(snapshot, s):
        ops.eligible(snapshot, s)
        settled_cohort(snapshot, op)
        ready(private, pilot, op)
        check(
            s == spec
            and r.pinned(root, digest(op)) == op
            and c.implementation() == op["implementation"],
            "operation changed",
        )
        ops.save(marker, binding(op), True)

    def save(path, value, *args):
        check(
            path.parent == work
            and path.name in {"manifest.json", "spec.json", "request.json", "receipt.json"},
            "unexpected controller write",
        )
        if path.name == "manifest.json":
            check(
                value["inputs"] == op["inputs"]
                and value["release"] == op["release"]
                and value["phase"] == "evaluate"
                and value["before"] + 8 <= ops.CAP,
                "unapproved manifest",
            )
            value = dict(value, phase_c_handoff=binding(op))
        if path.name == "request.json":
            check(
                value == intake.request(template, private, pilot, work, spec, op)
                and r.load(marker)
                == binding(op)
                == r.load(work / "manifest.json")["phase_c_handoff"]
                and r.load(work / "spec.json") == spec
                and ops.digest(ops.finalist_plan(private, spec)) == spec["finalist_plan"]
                and not (private / "pause").exists(),
                "changed request",
            )
        ops.save(path, value, True)

    with guard.installed(private, persist=True):
        initial = capacity(private, template, pilot)
        ops.eligible(initial, spec)
        settled_cohort(initial, op)
        # bind copies globals, so take this snapshot after installing the identity check.
        submit = bind(ops.submit, freeze=frozen, account=capacity, eligible=eligible, save=save)
        allocation = submit(private, pilot, template, spec, op["commit"], False)
    check(allocation["run"] == spec["id"], "wrong score submission")
    return allocation


def execute(
    private, pilot, *, review, operation=None, dispatch_job=False, receipt=None, evidence=None
):
    check(
        type(dispatch_job) is bool
        and (not dispatch_job or (operation and receipt is None))
        and (receipt is None or operation is not None)
        and (evidence is None or receipt is not None),
        "need one reviewed operation or a read-only result check",
    )
    check(
        all(
            isinstance(p, Path)
            and p.is_dir()
            and p.resolve() == p
            and not p.is_relative_to(ops.REPO)
            for p in (private, pilot)
        ),
        "private absolute paths only",
    )
    root = private / "locks/phase-c"
    with r.file(private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        approved = None if operation is None else r.pinned(root, operation)
        op, template, lock, members, releases = c.assemble(private, pilot, review)
        check(
            operation is None or (operation == digest(op) and approved == op),
            "stale score operation",
        )
        if receipt is not None:
            from .replay import review_packet

            state(private, op, replay=True)
            return review_packet(
                private,
                pilot,
                template,
                op,
                lock,
                members,
                releases,
                receipt=receipt,
                expected=evidence,
            )
        ready(private, pilot, op)
        out = dict(
            operation=op,
            operation_sha256=digest(op),
            reviewed=approved is not None,
            dispatched=False,
            scheduler_checked=False,
        )
        if dispatch_job:
            allocation = dispatch(private, pilot, op, template)
            out.update(dispatched=True, scheduler_checked=True, allocation=allocation)
        return out
