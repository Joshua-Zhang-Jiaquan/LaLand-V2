"""Hold the shared dispatcher lease through a dry check or one approved CreateJob."""

import fcntl
from types import SimpleNamespace
from confirmation_training.binding import bind
from data import check
from dispatch_guard import admission as guard
from evaluation.long_context import digest
from ops import controller as ops
from . import evidence, reservation, review as r


def account(private, template, pilot):
    # Status reconciliation belongs to dispatch_guard. A missing historical receipt
    # blocks both modes rather than synthesizing an attempt while inspecting one.
    entries = reservation.catalog(private, template, pilot)
    inventory = None

    def receipt(work, req):
        return r.load(work / "receipt.json")["job_id"]

    def inspect(path, *args):
        check(path.name == "closed.json", "unexpected ledger mutation")

    def listed(req):
        nonlocal inventory
        jobs = ops.list_mine(req)
        inventory = jobs
        check(
            all(j["status"] in guard.ACTIVE + guard.TERMINAL for j in jobs.values()),
            "unknown peer status",
        )
        check(
            all(int(j["gpu_count"]) > 0 for j in jobs.values() if guard.committed(j)),
            "missing commitment size",
        )
        return jobs

    def known(j):
        if guard.committed(j):
            check(int(j["gpu_count"]) > 0, "missing commitment size")
            return True
        return False

    snapshot = bind(
        ops.account,
        save=inspect,
        recover_receipt=receipt,
        list_mine=listed,
        committed=known,
        hours=reservation.charge,
    )(private, template, pilot)
    check(all(v["hours"] >= 0 for v in snapshot["states"].values()), "invalid billing")
    return reservation.reconcile(snapshot, entries, inventory)


class _Dry(Exception):
    pass


def execute(
    private,
    pilot,
    *,
    approval,
    shortlist,
    name=None,
    operation=None,
    dispatch=False,
    terminal=False,
):
    """Name is preview-only. Operation mode resolves the name from independently pinned bytes."""
    check(
        (operation is None) != (name is None)
        and type(dispatch) is bool
        and (not dispatch or operation is not None)
        and (not terminal or name is not None),
        "independently reviewed operation required",
    )
    check(
        all(
            p.is_dir() and p.resolve() == p and not p.is_relative_to(ops.REPO)
            for p in (private, pilot)
        ),
        "private paths must be absolute and outside source",
    )
    with r.file(private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with guard.installed(private, persist=dispatch):
            root = private / "locks/phase-c"
            if operation is not None:
                name = r.pinned(root, operation)["name"]
            template = r.load(pilot / "request-003.json")
            if terminal:
                return evidence.build(
                    private, pilot, template, approval, shortlist, name, terminal=True
                )
            op, admission, spec, screen = evidence.build(
                private, pilot, template, approval, shortlist, name
            )
            expected = digest(op)
            check(operation is None or expected == operation, "stale or unrelated operation")
            job = r.load(pilot / "receipt-003.json")["Result"]["job_id"]
            ref = ops.q("GetJob", dict(job_id=job))
            ops.validate_template(template, ref)
            check(
                ref["job_id"] == job and ref["status"] in guard.TERMINAL,
                "shared template must be from a closed allocation",
            )
            folder = private / "results" / name
            work = private / "ledger" / name / op["attempt"]
            binding = dict(**admission, operation=expected)
            result = dict(
                operation=op,
                operation_sha256=expected,
                reviewed=operation is not None,
                dispatched=False,
            )

            def frozen(base, commit):
                check(base == private and commit == op["commit"], "wrong release")
                return evidence.release(base, screen)

            def admit(snapshot, s):
                ops.eligible(snapshot, s)
                check(
                    s == spec and not work.exists() and not work.is_symlink(), "ambiguous restart"
                )
                pins = folder / "pins.json"
                previous = r.load(pins) if pins.exists() or pins.is_symlink() else []
                cursor = r.load(folder / "latest.json")
                step = op["step"]
                check(
                    not (folder / "pause").exists()
                    and not (private / "pause").exists()
                    and not (folder / "pause").is_symlink()
                    and not (private / "pause").is_symlink()
                    and r.file(folder / "status").read_text().strip()
                    == ("complete" if step == 512 else "paused at checkpoint")
                    and cursor["file"] == f"step-{step:06d}.pt"
                    and digest(previous) == op["prior_pins"]
                    and cursor["step"] == step
                    and digest(r.load(folder / f"step-{step:06d}.json"))
                    == op["retained"][str(step)]
                    and cursor["sha256"] == r.load(folder / f"step-{step:06d}.json")["sha256"]
                    and all(
                        ops.digest(r.file(folder / f"{k}.jsonl")) == op[h]
                        for k, h in [("training", "training_sha256"), ("cost", "costs_sha256")]
                    ),
                    "run changed before dispatch",
                )
                result.update(
                    committed_before=snapshot["committed"],
                    charged_and_reserved=snapshot["charged_and_reserved"],
                )
                if not dispatch:
                    raise _Dry()
                check(r.pinned(root, operation) == op, "operation changed")
                active = root / "active.json"
                if not active.exists():
                    ops.save(active, admission, True)
                check(r.load(active) == admission, "changed active shortlist")
                ops.save(pins, op["protect"])
                check(r.load(pins) == op["protect"], "retention write failed")

            def write(path, value, *args):
                check(dispatch and path.parent == work, "unexpected controller write")
                if path.name == "manifest.json":
                    source = evidence.preflight()
                    check(r.sha(source) == op["launcher"]["source"], "changed launch prelude")
                    value = dict(value, phase_c=binding, prelude=source.decode())
                if path.name == "request.json":
                    check(
                        value == evidence.request(template, private, pilot, work, spec, screen)
                        and r.load(work / "manifest.json")["phase_c"] == binding
                        and r.load(folder / "pins.json") == op["protect"]
                        and not (folder / "pause").exists()
                        and not (private / "pause").exists(),
                        "request does not match approval",
                    )
                ops.save(path, value, True)

            if dispatch:
                # Retain visible peers across release and input checks under this lease.
                ops.eligible(account(private, template, pilot), spec)
            submit = bind(
                ops.submit,
                freeze=frozen,
                account=account,
                eligible=admit,
                save=write,
                shlex=SimpleNamespace(join=evidence.guarded_command),
            )
            try:
                outcome = submit(private, pilot, template, spec, op["commit"], True)
            except _Dry:
                return result
            check(dispatch and outcome["run"] == name, "unexpected submission")
            return dict(result, dispatched=True, receipt=outcome)
