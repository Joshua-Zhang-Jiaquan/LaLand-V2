"""Private one-shot admission using the same lease, quota and billing as the original pilot."""

import hashlib
import os
import re
import shlex
import time
from pathlib import Path

from confirmation_training.binding import bind
from data import check
from long_training import contract as c
from ops import controller as ops

from . import cohort, policy, provenance
from .mission import Mission, confined, smoke, smoke_command

PREFIX = "experiments/icml2027/confirmation_ops"


def safe(private, pilot):
    check(
        (pilot.parent / "hl-next16/hold").is_file() and not (private / "pause").exists(),
        "dispatch paused or standalone hold missing",
    )
    check(
        not private.is_relative_to(ops.REPO) and not pilot.is_relative_to(ops.REPO),
        "private state in source release",
    )


def store(private, proposal):
    """Save one new canonical private file. The caller supplies all approvals externally."""
    pin = c.digest(proposal)
    folder = confined(private, "locks", "phase-d")
    folder.mkdir(parents=True, exist_ok=True)
    path = confined(folder, pin + ".json")
    if not path.exists():
        with path.open("xb") as f:
            f.write(c.canonical(proposal))
            f.flush()
            os.fsync(f.fileno())
    check(c.checked_plan(path, pin) == proposal, "different stored approval")
    return pin


def verify_tree(src, commit, entries):
    """Bind the full immutable archive to a locally resolved, published Git commit."""
    git_type = ops.git("rev-parse", "--show-object-format")
    check(git_type in ("sha1", "sha256"), "unknown repository format")
    expected = {}
    for line in ops.git(
        "ls-tree", "-r", commit, "experiments/hl-block200", "experiments/icml2027"
    ).splitlines():
        meta, name = line.split("\t", 1)
        if "tests" in Path(name).parts or not name.endswith((".py", ".sh", ".json")):
            continue
        mode, kind, oid = meta.split()
        check(mode in ("100644", "100755") and kind == "blob", "indirect source")
        expected[name] = oid
    check(set(entries) == set(expected) and expected, "different Git source inventory")
    for name, oid in expected.items():
        raw = confined(src, name, file=True).read_bytes()
        header = f"blob {len(raw)}".encode() + bytes(1)
        check(
            hashlib.new(git_type, header + raw).hexdigest() == oid
            and hashlib.sha256(raw).hexdigest() == entries[name],
            "different Git source",
        )


def release(private, commit, *, prepare=False, published=False):
    check(re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", commit), "unregistered git commit")
    src = confined(private, "release", commit)
    if prepare or published:
        branch = ops.git("ls-remote", "--heads", "origin", "refs/heads/" + ops.BRANCH).split()[0]
        ops.git("merge-base", "--is-ancestor", commit, branch)
    if prepare:
        check(ops.freeze(private, commit) == src, "untracked freeze")
    manifest = confined(src, "files.sha256", file=True)
    entries = {}
    for line in manifest.read_text().splitlines():
        pin, sep, name = line.partition("  ")
        check(
            c.is_hash(pin)
            and sep
            and name not in entries
            and re.fullmatch(r"experiments/(hl-block200|icml2027)/[A-Za-z0-9._/-]+", name),
            "unexpected release entry",
        )
        entries[name] = pin
    check(
        all(
            not p.is_symlink()
            and (p.is_dir() or p == manifest or str(p.relative_to(src)) in entries)
            for p in src.rglob("*")
        ),
        "unexpected object in immutable release",
    )
    if prepare or published:
        verify_tree(src, commit, entries)
    packages = (
        "confirmation_ops",
        "confirmation_qualify",
        "confirmation_training",
        "selection_proof",
    )
    if published:
        packages += ("ops", "dispatch_guard")
    for folder in packages:
        group = "experiments/icml2027/" + folder
        modules = {
            k: v
            for k, v in entries.items()
            if k.startswith(group + "/") and (k.endswith(".py") or k.endswith(".sh"))
        }
        home = ops.REPO / group
        sources = {
            str(p.relative_to(ops.REPO)): ops.digest(p)
            for p in home.rglob("*")
            if p.suffix in (".py", ".sh") and "tests" not in p.relative_to(home).parts
        }
        check(
            modules
            and modules == sources
            and all(ops.digest(confined(src, k, file=True)) == v for k, v in modules.items()),
            "unexpected execution code",
        )
    check(PREFIX + "/worker.sh" in entries, "missing launcher")
    return src, ops.digest(manifest)


def complete(work):
    state = ops.read(work / "closed.json")
    job = ops.read(work / "receipt.json")
    status = (work / "exit").read_text().split()
    check(
        state["status"] == "job_succeeded"
        and state["job_id"] == job["job_id"]
        and len(status) == 2
        and status[0] == "0"
        and status[1].isdecimal(),
        "unclean attempt or unsettled charge",
    )


def attempts(private, name, *, ignore=None):
    """Collect training and separate preflight attempts for one scientific run."""
    found = {}
    for rid in (name, "dev131-" + name):
        parent = confined(private, "ledger", rid)
        for work in parent.iterdir() if parent.exists() else ():
            if work == ignore or work.name == "worker.lock":
                continue
            check(
                work.is_dir() and work.resolve() == work and re.fullmatch(r"[0-9]{3}", work.name),
                "unaccounted prior attempt",
            )
            m = ops.read(work / "manifest.json")
            spec = ops.read(work / "spec.json")
            seq = m.get("sequence")
            check(
                m["name"] == rid + "/" + work.name
                and spec["id"] == rid
                and m["spec"] == ops.digest(work / "spec.json")
                and m["operation"] == spec["operation"]
                and c.is_hash(m["operation"])
                and type(seq) is int
                and seq > 0
                and seq not in found,
                "foreign ledger entry",
            )
            complete(work)
            found[seq] = (work, m)
    check(sorted(found) == list(range(1, len(found) + 1)), "ambiguous history")
    return [found[k] for k in sorted(found)]


def previous(task, *, ignore=None):
    seq = attempts(task.private, task.run.name, ignore=ignore)
    pin = task.operation["prior"]
    if not seq:
        check(pin is None, "missing operation history")
        return None, 1
    work, last = seq[-1]
    a = task.operation["approval"]
    for _, m in seq:
        check(
            m["approval"] == a
            and m["commit"] == task.approval["commit"]
            and m["release"] == task.run.release
            and m["operation"] != task.spec["operation"],
            "duplicate, fork or changed campaign",
        )
    record = c.checked_plan(confined(work, "inspection.json", file=True), pin)
    check(
        record["operation"] == last["operation"]
        and record["approval"] == a
        and record["manifest"] == ops.digest(work / "manifest.json")
        and record["job"] == ops.read(work / "receipt.json")["job_id"],
        "prior inspection does not bind this worker",
    )
    r = record["outcome"]
    check(
        r["run_id"] == task.run.name and r["status"] not in ("blocked", "complete"),
        "earlier gate blocked or run complete",
    )
    return r, len(seq) + 1


def _plan(private, pilot, commit, sha, authorization, pin, *, ignore=None, lease=None):
    if authorization is None:
        check(pin is None, "unexpected request for smoke")
        spec = smoke(sha)
        base = confined(private, "ledger", spec["id"])
        check(
            not base.exists()
            or all(x == ignore or x.name == "worker.lock" for x in base.iterdir()),
            "hardware smoke already attempted",
        )
        return spec, 1, smoke_command(private, sha), None
    check(c.is_hash(pin), "unreviewed operation")
    task = Mission.load(private, authorization, pin, commit, sha)
    envelope = cohort.review(task, worker=ignore is not None)
    if ignore is None and not envelope["active"]:
        provenance.witness(task, pilot, lease)
    previous_result, seq = previous(task, ignore=ignore)
    return task.spec, seq, task.prepare(pilot, previous_result), envelope


def plan(private, pilot, commit, sha, authorization, pin, *, ignore=None):
    return _plan(private, pilot, commit, sha, authorization, pin, ignore=ignore)[:3]


def account(private, template, pilot, *, dispatch):
    """Never recover receipts or write closed records during a preview."""
    check(
        getattr(ops.list_mine, "_guarded", False) and "job_restarting" in ops.ACTIVE,
        "shared scheduler guard required",
    )

    settled = {}
    paired = {}

    def listing(req):
        jobs = ops.list_mine(req)
        for jid, job in jobs.items():
            if job["status"] not in ops.ACTIVE:
                continue
            name = job["name"].removeprefix("laland-v2-ic27-")
            if name != job["name"] and cohort.PREFIX.match(name):
                paired[jid] = name
        return jobs

    def charge(job):
        raw = job.get("running_time_ms")
        if raw is None:
            check(
                job["status"] in ops.ACTIVE and job["status"] != "job_running",
                "missing scheduler duration",
            )
        else:
            check(
                type(raw) in (int, str)
                and str(raw).isdecimal()
                and (job["status"] != "job_succeeded" or int(raw) > 0),
                "invalid scheduler duration",
            )
        cost = ops.hours(job)
        if job["status"] in ops.TERMINAL:
            settled[job["job_id"]] = cost
        return cost

    def receipt(work, req):
        return ops.read(confined(work, "receipt.json", file=True))["job_id"]

    def observe(path, *args):
        check(path.name == "closed.json", "unexpected preview mutation")

    hooks = {} if dispatch else dict(recover_receipt=receipt, save=observe)
    snapshot = bind(ops.account, hours=charge, list_mine=listing, **hooks)(private, template, pilot)
    cohort.live(snapshot, paired)
    # The normal display rounds charges. Keep exact terminal hours for reserve arithmetic.
    return dict(snapshot, settled=settled)


def request(template, src, work, private, pilot, spec):
    cmd = shlex.join(
        [
            "bash",
            str(src / PREFIX / "worker.sh"),
            str(work),
            str(private),
            str(pilot),
            ops.digest(work / "manifest.json"),
        ]
    )
    return dict(
        template,
        name=f'laland-v2-ic27-{spec["id"]}-{work.name}',
        description="LaLand-V2 " + spec["phase"] + " " + spec["id"],
        command=cmd,
        max_running_time_ms=str(spec["minutes"] * 60000),
    )


def submit(
    private, pilot, template, commit, *, authorization=None, pin=None, dispatch=False, lease=None
):
    """The caller must hold the original exclusive scheduler lease."""
    safe(private, pilot)
    src, sha = release(private, commit, published=True)
    spec, seq, command, envelope = _plan(
        private, pilot, commit, sha, authorization, pin, lease=lease
    )
    ops.phase_inventory(private, spec)
    if spec["kind"] != "paired-smoke":
        check(
            ops.digest(pilot.parent / "runtime/wheels" / ops.TOKENIZERS) == ops.TOKENIZER_WHEEL,
            "unavailable tokenizer",
        )
    snap = account(private, template, pilot, dispatch=dispatch)
    ops.eligible(snap, spec)
    if envelope is not None:
        cohort.reserve(envelope, snap, spec)
    if not dispatch:
        return dict(
            dry_run=True,
            run=spec["id"],
            sequence=seq,
            release=sha,
            minutes=spec["minutes"],
            committed_before=snap["committed"],
        )
    base = confined(private, "ledger", spec["id"])
    idx = len(list(base.glob("*/request.json"))) + 1
    check(1 <= idx <= 999, "attempt identifier unavailable")
    work = confined(base, f"{idx:03d}")
    check(not work.exists(), "ambiguous next attempt")
    if authorization is not None:
        safe(private, pilot)
        check(
            cohort.marker(private, authorization, create=not envelope["active"]),
            "missing cohort marker",
        )
    work.mkdir(parents=True, exist_ok=False)
    ops.save(work / "spec.json", spec, True)
    m = dict(
        name=spec["id"] + "/" + work.name,
        commit=commit,
        release=sha,
        phase=spec["phase"],
        created=int(time.time()),
        before=snap["committed"],
        spec=ops.digest(work / "spec.json"),
        operation=pin,
        approval=authorization,
        sequence=seq,
        command_sha256=c.digest(command),
    )
    ops.save(work / "manifest.json", m, True)
    req = request(template, src, work, private, pilot, spec)
    safe(private, pilot)
    ops.save(work / "request.json", req, True)
    response = ops.q("CreateJob", work / "request.json")
    ops.save(work / "receipt.json", response, True)
    j = ops.q("GetJob", dict(job_id=response["job_id"]))
    ops.verify(j, req)
    return dict(
        run=spec["id"],
        job=j["job_id"],
        status=j["status"],
        name=j["name"],
        committed_before=snap["committed"],
    )
