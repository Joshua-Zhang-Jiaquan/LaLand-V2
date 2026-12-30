"""One immutable designation for all six runs and their 131K observers."""

import math
import re

from data import check
from long_training import contract as c
from ops import controller as ops

from . import policy
from .mission import confined, record

MARKER = "paired-cohort-v1"
PREFIX = re.compile(r"(dev131-)?c[0-9]{2}-")


def live(snapshot, paired):
    """A live sibling must have a matching charged attempt in this ledger."""
    for job, name in paired.items():
        run, _, attempt = name.rpartition("-")
        item = snapshot["states"].get(run + "/" + attempt, {})
        check(
            re.fullmatch("[0-9]{3}", attempt)
            and item.get("id") == job
            and item.get("status") in ops.ACTIVE,
            "untracked active confirmation worker",
        )


def marker(private, authorization, *, create=False):
    """Called under the dispatch lease for creation. A missing marker never adopts old jobs."""
    check(c.is_hash(authorization), "unregistered cohort")
    path = confined(private, "locks", "phase-d", "active.json")
    value = dict(protocol=MARKER, approval=authorization)
    if create and not path.exists():
        ops.save(path, value, True)
    if path.exists():
        check(path.is_file() and ops.read(path) == value, "different active confirmation cohort")
        return True
    return False


def duration(op, permit, limits, approved, release):
    """Every 16K interval, including the profile and clean resumes, has a role ceiling."""
    name = op["run"]
    check(name in limits, "run outside the approved confirmation roster")
    if op["kind"] == policy.PREFLIGHT:
        check(
            permit["width"] == 131072
            and permit["step"] == 10882
            and permit["release_sha256"] == release,
            "unregistered observer",
        )
        return "observer"
    check(
        op["kind"] == policy.TRAIN
        and permit["run_id"] == name
        and permit["approved"] == approved
        and permit["release_sha256"] == release
        and permit["width"] in policy.STAGES,
        "unregistered training interval",
    )
    if permit["width"] == 16384:
        check(op["minutes"] <= limits[name], "16K request exceeds registered duration")
        return "parent"
    return "later"


def review(task, *, worker=False, inspect=False):
    """Check every related ledger entry under the controller lease, including active siblings.

    Workers check their own operation and the immutable marker. They must not race
    a dispatcher constructing another run's private directory.
    """
    private, auth = task.private, task.approval
    key = task.operation["approval"]
    lock = task.run.registration.lock
    limits = {s["id"]: s["minutes"] for s in lock["approved"]}
    check(
        len(limits) == 6
        and limits.keys() == lock["owners"].keys()
        and all(type(v) is int and 20 <= v <= 2880 for v in limits.values()),
        "unlaunchable confirmation roster or duration",
    )
    active = marker(private, key)
    check(active or not (worker or inspect), "missing active confirmation cohort")

    def interval(op, permit):
        return duration(op, permit, limits, auth["approved"], auth["release"])

    kind = interval(task.operation, task.permit)
    if worker:
        return

    root = confined(private, "ledger")
    vault = confined(private, "locks", "phase-d")
    unstarted = set(limits)
    later = {}
    seen = set()
    for work in sorted(root.glob("*/*")):
        if work.name == "worker.lock":
            continue
        rid = work.parent.name
        check(work.resolve() == work and work.is_dir(), "indirect attempt")
        spec = ops.read(confined(work, "spec.json", file=True))
        m = ops.read(confined(work, "manifest.json", file=True))
        if not (
            PREFIX.match(rid)
            or spec.get("kind") in (policy.TRAIN, policy.PREFLIGHT)
            or "confirmation" in (spec.get("phase"), m.get("phase"))
        ):
            continue
        check(active and m.get("approval") == key, "unbound or mixed confirmation cohort")
        pin = m["operation"]
        _, op = record(vault, pin)
        policy.operation(op, pin, key)
        _, permit = record(vault, op["permit"])
        category = interval(op, permit)
        req = ops.read(confined(work, "request.json", file=True))
        check(
            pin not in seen
            and re.fullmatch("[0-9]{3}", work.name)
            and m["commit"] == auth["commit"]
            and m["release"] == auth["release"]
            and m["phase"] == spec["phase"]
            and m["name"] == rid + "/" + work.name
            and m["spec"] == ops.digest(work / "spec.json")
            and spec["id"] == rid
            and c.digest(spec) == c.digest(policy.job(op))
            and req["name"] == f"laland-v2-ic27-{rid}-{work.name}"
            and req["max_running_time_ms"] == str(op["minutes"] * 60000),
            "changed paired attempt, release or duration",
        )
        seen.add(pin)
        if category == "parent":
            unstarted.discard(rid)
        elif category == "later":
            later[m["name"]] = op["minutes"]
    if kind == "parent":
        unstarted.discard(task.run.name)
    return dict(
        active=active,
        kind=kind,
        unstarted=sum(limits[n] for n in unstarted) * 8 / 60,
        later=lock["resource_envelope"]["later_gpu_hours"],
        prior=later,
    )


def reserve(plan, snapshot, spec):
    """Protect the other fresh parents and remaining later-stage reserve once."""
    charged = 0.0
    for name, minutes in plan["prior"].items():
        item = snapshot["states"][name]
        if item["status"] in ops.ACTIVE:
            charged += minutes * 8 / 60
        else:
            charged += snapshot["settled"][item["id"]]
    funds = snapshot["charged_and_reserved"]
    request = spec["minutes"] * 8 / 60
    if plan["kind"] == "later":
        charged += request
    required = plan["unstarted"] + max(0, plan["later"] - charged)
    check(
        funds["confirmation"] + required + (0 if plan["kind"] == "observer" else request)
        <= ops.PHASE_HOURS["confirmation"] + 1e-9
        and math.fsum(funds.values()) + required + request <= sum(ops.PHASE_HOURS.values()) + 1e-9,
        "remaining confirmation plan no longer fits",
    )
