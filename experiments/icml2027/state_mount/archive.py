"""Import the pinned development teacher from the superseded control store.

The ledger is already mirrored. Only the two teacher files may be added.
Neither this operation nor its read-only checks dispatch or resume a job.
"""

import fcntl
from pathlib import Path

from campaign import matrix
from ops import controller as ops
from state_loop import recipe

from . import verify as v
from .operator import _teacher

RECORDS = ("spec", "config", "manifest", "request", "receipt", "closed")


def lineage(source, private):
    rid = Path(matrix.TEACHER).parent.name
    old, new = (root / "ledger" / rid for root in (source, private))
    for folder in (old, new):
        v.directory(folder)
        v.require(
            {p.name for p in folder.iterdir()} - {"worker.lock"} == {"001"},
            "unexpected teacher attempts",
        )
    a, b = old / "001", new / "001"
    pins = {k: v.sha(v.regular(a / (k + ".json"))) for k in RECORDS}
    records = {k: v.read(b / (k + ".json"), pin) for k, pin in pins.items()}
    spec, meta = records["spec"], records["manifest"]
    v.require(
        spec["kind"] == "train"
        and spec["phase"] == meta["phase"] == "screen"
        and spec["id"] == rid
        and spec["config"] == records["config"]
        and spec["config"]["seed"] == 42
        and meta["spec"] == pins["spec"]
        and meta["name"] == rid + "/001"
        and records["closed"]["status"] == "job_succeeded"
        and records["closed"]["job_id"]
        and records["closed"]["job_id"] == records["receipt"]["job_id"],
        "wrong teacher origin",
    )
    return pins


def import_teacher(source, private, pilot):
    """Require the same dispatch lease and the same terminal ledger on both stores."""
    for root in (source, private):
        v.directory(root, True)
        v.directory(root / "results", True)
    v.require(
        not source.is_relative_to(private)
        and not private.is_relative_to(source)
        and v.TEACHER == matrix.TEACHER,
        "overlapping roots or unregistered path",
    )
    lock = v.regular(source / "dispatch.lock", True)
    v.require((private / "dispatch.lock").samefile(lock), "different scheduling lease")
    with lock.open("r+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v.active(private, pilot)
        paused = v.sha(v.regular(source / "pause"))
        pins = lineage(source, private)
        target = (private / matrix.TEACHER).parent
        expected = matrix.TEACHER_DIGEST
        spec = recipe.spec_for(recipe.design(recipe.ROSTER[0], 120), 90)
        checks = {matrix.TEACHER: expected}
        payloads = v.teacher((source / matrix.TEACHER).parent, expected, mounted=False)
        v.require(ops.check_inputs(source, pilot, spec) == checks, "wrong source")
        v.active(private, pilot)
        _teacher(payloads, target, expected)
        v.require(ops.check_inputs(private, pilot, spec) == checks, "wrong destination")
        v.active(private, pilot)
        v.require(
            v.sha(v.regular(source / "pause")) == paused
            and lineage(source, private) == pins,
            "changed teacher records",
        )
        return dict(teacher=expected, sidecar=v.SIDECAR, mirrored_records=len(pins))
