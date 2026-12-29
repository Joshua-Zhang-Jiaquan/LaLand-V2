"""Account for peer restarts while retaining immutable training releases."""

from contextlib import contextmanager

from ops import controller as ops
from ops.controller import require, save, read

ACTIVE = tuple(dict.fromkeys((*ops.ACTIVE, "job_restarting")))
TERMINAL = ops.TERMINAL


def committed(j):
    return j["status"] in ACTIVE and (
        j["project_id"] == ops.PROJECT
        or j["logic_compute_group_id"] == ops.GROUP
        or j["name"].startswith(("laland-v2-", "lalaland-bf16-"))
    )


def reconcile_commitments(private, jobs, *, persist=False, lookup=None):
    """Recheck previously visible jobs before releasing their cards.

    A filtered list may briefly omit a job between attempts. Only a
    terminal scheduler receipt frees that commitment in this case.
    """
    require(type(persist) is bool, "invalid persistence flag")
    q = ops.q if lookup is None else lookup
    path = private / "observed-commitments.json"
    require(not path.is_symlink(), "unsafe commitment inventory")
    known = read(path) if path.exists() else {}
    require(
        type(known) is dict
        and all(type(k) is str and k and type(n) is int and n > 0 for k, n in known.items()),
        "invalid commitment inventory",
    )
    for jid, cards in known.items():
        if jid not in jobs:
            jobs[jid] = q("GetJob", dict(job_id=jid))
        job = jobs[jid]
        require(job["job_id"] == jid, "changed job identity")
        if job["status"] not in TERMINAL:
            require(
                committed(job) and int(job["gpu_count"]) >= cards,
                "unresolved scheduler commitment",
            )
    active = {jid: int(j["gpu_count"]) for jid, j in jobs.items() if committed(j)}
    require(all(n > 0 for n in active.values()), "invalid accelerator count")
    if persist and active != known:
        save(path, active)


@contextmanager
def installed(private, *, persist=True):
    """Use in one controller process. The underlying CLI owns the dispatch lock.

    Add the restart filter before the first query. Recover missing prior jobs
    inside the same list operation so the original cap and phase checks see them.
    Never install this policy in a training worker.
    """
    require(type(persist) is bool, "invalid persistence flag")
    original, active = ops.list_mine, ops.ACTIVE
    require(not getattr(original, "_guarded", False), "nested scheduler guard")

    def list_mine(req, active_only=True):
        jobs = original(req, active_only=active_only)
        if active_only:
            reconcile_commitments(private, jobs, persist=persist)
        return jobs

    list_mine._guarded = True
    try:
        ops.ACTIVE = ACTIVE
        ops.list_mine = list_mine
        yield
    finally:
        ops.list_mine, ops.ACTIVE = original, active


def account(private, template, pilot):
    """The caller owns the original dispatch lock."""
    with installed(private):
        return ops.account(private, template, pilot)
