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


def _size(value):
    require(type(value) in (int, str) and str(value).isdecimal(), "invalid accelerator count")
    return int(value)


class _Inventory(dict):
    """The pinned controller merges pilot and ledger observations into this object."""

    def __setitem__(self, jid, row):
        require(row["job_id"] == jid, "changed observed job identity")
        if jid in self and committed(self[jid]):
            require(
                committed(row) and _size(row["gpu_count"]) >= _size(self[jid]["gpu_count"]),
                "conflicting live commitment, refresh the inventory",
            )
        super().__setitem__(jid, row)


def _checked_query(query):
    total, seen = None, set()

    def call(op, params):
        nonlocal total
        reply = query(op, params)
        if op == "GetJob":
            require(reply["job_id"] == params["job_id"], "changed job identity")
        if op != "ListJobs" or "status_list" not in params:
            return reply
        page = params["PageNumber"]
        if page == 1:
            total = _size(reply["total"])
            seen.clear()
        rows = reply["jobs"] or []
        width = params["page_size"]
        require(
            total == _size(reply["total"])
            and len(seen) == (page - 1) * width
            and len(rows) == min(width, total - len(seen)),
            "incomplete active inventory",
        )
        for row in rows:
            jid = row["job_id"]
            require(
                type(jid) is str and jid and jid not in seen and row["status"] in ACTIVE,
                "duplicate or unknown active job",
            )
            seen.add(jid)
        return reply

    return call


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
                committed(job) and _size(job["gpu_count"]) >= cards,
                "unresolved scheduler commitment",
            )
    require(
        all(j["job_id"] == jid and j["status"] in ACTIVE + TERMINAL for jid, j in jobs.items()),
        "unexpected inventory identity or state",
    )
    active = {jid: _size(j["gpu_count"]) for jid, j in jobs.items() if committed(j)}
    require(all(n > 0 for n in active.values()), "invalid accelerator count")
    if persist and active != known:
        save(path, active)
    # A terminal cache must never mask a restarted allocation. A fresh query
    # distinguishes a stale list from a reopened job. Both require a new snapshot.
    if active:
        for record in (private / "ledger").glob("*/*/closed.json"):
            jid = read(record)["job_id"]
            if jid in active:
                latest = q("GetJob", dict(job_id=jid))
                require(latest["job_id"] == jid, "changed job identity")
                require(latest["status"] in TERMINAL, "active job conflicts with terminal cache")
                raise ValueError("job closed during inventory, refresh before admission")


@contextmanager
def installed(private, *, persist=True):
    """Use in one controller process. The underlying CLI owns the dispatch lock.

    Add the restart filter before the first query. Recover missing prior jobs
    inside the same list operation so the original cap and phase checks see them.
    Never install this policy in a training worker.
    """
    require(type(persist) is bool, "invalid persistence flag")
    original, active, query = ops.list_mine, ops.ACTIVE, ops.q
    require(not getattr(original, "_guarded", False), "nested scheduler guard")

    original_eligible = ops.eligible
    inventory = None

    def list_mine(req, active_only=True):
        nonlocal inventory
        if active_only:
            inventory = None
        jobs = original(req, active_only=active_only)
        if active_only:
            reconcile_commitments(private, jobs, persist=persist)
            inventory = _Inventory(jobs)
            return inventory
        return jobs

    def eligible(snapshot, spec):
        # The controller's 'states' contains only jobs that have a local
        # ledger entry or a pilot receipt. Check the live names as well.
        original_eligible(snapshot, spec)
        require(inventory is not None, "missing guarded live inventory")
        stem = "laland-v2-ic27-" + spec["id"]
        for job in inventory.values():
            if not committed(job):
                continue
            name = job["name"]
            suffix = name.removeprefix(stem + "-")
            require(
                name != stem and not (suffix != name and suffix.isdecimal()),
                "active scheduler job for the same experiment, reconcile before dispatch",
            )

    list_mine._guarded = True
    try:
        ops.ACTIVE = ACTIVE
        ops.q = _checked_query(query)
        ops.list_mine = list_mine
        ops.eligible = eligible
        yield
    finally:
        ops.eligible = original_eligible
        ops.list_mine, ops.ACTIVE, ops.q = original, active, query


def account(private, template, pilot):
    """The caller owns the original dispatch lock."""
    with installed(private):
        return ops.account(private, template, pilot)
