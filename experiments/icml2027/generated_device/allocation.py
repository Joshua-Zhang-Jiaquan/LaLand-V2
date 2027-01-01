"""Read-only checks for the one synthetic D2 allocation after all four readers.

The caller authenticates scheduler responses, prices, cutoff, receipts and the
full ledger before calling this check. It gives no permission to create work.
"""

from math import isfinite

from qr7_capacity import ACTIVE, TERMINAL, KEYS, BEGIN, END, WIDTH, PER_GROUP
from .entry import ARMS, RID, require

SLOT = RID + "/001"
FINAL = frozenset(f"iterative-v4-{arm.lower()}-s42/011" for arm in ARMS)


def _name(value):
    return type(value) is str and bool(value) and value.strip() == value


def scope(raw, *, final, qr7, now, external, diagnostic=None):
    """Account all active slots, including any independent project workload.

    With no diagnostic receipt require a completely empty original pool. With
    a receipt require exactly that one ledger key and scheduler identity. A
    completed or failed diagnostic still consumes its measured time. The
    caller must reconcile those charges separately from this capacity check.
    """
    require(
        type(now) is int
        and 0 < now < 2**63
        and type(external) is int
        and external in (0, WIDTH)
        and type(final) is dict
        and final.keys() == FINAL
        and type(qr7) is dict
        and qr7.keys() == KEYS
        and (diagnostic is None or _name(diagnostic))
        and type(raw) is dict
        and type(raw.get("states")) is dict,
        "incomplete scope",
    )
    states = raw["states"]
    expected = {**final, **qr7}
    if diagnostic is not None:
        expected[SLOT] = diagnostic
    require(expected.keys() <= states.keys(), "missing scheduler receipt")
    require(
        not any(
            k.startswith(RID + "/") and (k != SLOT or diagnostic is None)
            for k in states
            if _name(k)
        ),
        "unexpected synthetic attempt",
    )
    seen = set()
    running = worker = temporary = 0
    for key, row in states.items():
        require(_name(key) and type(row) is dict, "bad receipt")
        jid, status, hours = (row.get(k) for k in ("id", "status", "hours"))
        require(
            _name(jid)
            and jid not in seen
            and jid == expected.get(key, jid)
            and _name(status)
            and status in ACTIVE | TERMINAL
            and type(hours) in (float, int)
            and 0 <= hours < 2**63
            and isfinite(hours),
            "unbound, inconsistent or repeated receipt",
        )
        seen.add(jid)
        if key in final:
            require(
                status == "job_succeeded" and hours > 0, "unfinished original reader"
            )
        if status in TERMINAL:
            continue
        cards = row.get("gpu_count", WIDTH)
        require(type(cards) is int and cards == WIDTH, "wrong live allocation size")
        if key in qr7:
            require(BEGIN <= now < END, "expired QR7 allocation")
            temporary += WIDTH
        else:
            require(key == SLOT and diagnostic == jid, "other original commitment")
            worker += WIDTH
        if status == "job_running":
            running += WIDTH
    total = worker + temporary
    expected_counts = dict(
        committed=total + external,
        research_committed=total,
        research_running=running,
        other_group_commitments=external,
    )
    require(
        all(
            type(raw.get(k)) is int and raw[k] == v for k, v in expected_counts.items()
        ),
        "unreconciled service counts",
    )
    reserve = WIDTH if diagnostic is None else 0
    require(
        temporary <= PER_GROUP
        and worker + reserve <= WIDTH
        and total + reserve <= (2 if BEGIN <= now < END else 1) * PER_GROUP,
        "allocation ceiling",
    )
    return dict(
        original=worker,
        qr7=temporary,
        running=running,
        service=total + external,
        independent=external,
        total=total,
        with_proposal=total + reserve,
    )
