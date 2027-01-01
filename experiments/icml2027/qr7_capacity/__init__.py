"""Account for the four temporary QR7 reservations independently of reader slots."""

from math import isfinite
import re

BEGIN = 1798766160  # 2027-01-01 01:16:00 UTC
END = 1798938960  # 2027-01-03 01:16:00 UTC
WIDTH = 8
PER_GROUP = 32
KEYS = frozenset(f"qr7-{arm}/001" for arm in ("f1", "f2", "h1", "h2"))
READER = re.compile(r"iterative-v4-(f1|f2|h1|h2)-s42/(?:00[5-9]|01[01])")
ACTIVE = frozenset(
    (
        "job_running",
        "job_creating",
        "job_pending",
        "job_queuing",
        "job_scheduling",
        "job_starting",
        "job_stopping",
        "job_restarting",
    )
)
TERMINAL = frozenset(("job_stopped", "job_succeeded", "job_failed", "job_abnormal"))


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _name(value):
    return type(value) is str and bool(value) and value.strip() == value


def split(snapshot, pinned, *, now, adding=0):
    """Check an authenticated, complete observation. Never modify its states or cost.

    The caller must first authenticate each request, its ledger key and job ID,
    the live service inventory, and the single-node eight-card shape. This
    function accepts no new QR7 jobs and can reserve at most one reader slot.
    """
    _require(type(now) is int and 0 < now < 2**63, "invalid UTC second")
    _require(type(adding) is int and adding in (0, WIDTH), "invalid requested size")
    _require(
        type(pinned) is dict
        and set(pinned) == KEYS
        and all(_name(v) for v in pinned.values())
        and len(set(pinned.values())) == 4,
        "expected exactly four independent QR7 identities",
    )
    _require(
        type(snapshot) is dict
        and type(snapshot.get("states")) is dict
        and type(snapshot.get("committed")) is int
        and KEYS <= set(snapshot["states"]),
        "incomplete commitment inventory",
    )
    primary, qr7 = 0, 0
    ids, readers = set(), set()
    for key, row in snapshot["states"].items():
        _require(_name(key) and type(row) is dict, "malformed ledger entry")
        jid, status, hours = (row.get(k) for k in ("id", "status", "hours"))
        _require(
            _name(jid)
            and jid not in ids
            and _name(status)
            and status in ACTIVE | TERMINAL
            and type(hours) in (float, int)
            and 0 <= hours < 2**63
            and isfinite(hours),
            "missing, duplicated or invalid job evidence",
        )
        ids.add(jid)
        if key in KEYS:
            _require(jid == pinned[key], "different QR7 receipt")
        if status in TERMINAL:
            continue
        cards = row.get("gpu_count", WIDTH)
        _require(type(cards) is int and cards == WIDTH, "wrong live allocation size")
        if key in KEYS:
            _require(BEGIN <= now < END, "outside the QR7 window")
            qr7 += WIDTH
        else:
            match = READER.fullmatch(key)
            _require(
                match is not None and match[1] not in readers,
                "unrecognized active peer",
            )
            readers.add(match[1])
            primary += WIDTH

    total = primary + qr7
    _require(total == snapshot["committed"], "unaccounted or missing commitment")
    limit = 2 * PER_GROUP if BEGIN <= now < END else PER_GROUP
    _require(
        qr7 <= PER_GROUP and primary + adding <= PER_GROUP and total + adding <= limit,
        "insufficient original or combined capacity",
    )
    return dict(
        primary=primary,
        qr7=qr7,
        total=total,
        available=PER_GROUP - primary,
        after=total + adding,
    )
