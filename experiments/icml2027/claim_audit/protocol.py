"""Validate public registration and custodial metadata before any lazy private read."""

from datetime import datetime
import hashlib
import math
from pathlib import Path

from controls import meter
from data import check
from confirmation import contract as co
from confirmation.review import grid_id
from evaluation import serving
from evaluation.long_context import digest, is_hash

VERSION = "controlled-distance-and-cost-v1"
LIMIT = 256
TEXT_VOCAB = 248070
GRID = tuple((n, b) for n in serving.CAPS for b in (1, 8))


def analysis_id():
    files = {p.name: p for p in Path(__file__).parent.glob("*.py")}
    files["controls/meter.py"] = Path(meter.__file__)
    return digest(
        dict(
            local={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
            paired=co.analysis_id(),
        )
    )


def keys(obj, names):
    check(type(obj) is dict and obj.keys() == set(names), "unexpected record shape")


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def integer(x, minimum=0):
    return type(x) is int and minimum <= x < (1 << 63)


def tokens(x, n):
    check(
        type(x) is list and len(x) == n and all(type(v) is int and 0 <= v < TEXT_VOCAB for v in x),
        "invalid text IDs",
    )
    return x


def utc(x):
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    check(type(x) is str and len(x) == 20, "UTC instant required")
    try:
        t = datetime.strptime(x, fmt)
    except ValueError:
        raise ValueError("invalid UTC instant") from None
    check(t.strftime(fmt) == x, "noncanonical instant")
    return t


def workload(spec):
    """Rebuild the fixed-block-serving-v1 commitment without inspecting any tokens."""
    keys(spec, ("span", "batch", "full", "target", "width", "seed", "warmups", "repeats"))
    n, b = spec["span"], spec["batch"]
    check(
        all(integer(spec[k], 1) for k in ("span", "batch", "width", "warmups", "repeats"))
        and integer(spec["seed"])
        and spec["width"] <= LIMIT
        and (n, b) in GRID
        and all(is_hash(spec[k]) for k in ("full", "target")),
        "invalid serving workload",
    )
    seeds = tuple((spec["seed"] + 1000003 * i) % (1 << 32) for i in range(b))
    return digest(
        dict(
            version=serving.VERSION,
            full=spec["full"],
            target=spec["target"],
            batch=b,
            span=n,
            limit=LIMIT,
            seeds=seeds,
            warmups=spec["warmups"],
            repeats=spec["repeats"],
        )
    )


def verify_intent(intent, *, published, upstream, registered, handoff):
    """Only public commitments and the independently approved selection receipt are required."""
    keys(
        intent,
        (
            "version",
            "analysis",
            "registered",
            "declared_at",
            "fixture",
            "hardware",
            "efficient",
            "operator",
            "workloads",
        ),
    )
    check(not set(upstream).intersection(co.PRIVATE_PINS), "expected a case-free proposal")
    seeds = co.verify_intent(upstream, registered=registered)
    check(
        is_hash(published)
        and digest(intent) == published
        and intent["version"] == VERSION
        and intent["analysis"] == analysis_id()
        and intent["registered"] == registered
        and type(intent["fixture"]) is bool
        and all(is_hash(intent[k]) for k in ("operator", "hardware")),
        "unregistered audit",
    )
    utc(intent["declared_at"])
    pair = {k: upstream[k] for k in co.ROLES}
    if upstream["stage"] == "confirmation":
        check(
            digest(handoff) == upstream["selection"] and handoff["selected"] == pair,
            "missing development selection",
        )
    else:
        check(
            digest(handoff) == upstream["previous"]
            and handoff["selection"] == upstream["selection"]
            and handoff["transfer"] == pair
            and handoff["approved_for_transfer"] is True
            and handoff["stage"] == "confirmation"
            and all(is_hash(handoff[k]) for k in ("protocol", "review_sha256")),
            "missing transfer approval",
        )
    settings = upstream["serving"]
    eff = intent["efficient"]
    keys(eff, ("source", "parameters", "rounds", "decoder", "region_metric"))
    check(
        is_hash(eff["source"])
        and integer(eff["parameters"], 1)
        and integer(eff["rounds"])
        and eff["rounds"] == 1
        and eff["decoder"] in ("ar", "diffusion")
        and eff["region_metric"] in ("coarse_top4", "shortlist_induced_top4", "unavailable")
        and (settings["efficient"] != upstream["control"] or eff == upstream["models"]["control"]),
        "unregistered efficient architecture",
    )
    keys(intent["workloads"], (str(s) for s in seeds))
    for specs, seed in ((intent["workloads"][str(s)], str(s)) for s in seeds):
        check(type(specs) is list and len(specs) == len(GRID), "incomplete serving design")
        rows = [dict(**spec, workload=workload(spec)) for spec in specs]
        check(
            tuple((r["span"], r["batch"]) for r in rows) == GRID
            and grid_id(rows) == settings["grids"][seed],
            "changed serving design",
        )
    return seeds


def preflight(
    intent, *, published, lock, registered, expected, handoff, seal, sealed, receipt, audited
):
    """All three sidecar pins and both original confirmation pins are supplied independently."""
    public = {k: v for k, v in lock.items() if k not in co.PRIVATE_PINS}
    seeds = verify_intent(
        intent, published=published, upstream=public, registered=registered, handoff=handoff
    )
    co.verify_lock(lock, registered=registered, expected=expected)
    keys(seal, ("published", "lock", "sealed_at", "custodian", "targets_sha256"))
    keys(
        receipt,
        (
            "sealed",
            "evidence",
            "outputs_sha256",
            "started_at",
            "completed_at",
            "reviewed_at",
            "reviewer",
        ),
    )
    check(
        is_hash(sealed)
        and digest(seal) == sealed
        and seal["published"] == published
        and seal["lock"] == expected
        and is_hash(audited)
        and digest(receipt) == audited
        and receipt["sealed"] == sealed
        and all(
            is_hash(x)
            for x in (
                seal["custodian"],
                seal["targets_sha256"],
                receipt["reviewer"],
                receipt["evidence"],
                receipt["outputs_sha256"],
            )
        )
        and len({intent["operator"], seal["custodian"], receipt["reviewer"]}) == 3,
        "unverified custody chain",
    )
    check(
        utc(intent["declared_at"])
        < utc(seal["sealed_at"])
        < utc(receipt["started_at"])
        < utc(receipt["completed_at"])
        < utc(receipt["reviewed_at"]),
        "custody chronology",
    )
    return seeds
