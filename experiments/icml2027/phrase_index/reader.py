"""Frozen support and signature decisions. No input beyond the clean prefixes."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os
import stat

import numpy as np

ARMS = ("P0R0", "P0R1", "P1R0", "P1R1")
CONTEXTS = ("short", "neutral", "crowded")
METERS = (
    "lexical_bytes",
    "bridge_bytes",
    "allocated_raw_bytes",
    "used_raw_bytes",
    "posting_slots",
    "count_reads",
    "staged_pages",
    "lexical_updates",
    "bridge_updates",
    "verification_pairs",
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Read:
    route: object
    use: bool
    ids: tuple
    accept: bool


def _safe(path, digest):
    need(isinstance(path, Path) and path.resolve() == path and path.is_file(), "invalid input")
    meta = path.stat()
    need(
        meta.st_uid == os.geteuid()
        and meta.st_nlink == 1
        and stat.S_IMODE(meta.st_mode) & 0o077 == 0
        and 0 < meta.st_size <= 16 << 20
        and sha256(path.read_bytes()).hexdigest() == digest,
        "changed fit",
    )


def frozen(a, source, prior):
    """Only the private, previously fixed tables are required. Never open a data root."""
    from signature_dev import worker as earlier

    for path in (a.selector, a.gate_a, a.gate_b):
        need(not path.is_relative_to(earlier.packets.ROOT), "private artifact required")
        _safe(path, source["selector"] if path == a.selector else source["gate"])
    state, model, gate = earlier.trial.frozen(
        a.gate_a,
        a.gate_b,
        source["gate"],
        earlier.fit,
        earlier.packets.identity(earlier.fit),
        earlier.packets.ROOT,
    )
    need(
        state["totals"] == prior["fit"] and state["calibration"] == prior["calibration"],
        "different training fit",
    )
    obs = earlier.decisions.Observer(earlier.mix.Frozen(a.selector), model, gate)
    return obs, earlier.independent._decider(state)


def validate(prefix, route):
    for pair in (route.lexical, route.bridge, route.protected):
        need(
            len(pair) == 2
            and len(set(pair)) == 2
            and 0 <= min(pair) <= max(pair) < len(prefix) // 16 - 1,
            "invalid pair",
        )
    need(route.lexical[0] == route.protected[0], "unstable first page")
    m = route.work
    need(
        set(m) == set(METERS) and all(type(t) is int and t >= 0 for t in m.values()), "invalid work"
    )
    need(
        (m["lexical_bytes"], m["bridge_bytes"], m["allocated_raw_bytes"], m["used_raw_bytes"])
        == (2 << 20, 6 << 20, 2 << 20, prefix.nbytes),
        "different storage",
    )
    need(
        30 <= m["posting_slots"] - len(route.postings) <= 62
        and m["count_reads"] <= 30
        and 4 + len(route.candidates) <= m["staged_pages"] <= 4 + len(route.candidates) + 62,
        "work bound",
    )


def nominate(prefix, split):
    from .index import choices
    from .oracle import check

    need(
        prefix.ndim == 1
        and prefix.dtype == np.dtype("<i4")
        and len(prefix) in (4064, 16352)
        and not prefix.flags.writeable
        and 0 <= prefix.min() <= prefix.max() < 248070,
        "prefix",
    )
    out = choices(prefix, split=split)
    need(tuple(out) == ARMS, "changed arm order")
    check(prefix, out)
    for arm, route in out.items():
        validate(prefix, route)
        need(
            len(route.postings) == (62 if arm[1] == "0" else 55)
            and route.work["verification_pairs"]
            == (0 if arm[-1] == "0" else 81 * len(route.candidates)),
            "ranker work",
        )
    return out


def item(prefix, route):
    pages = prefix.reshape(-1, 16)
    return (
        pages[-1].astype(np.int64),
        pages[list(route.protected)].astype(np.int64),
        np.array(route.protected, dtype=np.int64),
    )


def support(obs, decide, items):
    """Batch only the same three fields used by the unchanged support selector."""
    need(not obs.traces and len(items) > 0, "unexpected history")
    _, top, use = obs.address(items)
    flags = obs.traces.pop()[-1]
    need(not obs.traces and tuple(use.shape) == (len(items),), "invalid decisions")
    answers = []
    for data, ids, both, flag in zip(items, top.tolist(), use.tolist(), flags, strict=True):
        need(
            type(both) is bool
            and len(ids) == 4
            and all(type(i) is int and (i == -1 or i in data[1][: 1 + both]) for i in ids),
            "proposal outside retained pages",
        )
        need(
            decide(list(flag.key), ids) == int(flag.affine) + 2 * int(flag.lookup)
            and flag.eligible == (-1 not in ids)
            and (not flag.lookup or flag.seen and flag.eligible),
            "lookup mismatch",
        )
        answers.append((both, tuple(ids), bool(flag.lookup)))
    return answers


def predict(prefixes, frozen_pair, *, split):
    """Finish decisions for the entire batch before the caller grades any label."""
    routes = [nominate(x, split) for x in prefixes]
    items = [
        item(x, route) for x, row in zip(prefixes, routes, strict=True) for route in row.values()
    ]
    answers = iter(support(*frozen_pair, items))
    out = [{k: Read(v, *next(answers)) for k, v in row.items()} for row in routes]
    need(next(answers, None) is None, "extra decisions")
    return out
