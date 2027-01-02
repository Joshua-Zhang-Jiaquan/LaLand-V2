"""One authenticated directional contrast per private training window."""

from base64 import b64encode, b64decode
from collections import Counter
from hashlib import sha256
from math import fsum
import numpy as np

from . import TARGETS, CUT, EDGE, expected, require, digest

SHAPE = (TARGETS, 2, 2, 3)


def identity(source, routes, index):
    require(
        len(source) == 3
        and all(type(x) is bytes for x in source)
        and type(index) is int
        and 0 <= index < 8,
        "bad window identity",
    )
    return digest([index, [sha256(x).hexdigest() for x in source], routes])


def _metadata(source, routes):
    y = np.frombuffer(source[0], dtype="<u4")[-TARGETS:]
    present = np.concatenate(
        [np.frombuffer(x, dtype="<u4", count=CUT) for x in source[1:]]
    )
    active = ~np.isin(y, present)
    pages = np.array(routes)
    require(pages.shape == (3, 8, 2) and pages.dtype == np.int64, "native addresses")
    hit = (pages[1:] == pages[:1] + EDGE // 16).all(-1)
    return active, (32 * hit.sum(-1)).tolist()


def encode(result, source, routes, index):
    terms, active, matches = result
    require(
        terms.dtype == np.float64
        and terms.shape == SHAPE
        and active.dtype == np.bool_
        and active.shape == (TARGETS,),
        "bad capture shape",
    )
    row = dict(
        key=identity(source, routes, index),
        numbers=b64encode(terms.astype("<f8", copy=False).tobytes()).decode("ascii"),
        hits=matches,
        count=int(active.sum()),
        work=expected(index < 2),
    )
    other, observed = decode(row, source, routes, index)
    require(
        np.array_equal(terms, other) and np.array_equal(active, observed), "roundtrip"
    )
    return row


def decode(row, source, routes, index):
    active, matches = _metadata(source, routes)
    require(
        type(row) is dict
        and set(row) == {"key", "numbers", "hits", "count", "work"}
        and type(row["numbers"]) is str
        and digest(row)
        == digest(
            dict(
                key=identity(source, routes, index),
                numbers=row["numbers"],
                hits=matches,
                count=int(active.sum()),
                work=expected(index < 2),
            )
        ),
        "changed private window",
    )
    raw = b64decode(row["numbers"], validate=True)
    require(
        b64encode(raw).decode("ascii") == row["numbers"], "changed numeric encoding"
    )
    arrays = np.frombuffer(raw, dtype="<f8").reshape(SHAPE)
    require(
        np.isfinite(arrays).all()
        and not arrays[~active, :, 1, :].any()
        and arrays[..., 2].min() >= -2e-12
        and np.max(np.abs(arrays[..., 0] - (arrays[..., 1] - arrays[..., 2]))) <= 2e-12,
        "nonfinite, conditional leakage or decomposition error",
    )
    return arrays, active


def reduce(rows, cohort):
    require(len(rows) == len(cohort) == 8, "incomplete panel")
    seen = set()
    resolved = []
    work = Counter()
    for i, (row, (source, routes, _)) in enumerate(zip(rows, cohort, strict=True)):
        resolved.append(decode(row, source, routes, i))
        work.update(row["work"])
        seen.add(source[0][-4 * TARGETS :])
    require(len(seen) == 8, "duplicate targets")
    values = np.stack([a for a, b in resolved])
    active = np.stack([b for a, b in resolved])
    mismatch = abs(values[..., 0] - (values[..., 1] - values[..., 2])).max()
    summary = []
    for k in (0, 1):
        x = values[k::2].reshape(-1, 2, 2, 3)
        means = np.array(
            [fsum(column) / len(x) for column in x.reshape(len(x), -1).T]
        ).reshape(2, 2, 3)
        summary.append(
            dict(
                absent=int(active[k::2].sum()),
                levels=means.tolist(),
                historical_rows=np.sum([r["hits"] for r in rows[k::2]], 0).tolist(),
            )
        )
    return dict(
        cases=summary,
        work=dict(work),
        worst_identity=float(mismatch),
        min_kl=float(values[..., 2].min()),
    )
