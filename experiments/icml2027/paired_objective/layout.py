"""CPU admission tests for generated, ordinary causal four-prompt examples.

This validates the observable token layout. The caller must independently verify
training provenance, label semantics, identical masks and isolation of supervision.
Never pass the result into the model's predictive path.
"""

from array import array
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
import sys


@dataclass(frozen=True)
class Layout:
    width: int
    prediction: int
    first_gap: int
    second_gap: int
    owners: tuple[int, ...]
    choices: tuple[int, ...]
    prefix_order_sha256: str


def need(ok):
    if not ok:
        raise ValueError("invalid remote four-way training layout")


def verify(rows, *, positions, prediction, gap, owners, vocabulary):
    """Check a common first divergence and exactly two crossed one-token edits.

    rows include teacher-forcing targets. The shared template starts at zero,
    with no packing resets. The two edit positions are ordered by axis, not time.
    gap is a strict minimum number of *intervening* positions. Only the last
    approved width has room for a 262,144 minimum. No trailing token is used as a feature.
    """
    need(sys.byteorder == "little" and array("I").itemsize == 4)
    need(type(rows) in (list, tuple) and len(rows) == 4)
    need(all(type(row) is array and row.typecode == "I" for row in rows))
    need(type(vocabulary) is int and 4 <= vocabulary <= 2**32)
    width = len(rows[0])
    need(
        width in (16384, 65536, 131072, 262144, 524288)
        and all(len(r) == width and max(r) < vocabulary for r in rows)
    )
    need(
        type(prediction) is int
        and 0 < prediction < width
        and type(gap) is int
        and gap >= 0
    )
    need(
        type(owners) is tuple
        and len(owners) == 4
        and all(type(i) is int and 0 <= i < 8 for i in owners)
        and len(set(owners)) == 4
    )
    need(
        type(positions) is tuple
        and len(positions) == 2
        and all(type(t) is int and 0 <= t < prediction - gap - 1 for t in positions)
    )
    p, q = positions
    need(p != q)
    x0, x1, x2, x3 = (r[p] for r in rows)
    y0, y1, y2, y3 = (r[q] for r in rows)
    need(x0 == x1 and x2 == x3 and x0 != x2 and y0 == y2 and y1 == y3 and y0 != y1)
    left, right = sorted((p, q))
    for i, j in ((0, left), (left + 1, right), (right + 1, prediction)):
        need(all(rows[0][i:j] == r[i:j] for r in rows[1:]))
    labels = tuple(r[prediction] for r in rows)
    need(len(set(labels)) == 4)
    # This private digest binds the join only, never the source or the answer semantics.
    digest = sha256(pack("<13Q", width, prediction, gap, p, q, *owners, *labels))
    for r in rows:
        digest.update(memoryview(r)[:prediction])
    return Layout(
        width,
        prediction,
        prediction - p - 1,
        prediction - q - 1,
        owners,
        labels,
        digest.hexdigest(),
    )
