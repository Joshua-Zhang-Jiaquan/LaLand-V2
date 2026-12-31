"""Two pinned training packets. No case loading from evaluation sources."""

import hashlib
import json
from collections import Counter

import numpy as np

from bridge_probe import training as bundles
from . import check

PACKETS = (
    (
        "screen",
        "screen",
        "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1",
    ),
    (
        "part-00129",
        "early",
        "5538bdf4b2f9c67a06e788daee9c76e9c350e297dca41058a56fa943d09f3171",
    ),
)
SIZES = (256, 128)


def key(cohort, index):
    return hashlib.sha256(f"copy-state-42/{cohort}/{index}".encode()).digest()


def select(rows, cohort, n):
    eligible = [i for i, r in enumerate(rows) if r["task"] == "plain"]
    check(
        len(eligible) == 3072
        and all(
            not rows[i]["answers"] and not rows[i].get("annotations") for i in eligible
        ),
        "wrong plain training population",
    )
    return sorted(eligible, key=lambda i: key(cohort, i))[:n]


def unique(documents):
    inputs, targets = set(), set()
    result = []
    for x in documents:
        check(
            x.dtype == np.dtype("<u4") and x.shape == (16384,) and x.max() < 248070,
            "invalid training row",
        )
        a, b = (hashlib.sha256(part).hexdigest() for part in (x, x[-256:]))
        check(a not in inputs and b not in targets, "training overlap")
        inputs.add(a)
        targets.add(b)
        result.append(a)
    return hashlib.sha256("".join(result).encode()).hexdigest()


def sample(training_root):
    root = bundles._root(training_root)
    check(tuple(bundles._RELEASES[:2]) == PACKETS, "unexpected training source")
    observed, parts = [], []
    for (name, cohort, h), n in zip(PACKETS, SIZES, strict=True):
        release = bundles._manifest(root, name, h)
        p = root / name
        rows = json.loads(bundles._verified(p / "rows.json", release["rows"]))
        check(
            len(rows) == 4096 and Counter(r["task"] for r in rows) == release["tasks"],
            "training release mismatch",
        )
        choice = select(rows, cohort, n)
        source = bundles._tokens(p / "tokens.u32", release["tokens"])
        rows = source[choice].copy()
        rows.flags.writeable = False
        parts.append(rows)
        observed.extend(rows)
    check(len(observed) == sum(SIZES), "incomplete sample")
    return tuple(parts), unique(observed)
