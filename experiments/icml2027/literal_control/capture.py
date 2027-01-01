"""Score the fixed rule only if all eight development commitments verify."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from data import Bundle
import evaluate
from evaluation import development as dev
from donor_65 import members
from within_width import analysis as within
from . import (
    WIDTH,
    STEPS,
    DESIGN,
    RELEASE,
    HERE,
    LANGS,
    digest,
    geometry,
    grade,
    need,
    validate_levels,
)
from collections import Counter


def inputs(root, pins):
    receipts = within.report()
    ref = None
    for step in STEPS:
        public, _ = within._public(step, WIDTH, receipts)
        need(digest(within.EVIDENCE / f"windows-{step}.json") == pins[str(step)])
        reports = within._read(root, step, WIDTH, receipts, public)
        for arm in within.ARMS:
            trials = reports[arm]["trials"]
            meta = [(r["domain"], r["id"], r["source"], r["gap"]) for r in trials]
            if ref is None:
                ref = meta
            need(meta == ref)
    return ref


def read_case(doc, i, j, w):
    x, y, pos = dev.probe(doc, WIDTH, j, 4200 + i * 100 + j)
    need(x.shape == (4, WIDTH - 32) and y.shape == (4, 4))
    packed = np.ascontiguousarray(x, dtype="<u4")
    need(
        w == (LANGS[i], j, sha256(packed.tobytes()).hexdigest(), WIDTH - 40 - pos - 12)
    )
    need(pos == 128 * ((2 * (j % 10) + 1) * (WIDTH // 256 - 3) // 20))

    def keys(a, b):
        return np.array_equal(a, b)

    need(keys(x[0, -8:], x[1, -8:]) and keys(x[2, -8:], x[0, -8:]))
    for t in (0, 2, 3):
        need(
            keys(x[t, pos : pos + 8], x[0, -8:])
            and keys(x[t, pos + 8 : pos + 12], y[0])
        )
    need(keys(x[1, pos : pos + 12], doc[pos : pos + 12]))
    for t in (2, 3):
        need(keys(x[t, -128:-120], x[0, -8:]) and keys(x[t, -120:-116], y[2]))
        need(keys(x[t, -256:-248], x[3, -8:]) and keys(x[t, -248:-244], y[3]))
    return tuple(a.tobytes() for a in packed), tuple(
        np.asarray(v, dtype="<u4").tobytes() for v in y
    )


def run(root, pilot, first, last):
    pins = dict(zip(map(str, STEPS), (first, last), strict=True))
    need(digest(HERE / "DESIGN.md") == DESIGN)
    need(dev.probe is evaluate.probe)
    need(
        digest(Path(evaluate.__file__))
        == "99705f62ba099ae76f1b6d44e5f318c528c2f3ae0fa7ada03dd1cf9be0ae5c38"
    )
    need(
        digest(Path(dev.__file__))
        == "75329c2ecbbb9f46e889e628ebd5e279ff7d73fec1600b713b86d0b5e3d1f955"
    )
    need(members.RELEASE == dev.LONG_DEV == RELEASE)
    expected = inputs(root, pins)
    _, _, groups, _ = members.inventory(pilot)
    bundle = Bundle(pilot / "long-dev")
    scores = {str(t): {lang: Counter() for lang in LANGS} for t in (4096, WIDTH)}
    for i, indices in enumerate(groups):
        need(len(indices) == 20)
        for j, src in enumerate(indices):
            x, y = read_case(bundle.x[src], i, j, expected[20 * i + j])
            for t, by_lang in scores.items():
                by_lang[LANGS[i]].update(grade(x, y, int(t)))
    for table in scores.values():
        for v in table.values():
            validate_levels(dict(v), 20)
        table["all"] = dict(
            Counter({k: sum(v[k] for v in table.values()) for k in table[LANGS[0]]})
        )
        validate_levels(table["all"], 40)
    return dict(
        protocol=DESIGN,
        split="development",
        release=RELEASE,
        windows=pins,
        distances=geometry(),
        scores=scores,
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot"):
        p.add_argument("--" + k, required=True, type=Path)
    for k in ("profile", "last"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            run(args.root, args.pilot, args.profile, args.last),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
