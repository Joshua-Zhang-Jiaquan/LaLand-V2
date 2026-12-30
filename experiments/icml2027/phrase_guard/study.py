"""Two-entry phrase checks on committed synthetic IDs, without trained weights."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from layout_transfer import panel as base
from layout_transfer.panel import require
from phrase_index import panel
from posting_check import fixtures

from .reader import ARMS, check, read

HERE = Path(__file__).resolve().parent
DESIGN = "929735113ab4d05570548c0ee87b9ea6ded053785edcc89281a1f50fb080675b"
EXTENSION = "10470f0715cf11750c6be6941e875e3f2d66fa703196f0e4f995ced2a83fd023"
SOURCES = {
    "phrase_guard": ("reader", "study", "matching", "guard", "oracle"),
    "bridge_probe": ("index", "conditional"),
    "posting_check": ("guard", "fixtures"),
    "layout_transfer": ("panel", "score"),
    "phrase_index": ("panel", "oracle"),
}
CONTEXTS = ("short", "neutral", "crowded")
SUPPLIED = ("direct", "rival", "revision", "stale_first")
SEED = 20261230
DRAWS = 10_000


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def identify():
    require(__debug__ and digest((HERE / "DESIGN.md").read_bytes()) == DESIGN, "design mismatch")
    raw = (HERE.parent / "phrase_index/commitments.json").read_bytes()
    require(digest(raw) == EXTENSION, "unregistered extension")
    source = {}
    for package, files in SOURCES.items():
        for name in ("__init__", *files):
            key = package if name == "__init__" else package + "." + name
            relative = package + "/" + name + ".py"
            path = HERE.parent / relative
            module = sys.modules.get(__name__ if key == "phrase_guard.study" else key)
            require(module and Path(module.__file__).resolve() == path, "mixed source")
            source[relative] = digest(path.read_bytes())
    spec = dict(
        schema="phrase-check-synthetic-v1",
        split="synthetic-development",
        design=DESIGN,
        implementation=digest(encode(source)),
        manifest=base.PIN,
        extension=EXTENSION,
        arms=ARMS,
        seed=SEED,
        draws=DRAWS,
        resampling="whole-family",
        training=False,
        eligible=False,
    )
    return spec, json.loads(raw)


def tally(row, verdict, address=None, label=None):
    """One check per prompt even on a route abstention. Source-supplied checks have no address."""
    row["cases"] += 1
    row["proposals"] += int(verdict is not None)
    for key in ("probes", "pair_rows", "pair_pages", "rows", "one_pages", "two_pages"):
        value = getattr(verdict, key) if verdict is not None else 0
        row[key] += value
        row["max_" + key] = max(row["max_" + key], value)
    for i in range(1, 5):
        row["minimum_" + str(i)] += int(verdict is not None and min(4, verdict.minimum) == i)
    for i, name in enumerate(ARMS):
        active = verdict is not None and verdict.accepts[i]
        row[name + "_accepted"] += int(active)
        if label is not None:
            require((address is None) == (verdict is None), "missing proposal")
            missing = label.condition in base.MISSING
            row[name + "_correct"] += int(active and not missing and address == label.answer)
            row[name + "_stale"] += int(active and address == label.old)
            row[name + "_unsupported"] += int(active and missing)
            row[name + "_foil"] += int(active and address == label.removed_foil)


def generated():
    row, names = Counter(), set()
    for case in fixtures.cases():
        require(case.name not in names, "duplicate fixture")
        names.add(case.name)
        index = ConditionalIndex().extend(case.prefix)
        tally(row, check(case.prefix, index, case.source, case.start, case.length))
    require(row["cases"] == 132, "incomplete operator comparison")
    return row


def score(prefix, label, route, supplied):
    proposal, index = read(prefix)
    # No label argument enters read(). This intervention is made only after
    # freezing the local proposal and all lexical verification outcomes.
    if supplied is not None:
        tally(supplied, check(prefix, index, label.required[0], label.offset, 8))
    complete = proposal.alignment is not None
    address = proposal.alignment[-1] if complete else None
    route["staged"] += proposal.staged
    route["max_staged"] = max(route["max_staged"], proposal.staged)
    route["reply_seen"] += int(bool(label.required) and label.required[-1] in proposal.pair)
    route["reply_selected"] += int(
        complete and bool(label.required) and proposal.alignment[0] == label.required[-1]
    )
    route["local_correct"] += int(bool(label.required) and address == label.answer)
    tally(route, proposal.verdict, address, label)


def family(cases):
    known = {length: {c: Counter() for c in SUPPLIED} for length in CONTEXTS}
    route = {length: {c: Counter() for c in base.CONDITIONS} for length in CONTEXTS}
    for triple, label in cases:
        c = label.condition
        for length, ids in zip(CONTEXTS, triple, strict=True):
            prefix = ids.astype(np.int64)
            prefix.setflags(write=False)
            score(prefix, label, route[length][c], known[length].get(c))
    return dict(known=known, route=route)


def total(rows):
    require(len(rows) == 16, "incomplete family set")
    for row in rows:
        require(row.keys() == rows[0].keys() and row["cases"] == 45, "incomplete layout")
    return {key: (max if key.startswith("max_") else sum)(r[key] for r in rows) for key in rows[0]}


def contrast(rows, metric, draws):
    gain = np.asarray([r["two_" + metric] - r["one_" + metric] for r in rows], dtype=np.int64)
    require(gain.shape == (16,) and np.all((0 <= gain) & (gain <= 45)), "gain range")
    values = gain[draws].sum(1) / 720
    interval = np.quantile(values, [0.025, 0.975], method="linear")
    return dict(
        family_changes=gain.tolist(),
        count=int(gain.sum()),
        denominator=720,
        fraction=float(gain.sum() / 720),
        ci95=interval.tolist(),
    )


def summarize(families):
    out = {}
    for name, conditions in (("known", SUPPLIED), ("route", base.CONDITIONS)):
        out[name] = {
            length: {c: total([row[name][length][c] for row in families]) for c in conditions}
            for length in CONTEXTS
        }
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, 16, size=(DRAWS, 16))
    out["changes"] = {}
    for length in CONTEXTS:
        out["changes"][length] = {
            name: contrast([f[mode][length][c] for f in families], metric, draws)
            for name, mode, c, metric in (
                ("supplied_direct", "known", "direct", "accepted"),
                ("direct_correct", "route", "direct", "correct"),
                ("missing_rival_unsupported", "route", "missing_rival", "unsupported"),
            )
        }
    return out


def main():
    p = ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--identity", action="store_true")
    group.add_argument("--expected")
    args = p.parse_args()
    spec, pins = identify()
    source = digest(encode(spec))
    if args.identity:
        print(source)
        return
    require(args.expected == source, "expected another source")
    checks = generated()
    records = []
    for cases in panel.families(pins):
        records.append(family(cases))
        del cases
        print("checked family", len(records), file=sys.stderr, flush=True)
    data = summarize(records)
    require((spec, pins) == identify(), "implementation changed during replay")
    sys.stdout.buffer.write(encode(dict(identity=spec, source=source, generated=checks, **data)))


if __name__ == "__main__":
    main()
