"""Score ten readouts at the same checkpoint and replay the private results."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from adaptive_postings.unigram import reader as adaptive
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from relay_alignment import effects, reader, study

from . import natural, source

TOL = 1.0e-5
PAIRS = (
    ("posterior", "actual"),
    ("posterior", "fixed"),
    ("posterior", "intermediate"),
    ("intermediate", "actual"),
    ("second", "intermediate"),
    ("unbiased", "intermediate"),
    ("unbiased_second", "second"),
    ("unbiased_second", "unbiased"),
    ("commitment", "posterior"),
    ("commitment", "actual"),
    ("commitment", "fixed_commitment"),
    ("commitment", "literal"),
)
FIELDS = ("exact", "first", "causal_nll", "first_nll", "later_nll")


def analyze(rows):
    check(
        len(rows) == 8
        and [(e["meta"]["domain"], e["meta"]["id"]) for e in rows]
        == [(d, i) for d in linked.LANGUAGES for i in (21, 25, 29, 33)],
        "different strata",
    )
    items = [q for d in rows for q in d["rows"]]
    active = [q for q in items if q["eligible"]]
    check(len(items) == 128 and len(active) == 113, "different coverage")
    size = np.asarray([p["tokens"] for p in items], dtype=int)
    check((size == 4).all(), "different denominator")
    stats = {}
    idx = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
    idx[:, 1] += 4
    idx = idx.reshape(-1, 8)
    for field in FIELDS:
        binary = field in ("first", "exact")

        def value(row):
            if field == "later_nll":
                return (4 * row["causal_nll"] - row["first_nll"]) / 3
            return row[field]

        scores = {
            name: np.array([value(q["values"][name]) for q in items])
            for name in source.NAMES
        }
        seen = {
            name: (int(v.sum()) if binary else float(v.mean()))
            for name, v in scores.items()
        }
        pairs = {}
        for treatment, control in PAIRS:
            diff = scores[treatment] - scores[control]
            dist = diff.reshape(8, 16).mean(-1)[idx].mean(-1)
            pairs[treatment + "_minus_" + control] = dict(
                delta=float(diff.mean()),
                interval=np.quantile(dist, [0.025, 0.975]).tolist(),
                higher=int((diff > 0).sum()),
                lower=int((diff < 0).sum()),
                domains={
                    d: float(x.mean())
                    for d, x in zip(linked.LANGUAGES, diff.reshape(2, 64), strict=True)
                },
            )
        stats[field] = dict(observed=seen, contrasts=pairs)
    allocation = {}
    for k in source.CONTROLS:
        parts = [v["source"][k] for v in active]
        x = np.array([v["first_mass"] for v in parts])
        allocation[k] = dict(
            on_first=float(x.mean()),
            on_second=float(1 - x.mean()),
            favor_first=int((x > 0.5).sum()),
            emission=dict(Counter(v["emitted"] for v in parts)),
        )
    return dict(
        documents=8,
        queries=len(items),
        tokens=int(size.sum()),
        eligible=len(active),
        max_residual=max(x["residual"] for x in active),
        max_regret=max(x["regret"] for x in active),
        first_slot_allocation=allocation,
        **stats,
    )


def build(m, variant, meta, x, annotations, info):
    rows = []
    if meta["task"] == "related":
        seed = (
            210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
        )
        state = None
        cursor = 0
        for j, (ann, (pair, cue, base)) in enumerate(
            zip(annotations, info, strict=True)
        ):
            a, b = ann["answer"]
            state = m.commit(linked._tensor(m, x[None, cursor:a]), state)
            cursor = a
            if base["eligible"]:
                bundles = reader.prepare(m, variant, state, seed + j, pair, cue)
                q = source.score(m, bundles["actual"], linked._tensor(m, x[a:b]))
            else:
                q = dict(
                    values={key: base["values"]["actual"] for key in source.NAMES},
                    source={},
                    regret=None,
                    residual=None,
                )
            rows.append(dict(tokens=b - a, eligible=base["eligible"], **q))
    return dict(meta=meta, rows=rows)


def validate(record, meta, info, baseline):
    check(
        record["meta"] == meta and set(record) == {"meta", "rows"}, "different document"
    )
    if meta["task"] != "related":
        check(
            not any(q[2]["eligible"] for q in info) and record["rows"] == [],
            "unexpected task activation",
        )
        return
    for q, (_, _, ref), orig in zip(
        record["rows"], info, baseline["rows"], strict=True
    ):
        check(
            q["tokens"] == ref["tokens"]
            and q["eligible"] is ref["eligible"]
            and set(q["values"]) == set(source.NAMES),
            "different question",
        )
        for v in q["values"].values():
            effects.valid(v, False)
        if not ref["eligible"]:
            check(
                q["regret"] is None
                and q["residual"] is None
                and q["source"] == {}
                and all(v == ref["values"]["actual"] for v in q["values"].values()),
                "veto ignored",
            )
            continue
        check(
            set(q["source"]) == set(source.CONTROLS)
            and all(
                0 <= u["first_mass"] <= 1
                and u["emitted"] in ("first", "second", "neither", "both")
                for u in q["source"].values()
            )
            and all(
                q["source"][name]["first_mass"] == 0.0
                for name in ("second", "unbiased_second")
            ),
            "invalid copy allocation",
        )
        check(
            math.isfinite(q["regret"])
            and q["regret"] <= math.log(2) + 1.0e-4
            and 0 <= q["residual"] <= 1.0e-4,
            "invalid sequence bound",
        )
        for name in ("actual", "intermediate"):
            now = q["values"][name]
            was = orig["values"][name]
            check(
                all(now[m] == was[m] for m in ("first", "exact"))
                and all(
                    abs(now[m] - was[m]) <= TOL for m in ("first_nll", "causal_nll")
                ),
                "old endpoint changed",
            )
        for name, other in (("fixed", "posterior"), ("commitment", "fixed_commitment")):
            for field in ("first", "first_nll"):
                check(
                    q["values"][name][field] == q["values"][other][field],
                    "first posterior mismatch",
                )


def binding(registered, primary_pin):
    here = Path(__file__).parent
    return dict(
        version="two-pointer-hypotheses-v2",
        parent=registered,
        primary=primary_pin,
        implementation=digest(
            [
                natural.code(),
                sha(source.cross.__code__.co_filename),
                *[
                    sha(here / p)
                    for p in (
                        "linked.py",
                        "PROTOCOL.md",
                        "COMMITMENT.md",
                        "SOURCE.md",
                        "source.py",
                        "commitment.py",
                    )
                ],
            ]
        ),
        tolerance=TOL,
    )


@torch.inference_mode()
def evaluate(
    pilot,
    source,
    pin,
    expected,
    restoration,
    primary,
    primary_pin,
    private,
    checkpoint=None,
    receipt=None,
):
    registered, roster, prior = study.preflight(
        pilot, source, pin, expected, restoration
    )
    previous, chain = development.snapshot(primary, primary_pin, False)
    check(
        chain.hexdigest() == primary_pin and previous[0] == registered,
        "unmatched parent",
    )
    header = binding(registered, primary_pin)
    writing = checkpoint is not None
    if writing:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "unexpected raw folder",
            )
            custody.emit(private / "bind.json", header)
    cache, chain = development.snapshot(private, receipt, writing)
    check(cache[0] == header, "different implementation or parent")
    if writing:
        m, ident = load(checkpoint, expected, 16384)
        check(registered["source"]["identity"] == ident, "wrong weights")
        variant = adaptive.view(m)
    records = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, ((meta, x, ann), raw, old) in enumerate(
            zip(roster, prior[1:], previous[1:], strict=True), 1
        ):
            development.validate(raw, meta, ann)
            info = study.verify_source(x, ann, raw)
            study.verify_result(old, meta, info)
            if i < len(cache):
                report = cache[i]
            else:
                check(writing, "incomplete report")
                report = build(m, variant, meta, x, ann, info)
            validate(report, meta, info, old)
            if i >= len(cache):
                file = private / development.FILES[i]
                custody.emit(file, report)
                check(custody.consume(chain, file) == report, "bad write")
                print(
                    i,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            if meta["task"] == "related":
                records.append(report)
    return dict(
        registration=header,
        split="development",
        draws=10000,
        receipt=chain.hexdigest(),
        inactive_other_tasks=384,
        results=analyze(records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "source", "private", "primary"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--restoration", nargs=3, type=Path, required=True)
    for name in ("pin", "primary-pin", "expected"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--checkpoint", type=Path)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
