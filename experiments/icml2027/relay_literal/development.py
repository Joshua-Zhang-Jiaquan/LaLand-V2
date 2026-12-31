"""Evaluate two mechanical controls on the registered development documents."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from cue_mixture import linked as trial
from cycle_four import layout
from data import check, sha
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from relay_alignment import coverage
from revision_order.routes import PANEL

from . import METHODS, respond

SOURCE = "a8a5d31518523e4b7c31dc77409139a11bbb6412e0a2f4ff47227a6c8b3fb174"
HERE = Path(__file__).parent


def source_hash():
    from bridge_probe import control, index
    from one_index import oracle
    from relay_transfer import score

    return digest(
        [
            sha(path)
            for path in [
                HERE / "DESIGN.md",
                HERE / "__init__.py",
                __file__,
                *[mod.__file__ for mod in (control, index, oracle, score, coverage)],
            ]
        ]
    )


def checked(x, cuts):
    """Recompute each clean prefix in isolation. Validate sparse production routing."""
    rows = [respond(x[:cut]) for cut in cuts]
    pages = torch.from_numpy(x.astype("int32")).view(1, -1, 16)
    pair, mask, cues, _ = coverage.decide(pages, torch.tensor(cuts) // 16)
    for j, r in enumerate(rows):
        check(
            tuple(pair[0, j].tolist()) == r.pair and bool(mask[0, j]) == bool(r.cue),
            "different route or eligibility",
        )
        if r.cue:
            check(
                tuple(v for v in cues[0, j].tolist() if v >= 0) == r.cue,
                "different inferred cue",
            )
    return rows


def tally(row, target, name):
    out = getattr(row, name)
    check(len(target) == 4 and 0 <= len(out) <= 4, "wrong scoring convention")
    complete = len(out) == 4
    exact = out == target
    return Counter(
        questions=1,
        activated=int(bool(row.cue)),
        abstained=int(not out),
        partial=int(0 < len(out) < 4),
        complete=int(complete),
        first=int(out[:1] == target[:1]),
        exact=int(exact),
        wrong_complete=int(complete and not exact),
    )


def paired(values):
    a = np.asarray(values)
    check(
        a.shape == (128,) and np.isin(a, [-1, 0, 1]).all(),
        "incomplete paired comparison",
    )
    draws = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
    draws[:, 1] += 4
    dist = a.reshape(8, 16).mean(1)[draws].mean((1, 2))
    return dict(
        delta=float(a.mean()),
        interval=np.quantile(dist, [0.025, 0.975]).tolist(),
        higher=int((a > 0).sum()),
        lower=int((a < 0).sum()),
    )


def archived(root):
    p = HERE.parent / "cue_mixture/evidence/f2-linked.json"
    check(sha(p) == SOURCE, "changed linked report")
    ref = json.loads(p.read_bytes())
    eligible, chain = development.snapshot(root, ref["receipt"], False)
    outputs = eligible[1:]
    check(
        len(outputs) == 32
        and eligible[0] == ref["registration"]
        and chain.hexdigest() == ref["receipt"]
        and trial.analyze([d for d in outputs if d["meta"]["task"] == "related"])
        == ref["results"],
        "unverified neural scores",
    )
    return outputs


def related(pilot, root):
    docs = list(linked.documents(pilot, 0, 1))
    check(
        linked._commitment([d for d, _, _ in docs]) == linked.BINDINGS,
        "wrong linked panel",
    )
    fixed = [checked(x, [v["answer"][0] for v in ann]) for _, x, ann in docs]
    ref = archived(root)
    counts = {k: Counter() for k in linked.TASKS}
    by_domain = {d: {k: Counter() for k in METHODS} for d in linked.LANGUAGES}
    diffs = {k: [] for k in METHODS}
    for (meta, x, ann), rows, prior in zip(docs, fixed, ref, strict=True):
        check(meta == prior["meta"] and len(rows) == 16, "unpaired document")
        task = meta["task"]
        for j, (info, row) in enumerate(zip(ann, rows, strict=True)):
            ordered = tuple(t // 16 for t in info["evidence"])
            support = set(linked.required_pages(task, info["evidence"]))
            counts[task].update(
                questions=1,
                active=int(bool(row.cue)),
                access=int(support <= set(row.pair)),
                ordered_all=int(ordered == row.pair[: len(ordered)]),
                active_access=int(bool(row.cue) and support <= set(row.pair)),
            )
            if task != "related":
                check(not row.cue and prior["rows"] == [], "unexpected activation")
                continue
            actual = prior["rows"][j]
            check(actual["eligible"] == bool(row.cue), "different decision")
            a, b = info["answer"]
            target = tuple(x[a:b].tolist())
            for k in METHODS:
                t = tally(row, target, k)
                by_domain[meta["domain"]][k].update(t)
                diffs[k].append(
                    t["exact"] - int(actual["values"]["commitment"]["exact"])
                )
    totals = {}
    for k in METHODS:
        c = Counter()
        for d in by_domain.values():
            c.update(d[k])
        totals[k] = c
    return dict(
        panel=linked.BINDINGS,
        checked=512,
        support=counts,
        linked=totals,
        domains=by_domain,
        paired_minus_commitment={k: paired(v) for k, v in diffs.items()},
        decisions=digest(fixed),
        reference=SOURCE,
    )


def natural(pilot):
    check(layout.commitment(pilot, True) == PANEL, "wrong natural panel")
    docs = layout._documents(pilot)
    selected, _ = layout._select(docs, layout._lengths(pilot))
    cuts = list(range(16128, 16384, 32))
    rows = []
    domains = {}
    totals = {k: Counter() for k in METHODS}
    for d, name in enumerate(layout.dev.DOMAINS):
        count = {k: Counter() for k in METHODS}
        subset = docs[d, selected[d]]
        check(subset.shape == (59, 16384), "changed inventory")
        for x in subset:
            fixed = checked(x, cuts)
            rows.append(fixed)
            for c, r in zip(cuts, fixed, strict=True):
                for k in METHODS:
                    result = tally(r, tuple(x[c : c + 4].tolist()), k)
                    count[k].update(result)
                    totals[k].update(result)
        domains[name] = count
    check(
        all(x["questions"] == 1888 and x["activated"] == 12 for x in totals.values()),
        "unmatched natural coverage",
    )
    return dict(
        panel=PANEL,
        checked=1888,
        first_four=totals,
        domains=domains,
        decisions=digest(rows),
    )


def evaluate(pilot, root):
    return dict(
        split="development",
        implementation=source_hash(),
        paired=related(pilot, root),
        text=natural(pilot),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
