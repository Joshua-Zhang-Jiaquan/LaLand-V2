"""Private 16K development layout for cycle two.

The same development documents supply a disjoint 256-token suffix after the
original endpoint. The new retrieval documents avoid the first 20 pilot probes
and the separate linked diagnostic's 20..35. These are still development data.
"""

import math
import sys

import torch

from confirmation_training.binding import bind
from data import check
from evaluation import development as dev
from evaluation import linked
from evaluation.long_context import digest, is_hash
from phase_c_handoff.contract import cases as pilot_cases

WIDTH = 16384
SHIFT = 256
FIRST = 40
VERSION = "cycle-two-causal-prefix-v1"


def _ordinal(d, j):
    # The pilot derives both binding and generation seeds from this ordinal.
    # A permutation within a fresh range gives two placements per depth bin.
    return 20000 + (7 * j + 3 + d) % 20


PANEL = digest(
    dict(
        source=dev.PANEL,
        version=VERSION,
        width=WIDTH,
        shift=SHIFT,
        first_document=FIRST,
        ordinals=[[_ordinal(d, j) for j in range(20)] for d in range(2)],
    )
)


def development_api(recipe):
    check(recipe.model == "research", "cycle two research models only")
    return sys.modules[__name__], linked


def _documents(root):
    docs = dev.panel(root)
    check(docs.shape == (4, 64, 16896), "development array shape")
    return docs[:, :, SHIFT : SHIFT + WIDTH]


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True, *, head_off=False):
    """Reuse the audited scorer with a private view and new retrieval ordinals."""
    check(
        type(rank) is type(world) is type(n) is int and n == WIDTH and 0 <= rank < world,
        "cycle two development request",
    )
    docs = _documents(root)

    def retrieval(model, _unused, span, d, j):
        row = dev.retrieval_row(model, docs[d, FIRST + j], span, d, _ordinal(d, j))
        return {**row, "id": j}

    score = bind(
        dev.evaluate.__wrapped__,
        panel=lambda _: docs,
        retrieval_row=retrieval,
        VERSION=VERSION,
        PANEL=PANEL,
        CAPS=(WIDTH,),
    )
    return score(m, root, rank, world, n, retrieve, head_off=head_off)


def _inventory(rows, trials, retrieve):
    for group, domains, count in (
        (rows, dev.DOMAINS, 64),
        (trials, dev.DOMAINS[:2], 20 if retrieve else 0),
    ):
        check(
            [(r["domain"], r["id"]) for r in group]
            == [(d, i) for d in domains for i in range(count)]
            and all(
                type(r["id"]) is int and r["span"] == WIDTH and is_hash(r["source"]) for r in group
            ),
            "unaligned cycle two cases",
        )
    check(
        all(
            r["tokens"] == dev.SUFFIX
            and type(r["bytes"]) is int
            and r["bytes"] > 0
            and is_hash(r["suffix"])
            for r in rows
        ),
        "invalid suffix identity",
    )
    check(
        len({r["source"] for r in trials}) == len(trials)
        and all(type(r["gap"]) is int and 0 < r["gap"] < WIDTH for r in trials),
        "invalid retrieval inventory",
    )
    if retrieve:
        for start in (0, 20):
            gaps = [row["gap"] for row in trials[start : start + 20]]
            check(
                len(set(gaps)) == 10 and all(gaps.count(gap) == 2 for gap in gaps),
                "unbalanced retrieval depths",
            )
        events = pilot_cases(dict(rows=rows, trials=trials, constructed=[]))
    else:
        events = digest(
            sorted(
                ["suffix", r["domain"], r["id"], r["source"], r["suffix"], r["bytes"]] for r in rows
            )
        )
    return digest(dict(panel=PANEL, tokenizer=dev.TOKENIZER, retrieve=retrieve, events=events))


def commitment(root, retrieve=True):
    """Regenerate an independent case commitment with no model or raw case output."""
    check(type(retrieve) is bool, "retrieval flag")
    docs = _documents(root)
    lengths = dev.byte_lengths(root.parent / "hl-next16/raw/tokenizer.json")
    rows, trials = [], []
    for d, domain in enumerate(dev.DOMAINS):
        for i, doc in enumerate(docs[d]):
            suffix = doc[-dev.SUFFIX :]
            rows.append(
                dict(
                    domain=domain,
                    id=i,
                    span=WIDTH,
                    source=dev._digest(doc),
                    suffix=dev._digest(suffix),
                    tokens=dev.SUFFIX,
                    bytes=dev.byte_count(suffix, lengths),
                )
            )
        if retrieve and d < 2:
            for j in range(20):
                ordinal = _ordinal(d, j)
                inputs, _, pos = dev.probe(
                    docs[d, FIRST + j], WIDTH, ordinal, 4200 + d * 100 + ordinal
                )
                trials.append(
                    dict(
                        domain=domain,
                        id=j,
                        span=WIDTH,
                        source=dev._digest(inputs),
                        gap=WIDTH - 40 - (pos + 12),
                    )
                )
    return _inventory(rows, trials, retrieve)


def cases(report):
    """Validate the inventory and return its commitment for independent comparison."""
    check(
        report["protocol"] == VERSION
        and report["panel"] == PANEL
        and report["split"] == "development"
        and report["tokenizer"] == dev.TOKENIZER
        and report["span"] == WIDTH
        and not report["constructed"]
        and type(report["retrieve"]) is bool,
        "wrong cycle two protocol",
    )
    pin = _inventory(report["rows"], report["trials"], report["retrieve"])
    check(pin == report["case_sha256"], "case commitment changed")
    return pin


_aggregate = bind(dev.aggregate, VERSION=VERSION, PANEL=PANEL, CAPS=(WIDTH,))


def aggregate(parts):
    check(parts, "no development shards")
    world = len(parts)
    for part in parts:
        rank = part["rank"]
        check(
            type(rank) is int
            and type(part["world"]) is int
            and all(row["id"] // 2 % world == rank for row in part["rows"])
            and all(row["id"] % world == rank for row in part["trials"]),
            "invalid shard ownership",
        )
    result = _aggregate(parts)
    result["case_sha256"] = _inventory(result["rows"], result["trials"], result["retrieve"])
    return result


def paired(a, b):
    check(cases(a) == cases(b), "different cycle two panels")


_paired = paired
_gate = bind(dev.gate, _paired=paired)


def gate(report, reference):
    check(report["retrieve"] and reference["retrieve"], "gate requires retrieval")
    summary(report)
    summary(reference)
    return _gate(report, reference)


def summary(report):
    """Recompute case-free metrics from private records. Linked scores stay separate."""
    cases(report)
    world = report["world"]
    check(type(world) is int and 0 < world <= 8, "development worker count")
    shards = []
    for rank in range(world):
        shards.append(
            dict(
                report,
                rank=rank,
                rows=[r for r in report["rows"] if r["id"] // 2 % world == rank],
                trials=[r for r in report["trials"] if r["id"] % world == rank],
            )
        )
    rebuilt = aggregate(shards)
    check(
        all(digest(rebuilt[k]) == digest(report[k]) for k in ("domains", "causal", "metrics")),
        "inconsistent development summary",
    )
    result = dict(
        protocol=VERSION,
        documents=len(rebuilt["rows"]),
        causal=rebuilt["causal"],
        short_minus_full_nll=rebuilt["metrics"]["short_minus_full_nll"],
        probes=len(rebuilt["trials"]),
    )
    if rebuilt["retrieve"]:
        fields = (
            "region_hit",
            "candidate_hit",
            "shortlist_hit",
            "hit",
            "first",
            "exact",
            "removed",
            "net",
        )
        languages = {d: rebuilt["domains"][d] for d in dev.DOMAINS[:2]}
        check(
            all(math.isfinite(t["nll"]) and t["nll"] >= 0 for t in rebuilt["trials"]), "trial loss"
        )
        result["languages"] = {
            d: {k: row[k] for k in (*fields, "exact_given_hit", "mean_nll")}
            for d, row in languages.items()
        }
        result.update({k: sum(row[k] for row in languages.values()) for k in fields})
        result["first_token_nll"] = sum(row["mean_nll"] for row in languages.values()) / 2
        result["exact_given_hit"] = (
            sum(t["exact"] * t["hit"] for t in rebuilt["trials"]) / result["hit"]
            if result["hit"]
            else None
        )
    return result
