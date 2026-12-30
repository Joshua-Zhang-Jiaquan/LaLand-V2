"""Conditional third development panel. No access to confirmation or test data.

The first two retrieval inventories used documents 0..19 and 40..59. New
primary trials use documents 20..39. Some also supply the separate historical
linked diagnostic. Do not treat linked results as an independent replication.
"""

import sys

import torch

from confirmation_training.binding import bind
from cycle_two import layout as prior
from data import check
from evaluation import development as dev
from evaluation import linked
from evaluation.long_context import digest, is_hash

WIDTH = 16384
SHIFT = 512
FIRST = 20
VERSION = "cycle-three-causal-prefix-v1"


def _ordinal(d, j):
    return 30000 + (13 * j + 5 + d) % 20


def _position(ordinal):
    # Two distinct interior regions per depth decile. Keep the last three
    # regions free for the original probe's control and query locations.
    slot = ordinal - 30000
    check(type(slot) is int and 0 <= slot < 20, "cycle three ordinal")
    return 128 * (((2 * slot + 1) * (WIDTH // 128 - 3) + 39) // 40)


def probe(doc, n, ordinal, seed):
    """Use the pilot generator unchanged, then move only its primary evidence."""
    check(n == WIDTH and doc.shape == (WIDTH,), "cycle three probe width")
    inputs, targets, old = dev.probe(doc, n, ordinal, seed)
    pos = _position(ordinal)
    check(pos != old and pos + 12 < n - 32 - 256, "invalid evidence placement")
    inputs[:, pos : pos + 12] = inputs[:, old : old + 12]
    inputs[1, pos : pos + 12] = doc[pos : pos + 12]
    inputs[:, old : old + 12] = doc[old : old + 12]
    return inputs, targets, pos


def development_api(recipe):
    check(recipe.model == "research", "cycle three research models only")
    return sys.modules[__name__], linked


_documents = bind(prior._documents, SHIFT=SHIFT)
_retrieval = bind(dev.retrieval_row.__wrapped__, probe=probe)

# The 16,896-position pilot permits one final 16K window with a new
# 256-position target, [16640,16896). Two QA targets contain special tokens
# without an ordinary byte length. Three more repeat 256-token sequences from
# earlier targets, including windows crossing the two earlier target spans.
# Keep the first 59 eligible continuations per domain in immutable panel order.
# This preserves natural contexts and the original equal-domain weighting.
COUNT = 59
PANEL = digest(
    dict(
        version=VERSION,
        source=dev.PANEL,
        previous=prior.PANEL,
        width=WIDTH,
        shift=SHIFT,
        target=dev.SUFFIX,
        selection="first-unique-bytelevel-exclude-prior-sliding-v1",
        per_domain=COUNT,
        first_document=FIRST,
        ordinals=[[_ordinal(d, j) for j in range(20)] for d in range(2)],
        positions=[_position(30000 + i) for i in range(20)],
    )
)


def _select(docs, lengths):
    # In the shifted view the two previous targets immediately precede the last.
    size = dev.SUFFIX
    start = WIDTH - 3 * size
    seen = {
        dev._digest(doc[i : i + size])
        for group in docs
        for doc in group
        for i in range(start, start + size + 1)
    }
    selected, counts = [], {}
    for domain, group in zip(dev.DOMAINS, docs, strict=True):
        rows = []
        special = duplicate = 0
        for i, doc in enumerate(group):
            suffix = doc[-size:]
            key = dev._digest(suffix)
            if suffix.max() >= len(lengths):
                special += 1
            elif key in seen:
                duplicate += 1
            else:
                seen.add(key)
                rows.append(i)
        check(len(rows) >= COUNT, "insufficient disjoint cycle three targets")
        selected.append(rows[:COUNT])
        counts[domain] = dict(
            special=special, duplicate=duplicate, balance=len(rows) - COUNT, scored=COUNT
        )
    return selected, counts


def _lengths(root):
    return dev.byte_lengths(root.parent / "hl-next16/raw/tokenizer.json")


def exclusions(root):
    """Return aggregate eligibility counts. Never publish document identities."""
    return _select(_documents(root), _lengths(root))[1]


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True, *, head_off=False):
    check(
        type(rank) is type(world) is type(n) is int and n == WIDTH and 0 <= rank < world,
        "cycle three development request",
    )
    docs = _documents(root)
    selected, _ = _select(docs, _lengths(root))

    def language(model, _unused, domain, start, cap, lengths, *, head_off):
        d = dev.DOMAINS.index(domain)
        ids = selected[d][start : start + 2]
        if not ids:
            return []
        return dev.language_rows(
            model, docs[d, ids], domain, start, cap, lengths, head_off=head_off
        )

    def retrieval(model, _unused, span, d, j):
        row = _retrieval(model, docs[d, FIRST + j], span, d, _ordinal(d, j))
        return {**row, "id": j}

    score = bind(
        dev.evaluate.__wrapped__,
        panel=lambda _: docs,
        language_rows=language,
        retrieval_row=retrieval,
        VERSION=VERSION,
        PANEL=PANEL,
        CAPS=(WIDTH,),
    )
    return score(m, root, rank, world, n, retrieve, head_off=head_off)


def _inventory(rows, trials, retrieve):
    for group, domains, count in (
        (rows, dev.DOMAINS, COUNT),
        (trials, dev.DOMAINS[:2], 20 if retrieve else 0),
    ):
        check(
            [(r["domain"], r["id"]) for r in group]
            == [(d, i) for d in domains for i in range(count)]
            and all(
                type(r["id"]) is int and r["span"] == WIDTH and is_hash(r["source"]) for r in group
            )
            and len({r["source"] for r in group}) == len(group),
            "unaligned cycle three cases",
        )
    check(
        all(
            r["tokens"] == dev.SUFFIX
            and type(r["bytes"]) is int
            and r["bytes"] > 0
            and is_hash(r["suffix"])
            for r in rows
        )
        and len({r["suffix"] for r in rows}) == len(rows),
        "invalid or repeated suffix",
    )
    check(
        all(
            type(r["gap"]) is int
            and r["gap"]
            == WIDTH - 52 - _position(_ordinal(dev.DOMAINS.index(r["domain"]), r["id"]))
            for r in trials
        ),
        "incorrect cycle three placement",
    )
    return digest(
        dict(
            panel=PANEL,
            tokenizer=dev.TOKENIZER,
            retrieve=retrieve,
            suffixes=[[r["domain"], r["id"], r["source"], r["suffix"], r["bytes"]] for r in rows],
            probes=[[r["domain"], r["id"], r["source"], r["gap"]] for r in trials],
        )
    )


def commitment(root, retrieve=True):
    """Independently regenerate the ordered private identities without inference."""
    check(type(retrieve) is bool, "retrieval flag")
    docs = _documents(root)
    lengths = _lengths(root)
    selected, _ = _select(docs, lengths)
    rows, trials = [], []
    for d, domain in enumerate(dev.DOMAINS):
        for i, index in enumerate(selected[d]):
            doc = docs[d, index]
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
                inputs, _, pos = probe(docs[d, FIRST + j], WIDTH, ordinal, 4200 + d * 100 + ordinal)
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


def _ordered(parts, key, domains, count):
    return dev._ordered(parts, key, domains, COUNT if key == "rows" else count)


# Keep the audited reduction, rank-ownership check and private summary replay.
# All layout-specific hooks are bound on copies, leaving both earlier APIs intact.
_aggregate = bind(dev.aggregate, VERSION=VERSION, PANEL=PANEL, CAPS=(WIDTH,), _ordered=_ordered)
aggregate = bind(prior.aggregate, _aggregate=_aggregate, _inventory=_inventory)
cases = bind(prior.cases, VERSION=VERSION, PANEL=PANEL, _inventory=_inventory)
paired = _paired = bind(prior.paired, cases=cases)
summary = bind(prior.summary, cases=cases, aggregate=aggregate, VERSION=VERSION)
gate = bind(prior.gate, summary=summary, _gate=bind(dev.gate, _paired=paired))
