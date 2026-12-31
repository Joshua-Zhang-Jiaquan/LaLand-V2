"""Fourth private development panel, restricted to the 16K stage.

Shift 768 uses the original development documents and one extra block of
independently authenticated held-out targets. Earlier labels can be context.
Run the longer stages with their own original-panel reference and gate.
"""

import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from cycle_three import layout as previous
from data import check
from evaluation import development as dev
from evaluation import linked
from evaluation.long_context import digest, is_hash

from . import supplement

WIDTH = 16384
SHIFT = 768
FIRST = 0
COUNT = 59
VERSION = "cycle-four-causal-prefix-v1"
# Begin with the four documents outside all previous primary retrieval sets,
# then interleave the three earlier sets. Incomplete documents sort last.
ORDER = (60, 61, 62, 63, *((11 * i + 3) % 60 for i in range(60)))


def _ordinal(d, j):
    return 40000 + (17 * j + 9 + d) % 20


def _position(ordinal):
    slot = ordinal - 40000
    check(type(slot) is int and 0 <= slot < 20, "cycle four ordinal")
    decile, side = divmod(slot, 2)
    # Avoid the historical midpoint and both cycle-three regions per decile.
    historical = {int((i + 0.5) / 10 * 125) for i in range(10)}
    historical.update(previous._position(30000 + i) // 128 for i in range(20))
    free = [r for r in range(1, 125) if (10 * r) // 128 == decile and r not in historical]
    return 128 * free[1 if not side else -2]


PANEL = digest(
    dict(
        version=VERSION,
        source=dev.PANEL,
        previous=previous.PANEL,
        release=supplement.RELEASE,
        supplement=supplement.SUPPLEMENT,
        width=WIDTH,
        shift=SHIFT,
        target=dev.SUFFIX,
        order=ORDER,
        selection="complete-first-unique-bytelevel-exclude-three-prior-sliding-v1",
        per_domain=COUNT,
        first_document=FIRST,
        ordinals=[[_ordinal(d, j) for j in range(20)] for d in range(2)],
        positions=[_position(40000 + i) for i in range(20)],
    )
)
probe = bind(previous.probe, _position=_position)
_retrieval = bind(dev.retrieval_row.__wrapped__, probe=probe)
_lengths = previous._lengths


def _documents(root):
    docs = dev.panel(root)
    extension = supplement.load(root)
    check(docs.shape == (4, 64, 16896) and extension.shape == (4, 64, 256), "pilot shape")
    merged = np.concatenate((docs[:, :, SHIFT:], extension), axis=2)
    for group in merged:
        ids = sorted(ORDER, key=lambda i: group[i, -1] == supplement.SHORT)
        group[:] = group[ids]
    check((merged[:2, :20] < 248070).all(), "incomplete retrieval documents")
    merged.flags.writeable = False
    return merged


def _select(docs, lengths):
    # Exclude all 256-token windows within the previous 768 target positions,
    # including cross-boundary duplicates. Never splice, pad or shorten a target.
    size = dev.SUFFIX
    start = WIDTH - 4 * size
    seen = {
        dev._digest(doc[i : i + size])
        for group in docs
        for doc in group
        for i in range(start, start + 2 * size + 1)
    }
    selected, counts = [], {}
    for domain, group in zip(dev.DOMAINS, docs, strict=True):
        rows = []
        short = special = duplicate = 0
        for i, doc in enumerate(group):
            suffix = doc[-size:]
            key = dev._digest(suffix)
            if suffix[-1] == supplement.SHORT:
                short += 1
            elif suffix.max() >= len(lengths):
                special += 1
            elif key in seen:
                duplicate += 1
            else:
                seen.add(key)
                rows.append(i)
        check(len(rows) >= COUNT, "insufficient distinct cycle four targets")
        selected.append(rows[:COUNT])
        counts[domain] = dict(
            short=short,
            special=special,
            duplicate=duplicate,
            balance=len(rows) - COUNT,
            scored=COUNT,
        )
    return selected, counts


exclusions = bind(previous.exclusions, _documents=_documents, _select=_select)


def development_api(recipe):
    check(recipe.model == "research", "cycle four research models only")
    return sys.modules[__name__], linked


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True, *, head_off=False):
    check(
        type(rank) is type(world) is type(n) is int and n == WIDTH and 0 <= rank < world,
        "cycle four development request",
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
            "unaligned cycle four cases",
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
        "invalid cycle four placement",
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


# Reuse the earlier inventory generation, aggregation and summary checks.
# Binding creates private function objects and leaves earlier protocols unchanged.
commitment = bind(
    previous.commitment,
    _documents=_documents,
    _select=_select,
    _ordinal=_ordinal,
    probe=probe,
    FIRST=FIRST,
    _inventory=_inventory,
)
_aggregate = bind(previous._aggregate, VERSION=VERSION, PANEL=PANEL)
aggregate = bind(previous.aggregate, _aggregate=_aggregate, _inventory=_inventory)
cases = bind(previous.cases, VERSION=VERSION, PANEL=PANEL, _inventory=_inventory)
paired = _paired = bind(previous.paired, cases=cases)
summary = bind(previous.summary, cases=cases, aggregate=aggregate, VERSION=VERSION)
gate = bind(previous.gate, summary=summary, _gate=bind(dev.gate, _paired=paired))
