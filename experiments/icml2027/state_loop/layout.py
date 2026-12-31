"""Fresh suffix targets within the existing development documents.

The copy probes remain retention controls. No panel here is a held-out test.
"""

import sys
from types import CodeType, FunctionType

import numpy as np
import torch
from confirmation_training.binding import bind
from cycle_four import layout as prior, supplement
from cycle_three import layout as earlier
from data import check
from evaluation import development as dev, linked
from evaluation.long_context import digest

from . import panel

VERSION = "fixed-read-state-development-v1"
WIDTH = 16384
COUNT = 58
FIRST = 0
ORDER = tuple((29 * i + 17) % 64 for i in range(64))
_lengths = prior._lengths


def _ordinal(d, j):
    return 50000 + (7 * j + 11 + d) % 20


def _position(ordinal):
    slot = ordinal - 50000
    check(type(slot) is int and 0 <= slot < 20, "state development ordinal")
    depth, side = divmod(slot, 2)
    used = {int((i + 0.5) / 10 * 125) for i in range(10)}
    used.update(earlier._position(30000 + i) // 128 for i in range(20))
    used.update(prior._position(40000 + i) // 128 for i in range(20))
    free = [i for i in range(1, 125) if (10 * i) // 128 == depth and i not in used]
    return 128 * free[0 if not side else -1]


PANEL = digest(
    dict(
        version=VERSION,
        previous=prior.PANEL,
        supplement=panel.SUPPLEMENT,
        width=WIDTH,
        shift=1024,
        target=dev.SUFFIX,
        per_domain=COUNT,
        order=ORDER,
        selection="complete-first-exclude-four-sliding-v1",
        ordinals=[[_ordinal(d, j) for j in range(20)] for d in range(2)],
        positions=[_position(50000 + i) for i in range(20)],
    )
)
probe = bind(earlier.probe, _position=_position)
_retrieval = bind(dev.retrieval_row.__wrapped__, probe=probe)


def _documents(root):
    docs = np.concatenate(
        (dev.panel(root)[:, :, 1024:], supplement.load(root), panel.load(root)), axis=2
    )
    check(docs.shape == (4, 64, WIDTH), "incorrect state development shape")
    for group in docs:
        ids = sorted(ORDER, key=lambda i: group[i, -1] == supplement.SHORT)
        group[:] = group[ids]
    check((docs[:2, :20] < 248070).all(), "incomplete copy controls")
    docs.flags.writeable = False
    return docs


def _select(docs, lengths):
    size = dev.SUFFIX
    # Every 256-token window inside the four successive previous target blocks.
    seen = {
        dev._digest(doc[start : start + size])
        for group in docs
        for doc in group
        for start in range(WIDTH - 5 * size, WIDTH - 2 * size + 1)
    }
    selected, counts = [], {}
    for domain, group in zip(dev.DOMAINS, docs, strict=True):
        ids = []
        short = special = duplicate = 0
        for i, doc in enumerate(group):
            suffix = doc[-size:]
            key = dev._digest(suffix)
            if suffix[-1] == supplement.SHORT:
                short += 1
            elif doc.max() >= len(lengths):
                special += 1
            elif key in seen:
                duplicate += 1
            else:
                seen.add(key)
                ids.append(i)
        counts[domain] = dict(
            short=short,
            special=special,
            duplicate=duplicate,
            balance=len(ids) - COUNT,
            scored=COUNT,
        )
        check(
            len(ids) >= COUNT, f"insufficient eligible {domain} documents ({len(ids)})"
        )
        selected.append(ids[:COUNT])
    return selected, counts


def development_api(recipe):
    check(recipe.model == "research" and recipe.cycle == 5, "wrong development recipe")
    return sys.modules[__name__], linked


exclusions = bind(prior.exclusions, _documents=_documents, _select=_select)


def _nested(fn, **dependencies):
    """Bind hooks used in nested language/retrieval and inventory comprehensions."""

    def names(code):
        yield from code.co_names
        for child in code.co_consts:
            if isinstance(child, CodeType):
                yield from names(child)

    check(
        not fn.__closure__
        and dependencies.keys() <= set(names(fn.__code__))
        and dependencies.keys() <= fn.__globals__.keys(),
        "changed scoring interface",
    )
    copied = FunctionType(
        fn.__code__, {**fn.__globals__, **dependencies}, fn.__name__, fn.__defaults__
    )
    copied.__kwdefaults__ = fn.__kwdefaults__
    return copied


evaluate = torch.no_grad()(
    _nested(
        prior.evaluate.__wrapped__,
        _documents=_documents,
        _select=_select,
        _retrieval=_retrieval,
        _ordinal=_ordinal,
        VERSION=VERSION,
        PANEL=PANEL,
    )
)
_inventory = _nested(
    prior._inventory, COUNT=COUNT, _position=_position, _ordinal=_ordinal, PANEL=PANEL
)
commitment = bind(
    prior.commitment,
    _documents=_documents,
    _select=_select,
    _ordinal=_ordinal,
    probe=probe,
    _inventory=_inventory,
)
_ordered = bind(earlier._ordered, COUNT=COUNT)
_aggregate = bind(prior._aggregate, VERSION=VERSION, PANEL=PANEL, _ordered=_ordered)
aggregate = bind(prior.aggregate, _aggregate=_aggregate, _inventory=_inventory)
cases = bind(prior.cases, VERSION=VERSION, PANEL=PANEL, _inventory=_inventory)
paired = _paired = bind(prior.paired, cases=cases)
summary = bind(prior.summary, cases=cases, aggregate=aggregate, VERSION=VERSION)
gate = bind(prior.gate, summary=summary, _gate=bind(dev.gate, _paired=paired))


# Independently regenerated from the private release before training.
CASES = "4b681890010446fffe735db6bb18ad35765bd7fa222a215a10ff6181c483ac0c"
SUFFIXES = "63ed06ef7b9e10c7c10f47ffbef775729263d85dec3434909a9f2d0283222f1c"
