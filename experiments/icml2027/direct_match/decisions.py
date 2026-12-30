"""Use authenticated lexical pairs, the original pointer batch and prefix-only counts."""

from dataclasses import dataclass

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from chain_transfer import training
from content_reader import panel
from data import check
from route_switch import text
from shared_dev import protocol

from . import guard, independent


@dataclass(frozen=True)
class Choice:
    joint: bool
    local: bool
    singleton: bool
    probes: int
    different_companion: bool

    def __post_init__(self):
        check(
            all(
                type(x) is bool
                for x in (self.joint, self.local, self.singleton, self.different_companion)
            )
            and type(self.probes) is int
            and 0 <= self.probes <= 15
            and self.local == (self.probes > 0)
            and (not self.singleton or self.local)
            and not (self.joint and self.local),
            "invalid fallback decision",
        )

    def codes(self):
        """Column order is lexical, joint, local policy, singleton policy."""
        if self.joint:
            return (0, 2, 2, 2)
        return (0, 0, int(self.local), int(self.singleton))


def counts(rows):
    check(rows and all(type(x) is Choice for x in rows), "invalid workload")
    joint = sum(x.joint for x in rows)
    local = sum(x.local for x in rows)
    singleton = sum(x.singleton for x in rows)
    return dict(
        queries=len(rows),
        joint=joint,
        additional_local=local,
        additional_singleton=singleton,
        vetoes=local - singleton,
        lexical_pointer_on_decline=len(rows) - joint,
        distinct_companion_on_decline=sum(x.different_companion and not x.joint for x in rows),
        singleton_bucket_reads=sum(x.probes for x in rows),
        local_total=joint + local,
        singleton_total=joint + singleton,
    )


def decide(prefix, pair, other, joint, top):
    """No score, task, annotation, target, or future token is an argument."""
    check(type(joint) is bool, "decision must be boolean")
    index = ConditionalIndex().extend(prefix)
    routes = index.compare_routes()
    check(
        routes.lexical == pair and routes.protected == other and pair[0] == other[0],
        "unmatched prefix or pair",
    )
    changed = pair != other
    if joint:
        return Choice(True, False, False, 0, changed)
    visible, pages, _ = training.take(prefix, pair)
    found = guard.decide(visible, pages, top, index.frequency)
    reference = independent.reconstruct(prefix, pair, top)
    check(tuple(found) == reference, "independent match failed")
    return Choice(False, found.local, found.singleton, found.probes, changed)


def batch(reader, prefixes, left, right, joint):
    size = len(prefixes)
    check(size in (1, 16) and len(left) == len(right) == len(joint) == size, "wrong pointer batch")
    views = []
    for prefix, pair in zip(prefixes, left, strict=True):
        check(
            prefix.dtype == np.int64
            and prefix.ndim == 1
            and 64 <= len(prefix) <= 16384
            and len(prefix) % 32 == 0
            and len(set(pair)) == 2
            and all(type(x) is int and 0 <= x < len(prefix) // 16 - 1 for x in pair),
            "invalid visible prefix",
        )
        views.append(training.take(prefix, pair))
    # This is an offline audit using every parent row in its original batch.
    # The policy needs the lexical pointer only on joint declines.
    _, top, _ = reader.address(views)
    proposals = top.numpy()
    check(proposals.dtype == np.int64 and proposals.shape == (size, 4), "wrong proposal grid")
    return [decide(*args) for args in zip(prefixes, left, right, joint, proposals, strict=True)]


def generation(root, observer, native, protected):
    original = observer.generated()
    flags = []

    def append(prefix, a, b):
        j = len(flags)
        flags.extend(
            batch(
                observer.reader,
                [np.asarray(prefix, dtype=np.int64)],
                [tuple(a)],
                [tuple(b)],
                [original[j].lookup],
            )
        )

    for i, (label, args) in enumerate(protocol.inputs(root, "generation")):
        if i < 32:
            check(label == "linked", "changed linked order")
            _, tokens, annotations = args
            a, b = (x[label][i]["answers"] for x in (native, protected))
            for left, right, annotation in zip(a, b, annotations, strict=True):
                stop = annotation["answer"][0]
                append(tokens[:stop], left["pair"], right["pair"])
        else:
            check(label == "single" and i < 72, "changed key order")
            _, prefixes, _ = panel.inputs(*args)
            a, b = (x[label][i - 32]["scores"] for x in (native, protected))
            for name, prefix in zip(panel.CONDITIONS, prefixes, strict=True):
                append(prefix, a[name]["pair"], b[name]["pair"])
    check(len(flags) == len(original) == 752, "answer count")
    return flags


def natural(root, observer, native, protected):
    original = text._choices(observer.traces)
    flags = {n: [] for n in text.SIZES}
    for i, (label, args) in enumerate(protocol.inputs(root, "text")):
        docs, domain, start = args
        check(
            label == "text" and (domain, start) == divmod(2 * i, 64) and docs.shape == (2, 16384),
            "changed suffix order",
        )
        for j, n in enumerate(text.SIZES):
            rows = slice(2 * i, 2 * i + 2)
            prefixes = [
                np.asarray(x[-n:][:stop], dtype=np.int64)
                for x in docs
                for stop in range(n - 256, n, 32)
            ]
            left, right = (
                [tuple(pair) for row in source[str(n)][rows] for pair in row["pairs"]]
                for source in (native, protected)
            )
            current = batch(
                observer.reader, prefixes, left, right, original[j, rows].reshape(-1).tolist()
            )
            flags[n].extend([current[:8], current[8:]])
    check(all(len(grid) == 256 for grid in flags.values()), "incomplete suffix inventory")
    return flags
