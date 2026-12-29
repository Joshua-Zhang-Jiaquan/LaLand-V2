"""Replay unedited protected pages in order. Scored tokens travel on a separate channel."""

from dataclasses import dataclass
import numpy as np

from bridge_probe.conditional import ConditionalIndex
from signature_gate import packets
from .counter import BLOCK, Prefix, need, outside_reference

WIDTH = 16384
SUFFIX = 256


@dataclass(frozen=True)
class Target:
    ids: np.ndarray
    fallback: np.ndarray | None = None
    task: str | None = None
    first: bool = False


def natural(ids, mix, *, audit):
    """Yield the same eight block predictions as mix.language_pairs, in causal order."""
    need(ids.shape == (WIDTH,), "16K ordinary training row only")
    table = Prefix()
    index = ConditionalIndex()
    for cut in range(WIDTH - SUFFIX, WIDTH, BLOCK):
        prefix = ids[:cut]
        item, _ = mix.route(prefix, index, table.size)
        table.append(prefix[table.size :])
        external = table.read(prefix, item)
        y = ids[cut : cut + BLOCK].copy()
        b = table.fallback(external, y)
        if audit and cut in (WIDTH - SUFFIX, WIDTH - BLOCK):
            outside_reference(prefix, external, y, b)
        yield external, Target(y, b)


def ordinary(root, role, fit):
    need(role in ("fit", "out"), "unexpected ordinary packet")
    rows, ids = packets.load(root, role, fit)
    items = []
    seen = 0
    for row, source in zip(rows, ids, strict=True):
        if row["task"] != "plain":
            continue
        need(not row["answers"] and not row["annotations"], "unexpected ordinary labels")
        items.extend(natural(np.asarray(source), fit.mix, audit=seen % 128 == 0))
        seen += 1
        if seen % 32 == 0:
            need(len(items) == 256, "incomplete ordinary batch")
            yield list(zip(*items, strict=True))
            items = []
    need(seen == 3072 and not items, "ordinary population")


def linked(root, fit):
    """Reconcile each protected pair with the original packed row and block start."""
    rows, ids = packets.load(root, "out", fit)
    documents = iter(
        (row, np.asarray(source))
        for row, source in zip(rows, ids, strict=True)
        if row["task"] != "plain"
    )
    count = 0
    for records in packets.linked(root, "out", fit):
        batch = []
        for bundle, truth, task, first, _ in records:
            j = count % 16
            if not j:
                row, source = next(documents)
                table = Prefix()
                need(len(row["answers"]) == 16 and source.shape == (WIDTH,), "linked extent")
            start, end = row["answers"][j]
            need(
                task == row["task"]
                and bool(first) == (j == 0)
                and table.size < start < end <= WIDTH
                and start % 32 == 0,
                "wrong historical cutoff or linked row",
            )
            prefix = source[:start]
            table.append(prefix[table.size :])
            external = table.read(prefix, bundle["protected"])
            need(np.array_equal(source[start:end], truth[truth >= 0]), "linked scoring alignment")
            if count // 16 % 64 == 0 and j in (0, 15):
                sample = source[start : start + BLOCK]
                b = table.fallback(external, sample)
                outside_reference(prefix, external, sample, b)
            batch.append((external, Target(truth, task=task, first=bool(first))))
            count += 1
        yield list(zip(*batch, strict=True))
    need(count == 16384 and next(documents, None) is None, "linked population")
