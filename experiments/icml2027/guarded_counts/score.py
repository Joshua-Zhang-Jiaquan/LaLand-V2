"""Observation-only restoration, then separate lexical and linked scoring."""

from collections import Counter

import numpy as np
import torch

from prefix_counts import address, score as base
from prefix_counts.counter import need
from signature_gate import summary

from . import packets

GUARDED = ("guarded", "shuffle")
ARMS = ("native", "raw", *GUARDED)


def restore(block, candidate):
    """Restore every address in any slot that changed a standalone FP32 decision."""

    def decision(weight):
        return address.propose(block.ids, weight, block.fallback)

    need(
        candidate.shape == block.weights.shape
        and candidate.dtype == block.weights.dtype == torch.float64
        and torch.isfinite(candidate).all()
        and (candidate >= 0).all()
        and torch.equal(candidate > 0, block.weights > 0)
        and torch.equal(decision(block.weights), block.original),
        "invalid distribution or reference decision",
    )
    revert = decision(candidate) != block.original
    result = torch.where(revert[..., None], block.weights, candidate)
    need(
        torch.equal(decision(result), block.original)
        and torch.equal(result[revert], block.weights[revert])
        and torch.equal(result[~revert], candidate[~revert]),
        "individual proposal or weight changed",
    )
    return result, int(revert.sum())


def variants(block, *, audit):
    raw = address.tilt(block.weights, block.real, -1.0, audit=audit)
    placebo = address.tilt(block.weights, block.control, -1.0, audit=audit)
    guarded, nr = restore(block, raw)
    shuffle, ns = restore(block, placebo)
    return dict(native=block.weights, raw=raw, guarded=guarded, shuffle=shuffle), dict(
        guarded=nr, shuffle=ns
    )


def ordinary_report(rows, reverted):
    need(
        tuple(rows) == (base.BASE, *ARMS)
        and all(
            x.shape == (3072, 2)
            and np.isfinite(x).all()
            and np.array_equal(x[:, 1], rows[base.BASE][:, 1])
            for x in rows.values()
        ),
        "incomplete or unequal ordinary populations",
    )
    changes = np.stack(
        [(rows["guarded"][:, 0] - rows[k][:, 0]) / 256 for k in ("native", "shuffle")], axis=1
    )
    return dict(
        rows=3072,
        blocks=24576,
        tokens=786432,
        active=98304,
        inactive=688128,
        scores={k: base.losses(v) for k, v in rows.items()},
        paired=base.intervals(changes),
        reverts=dict(reverted),
        draws=base.DRAWS,
        seed=base.SEED,
    )


def ordinary(root, role, fit, reader):
    rng = base.generator(packets.ROLES[role][3])
    rows = {k: [] for k in (base.BASE, *ARMS)}
    reverted = Counter()
    feed = packets.stream_for(role).ordinary(root, "out", fit)
    for i, (exposures, targets) in enumerate(feed):
        block = address.prepare(exposures, reader, rng)
        models, counts = variants(block, audit=i % 8 == 0)
        reverted.update(counts)
        values = base.score(block, models, targets)
        for k, row in values.items():
            rows[k].append(row.reshape(32, 8, 2).sum(1))
        if (i + 1) % 24 == 0:
            print(role, "ordinary", (i + 1) * 32, flush=True)
    return ordinary_report({k: np.concatenate(a) for k, a in rows.items()}, reverted)


def group(rows, choose):
    selected = {k: [t for t in row if choose(t)] for k, row in rows.items()}
    native = selected["native"]
    need(
        native and all(selected[k] == native for k in GUARDED),
        "individual recovery or gate changed",
    )
    table = {k: base.marginals(row) for k, row in selected.items()}
    delta = {}
    for arm in ARMS[1:]:
        changes = [(t.correct, n.correct) for t, n in zip(selected[arm], native, strict=True)]
        delta[arm] = dict(wins=changes.count((True, False)), losses=changes.count((False, True)))
    return dict(scores=table, vs_native=delta)


def linked(root, role, fit, reader, model, gate):
    rng = base.generator(packets.ROLES[role][3] + 1)
    rows = {k: [] for k in ARMS}
    reverted = Counter()
    labels = 0
    for i, (exposures, targets) in enumerate(packets.stream_for(role).linked(root, fit)):
        block = address.prepare(exposures, reader, rng)
        models, counts = variants(block, audit=i % 8 == 0)
        reverted.update(counts)
        calls = base.linked_decisions(block, models, model, gate)
        need(all(calls[k] == calls["native"] for k in GUARDED), "proposal or gate mismatch")
        for k, predictions in calls.items():
            for (key, s, passed, ids), target in zip(predictions, targets, strict=True):
                hit = summary.correct(ids, target.ids.tolist())
                rows[k].append(summary.Answer(target.task, target.first, key, s, passed, hit))
        labels += sum(int((t.ids >= 0).sum()) for t in targets)
        if (i + 1) % 16 == 0:
            print(role, "linked", len(rows["native"]), flush=True)
    need(
        len(rows["native"]) == 16384
        and sum(a.first for a in rows["native"]) == 1024
        and labels == packets.ROLES[role][2]
        and {a.task for a in rows["native"]} == set(summary.TASKS),
        "incomplete linked population",
    )
    return dict(
        labels=labels,
        slots=65536,
        reverts=dict(reverted),
        all=group(rows, lambda t: True),
        first=group(rows, lambda t: t.first),
        tasks={k: group(rows, lambda t: t.task == k) for k in summary.TASKS},
    )


def favorable(results):
    need(set(results) == set(packets.ROLES), "both training packets required")
    for v in results.values():
        bounds = v["ordinary"]["paired"]
        need(set(bounds) == {"native", "shuffle"}, "missing paired control")
    return all(
        v["ordinary"]["paired"][k]["interval95"][1] < 0
        for v in results.values()
        for k in ("native", "shuffle")
    )
