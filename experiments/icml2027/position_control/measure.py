"""Feed a fixed set of page views to the frozen reader before exposing the target."""

from dataclasses import dataclass

import numpy as np
import torch
from chain_transfer import selector
from signature_gate import core, summary, trial
from . import views
from .counts import outcome


@dataclass
class Predictions:
    keys: list
    values: list
    passed: list
    ids: list
    use: list
    positions: torch.Tensor
    valid: torch.Tensor
    address: torch.Tensor
    fallback: torch.Tensor
    observation: object


def predict(fit, reader, items, model, gate):
    """Reproduce the original scorer and check the raw address tensor ahead of ID pooling."""
    scores, keys, obs, ids = trial.score(fit, reader, items, model)
    passed = []
    for key, score in zip(keys, scores, strict=True):
        core.signs(key, score, model, gate)
        passed.append(gate.choose(score))
    raw = fit.mix.collect(items)
    chosen, use = selector.apply(raw, reader.coef)
    unpooled = reader.reader(chosen)
    address = unpooled.address
    core.require(
        torch.equal(unpooled.top(chosen)[:, :4], obs.top)
        and address.dtype == torch.float32
        and address.shape == (len(items), 32, 32)
        and torch.isfinite(address).all()
        and (address >= 0).all()
        and not address[:, 4:].count_nonzero()
        and not address.masked_select(~chosen.valid.flatten(1)[:, None]).count_nonzero(),
        "different address, top or active positions",
    )
    return Predictions(
        keys,
        scores,
        passed,
        ids,
        use.tolist(),
        chosen.positions,
        chosen.valid,
        address,
        unpooled.fallback,
        obs,
    )


def invariant(original, moved, *, remap):
    core.require(
        moved.keys == original.keys
        and moved.use == original.use
        and all(
            torch.equal(getattr(original, k), getattr(moved, k))
            for k in ("positions", "valid", "address", "fallback")
        )
        and all(
            a == b or a is None or b is None
            for a, b in zip(original.values, moved.values, strict=True)
        ),
        "feature, support or address changed",
    )
    if remap:
        core.require(
            moved.values == original.values
            and moved.passed == original.passed
            and moved.ids == views.relabel(np.asarray(original.ids)).tolist(),
            "failed vocabulary relabeling",
        )


def batch(fit, reader, model, gate, records, study):
    # Readers get only retrieved observations. Targets, task and query order stay with the scorer.
    items = [r[0]["protected"] for r in records]
    data, starts = views.batches(items)
    base = predict(fit, reader, items, model, gate)
    predictions = []
    for i, rows in enumerate(data):
        current = predict(fit, reader, rows, model, gate)
        invariant(base, current, remap=i == 4)
        if i == 0:
            core.require(
                base.ids == current.ids and base.passed == current.passed, "identity mismatch"
            )
        predictions.append(current)
    audit, labels = trial.labels(fit, base.observation, base.ids, records)
    original = []
    for j, (_, truth, task, first, _) in enumerate(records):
        width = int((truth >= 0).sum())
        actual = truth.tolist()
        tops = [p.ids[j] for p in predictions[:4]]
        matches = [summary.correct(y, actual) for y in tops]
        core.require(
            matches[0]
            == audit[j]
            == summary.correct(predictions[4].ids[j], views.relabel(truth).tolist()),
            "relabelled accuracy or original changed",
        )
        original.append(
            summary.Answer(task, first, base.keys[j], base.values[j], base.passed[j], matches[0])
        )
        pages = [inputs[j][1] for inputs in data[:4]]
        extent = views.eligible(items[j][0], pages, truth, base.use[j], starts[j])
        outcomes = [
            outcome(hit, s.values[j] is not None, s.passed[j])
            for hit, s in zip(matches, predictions[:4], strict=True)
        ]
        if extent:
            # The first score alone imposes the restriction. No later slot can rescue a miss.
            core.require(
                sum(t[0] == actual[0] for t in tops[:extent]) <= 1,
                "multiple unique first-token hits",
            )
        study.add(
            task, first, width, extent, tops, outcomes, not np.array_equal(pages[0], pages[1])
        )
    return original, labels
