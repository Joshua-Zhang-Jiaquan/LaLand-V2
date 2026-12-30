"""Paired, stratified endpoint contrasts using shared draws for all six screens."""

from factorial_dev.effects import DRAWS, check, contrasts, resample
from factorial_dev.panel import align
from . import DESIGNS, LABELS, PROTOCOL


def terms(axes, slots):
    x, y = axes
    a, b, c, d = slots
    return {
        x: [-0.5, 0.5, -0.5, 0.5],
        y: [-0.5, -0.5, 0.5, 0.5],
        "interaction": [1, -1, -1, 1],
        f"{b}-{a}": [-1, 1, 0, 0],
        f"{d}-{c}": [0, 0, -1, 1],
        f"{c}-{a}": [-1, 0, 1, 0],
        f"{d}-{b}": [0, -1, 0, 1],
    }


def summarize(rows):
    check(set(rows) == set(LABELS) and DRAWS == PROTOCOL["draws"], "different gate panel")
    aligned = align([rows[k] for k in LABELS], answers=True)
    draws = {}
    for key, (values, weights, seed) in aligned.items():
        group = {"probe_net": "probes", "exact": "linked", "linked_nll": "linked"}.get(
            key, "language"
        )
        check(seed == PROTOCOL["bootstrap_seeds"][group], "changed resampling seed")
        draws[key] = resample(values, weights, seed=seed)
    draws["context_benefit"] = tuple(
        a - b for a, b in zip(draws["short_nll"], draws["long_nll"], strict=True)
    )
    output = {}
    for name, (axes, slots) in DESIGNS.items():
        indices = [list(LABELS).index(k) for k in slots]
        design = terms(axes, slots)
        output[name] = {
            key: contrasts(design, means[indices], replicates[indices])
            for key, (means, replicates) in draws.items()
        }
    return output
