"""Three post-update additive paths. Subsets are encoded as linear + 2*sparse + 4*pointer."""

from itertools import permutations
import numpy as np

from donor_65.members import require
from source_65 import analysis

PATHS = {1: "linear", 2: "sparse", 4: "pointer"}
LENGTHS = (16384, 65536)


def effects(nll):
    """nll has shape [..., subset, token]. Average marginals over all six permutations."""
    require(
        nll.ndim >= 2
        and nll.shape[-2] == 8
        and nll.dtype == np.float64
        and np.isfinite(nll).all()
        and np.min(nll) >= 0,
        "invalid path losses",
    )
    full = nll[..., 7, :]
    total = nll[..., 0, :] - full
    paths = {k: np.zeros_like(total) for k in PATHS}
    for order in permutations(PATHS):
        before = 0
        for bit in order:
            after = before | bit
            paths[bit] += nll[..., before, :] - nll[..., after, :]
            before = after
    result = dict(total=total)
    for bit, name in PATHS.items():
        result[name] = paths[bit] / 6
        result["without_" + name] = nll[..., 7 ^ bit, :] - full
    require(
        np.allclose(sum(result[k] for k in PATHS.values()), total, rtol=0, atol=1e-12),
        "path sum does not reconstruct second read",
    )
    return result


def columns(raw):
    require(
        raw.shape == (analysis.N, 2, 8, 2, 256)
        and np.array_equal(raw[:, :, :4, 1], raw[:, :, 4:, 1]),
        "missing a subset or pointer leakage",
    )
    out = {}
    for k, mode in enumerate(("live", "off")):
        x = raw[:, :, :, k]
        terms = effects(x)
        for n, length in enumerate(LENGTHS):
            out[f"{mode}_{length}"] = {
                key: value[:, n, :] for key, value in terms.items()
            }
        out[mode + "_extra"] = {
            key: value[:, 1, :] - value[:, 0, :] for key, value in terms.items()
        }
    return out


def summarize(raw, labels):
    layout = analysis.checked_layout(labels)
    result = analysis.summarize(columns(raw), layout, analysis.weights(layout))
    means = raw.mean((0, 4))
    primary = result["live_65536"]["all"]["linear"]
    diff = result["live_extra"]["all"]["linear"]
    return dict(
        parents=analysis.N,
        pairs=analysis.N // 2,
        targets=analysis.N * 256,
        attribution=result,
        losses={
            str(w): dict(live=means[i, :, 0].tolist(), off=means[i, :, 1].tolist())
            for i, w in enumerate(LENGTHS)
        },
        linear_length_criterion_met=bool(min(primary["ci95"][0], diff["ci95"][0]) > 0),
    )


def progress(first, second, labels):
    a, b = columns(first), columns(second)
    paired = {k: {term: row - a[k][term] for term, row in b[k].items()} for k in a}
    layout = analysis.checked_layout(labels)
    return analysis.summarize(paired, layout, analysis.weights(layout))
