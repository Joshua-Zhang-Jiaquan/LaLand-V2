"""Fixed paired estimands for continuous 131K histories and their 65K crops."""

import numpy as np

from donor_65.members import require
from window_gain import fractions

from . import TARGETS
from .inputs import BINS

LAYOUT = (("en", 3), ("math", 33))
PAIRS = sum(n for _, n in LAYOUT)
PARENTS = 2 * PAIRS
SCORES = 18
MARKS = 7


def layout(labels, occurrences):
    require(
        labels == [d for d, n in LAYOUT for _ in range(2 * n)]
        and len(occurrences) == PARENTS
        and all(
            len(doc) == 8 and all(len(x) == 2 and set(x) <= set(BINS) for x in doc)
            for doc in occurrences
        ),
        "different domains, pair ordering or repetition labels",
    )


def checked(raw, flags):
    require(
        raw.shape == (PARENTS, SCORES, TARGETS)
        and np.isfinite(raw).all()
        and (raw >= 0).all()
        and flags.shape == (PARENTS, MARKS, 8)
        and flags.dtype == np.bool_,
        "invalid intervention dimensions",
    )
    for i in (0, 3):
        # Any choice outside the final 65K must differ from the ordered 65K pair.
        require(
            not ((flags[:, i] | flags[:, i + 1]) & ~flags[:, i + 2]).any(),
            "nonlocal read matched translated pair",
        )


def effects(raw):
    a = raw.astype(np.float64, copy=False)
    out = {}
    for i, mode in enumerate(("live", "off")):
        crop, original, swap = (a[:, k + i] for k in (0, 4, 11))
        short_gain, long_gain, donated_gain = (
            a[:, k + i + 2] - a[:, k + i] for k in (0, 4, 11)
        )
        terms = dict(
            short=crop,
            full=original,
            donated=swap,
            length=crop - original,
            identity=swap - original,
            forced_identity=a[:, 15 + i] - a[:, 8 + i],
            address_original=a[:, 8 + i] - original,
            address_donated=a[:, 15 + i] - swap,
            feedback_short=short_gain,
            feedback_full=long_gain,
            feedback_donated=donated_gain,
            feedback_length=long_gain - short_gain,
            feedback_identity=long_gain - donated_gain,
        )
        out.update({mode + "_" + k: v for k, v in terms.items()})
    out["zero"] = a[:, 17] - a[:, 10]
    out["linear"] = out["off_forced_identity"] - out["zero"]
    out["pointer_length"] = out["live_length"] - out["off_length"]
    out["pointer_identity"] = out["live_identity"] - out["off_identity"]
    return out


def matrix():
    rng = np.random.default_rng(42)
    return np.concatenate([fractions(n, rng) * (n / PAIRS) for _, n in LAYOUT], axis=1)


def intervals(e):
    """A whole resampled row contains both directions of a reciprocal pair."""
    block = np.stack(list(e.values()), axis=-1).reshape(PAIRS, 2, 8, 32, len(e))
    table = {}
    weights = matrix()
    for key, sl in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        x = block[:, :, :, sl, :].mean((1, 2, 3))
        boot = weights @ x
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        start = 0
        grouped = {}
        for group, n in LAYOUT:
            grouped[group] = x[start : start + n].mean(axis=0)
            start += n
        table[key] = {
            name: dict(
                mean=float(x[:, j].mean()),
                ci95=[float(low[j]), float(high[j])],
                by_domain={g: float(v[j]) for g, v in grouped.items()},
            )
            for j, name in enumerate(e)
        }
    return table


def zero_control(raw, flags):
    delta = raw[:, 17] - raw[:, 10]
    return dict(
        exact=not (delta.any() or flags[:, 6].any()),
        max_abs=float(np.abs(delta).max()),
        targets_different=int(np.count_nonzero(delta)),
        blocks_with_changed_input=int(flags[:, 6].sum()),
    )


def details(values, mask):
    require(mask.shape == (PARENTS, 8) and mask.dtype == np.bool_, "invalid block mask")
    return dict(
        blocks=int(mask.sum()),
        means=(
            {
                k: float(v.reshape(PARENTS, 8, 32)[mask].mean())
                for k, v in values.items()
            }
            if mask.any()
            else None
        ),
    )


def describe(e, occurrences):
    found = np.asarray(occurrences)
    full = found[:, :, 0] != "absent"
    repeated = found[:, :, 1] != "absent"
    return dict(
        no_full_match=details(e, ~full),
        neither=details(e, ~full & ~repeated),
        repeated=details(e, full | repeated),
    )


def report(raw, flags, labels, occurrences):
    checked(raw, flags)
    layout(labels, occurrences)
    values = effects(raw)
    table = intervals(values)
    controls = zero_control(raw, flags)
    support = all(
        table["all"][k]["ci95"][0] > 0 for k in ("live_length", "live_identity")
    )
    return dict(
        parents=PARENTS,
        pairs=PAIRS,
        targets=PARENTS * TARGETS,
        cluster_counts=dict(LAYOUT),
        missing=["zh", "qa"],
        singleton_strata=[d for d, n in LAYOUT if n == 1],
        draws=10000,
        seed=42,
        zero_control=controls,
        linear_interpretable=controls["exact"],
        native_both_positive=bool(support),
        effects=table,
        repetition=describe(values, occurrences),
        routes={
            group: {
                name: details(values, flags[:, offset + i])
                for i, name in enumerate(("exchanged", "buffer", "different"))
            }
            for group, offset in (("original", 0), ("donated", 3))
        },
    )


def change(before, before_flags, after, after_flags, labels, occurrences):
    layout(labels, occurrences)
    checked(before, before_flags)
    checked(after, after_flags)
    a, b = effects(before), effects(after)
    delta = {k: b[k] - a[k] for k in a}
    controls = [
        zero_control(x, flags)
        for x, flags in ((before, before_flags), (after, after_flags))
    ]
    return dict(
        effects=intervals(delta),
        repetition=describe(delta, occurrences),
        controls=controls,
        linear_interpretable=all(v["exact"] for v in controls),
        pairs=PAIRS,
        draws=10000,
        seed=42,
    )
