"""Paired likelihood and distance checks with a fixed 4K neural base."""

from pathlib import Path

import numpy as np

from window_gain import DRAWS, STRATA, fractions, require, summary

HERE = Path(__file__).resolve().parent
DESIGN = "d12b00036f824dd41fe51546573ba9b1503230c581d99808dc55f5d9e6803a79"
STEP = 11650
WIDTH = 262144
TARGETS = 256
SHORT = 4096
PAIRS = 20
BASES = ("short", "long")
SCOPES = ("native", "local", "buffer", "full", "exchange")
GROUPS = STRATA[:2]
BINS = ("all", "first", "later")
COUNTS = (
    "changed_buffer",
    "changed_local",
    "changed_exchange",
    "true_remote",
    "any_remote",
)
COMPARISONS = {
    "native_long": "long.native",
    "same_index": "long.full",
    "local": "short.local",
    "distance": "short.buffer",
    "exchange": "short.exchange",
}
PRIMARY = "short.full"


def check_counts(record):
    require(
        type(record) is dict
        and set(record) == set(COUNTS)
        and all(type(v) is int and 0 <= v <= TARGETS for v in record.values())
        and record["true_remote"] <= record["any_remote"],
        "bad suffix counts",
    )


def split(scores):
    require(
        type(scores) is np.ndarray
        and scores.shape == (40, 2, 5, TARGETS)
        and scores.dtype == np.float64
        and np.isfinite(scores).all()
        and scores.min() >= 0,
        "bad prediction panel",
    )
    native = scores[:, :, 0]
    require(np.array_equal(native, native.astype(np.float32)), "changed neural scores")
    x = scores.reshape(2, 10, 2, 2, 5, 8, 32)
    return dict(
        all=x.mean(axis=(2, 5, 6)),
        first=x[..., 0].mean(axis=(2, 5)),
        later=x[..., 1:].mean(axis=(2, 5, 6)),
    )


def summarize(x, weights):
    require(x.shape == (2, 10) and np.isfinite(x).all(), "unpaired contrast")
    y = x.reshape(-1)
    boot = sum(w @ v for w, v in zip(weights, x, strict=True)) / 2
    z = summary(x, boot, GROUPS)
    return z, boot, y


def changes(observed, weights):
    result = {}
    errors = []
    for key, name in COMPARISONS.items():
        delta = observed[name] - observed[PRIMARY]
        row, boot, y = summarize(delta, weights)
        largest = np.flatnonzero(y > 0)
        removed = largest[np.argsort(-y[largest], kind="stable")[:3]]
        trimmed = np.delete(y, removed)
        row.update(
            positive=int((y > 0).sum()),
            negative=int((y < 0).sum()),
            tied=int((y == 0).sum()),
            median=float(np.median(y)),
            removed=int(len(removed)),
            without_largest=float(trimmed.mean()),
        )
        result[key] = row
        errors.append(np.abs(boot - row["mean"]))
    radius = float(np.quantile(np.stack(errors).max(axis=0), 0.95))
    for row in result.values():
        row["band95"] = [row["mean"] - radius, row["mean"] + radius]
    return result, radius


def report(scores, counts, anchors):
    """Return only population summaries, never target or document data."""
    parts = split(scores)
    require(
        len(counts) == 40
        and type(anchors) is np.ndarray
        and anchors.shape == (40, 2)
        and anchors.dtype == np.float64
        and np.isfinite(anchors).all()
        and anchors.min() >= 0,
        "invalid endpoint anchors",
    )
    for c in counts:
        check_counts(c)
    totals = {}
    for key, rows in (
        ("all", counts),
        ("english", counts[:20]),
        ("chinese", counts[20:]),
    ):
        totals[key] = {k: sum(r[k] for r in rows) for k in COUNTS}
    rng = np.random.Generator(np.random.PCG64(42))
    weights = np.stack([fractions(10, rng) for _ in GROUPS])
    require(
        weights.shape == (2, DRAWS, 10) and np.allclose(weights.sum(2), 1),
        "wrong draws",
    )
    outcomes = {}
    for slot, values in parts.items():
        observed = {
            f"{base}.{scope}": values[:, :, i, j]
            for i, base in enumerate(BASES)
            for j, scope in enumerate(SCOPES)
        }
        levels = {k: summarize(v, weights)[0] for k, v in observed.items()}
        effects, radius = changes(observed, weights)
        outcomes[slot] = dict(paths=levels, contrasts=effects, radius=radius)
    native = scores[:, :, 0].mean(axis=-1)
    delta = native - anchors
    comparison = {}
    for i, name in enumerate(BASES):
        col = delta[:, i]
        comparison[name] = dict(
            cpu=float(native[:, i].mean()),
            gpu=float(anchors[:, i].mean()),
            mean_cpu_minus_gpu=float(col.mean()),
            mean_abs=float(np.abs(col).mean()),
            max_abs=float(np.abs(col).max()),
        )
    gains = outcomes["all"]["contrasts"]
    wins = [key for key in COMPARISONS if gains[key]["band95"][0] > 0]
    return dict(
        outcomes=outcomes,
        counts=totals,
        native=comparison,
        criteria=dict(
            positive_lower_band=wins,
            all_five=len(wins) == 5,
            useful_beyond_131k=all(k in wins for k in ("distance", "exchange")),
        ),
        bootstrap=dict(
            pairs=20,
            groups=list(GROUPS),
            per_group=10,
            draws=DRAWS,
            seed=42,
            generator="PCG64",
            band="within slot, max absolute centered error",
        ),
    )
