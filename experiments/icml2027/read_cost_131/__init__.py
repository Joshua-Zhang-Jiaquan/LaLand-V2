"""Transfer the registered shorter-neural-reader comparison to two 131K checkpoints."""

import numpy as np

from source_131 import LENGTH, SHORT, TARGETS

PATHS = ("short_one", "short_two", "long_one", "long_two")
INDEX = ("none", "buffered", "full", "exchanged")
DRAW_COUNT = 10000
TOL = 1e-12


def require(ok, note="invalid paired measurement"):
    if not ok:
        raise ValueError(note)


def checked(raw):
    require(type(raw) is np.ndarray and raw.dtype == np.float64)
    require(
        raw.shape == (36, 2, 4, 4, 256) and np.isfinite(raw).all() and raw.min() >= 0
    )


def workload():
    """Per intact history, counting logical reader calls rather than hardware time."""
    rows = {}
    for name, width in zip(PATHS, (SHORT, SHORT, LENGTH, LENGTH), strict=True):
        rows[name] = dict(
            clean_neural_prefix=width - TARGETS,
            scored_blocks=TARGETS // 32,
            historical_passes=TARGETS // 32 * (1 if name.endswith("one") else 2),
            scored_targets=TARGETS,
            full_index_initial=LENGTH - TARGETS,
            full_index_predictions=TARGETS,
        )
    return rows


def effects(raw):
    """Axes pair, direction, path, index, target. Positive regret favors long two."""
    checked(raw)
    observed = {}
    for index, kind in enumerate(INDEX):
        x = raw[:, :, :, index]
        a, b, c, d = np.moveaxis(x, 2, 0)
        values = dict(zip(PATHS, (a, b, c, d), strict=True))
        values.update(
            regret=a - d,
            remove_at_65=a - b,
            remove_at_131=c - d,
            shorten_at_one=a - c,
            shorten_at_two=b - d,
            interaction=(a - b) - (c - d),
        )
        for width, query in (("65", "two"), ("131", "one")):
            err = (
                values["remove_at_" + width]
                + values["shorten_at_" + query]
                - values["regret"]
            )
            require(np.max(np.abs(err)) < TOL, "path decomposition failed")
        require(np.allclose(values["interaction"], (a - c) - (b - d), rtol=0, atol=TOL))
        observed[kind] = values
    for i, path in enumerate(PATHS):
        neural, buffered, full, exchanged = np.moveaxis(raw[:, :, i], 2, 0)
        observed[path] = dict(
            index_gain=neural - full, length=buffered - full, identity=exchanged - full
        )
    return observed


def paired(effect, draws):
    require(effect.shape == (36, 2, TARGETS))
    # Preserve both directions throughout the resampling.
    x = effect.mean(axis=-1).mean(axis=1)
    samples = x[draws].mean(axis=1)
    return dict(
        mean=float(x.mean()),
        ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
        by_domain=dict(en=float(x[:3].mean()), math=float(x[3:].mean())),
        positive=int((x > TOL).sum()),
        negative=int((x < -TOL).sum()),
        ties=int((np.abs(x) <= TOL).sum()),
    )


def draws():
    rng = np.random.Generator(np.random.PCG64(42))
    return np.column_stack(
        [
            rng.integers(3, size=(DRAW_COUNT, 3)),
            3 + rng.integers(33, size=(DRAW_COUNT, 33)),
        ]
    )


def summarize(raw, earlier=None):
    current = effects(raw)
    sample = draws()

    def table(data):
        return {
            group: {k: paired(v, sample) for k, v in w.items()}
            for group, w in data.items()
        }

    estimates = table(current)
    change = None
    if earlier is not None:
        prior = effects(earlier)
        change = table(
            {
                p: {k: v - prior[p][k] for k, v in cells.items()}
                for p, cells in current.items()
            }
        )
    return dict(
        scores=estimates,
        change=change,
        both_lower_positive=all(
            estimates["short_one"][x]["ci95"][0] > 0 for x in ("length", "identity")
        ),
    )
