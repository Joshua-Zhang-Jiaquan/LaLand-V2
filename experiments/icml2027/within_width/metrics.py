"""Resample whole documents within language, retaining all paired observations."""

import numpy as np
from window_gain import ARMS, DRAWS, STRATA, fractions, require, summary

LANGUAGES = STRATA[:2]
PAIRS = (("F2", "F1"), ("H2", "H1"), ("H2", "F2"), ("H1", "F2"))
STATES = ("latest", "stale", "other")


def _groups(x):
    return {"all": x.reshape(-1), **dict(zip(LANGUAGES, x, strict=True))}


def _changes(delta):
    return {
        d: dict(improved=int((z > 0).sum()), regressed=int((z < 0).sum()), tied=int((z == 0).sum()))
        for d, z in _groups(delta).items()
    }


def _measurements(series, sign, weights):
    """Raw values for each reader. Orient all changes and paired advantages favorably."""

    def estimate(x):
        # Integer counts avoid numerical ties turning into small signed rate differences.
        resampled = sum(w @ v for w, v in zip(weights, x, strict=True)) / 40
        return summary(x, resampled, LANGUAGES)

    def levels(values, direction):
        start, end = values
        delta = direction * (end - start)
        return dict(
            profile=estimate(start),
            end=estimate(end),
            change=estimate(delta),
            counts=_changes(delta),
        )

    readers = {arm: levels(x, sign) for arm, x in series.items()}
    gaps = {}
    for left, right in PAIRS:
        gap = sign * (series[left] - series[right])
        gaps[f"{left}_vs_{right}"] = levels(gap, 1)
    return dict(readers=readers, contrasts=gaps)


def _column(profile, end, panel, value):
    return {
        arm: np.asarray(
            [[value(r) for r in group[arm][panel]] for group in (profile, end)], dtype=np.float64
        ).reshape(2, 2, 20)
        for arm in ARMS
    }


def _matrix(latest, stale):
    # The two targets are distinct. A revision can also emit neither answer.
    require((latest + stale <= 1).all(), "revision matches both targets")
    state = np.where(latest == 1, 0, np.where(stale == 1, 1, 2))
    encoded = 3 * state[0] + state[1]
    return {
        d: np.bincount(x, minlength=9).reshape(3, 3).tolist() for d, x in _groups(encoded).items()
    }


def _controls(before, after):
    """Count exact-match controls without conflating a removed-evidence hit with success."""

    def counts(x, y):
        return dict(
            profile=int(x.sum()),
            end=int(y.sum()),
            gained=int((y > x).sum()),
            lost=int((y < x).sum()),
        )

    final = _groups(after)
    return {d: counts(x, final[d]) for d, x in _groups(before).items()}


def compare(profile, end):
    """Compare already authenticated and paired reports on two separate panels."""
    rng = np.random.Generator(np.random.PCG64(42))
    weights = [np.rint(fractions(20, rng) * 20) for _ in LANGUAGES]
    require(
        all(w.shape == (DRAWS, 20) and (w.sum(1) == 20).all() for w in weights),
        "unexpected bootstrap draws",
    )
    short = _column(profile, end, "constructed", lambda row: row["short"]["nll"])
    full = _column(profile, end, "constructed", lambda row: row["long"]["nll"])
    gain = {a: short[a] - full[a] for a in ARMS}
    language = dict(
        nll_4k=_measurements(short, -1, weights),
        nll_full=_measurements(full, -1, weights),
        gain=_measurements(gain, 1, weights),
    )
    trial = {
        k: _column(profile, end, "trials", lambda row: row[k])
        for k in ("latest", "stale", "exact", "removed", "unrelated")
    }
    latest, stale = trial["latest"], trial["stale"]
    controls = {}
    for a in ARMS:
        by_type = {k: _controls(*trial[k][a]) for k in ("exact", "removed", "unrelated")}
        by_type["net"] = {
            d: {
                point: by_type["exact"][d][point] - by_type["removed"][d][point]
                for point in ("profile", "end")
            }
            for d in ("all", *LANGUAGES)
        }
        controls[a] = by_type
    revision = dict(
        state_order=list(STATES),
        profile_to_end={a: _matrix(latest[a], stale[a]) for a in ARMS},
        latest=_measurements(latest, 1, weights),
        stale=_measurements(stale, -1, weights),
        exact_controls=controls,
        min_original_gap=min(r["gap"] for r in profile["F1"]["trials"]),
    )
    return dict(constructed=language, revision=revision)
