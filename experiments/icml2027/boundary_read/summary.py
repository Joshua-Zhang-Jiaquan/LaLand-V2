"""Stratified paired analysis of one model on the development boundary reads.

Each arm reports mean first-token NLL and counts. Contrasts are differences
of paired NLLs or rates. Gains mean lower loss or a higher indicator or net
score. A removed-history hit tracks the original address alone. These changes
describe correctness and address selection, without comparing generated IDs.
"""

import math

import numpy as np

ARMS = ("native", "exact", "singles", "cube", "full", "evidence", "wrong")
LANGUAGES = ("english", "chinese")
HISTORIES = ("intact", "removed")
METRICS = ("nll", "first", "exact", "hit")
PAIRS = tuple((arm, "native") for arm in ARMS[1:]) + (("evidence", "wrong"),)
SEED = 20261230
DRAWS = 10000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(record, expected):
    _require(type(record) is dict and record.keys() == set(expected), "Unexpected fields")


def _validated(rows):
    _require(type(rows) is list and len(rows) == 40, "Expected 40 paired prompts")
    scores = np.empty((40, len(ARMS), len(HISTORIES), len(METRICS)), dtype=np.float64)
    for i, row in enumerate(rows):
        _keys(row, ("language", *HISTORIES))
        _require(
            type(row["language"]) is str and row["language"] == LANGUAGES[i // 20],
            "Unexpected language order",
        )
        for h, history in enumerate(HISTORIES):
            _keys(row[history], ARMS)
            for a, arm in enumerate(ARMS):
                cell = row[history][arm]
                _keys(cell, METRICS)
                nll = cell["nll"]
                _require(type(nll) is float and math.isfinite(nll) and nll >= 0, "Invalid NLL")
                for metric in METRICS[1:]:
                    bit = cell[metric]
                    _require(type(bit) is int and bit in (0, 1), "Invalid outcome bit")
                _require(cell["exact"] <= cell["first"], "Exact answer missed first token")
                if arm in ("evidence", "wrong"):
                    _require(cell["hit"] == int(arm == "evidence"), "Oracle address mismatch")
                scores[i, a, h] = [cell[key] for key in METRICS]
    return scores


def _arm(scores):
    result = {}
    for h, history in enumerate(HISTORIES):
        mean = float(scores[:, h, 0].mean())
        _require(math.isfinite(mean), "Nonfinite mean NLL")
        result[history] = dict(nll=mean)
        for k, metric in enumerate(METRICS[1:], 1):
            result[history][metric] = int(scores[:, h, k].sum())
    result["net_exact"] = result["intact"]["exact"] - result["removed"]["exact"]
    return result


def _contrast(delta, indices, lower=False):
    # Only one metric's samples are materialized at a time.
    observed = float(delta.mean())
    samples = delta[indices].mean(axis=1)
    _require(math.isfinite(observed) and np.isfinite(samples).all(), "Nonfinite paired means")
    ci = np.quantile(samples, (0.025, 0.975), method="linear")
    _require(np.isfinite(ci).all(), "Nonfinite interval")
    improvement = -delta if lower else delta
    return dict(
        estimate=observed,
        ci95=ci.tolist(),
        gains=int((improvement > 0).sum()),
        losses=int((improvement < 0).sum()),
        ties=int((improvement == 0).sum()),
    )


def _group(scores, indices):
    by_arm = {arm: scores[:, a] for a, arm in enumerate(ARMS)}
    contrasts = {}
    for left, right in PAIRS:
        delta = by_arm[left] - by_arm[right]
        result = {}
        for h, history in enumerate(HISTORIES):
            result[history] = {
                metric: _contrast(delta[:, h, k], indices, lower=metric == "nll")
                for k, metric in enumerate(METRICS)
            }
        # Difference in net recovery can range from -2 to 2 for one prompt.
        exact = delta[:, :, METRICS.index("exact")]
        result["net_exact"] = _contrast(exact[:, 0] - exact[:, 1], indices)
        contrasts[f"{left}_minus_{right}"] = result
    return dict(
        queries=len(scores),
        arms={arm: _arm(values) for arm, values in by_arm.items()},
        contrasts=contrasts,
    )


def summarize(rows):
    """Use one shared draw across both histories and all arms, keeping models separate."""
    scores = _validated(rows)
    draws = np.random.default_rng(SEED).integers(0, 20, size=(DRAWS, 2, 20))
    with np.errstate(over="ignore", invalid="ignore"):
        languages = {
            name: _group(scores[20 * i : 20 * (i + 1)], draws[:, i, :])
            for i, name in enumerate(LANGUAGES)
        }
        draws[:, 1, :] += 20
        overall = _group(scores, draws.reshape(DRAWS, 40))
    primary = {
        name: overall["contrasts"][name]["intact"]["nll"]
        for name in ("evidence_minus_wrong", "full_minus_native")
    }
    return dict(seed=SEED, draws=DRAWS, overall=overall, languages=languages, primary=primary)
