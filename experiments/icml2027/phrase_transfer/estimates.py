"""Case-free paired proportions for the fixed natural phrase-transfer panel."""

from collections.abc import Mapping

import numpy as np

LENGTHS = ("4096", "16384")
ARMS = ("P0R0", "P0R1", "P1R0", "P1R1")
DOMAINS = ("english", "chinese", "math", "qa")
COMMON = ("key", "room", "eligible", "far", "ambiguous")
RETRIEVAL = ("lexical", "protected", "support", "joint")
ADDRESS = ("full", "exact", "accepted", "accepted_exact", "wrong_full", "wrong_ambiguous")
CHANGES = ("changed", "changed_joint", "changed_protected")
OUTCOMES = (*RETRIEVAL, "first", "four", *ADDRESS, *CHANGES)
METRICS = COMMON + OUTCOMES
SEED = 20261230
DRAWS = 10000


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(record, names):
    _need(isinstance(record, Mapping) and set(record) == set(names), "unexpected panel fields")


def _same(a, b):
    _need(np.array_equal(a, b), "inconsistent paired outcomes")


def _check_cell(row, base):
    _keys(row, METRICS)
    for k in METRICS:
        v = row[k]
        _need(
            isinstance(v, np.ndarray)
            and not np.ma.isMaskedArray(v)
            and v.dtype == np.int64
            and v.shape == (4, 64, 8)
            and v.min() >= 0
            and v.max() <= 1,
            "expected int64 indicator panel",
        )
    for k in COMMON:
        _same(row[k], base[k])
    for child, parent in (
        ("room", "key"),
        ("eligible", "room"),
        ("far", "eligible"),
        ("ambiguous", "eligible"),
        ("lexical", "eligible"),
        ("protected", "eligible"),
        ("support", "protected"),
        ("lexical", "four"),
        ("four", "first"),
        ("exact", "full"),
        ("accepted", "full"),
        ("changed_protected", "changed"),
        ("changed_joint", "changed"),
    ):
        _need((row[child] <= row[parent]).all(), f"{child} without {parent}")
    _same(row["joint"], np.where(row["accepted"], row["protected"], row["lexical"]))
    _same(row["accepted_exact"], row["accepted"] & row["exact"])
    _same(row["wrong_full"], row["full"] - row["exact"])
    _same(row["wrong_ambiguous"], row["wrong_full"] & row["ambiguous"])
    for change, fields in (
        ("changed", ("lexical", "first", "four")),
        ("changed_protected", ("protected", "support", *ADDRESS)),
        ("changed_joint", ("joint",)),
    ):
        same = row[change] == 0
        for k in fields:
            _same(row[k][same], base[k][same])
    for accepted, change in ((0, "changed"), (1, "changed_protected")):
        same = (row["accepted"] == accepted) & (base["accepted"] == accepted)
        _same(row["changed_joint"][same], row[change][same])


def _validate(records):
    _keys(records, LENGTHS)
    for length in LENGTHS:
        arms = records[length]
        _keys(arms, ARMS)
        for arm in ARMS:
            _check_cell(arms[arm], arms["P0R0"])
        _need(not any(arms["P0R0"][k].any() for k in CHANGES), "baseline changed")
    short, long = (records[length]["P0R0"] for length in LENGTHS)
    _need(not short["far"].any(), "distant access at 4K")
    # Matched suffixes: any extra eligible page must precede the final 4K.
    _same(long["eligible"], short["eligible"] | long["far"])
    for k in ("key", "room", "ambiguous"):
        _need((short[k] <= long[k]).all(), "missing short-span evidence")


def _ratio(x, n):
    return x / n if n else None


def _counts(row, index):
    values = {k: row[k][index] for k in METRICS}
    n = values["eligible"].size
    counts = {k: int(v.sum()) for k, v in values.items()}
    eligible = values["eligible"] == 1
    return dict(
        counts=counts,
        rates={k: x / n for k, x in counts.items()},
        given_eligible={
            k: _ratio(int(values[k][eligible].sum()), counts["eligible"]) for k in OUTCOMES
        },
        precision=dict(
            exact_given_full=_ratio(counts["exact"], counts["full"]),
            exact_given_accept=_ratio(counts["accepted_exact"], counts["accepted"]),
            wrong_full_given_ambiguous=_ratio(counts["wrong_ambiguous"], counts["ambiguous"]),
        ),
    )


def _group(arms, index):
    n = arms["P0R0"]["key"][index].size
    return dict(documents=n // 8, queries=n, arms={k: _counts(arms[k], index) for k in ARMS})


def _weights():
    """One common draw stream for both spans, all arms, numerators and denominators."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(64, size=(DRAWS, 4, 64)).astype(np.uint8)
    weights = np.empty(ids.shape, dtype=np.int16)
    for start in range(0, DRAWS, 128):
        take = ids[start : start + 128]
        offsets = 64 * np.arange(4 * len(take)).reshape(-1, 4, 1)
        weights[start : start + len(take)] = np.bincount(
            (offsets + take).ravel(), minlength=take.size
        ).reshape(take.shape)
    return weights.reshape(DRAWS, 256)


def _draw_counts(weights, values):
    # At most 2048 signed queries per draw. All eight positions stay together.
    totals = values.sum(-1).reshape(256).astype(np.int16)
    return weights @ totals if totals.any() else np.zeros(DRAWS, dtype=np.int16)


def _verify_primary(base, arm, report, draws):
    """Reconstruct the primary with explicit paired document sums and fresh indexing."""
    totals = np.array(
        [
            [
                sum(int(y) - int(x) for x, y in zip(a, b, strict=True))
                for a, b in zip(left, right, strict=True)
            ]
            for left, right in zip(base, arm, strict=True)
        ]
    )
    _need(
        report["n"] == 2048 and report["delta"] == int(totals.sum()) / 2048, "primary disagreement"
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    checks = np.empty(DRAWS)
    for start in range(0, DRAWS, 100):
        indices = rng.integers(64, size=(100, 4, 64))
        checks[start : start + 100] = (
            totals[np.arange(4)[None, :, None], indices].sum((1, 2)) / 2048
        )
    _same(checks, draws)
    checks.sort()
    for p, actual in zip((0.025, 0.975), report["ci95"], strict=True):
        h = p * (DRAWS - 1)
        i = int(h)
        expected = checks[i] + (h - i) * (checks[i + 1] - checks[i])
        _need(abs(expected - actual) <= 1e-15, "primary interval disagreement")


def _paired(base, arm, weights, denom, mask=None, verify=False):
    difference = arm - base
    n = difference.size if mask is None else int(mask.sum())
    if mask is not None:
        difference = difference * mask
    gains = int((difference > 0).sum())
    losses = int((difference < 0).sum())
    good = denom > 0
    draws = _draw_counts(weights, difference)[good] / denom[good]
    report = dict(
        n=n,
        gains=gains,
        losses=losses,
        ties=n - gains - losses,
        delta=_ratio(gains - losses, n),
        ci95=np.quantile(draws, [0.025, 0.975], method="linear").tolist() if draws.size else None,
        valid_draws=int(draws.size),
    )
    if verify:
        _verify_primary(base, arm, report, draws)
    return report


def _span(arms, weights, is_long):
    base = arms["P0R0"]
    all_queries = np.full(DRAWS, base["eligible"].size)
    eligible = _draw_counts(weights, base["eligible"])
    contrasts = {}
    for k in ARMS[1:]:
        contrasts[k] = dict(
            all={
                m: _paired(
                    base[m],
                    arms[k][m],
                    weights,
                    all_queries,
                    verify=is_long and k == "P1R0" and m == "lexical",
                )
                for m in OUTCOMES
            },
            given_eligible={
                m: _paired(base[m], arms[k][m], weights, eligible, base["eligible"])
                for m in OUTCOMES
            },
        )
    return dict(
        overall=_group(arms, slice(None)),
        domains={key: _group(arms, i) for i, key in enumerate(DOMAINS)},
        contrasts=contrasts,
    )


def summarize(records):
    """Positive deltas always mean more flags, including for wrong proposals.

    Conditional effects pool eligible queries under domain-stratified whole-document
    draws. Zero-denominator draws are omitted from that interval and counted via
    valid_draws. Empty observed sets have null rates and null intervals.
    """
    _validate(records)
    weights = _weights()
    lengths = {k: _span(records[k], weights, k == "16384") for k in LENGTHS}
    primary = lengths["16384"]["contrasts"]["P1R0"]["all"]["lexical"]
    four = {k: v["contrasts"]["P1R0"]["all"]["four"]["delta"] for k, v in lengths.items()}
    positive = primary["ci95"][0] > 0
    preserved = min(four.values()) >= 0
    return dict(
        seed=SEED,
        draws=DRAWS,
        primary=primary,
        lengths=lengths,
        decision=dict(
            positive_lower_bound=positive,
            four_deltas=four,
            no_four_decline=preserved,
            replay_justified=positive and preserved,
        ),
    )
