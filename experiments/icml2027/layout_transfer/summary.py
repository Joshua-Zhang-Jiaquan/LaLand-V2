"""Shared family-level bootstrap. A layout replication is never an independent family."""

import numpy as np

from .panel import CONDITIONS, FAMILIES, OFFSETS, PIN, SHIFTS, VERSION, require


def _rate(total, n):
    return None if not n else total / n


def _condition(rows, c):
    by_key = [rows[c, i, o, q] for i in range(FAMILIES) for o in OFFSETS for q in SHIFTS]
    shape = (FAMILIES, len(OFFSETS), len(SHIFTS))
    return {k: np.array([d[k] for d in by_key], dtype=np.int8).reshape(shape) for k in by_key[0]}


def _counts(data, weights):
    counts = {k: int(v.sum()) for k, v in data.items()}
    n = data["full"].size
    require(
        counts["full"] + counts["partial"] + counts["abstain"] == n, "incomplete address decisions"
    )
    result = dict(cases=n, counts=counts, by_layout={k: v.sum(0).tolist() for k, v in data.items()})
    if "route_complete" in data:
        require(
            sum(
                counts[k]
                for k in (
                    "missed_route",
                    "discarded_support",
                    "wrong_address",
                    "correct_with_support",
                )
            )
            == n,
            "invalid attribution",
        )
        result["address_given_support"] = _rate(
            counts["correct_with_support"], counts["support_complete"]
        )
        for key in ("reply_first", "reply_second"):
            result["address_given_" + key] = _rate(
                int((data["address_exact"] * data[key]).sum()), counts[key]
            )
        if "generated_exact" in data:
            result["generation_given_correct_address"] = _rate(
                counts["generated_with_correct_address"], counts["address_exact"]
            )
            result["generated_first_minus_initial_top1"] = _interval(
                data["generated_first"] - data["initial_top1"], weights
            )
    return result


def _interval(change, weights):
    delta = change.mean(axis=tuple(range(1, change.ndim)))
    require(delta.shape == (FAMILIES,), "unpaired family")
    ci = np.quantile(np.einsum("ij,j->i", weights, delta), [0.025, 0.975])
    return dict(delta=float(delta.mean()), ci95=ci.tolist())


def _paired(a, b, weights):
    question = "route_complete" in a
    columns = (
        (
            "route_complete",
            "reply_first",
            "support_complete",
            "address_exact",
            "initial_top1",
            "generated_first",
            "generated_exact",
            "stale_address",
            "stale_generation",
        )
        if question
        else ("abstain", "full", "foil_address", "foil_generation")
    )
    return {k: _interval(a[k] - b[k], weights) for k in columns if k in a and k in b}


def _layout(values, weights):
    def section(a, s, t):
        return {k: v[:, s, t] for k, v in a.items()}

    keep = slice(None)
    return dict(
        offset_1_to_4_minus_0=_paired(
            section(values, slice(1, None), keep), section(values, slice(1), keep), weights
        ),
        earlier_1_minus_0=_paired(section(values, keep, 1), section(values, keep, 0), weights),
        earlier_1_to_8_minus_0=_paired(
            section(values, keep, slice(1, None)), section(values, keep, slice(1)), weights
        ),
    )


def aggregate(records, baseline):
    locked = FAMILIES * len(OFFSETS) * len(SHIFTS) * len(CONDITIONS)
    rng = np.random.default_rng(2027)
    weights = rng.multinomial(FAMILIES, np.full(FAMILIES, 1 / FAMILIES), size=10000) / FAMILIES
    methods = {}
    original = {c: _condition(records[baseline], c) for c in CONDITIONS}
    for name, rows in records.items():
        require(len(rows) == locked, "unbalanced synthetic trial grid")
        summary = {c: _condition(rows, c) for c in CONDITIONS}
        changes = {
            f"{a}_minus_{b}": _paired(summary[a], summary[b], weights)
            for a, b in (
                ("rival", "direct"),
                ("stale_first", "revision"),
                ("missing_rival", "missing"),
            )
        }
        methods[name] = dict(
            generation="generated_exact" in summary["direct"],
            conditions={k: _counts(v, weights) for k, v in summary.items()},
            within_condition={k: _layout(v, weights) for k, v in summary.items()},
            companion_effects=changes,
            versus_baseline=(
                {}
                if name == baseline
                else {k: _paired(v, original[k], weights) for k, v in summary.items()}
            ),
        )
    return dict(
        version=VERSION,
        manifest_sha256=PIN,
        split="synthetic-development",
        independent_families=FAMILIES,
        cases_per_method=locked,
        source_offsets=list(OFFSETS),
        query_left_shifts=list(SHIFTS),
        bootstrap=dict(draws=10000, seed=2027, unit="family", pointwise=True),
        baseline=baseline,
        methods=methods,
        exploratory=True,
    )
