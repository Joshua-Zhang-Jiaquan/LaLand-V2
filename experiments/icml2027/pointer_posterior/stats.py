"""Reconstruct paired document contrasts from the complete archived likelihoods."""

import numpy as np

from address_state import analysis as registered
from address_state.policy import mixture
from donor_65.members import require
from .probability import trajectory

PARTS = ("all", "first", "later")


def observations(raw, prior):
    """Each observation comprises the same 8 blocks of 32 teacher-forced labels."""
    require(
        raw.shape == (registered.TOTAL, 4, 8, 32)
        and raw.dtype == np.float64
        and np.isfinite(raw).all()
        and (raw >= -1e-10).all(),
        "invalid deployment rows",
    )
    decisions, past, cues = registered.assigned(prior)
    active = cues[0] == 2
    require(
        np.array_equal(raw[:, 0][~active], raw[:, 1][~active]),
        "intervention on unchanged address",
    )
    reduced = []
    odds = []
    for item in raw:
        scores, state = trajectory(item[0], item[1])
        reduced.append(scores)
        odds.append(state)
    series = {k: np.stack([r[k] for r in reduced]) for k in reduced[0]}
    series["deployed_cued"] = raw[:, 2]
    values = {k: (v.sum(2), v[:, :, 0]) for k, v in series.items()}
    require(
        all(
            np.allclose(actual, reference, rtol=0, atol=1e-10)
            for actual, reference in zip(
                values["deployed_cued"], decisions["cued"], strict=True
            )
        ),
        "cued reader moved",
    )
    for name in ("short", "native", "terminal", "address_mix", "context_mix"):
        values[name] = decisions[name]
    # Independent check using only expert block sums and first positions.
    total, first, regret = mixture(
        values["cued"][0],
        values["alternate"][0],
        values["cued"][1],
        values["alternate"][1],
    )
    discrepancy = max(
        float(np.max(np.abs(left - right)))
        for left, right in zip((total, first), values["posterior"], strict=True)
    )
    require(discrepancy < 1e-9, "independent prefix calculation disagrees")
    n_active = int(active.sum())
    touched = int(active.any(1).sum())
    metrics = dict(
        changed_blocks=n_active,
        changed_documents=touched,
        suffixes=registered.TOTAL,
        total_blocks=int(active.size),
        logical_extra_token_slots_at_most=n_active * 32,
        vectorized_extra_blocks=touched * 8,
        vectorized_extra_values_including_recent=touched * 8 * 48,
        decoder_calls=len(raw),
        vocabulary_rows=len(raw) * 256,
        max_regret_nats=float(regret.max()),
        max_abs_independent_nats=discrepancy,
        max_abs_likelihood_change_from_normalization=float(
            np.abs(raw[:, 2] - raw[:, 0]).max()
        ),
        alternate_max_abs_log_odds=float(np.max(np.abs(odds))),
    )
    slots = {}
    for part in PARTS:
        means = {}
        for key, (block, start) in values.items():
            obs = {"all": block / 32, "first": start, "later": (block - start) / 31}[
                part
            ]
            means[key] = obs.mean(1)
        slots[part] = means
    return slots, metrics


def differences(ps):
    return {
        **{
            k + "_minus_posterior": v - ps["posterior"]
            for k, v in ps.items()
            if k != "posterior"
        },
        "deployed_minus_fp64": ps["deployed_cued"] - ps["cued"],
        "address_mix_gain": ps["deployed_cued"] - ps["address_mix"],
        "static_gain": ps["cued"] - ps["static"],
    }


def summary(means, metrics, weights):
    results = {}
    for label, v in means.items():
        results[label] = dict(
            nll={k: float(x.mean()) for k, x in v.items()},
            contrasts={
                k: registered.contrast(x, weights) for k, x in differences(v).items()
            },
        )
    effects = results["all"]["contrasts"]
    good = lambda name: effects[name + "_minus_posterior"]["ci95"][0] > 0
    eligible = good("cued") and good("native") and good("short")
    return dict(
        usage=metrics,
        results=results,
        development=dict(
            primary_positive=good("cued"),
            repair=eligible,
            posterior_over_static=good("static"),
            carry_over_reset=good("reset"),
            all_conditions=eligible and good("static") and good("reset"),
        ),
    )


def interaction(first, second):
    require(set(first) == set(second) == set(PARTS), "unmatched slots")
    draws = registered.bootstrap()
    report = {}
    for key in PARTS:
        a, b = first[key], second[key]
        x, y = differences(a), differences(b)
        report[key] = dict(
            F1_minus_F2_posterior=registered.contrast(
                a["posterior"] - b["posterior"], draws
            ),
            F2_minus_F1_effects={
                k: registered.contrast(y[k] - v, draws) for k, v in x.items()
            },
        )
    return report
