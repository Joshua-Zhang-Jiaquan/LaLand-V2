"""Matched interventions with fixed prompts and targets, plus promotion checks."""

import math
import numpy as np
import torch

from confirmation_window import project
from evaluation import decision
from evaluation.long_context import digest, is_hash
from .campaign import require
from .local import archive_bytes


@torch.no_grad()
def intervene(model, prefix, answer, forced, seed):
    """Greedy one-block replay on the same clean prefix, including an oracle diagnostic."""
    require(
        not model.training
        and prefix.ndim == 2
        and answer.ndim == 2
        and len(prefix) == len(answer)
        and 0 < answer.size(1) <= 32,
        "expected evaluation rows",
    )
    require(
        prefix.size(1) % 32 == 0
        and prefix.size(1) > 0
        and forced.shape == (len(prefix), 1, 2)
        and (forced >= 0).any(-1).all(),
        "missing evidence pages",
    )
    state = model.commit(prefix, seeds=seed)
    results = {}
    for mode, options in (
        ("live", {}),
        ("no_memory", dict(no_memory=True)),
        ("no_feedback", dict(no_feedback=True)),
        ("no_pointer", dict(no_copy=True)),
        ("forced", dict(force=forced)),
    ):
        logits, tokens, _, _ = model.predict(state, seed=seed, diagnostics=options)
        require(torch.isfinite(logits).all(), "nonfinite scores")
        matches = tokens[:, : answer.size(1)] == answer
        results[mode] = dict(exact=matches.all(-1).sum().item(), first=matches[:, 0].sum().item())
    return dict(rows=len(prefix), bytes=archive_bytes(state), interventions=results)


def context_effect(rows, expected):
    """Require gains on the same documents for all three controls, grouped by domain."""
    require(set(rows) == {42, 43, 44}, "three confirmation seeds required")
    scenarios = ("short", "shuffled", "removed")
    values = {key: [] for key in scenarios}
    for seed in sorted(rows):
        records = rows[seed]
        keys = [(r["domain"], r["source"], r["suffix"], r["controls"]) for r in records]
        require(
            digest(keys) == expected
            and len(set(k[1] for k in keys)) == len(keys)
            and all(is_hash(k[1]) and is_hash(k[2]) for k in keys)
            and {k[0] for k in keys} == set(decision.DOMAINS),
            "different prediction targets",
        )
        for row in records:
            require(
                set(row["controls"]) == set(row["scores"]) == {"full", *scenarios}
                and row["controls"]["full"] == row["source"]
                and len(set(row["controls"].values())) == 4
                and all(map(is_hash, row["controls"].values())),
                "missing context control",
            )
        for mode in scenarios:
            values[mode].append([[r["scores"][k]["nll"] for k in ("full", mode)] for r in records])
    return {
        mode: decision.paired(v, [k[0] for k in keys], relative=True) for mode, v in values.items()
    }


def serving(records):
    """Paired prefill scaling and end-to-end time at each measured length."""
    ratios = {}
    slopes = {}
    lengths = [16384, 65536, 131072, 262144, 524288]
    for batch in (1, 8):
        times = []
        for n in lengths:
            key = f"{batch}/{n}"
            pair = records[key]
            a, b = pair["candidate"], pair["control"]
            require(
                a["hardware"] == b["hardware"]
                and a["workload"] == b["workload"]
                and is_hash(a["hardware"])
                and is_hash(a["workload"]),
                "unpaired workload",
            )
            for item in (a, b):
                require(
                    item["batch"] == batch
                    and item["positions"] == n
                    and 0 < item["prefill"] <= item["seconds"]
                    and math.isfinite(item["seconds"]),
                    "invalid timing",
                )
            ratios[key] = a["seconds"] / b["seconds"]
            times.append(a["prefill"])
        slopes[str(batch)] = float(np.polyfit(np.log(lengths), np.log(times), 1)[0])
    return dict(
        time_ratios=ratios,
        exponents=slopes,
        within_limit=max(ratios.values()) <= 1.3,
        scaling_target=max(slopes.values()) <= 1.2 + 1e-12,
    )


def confirmation_window(clocks, bands, target):
    forecast = project(clocks, bands=bands, target=target, tolerance=0.02)
    require(
        forecast["target"] and forecast["target"]["passes_necessary_checks"],
        "no comparable 524K crossing at this target",
    )
    return forecast


def internal_review(comparisons, contexts, context_pin, timings, **registration):
    """An offline check. Neither authorize training nor claim mechanistic causality."""
    paired = decision.review(comparisons, **registration)
    require(paired["stage"] == "confirmation", "expected confirmation pairs")
    effects = context_effect(contexts, context_pin)
    speed = serving(timings)
    gates = dict(
        paired=all(all(v["evidence"].values()) for v in paired["comparisons"].values()),
        context=all(v["ci95"][0] > 0 for v in effects.values()),
        serving=speed["within_limit"],
        secondary_complete=not paired["secondary_pending"],
    )
    return dict(
        paired=paired,
        context=effects,
        serving=speed,
        gates=gates,
        review_interventions_separately=True,
        limitation="Three seeds give limited information about variation across training runs.",
    )
