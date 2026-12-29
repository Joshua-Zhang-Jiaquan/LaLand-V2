"""Paired inference grouped by document for repeated development trials."""

import numpy as np
from data import check
from .interventions import MODES, CONDITIONS

DOMAINS = ("english", "chinese")


def summarize(rows, repeats, per_domain=20, draws=10000):
    ordered = sorted(rows, key=lambda x: (DOMAINS.index(x["domain"]), x["id"], x["repeat"]))
    expected = [(d, j, k) for d in DOMAINS for j in range(per_domain) for k in range(repeats)]
    check(
        len(expected) > 0 and [(r["domain"], r["id"], r["repeat"]) for r in ordered] == expected,
        "incomplete or duplicate development trials",
    )
    check(
        all(
            set(r["cases"]) == set(CONDITIONS)
            and all(set(c["results"]) == set(MODES) for c in r["cases"].values())
            for r in ordered
        ),
        "missing intervention",
    )

    def stats(items):
        metrics = {}
        for condition in CONDITIONS:
            cases = [r["cases"][condition] for r in items]
            values = {}
            if condition != "removed":
                values.update(
                    {
                        k: float(np.mean([case[k] for case in cases]))
                        for k in ("region_hit", "candidate_hit", "hit")
                    }
                )
                hits = [case["results"]["learned"]["exact"] for case in cases if case["hit"]]
                values["hit_denominator"] = len(hits)
                values["exact_given_hit"] = float(np.mean(hits)) if hits else None
            for mode in MODES:
                values[mode] = {
                    k: float(np.mean([c["results"][mode][k] for c in cases]))
                    for k in ("exact", "matches", "first", "first_nll", "nll", "background")
                }
                if condition == "updated":
                    values[mode]["stale_rate"] = float(
                        np.mean(
                            [
                                c["results"][mode]["predicted"] == r["cases"]["intact"]["target"]
                                for r, c in zip(items, cases, strict=True)
                            ]
                        )
                    )
            metrics[condition] = values
        return metrics

    result = dict(
        documents=2 * per_domain,
        repeats_per_document=repeats,
        trials=len(ordered),
        draws=draws,
        seed=42,
        unit="document stratified by language",
        by_language={d: stats([r for r in ordered if r["domain"] == d]) for d in DOMAINS},
        overall=stats(ordered),
    )
    rng = np.random.default_rng(42)
    ids = rng.integers(0, per_domain, size=(2, draws, per_domain))

    def paired(values):
        a = np.array(values).reshape(2, per_domain, repeats).mean(-1)
        check(np.isfinite(a).all(), "invalid score")
        samples = a[np.arange(2)[:, None, None], ids].mean((0, 2))
        return dict(estimate=float(a.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist())

    differences = {}

    def score(r, cond, mode, metric):
        return r["cases"][cond]["results"][mode][metric]

    for mode in MODES:
        differences[mode + "_net_exact"] = paired(
            [
                score(r, "intact", mode, "exact") - score(r, "removed", mode, "exact")
                for r in ordered
            ]
        )
        if mode != "learned":
            differences["learned_minus_" + mode + "_nll"] = paired(
                [
                    score(r, "intact", "learned", "nll") - score(r, "intact", mode, "nll")
                    for r in ordered
                ]
            )
    differences["wrong_minus_oracle_nll"] = paired(
        [score(r, "intact", "wrong", "nll") - score(r, "intact", "oracle", "nll") for r in ordered]
    )
    differences["removed_minus_intact_learned_nll"] = paired(
        [
            score(r, "removed", "learned", "nll") - score(r, "intact", "learned", "nll")
            for r in ordered
        ]
    )
    result["paired"] = differences
    return result
