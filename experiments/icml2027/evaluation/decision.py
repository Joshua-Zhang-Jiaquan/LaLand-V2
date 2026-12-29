"""Offline matched evidence checks. This module cannot advance a job or read a split."""

from bisect import bisect_right
from collections import defaultdict
import math

import numpy as np

from data import TOTAL, STAGES, check, schedule
from evaluate import DOMAINS
from . import long_context

DRAWS = 10000
SEED = 2027
BASES = ("positions", "gpu_hours")
SEEDS = {"confirmation": (42, 43, 44), "transfer": (45,)}
STEPS = tuple(schedule())
LANGUAGES = DOMAINS[:2]
digest = long_context.digest


def exposure(step):
    """Account for every global update including the 15,936 adjustment."""
    check(type(step) is int and 0 < step <= len(STEPS), "invalid completed step")
    counts = [0] * len(STAGES)
    totals = [0] * len(STAGES)
    for i, (stage, n, rows) in enumerate(STEPS):
        totals[stage] += n * rows
        if i < step:
            counts[stage] += n * rows
    current = STEPS[step - 1][0]
    return dict(
        stage=current,
        positions=sum(counts),
        by_stage=counts,
        stage_fraction=counts[current] / totals[current],
    )


def _relative(a, b):
    check(math.isfinite(a) and math.isfinite(b) and min(a, b) > 0, "positive measurement required")
    return abs(a - b) / min(a, b)


def training_match(candidate, control, basis, bands, hour_tolerance=0.02):
    """Verify paired exposure using frozen within-stage bands and actual cumulative hours."""
    check(basis in BASES and 0 <= hour_tolerance <= 0.02, "invalid budget basis")
    check(
        len(bands) >= 2
        and bands[0] == 0
        and bands[-1] == 1
        and all(a < b for a, b in zip(bands, bands[1:])),
        "invalid exposure bands",
    )
    stats = []
    for run in (candidate, control):
        e = exposure(run["step"])
        e["band"] = min(len(bands) - 2, bisect_right(bands, e["stage_fraction"]) - 1)
        check(
            e["positions"] == run["positions"] and run["world"] == 8 and run["precision"] == "bf16",
            "unexpected training cursor or hardware",
        )
        check(
            all(
                long_context.is_hash(run[k])
                for k in ("checkpoint", "variant", "inventory", "order", "cost_trace")
            ),
            "missing training receipt",
        )
        stats.append(e)
    check(
        all(candidate[k] == control[k] for k in ("seed", "inventory", "order"))
        and all(candidate[k] != control[k] for k in ("checkpoint", "variant", "cost_trace")),
        "invalid paired training identities",
    )
    check(candidate["rounds"] >= 2 and control["rounds"] == 1, "expected loop and single pass")

    def divergence(k):
        a, b = candidate[k], control[k]
        return dict(
            candidate=a,
            control=b,
            absolute=abs(a - b),
            delta=a - b,
            relative_to_lower=_relative(a, b),
        )

    hours = divergence("hours")
    params = divergence("parameters")
    a, b = stats
    stages = a["stage"] == b["stage"]
    stratum = stages and a["band"] == b["band"]
    checks = dict(
        parameters=params["relative_to_lower"] <= 0.02 + 1e-12,
        same_stage=stages,
        exposure_stratum=stratum,
    )
    if basis == "positions":
        checks["full_positions"] = candidate["positions"] == control["positions"] == TOTAL
    else:
        checks["matched_hours"] = hours["relative_to_lower"] <= hour_tolerance + 1e-12
    return dict(
        basis=basis,
        checks=checks,
        matched=all(checks.values()),
        hours=hours,
        positions=divergence("positions"),
        parameters=params,
        executed_flops=divergence("executed_flops"),
        candidate=a,
        control=b,
        stage_position_delta=[x - y for x, y in zip(a["by_stage"], b["by_stage"], strict=True)],
    )


def holm(pvalues, family):
    """Multiplicity correction for exactly the registered secondary family."""
    check(
        set(pvalues) == set(family) and len(family) == len(set(family)),
        "incomplete secondary family",
    )
    check(all(type(p) in (float, int) and 0 <= p <= 1 for p in pvalues.values()), "bad p-value")
    adjusted = {}
    highest = 0.0
    for i, k in enumerate(sorted(family, key=lambda name: (pvalues[name], name))):
        highest = max(highest, (len(family) - i) * pvalues[k])
        adjusted[k] = min(1.0, highest)
    return adjusted


def _groups(keys):
    result = defaultdict(list)
    for i, key in enumerate(keys):
        result[key].append(i)
    return [result[k] for k in sorted(result)]


def paired(values, strata, *, relative=False, draws=DRAWS):
    """Seed×document bootstrap. The same row and seed draws apply to both arms.

    values[seed,document,0:2] corresponds to the candidate and control.
    Domain strata are equally weighted. For a loss, relative=True returns the
    fractional reduction. Otherwise return the candidate-minus-control gain.
    """
    x = np.asarray(values, dtype=float)
    check(
        x.ndim == 3
        and x.shape[2] == 2
        and x.shape[0]
        and x.shape[1] == len(strata) > 0
        and np.isfinite(x).all()
        and draws > 0,
        "incomplete paired measurements",
    )
    if relative:
        check((x > 0).all(), "positive language loss required")
    groups = _groups(strata)
    by_seed = sum(x[:, idx].mean(1) for idx in groups) / len(groups)
    rng = np.random.default_rng(SEED)
    s = len(x)
    ids = rng.integers(0, s, (draws, s))
    weights = np.array([(ids == i).sum(1) / s for i in range(s)]).T
    # One resampled document set per stratum is shared across all resampled seeds.
    # This preserves dependence when each seed scores the same held-out cases.
    samples = np.zeros((draws, 2))
    for idx in groups:
        rows = x[:, idx]
        for start in range(0, draws, 512):
            batch = weights[start : start + 512]
            chosen = rng.integers(0, len(idx), (len(batch), len(idx)))
            mean = np.einsum("bs,sdm->bdm", batch, rows)
            samples[start : start + len(batch)] += mean[
                np.arange(len(batch))[:, None], chosen
            ].mean(1)
    samples /= len(groups)

    def gain(a):
        return 1 - a[..., 0] / a[..., 1] if relative else a[..., 0] - a[..., 1]

    def summary(value, distribution):
        return dict(estimate=float(value), ci95=np.quantile(distribution, [0.025, 0.975]).tolist())

    avg = by_seed.mean(0)
    result = summary(gain(avg), gain(samples))
    return dict(
        **result,
        candidate=summary(avg[0], samples[:, 0]),
        control=summary(avg[1], samples[:, 1]),
        by_seed=gain(by_seed).tolist(),
        positive_seeds=int((gain(by_seed) > 0).sum()),
        documents=len(strata),
        strata=len(groups),
        draws=draws,
    )


def language_inventory(rows):
    """Canonical content commitment. Exclude every score and prediction."""
    fields = ("domain", "source", "family", "suffix", "span", "tokens", "bytes")
    inventory = [
        {k: r[k] for k in fields} for r in sorted(rows, key=lambda r: (r["domain"], r["source"]))
    ]
    check(
        {r["domain"] for r in rows} == set(DOMAINS)
        and all(r["span"] == 16384 and r["tokens"] == 256 and r["bytes"] > 0 for r in rows),
        "missing matched language domains",
    )
    for k in ("source", "family", "suffix"):
        check(
            len({r[k] for r in rows}) == len(rows)
            and all(long_context.is_hash(r[k]) for r in rows),
            "duplicate language observations",
        )
    return digest(inventory)


def _arrays(pairs, lock, manifest, stage, basis):
    seeds = SEEDS[stage]
    check(tuple(p["seed"] for p in pairs) == seeds, "incomplete paired seeds")
    runs = [pair[role]["training"] for pair in pairs for role in ("candidate", "control")]
    check(
        len({run["checkpoint"] for run in runs}) == len(runs)
        and len({run["order"] for run in runs}) == len(seeds),
        "repeated checkpoint or training order across seeds",
    )
    for role in ("candidate", "control"):
        check(
            all(
                len({pair[role]["training"][k] for pair in pairs}) == 1
                for k in ("decoder", "parameters", "rounds")
            ),
            "changing variant",
        )
    masked = all(run["decoder"] == "diffusion" for run in runs)
    check(all(run["decoder"] in ("ar", "diffusion") for run in runs), "unknown decoder")
    training = []
    losses = []
    short = {key: [] for key in (("nll", "masked") if masked else ("nll",))}
    memory = []
    routing = []
    common = None
    for p in pairs:
        a, b = p["candidate"], p["control"]
        match = training_match(
            a["training"], b["training"], basis, lock["bands"], lock["hour_tolerance"]
        )
        training.append(dict(seed=p["seed"], **match))
        lang = []
        mem = []
        for name, arm in (("candidate", a), ("control", b)):
            metadata = arm["training"]
            check(
                metadata["variant"] == lock[name]
                and metadata["seed"] == p["seed"]
                and metadata["inventory"] == lock["inventory"],
                "unregistered training identity",
            )
            check(
                language_inventory(arm["language"]) == lock["language"],
                "changed language inventory",
            )
            check(
                arm["protocol"] == digest(lock)
                and arm["split"] == "confirmation"
                and arm["checkpoint"] == metadata["checkpoint"],
                "wrong evaluator release",
            )
            lang.append(sorted(arm["language"], key=lambda r: (r["domain"], r["source"])))
            cohort = long_context.aggregate(arm["memory"], manifest)
            check(
                name != "candidate" or cohort["region_metric"] != "unavailable",
                "a routed candidate is required for confirmation",
            )
            mem.append(
                sorted(
                    arm["memory"], key=lambda r: (r["domain"], r["span"], r["depth"], r["source"])
                )
            )
            ids = [r["prompt"] for r in mem[-1]]
            if common is None:
                common = ids
            check(ids == common, "mismatched bindings or prompts")
        losses.append([[r["long"]["nll"] for r in z] for z in zip(*lang, strict=True)])
        for key, target in short.items():
            target.append([[r["short"][key] for r in z] for z in zip(*lang, strict=True)])
        memory.append([[r["exact"] - r["removed"] for r in z] for z in zip(*mem, strict=True)])
        routing.append([r["region_hit"] for r in mem[0]])
    domains = [r["domain"] for r in lang[0]]
    strata = [(r["domain"], r["span"], r["depth"]) for r in mem[0]]
    return (
        training,
        domains,
        strata,
        np.array(losses),
        {k: np.array(v) for k, v in short.items()},
        np.array(memory),
        np.array(routing),
    )


def _assess(pairs, lock, manifest, stage, basis):
    training, domains, strata, losses, short, net, routing = _arrays(
        pairs, lock, manifest, stage, basis
    )
    language = paired(losses, domains, relative=True)
    memory = paired(net, strata)
    per_language = {}
    regressions = {}
    for metric, values in short.items():
        regressions[metric] = {}
        for domain in DOMAINS:
            subset = values[:, np.array(domains) == domain]
            check(np.isfinite(subset).all() and (subset > 0).all(), "invalid short-context loss")
            scores = subset.mean(1)
            ratio = scores[:, 0] / scores[:, 1] - 1
            regressions[metric][domain] = dict(
                estimate=float(scores[:, 0].mean() / scores[:, 1].mean() - 1),
                by_seed=ratio.tolist(),
            )
    for d in LANGUAGES:
        ids = [i for i, (lang, n, depth) in enumerate(strata) if lang == d]
        far = [
            i
            for i, (lang, n, depth) in enumerate(strata)
            if lang == d and n == 524288 and depth >= 5
        ]
        check(
            len(far) == 100,
            "missing >262K evidence",
        )
        per_language[d] = dict(
            region=float(routing[:, ids].mean()),
            net_exact=float(net[:, ids, 0].mean()),
            far=paired(net[:, far], [strata[i] for i in far]),
        )
    flags = dict(
        matched=all(m["matched"] for m in training),
        causal_gain=language["estimate"] >= 0.005 - 1e-12,
        net_exact_gain=memory["estimate"] >= 0.05 - 1e-12,
        causal_bound=language["ci95"][0] > 0,
        net_bound=memory["ci95"][0] > 0,
        short_language=all(
            r["estimate"] <= 0.02 + 1e-12
            for metric in regressions.values()
            for r in metric.values()
        ),
        region_recall=all(v["region"] >= 0.70 for v in per_language.values()),
        net_recovery=all(v["net_exact"] >= 0.20 for v in per_language.values()),
        far_recovery=all(v["far"]["candidate"]["ci95"][0] > 0 for v in per_language.values()),
    )
    if stage == "confirmation":
        flags.update(
            positive_language_seeds=language["positive_seeds"] >= 2,
            positive_memory_seeds=memory["positive_seeds"] >= 2,
            jointly_positive_seeds=sum(
                x > 0 and y > 0 for x, y in zip(language["by_seed"], memory["by_seed"], strict=True)
            )
            >= 2,
        )
    return dict(
        basis=basis,
        training=training,
        causal_relative_gain=language,
        net_exact_gain=memory,
        short_regression=regressions,
        languages=per_language,
        evidence=flags,
    )


def review(comparisons, *, lock, expected_sha256, manifest, secondary=None):
    """Report evidence components for independent review. No promotion or submission."""
    stage = lock["stage"]
    check(
        stage in SEEDS
        and digest(lock) == expected_sha256
        and lock["protocol"] == "paired-v1"
        and set(comparisons) == set(BASES)
        and lock["candidate"] != lock["control"],
        "unlocked comparison",
    )
    check(
        manifest["sha256"] == lock["memory"]
        and manifest["split"] == "confirmation"
        and manifest["kind"] == "constructed",
        "wrong controlled memory panel",
    )
    results = {basis: _assess(comparisons[basis], lock, manifest, stage, basis) for basis in BASES}
    for final, cost in zip(comparisons["positions"], comparisons["gpu_hours"], strict=True):
        for name in ("candidate", "control"):
            a, b = final[name]["training"], cost[name]["training"]
            check(
                all(
                    a[k] == b[k]
                    for k in ("variant", "parameters", "seed", "order", "inventory", "rounds")
                )
                and b["step"] <= a["step"]
                and b["hours"] <= a["hours"],
                "cross-budget identity mismatch",
            )
            if a["step"] == b["step"]:
                check(
                    a["checkpoint"] == b["checkpoint"]
                    and a["hours"] == b["hours"]
                    and final[name] == cost[name],
                    "duplicate step identity",
                )
    adjusted = None if secondary is None else holm(secondary, lock["secondary"])
    return dict(
        stage=stage,
        protocol=expected_sha256,
        seeds=list(SEEDS[stage]),
        bootstrap_seed=SEED,
        interval="seed and stratified documents" if stage == "confirmation" else "documents only",
        primary="gpu_hours",
        comparisons=results,
        secondary_holm=adjusted,
        secondary_pending=bool(lock["secondary"] and adjusted is None),
        review_required=True,
    )
