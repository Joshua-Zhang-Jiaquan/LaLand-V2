"""Aggregate fresh serial GR pairs. Private documents and receipts never enter the report."""

from hashlib import sha256
from math import fsum, isfinite, ulp

import numpy as np

from . import _ARMS, _START, _fields, audit, require

__all__ = ("summarize", "validate", "render")

_CLOCKS = {"cpu": "Process CPU", "wall": "Wall"}
_CUTS = ("prefill", "1", "8", "32", "33", "release")
_PRIMARY = ("8", "release")
_META = dict(pairs=16, requests=32, targets_per_arm=528, draws=10000, seed=42)
_COUNTS = ("optimized_faster", "ties", "original_faster")
_MAXIMA = ("law", "original", "optimized", "between")


def _checked(triples):
    require(type(triples) in (list, tuple) and len(triples) == 16, "need exactly 16 triples")
    pairs, checks, prompts = [], [], set()
    for i, item in enumerate(triples):
        require(type(item) in (list, tuple) and len(item) == 3, "expected words, control and pair")
        words, control, pair = item
        # audit binds the 16,128 + 33 consumed IDs, domain, slot, index, order,
        # reference and clock records. The remaining continuation is untouched.
        checks.append(audit(pair, i, words, control))
        prompts.add(sha256(words[:_START].astype("<u4", copy=False).tobytes()).digest())
        pairs.append(pair)
    require(len(prompts) == len({p["stream"] for p in pairs}) == 16, "duplicate prefix")
    errors = {k: max(c[k] for c in checks) for k in _MAXIMA}
    errors["byte_differences"] = sum(c["byte_differences"] for c in checks)
    return pairs, errors


def _scores(pairs, arm):
    hits = sum(p[arm]["hits"] for p in pairs)
    nll = fsum(p[arm]["nll"] for p in pairs)
    return dict(index_bytes=7333976, hits=hits, accuracy=hits / 528,
                nll=nll, mean_nll=nll / 528)


def _draws():
    # The input is slot-major. Lay out four sampled slots for each domain,
    # then convert each slot back to its original development index.
    rng = np.random.Generator(np.random.PCG64(42))
    slots = rng.integers(4, size=(10000, 4, 4))
    return (4 * slots + np.arange(4)[:, None]).reshape(10000, 16)


def _group(values, *, marginal):
    out = {}
    for arm, times in zip(_ARMS, zip(*values), strict=True):
        out[arm] = dict(total_ns=sum(times))
        if marginal:
            q = np.quantile(times, [.5, .95], method="linear") / 1e6
            out[arm].update(p50_ms=float(q[0]), p95_ms=float(q[1]))
    ratios = np.asarray([a / b for a, b in values], dtype=np.float64)
    out.update(pairs=len(values), ratio=out["original"]["total_ns"] / out["optimized"]["total_ns"],
               median_pair_ratio=float(np.median(ratios)),
               optimized_faster=sum(a > b for a, b in values),
               ties=sum(a == b for a, b in values), original_faster=sum(a < b for a, b in values))
    return out, ratios


def _interval_key(clock, cut):
    return "ci975" if clock == "cpu" and cut in _PRIMARY else "ci95"


def _cell(pairs, clock, column, ids):
    values = [(p["original"][clock][column], p["optimized"][clock][column]) for p in pairs]
    out, ratios = _group(values, marginal=True)
    out["by_first"] = {}
    for arm in _ARMS:
        ordered = [v for v, p in zip(values, pairs, strict=True) if p["order"][0] == arm]
        out["by_first"][arm] = _group(ordered, marginal=False)[0]
    key = _interval_key(clock, _CUTS[column])
    tail = .0125 if key == "ci975" else .025
    sampled = np.median(ratios[ids], axis=1)
    out[key] = np.quantile(sampled, [tail, 1 - tail], method="linear").tolist()
    return out


def _decision(clocks):
    return all(clocks["cpu"][k]["ci975"][0] > 1
               and clocks["cpu"][k]["optimized_faster"] >= 12 for k in _PRIMARY)


def summarize(triples):
    """Audit all 16 ascending (words, control, pair) triples and return public totals.

    Callers authenticate the inputs and source pins before reduction. Both
    clocks and all time cuts use the same paired, within-domain resamples.
    """
    pairs, errors = _checked(triples)
    ids = _draws()
    try:
        paths = {a: _scores(pairs, a) for a in _ARMS}
        clocks = {c: {k: _cell(pairs, c, j, ids) for j, k in enumerate(_CUTS)} for c in _CLOCKS}
        return validate(dict(_META, paths=paths, errors=errors, clocks=clocks,
                             local_cpu_improvement=_decision(clocks)))
    except OverflowError as exc:
        raise ValueError("unrepresentable aggregate") from exc


def _count(x, high):
    require(type(x) is int and 0 <= x <= high, "invalid count")
    return x


def _number(x):
    require(type(x) is float and isfinite(x), "expected a finite statistic")
    return x


def _check_group(g, *, key=None):
    n = 8 if key is None else 16
    fields = ("pairs", *_ARMS, *_COUNTS, "ratio", "median_pair_ratio")
    _fields(g, fields if key is None else (*fields, key, "by_first"))
    require(_count(g["pairs"], n) == n and sum(_count(g[k], n) for k in _COUNTS) == n,
            "incorrect paired counts")
    for arm in _ARMS:
        p = g[arm]
        _fields(p, ("total_ns",) if key is None else ("total_ns", "p50_ms", "p95_ms"))
        require(type(p["total_ns"]) is int and p["total_ns"] >= n, "invalid aggregate time")
        if key is not None:
            require(0 < _number(p["p50_ms"]) <= _number(p["p95_ms"]) <= p["total_ns"] / 1e6,
                    "invalid time quantiles")
    a, b = (g[arm]["total_ns"] for arm in _ARMS)
    require(_number(g["ratio"]) == a / b > 0, "incorrect ratio of totals")
    point = _number(g["median_pair_ratio"])
    faster, slower = g["optimized_faster"], g["original_faster"]
    require(point > 0 and (faster >= n//2 or point <= 1.) and (slower >= n//2 or point >= 1.)
            and (slower or a - b >= faster) and (faster or b - a >= slower),
            "inconsistent paired direction")
    if key is None:
        return
    _fields(g["by_first"], _ARMS)
    parts = g["by_first"].values()
    for part in parts:
        _check_group(part)
    require(all(sum(r[k] for r in parts) == g[k] for k in _COUNTS)
            and all(sum(r[arm]["total_ns"] for r in parts) == g[arm]["total_ns"]
                    for arm in _ARMS), "execution orders do not reconcile")
    ci = g[key]
    require(type(ci) is list and len(ci) == 2 and 0 < _number(ci[0]) <= _number(ci[1])
            and (faster or ci[1] <= 1.) and (slower or ci[0] >= 1.), "invalid paired interval")


def validate(summary):
    """Reject extra fields and inconsistent aggregate counts, units or decisions."""
    _fields(summary, (*_META, "paths", "errors", "clocks", "local_cpu_improvement"))
    for k, expected in _META.items():
        require(_count(summary[k], expected) == expected, "wrong panel or resampling scheme")
    e, paths, clocks = summary["errors"], summary["paths"], summary["clocks"]
    _fields(e, (*_MAXIMA, "byte_differences"))
    require(all(0 <= _number(e[k]) <= 1.e-12 for k in _MAXIMA), "failed equivalence check")
    changes = _count(e["byte_differences"], 528)
    _fields(paths, _ARMS)
    for p in paths.values():
        _fields(p, ("index_bytes", "hits", "accuracy", "nll", "mean_nll"))
        require(_count(p["index_bytes"], 7333976) == 7333976
                and _count(p["hits"], 528)/528 == _number(p["accuracy"])
                and _number(p["nll"]) / 528 == _number(p["mean_nll"]) >= 0,
                "invalid quality totals")
    a, b = (paths[k] for k in _ARMS)
    # Each changed value can move the total by at most the reported maximum.
    # The nonnegative losses are summed first within requests, then across them.
    rounding = 4 * (ulp(a["nll"]) + ulp(b["nll"]))
    require(a["hits"] == b["hits"] and (changes or e["between"] == 0)
            and (e["between"] or (a["nll"] == b["nll"] and e["original"] == e["optimized"]))
            and abs(a["nll"] - b["nll"]) <= changes * e["between"] + rounding,
            "inconsistent paired scores")
    _fields(clocks, _CLOCKS)
    for c in _CLOCKS:
        _fields(clocks[c], _CUTS)
        prev = None
        for cut in _CUTS:
            row = clocks[c][cut]
            _check_group(row, key=_interval_key(c, cut))
            if prev:
                for arm in _ARMS:
                    require(row[arm]["total_ns"] >= prev[arm]["total_ns"] + 16
                            and all(row[arm][q] >= prev[arm][q] for q in ("p50_ms", "p95_ms"))
                            and all(row["by_first"][k][arm]["total_ns"] >=
                                    prev["by_first"][k][arm]["total_ns"] + 8 for k in _ARMS),
                            "noncumulative time")
            prev = row
    require(summary["local_cpu_improvement"] is _decision(clocks), "wrong CPU decision")
    return summary


def _order_text(group):
    return (f"{group['ratio']:.5f} / {group['median_pair_ratio']:.5f} "
            f"({group['optimized_faster']}/8)")


def render(summary):
    """Render the aggregate alone as deterministic Markdown for TABLES.md."""
    s = validate(summary)
    decision = "met" if s["local_cpu_improvement"] else "missed"
    out = [
        "# Paired CPU cost of serial GR lookup", "",
        f"**Local CPU criterion {decision}.** At both eight accepted tokens and release, "
        "the lower limit of the process CPU interval must exceed 1 and the optimized reader "
        "must win at least 12 of 16 pairs. The decision uses unrounded values.", "",
        "Each reader made 16 fresh requests on one CPU thread with one prepared model. "
        "Within each pair, both readers used the same 12,288 older lexical IDs, 3,840-token "
        "neural prompt and 33 supplied continuation tokens. The clocks include dispatch checks and "
        "the full neural and lookup work through each cut. Release includes cleanup.", "",
        "## Paired speedup", "",
        "All ratios divide original time by optimized time. Values above 1 favor the "
        "optimized reader. Total compares sums. Median uses the 16 within-pair ratios. "
        "Wins count strictly lower optimized times. Each order column reports total / "
        "median ratios and wins for its eight pairs.", "",
        "| Clock | Through | Total | Median | Median interval | Wins | Ties "
        "| Original first | Optimized first |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    times = [
        "## Cumulative times in milliseconds", "",
        "| Clock | Through | Original total | p50 | p95 | Optimized total | p50 | p95 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c, name in _CLOCKS.items():
        for cut in _CUTS:
            row = s["clocks"][c][cut]
            key = _interval_key(c, cut)
            coverage = "97.5%" if key == "ci975" else "95%"
            lo, hi = row[key]
            by_order = " | ".join(_order_text(row["by_first"][k]) for k in _ARMS)
            out.append(f"| {name} | {cut} | {row['ratio']:.6f} | {row['median_pair_ratio']:.6f} "
                       f"| {coverage} [{lo:.6f}, {hi:.6f}] | {row['optimized_faster']}/16 "
                       f"| {row['ties']} | {by_order} |")
            cells = [name, cut]
            for p in (row[k] for k in _ARMS):
                cells.extend(f"{x:.6f}" for x in (p["total_ns"]/1e6, p["p50_ms"], p["p95_ms"]))
            times.append("| " + " | ".join(cells) + " |")
    out.extend([
        "", "All cuts share 10,000 paired bootstrap samples from PCG64 seed 42. Each sample "
        "draws four histories with replacement in each domain. Linear percentile limits "
        "give central 97.5% intervals for the two primary process CPU cuts and descriptive "
        "95% intervals elsewhere. They measure variation across sampled histories. "
        "Wall time can also reflect host contention.", "",
        *times, "", "## Equivalence across 528 predictions per reader", "",
        "| Reader | Correct | Accuracy | Total NLL in nats | Nats/token | Max NLL error vs oracle |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    e = s["errors"]
    for arm in _ARMS:
        p = s["paths"][arm]
        out.append(f"| {arm} | {p['hits']}/528 | {p['accuracy']:.3%} | {p['nll']:.9f} "
                   f"| {p['mean_nll']:.9f} | {e[arm]:.6g} |")
    out.extend([
        "", f"The untimed original reader and batch oracle differed by at most {e['law']:.6g} "
        "on the checked forecast fields. "
        f"The largest absolute NLL difference between readers was {e['between']:.6g} nats. "
        f"The two readers differed in the FP64 representation of {e['byte_differences']} "
        "of 528 NLL values. Both matched all oracle greedy choices. Each index used "
        "7,333,976 bytes, excluding the model and temporary buffers.", "",
        "Only fresh paired measurements enter this comparison. Compilation, warm-up, shared "
        "model preparation and independent checks are outside the clocks. This local check "
        "does not establish GPU speed, free generation performance or quality at longer "
        "contexts.", "",
    ])
    return "\n".join(out)
