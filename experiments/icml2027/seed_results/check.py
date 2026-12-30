"""Independent aggregate checks for the S24 development seed diagnostic.

The historical report is pinned by its canonical public serialization. Private
rows and bootstrap replicates are unavailable, so percentile checks concern
feasibility only. The worker receipt remains necessary to authenticate a run.
"""

from hashlib import sha256
import json
import math


_REPORT = "185f906d5666451d3c112cbca3a2c5760faf1715193598ebd460ec2d9fce6d07"
_LANGUAGES = ("english", "chinese")
_ROUTES = ("hit", "region_hit", "shortlist_hit", "candidate_hit")
_PROBES = (*_ROUTES, "first", "exact", "removed", "latest", "stale", "unrelated", "net", "nll")
_ARMS = ("legacy", "aligned", "aligned_minus_legacy")
_LOSSES = ("first_nll", "causal_nll", "masked_nll")
_EPS = 1e-10


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _keys(record, expected):
    _require(type(record) is dict and set(record) == set(expected), "unexpected aggregate fields")


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x), "invalid numerical value")
    return x


def _close(x, target):
    _require(math.isclose(_number(x), target, rel_tol=1e-12, abs_tol=_EPS), "inconsistent total")


def _count(rate, n, *, signed=False):
    _require((-1 if signed else 0) <= _number(rate) <= 1, "invalid fraction")
    raw = rate * n
    _close(raw, round(raw))
    return round(raw)


def _same(actual, expected):
    # Avoid bool/int coercion when checking the exact historical replay and fixed counters.
    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)

    _require(encode(actual) == encode(expected), "changed historical or fixed fields")


def _work(summary):
    _keys(summary, ("protocol", "step", "span", "scope", "hardware", "elapsed_seconds", "results"))
    _require(
        summary["protocol"] == "s24-development-seed-replay-v1"
        and summary["scope"] == "development_diagnostic"
        and _number(summary["elapsed_seconds"]) > 0,
        "invalid diagnostic identity or elapsed time",
    )
    hw = summary["hardware"]
    _keys(hw, ("device", "world", "precision", "torch", "cuda"))
    _require(
        all(type(hw[k]) is str and hw[k].strip() for k in ("device", "torch", "cuda"))
        and "H100" in hw["device"]
        and hw["precision"] == "bf16",
        "expected H100 BF16 replay",
    )
    results = summary["results"]
    _keys(
        results,
        (
            "legacy_exact_replay",
            "bootstrap_draws",
            "bootstrap_seed",
            "prefill",
            "linked",
            "single_key",
        ),
    )
    _same(
        [
            summary["step"],
            summary["span"],
            hw["world"],
            results["legacy_exact_replay"],
            results["bootstrap_draws"],
            results["bootstrap_seed"],
        ],
        [512, 16384, 8, True, 10000, 42],
    )
    # The final 2K contains 16 answers at offset 96 within each 128-token slot.
    boundaries = range(16384 - 2048 + 96, 16384, 128)
    expected = dict(
        queries=32 * len(boundaries),
        legacy_positions=32 * boundaries[-1],
        aligned_positions=32 * sum(boundaries),
        single_key_positions_per_condition=40 * 4 * (16384 - 32),
        paired_routes=512 + 40 * 4,
    )
    work = results["prefill"]
    _keys(work, (*expected, "latent_changed", "latent_max_abs"))
    _same({k: work[k] for k in expected}, expected)
    drift, changed = _number(work["latent_max_abs"]), work["latent_changed"]
    _require(
        type(changed) is int
        and 0 <= changed <= 512
        and drift >= 0
        and (drift > 0) == (changed > 0),
        "inconsistent latent drift",
    )
    return (
        work["legacy_positions"]
        + work["aligned_positions"]
        + 2 * work["single_key_positions_per_condition"]
    )


def _support(old, new, repeats, binary=True):
    """Any document occurs at most once per draw slot in its stratum."""
    if not binary:
        return -old * repeats, new * repeats

    def low(p):
        return max(0, 1 - repeats * (1 - p))

    def high(p):
        return min(1, repeats * p)

    return low(new) - high(old), high(new) - low(old)


def _balanced_support(margins, repeats):
    """A draw preserves the size of each equally weighted subgroup."""
    spans = [_support(before, after, repeats) for before, after in margins]
    return tuple(math.fsum(column) / len(spans) for column in zip(*spans, strict=True))


def _effect(row, expected, unit, limits):
    _keys(row, ("estimate", "ci95", "unit"))
    _require(row["unit"] == unit, "incorrect effect unit")
    _close(row["estimate"], expected)
    ci = row["ci95"]
    _require(type(ci) is list and len(ci) == 2, "invalid interval")
    lo, hi = map(_number, ci)
    _require(limits[0] - _EPS <= lo <= hi <= limits[1] + _EPS, "impossible interval")
    if limits == (0, 0):
        _require(lo == hi == row["estimate"] == 0, "changed invariant effect")


def _scores(scores, reference):
    """Validate rates and losses in the appropriate question, token and update units."""
    _keys(scores, reference["learned"])
    n = reference["queries"]
    exact = _count(scores["exact"], n)
    first = _count(scores["first"], n)
    if "stale_rate" in scores:
        updates = n if n == 128 else n // 4
        stale = _count(scores["stale_rate"], updates)
        _require(exact + stale <= n, "incompatible stale and correct answers")
    for field in _LOSSES:
        _require(_number(scores[field]) >= 0, "negative linked loss")
    # The first-slot prediction occurs before any reveals. It may disagree with
    # a later exact answer. A missed top-one prediction costs at least log(2).
    _require(
        scores["first_nll"] + 1e-6 >= math.log(2) * (n - first) / n, "impossible first-slot loss"
    )
    return exact


def _linked(packet, ref):
    _keys(packet, _ARMS)
    old, new, changes = (packet[k] for k in _ARMS)
    expected = {"overall": ref["overall"]}
    for section in ("languages", "tasks"):
        expected[section] = {k: v["learned"] for k, v in ref[section].items()}
    _same(old, expected)
    _keys(new, expected)
    baseline, overall = ref["overall"], new["overall"]
    _keys(overall, baseline)
    fields = set(baseline) - {"learned", "exact_given_all"}
    _same({k: overall[k] for k in fields}, {k: baseline[k] for k in fields})
    before, after = baseline["learned"], overall["learned"]
    total = _scores(after, baseline)
    complete = _count(overall["exact_given_all"], baseline["complete_hits"])
    for section in ("languages", "tasks"):
        groups, scores = ref[section], new[section]
        _keys(scores, groups)
        lower = upper = 0
        for key, source in groups.items():
            exact = _scores(scores[key], source)
            hits = source["complete_hits"]
            lower += max(0, hits + exact - source["queries"])
            upper += min(hits, exact)
        _require(lower <= complete <= upper, "impossible exact count on complete reads")
        for name, mean in after.items():
            if name == "stale_rate" and section == "tasks":
                _close(scores["update"][name], mean)
                continue
            # Each language has the same number of updates. Only causal and
            # masked losses need unequal weights across language or task.
            unit = "tokens" if name in ("causal_nll", "masked_nll") else "queries"
            pooled = math.fsum(scores[k][name] * row[unit] for k, row in groups.items())
            _close(pooled / baseline[unit], mean)
    for name in ("first", "exact"):
        # A language contributes exactly 64 questions to each task.
        best = sum(min(64, _count(row[name], 128)) for row in new["tasks"].values())
        for row in new["languages"].values():
            _require(_count(row[name], 256) <= best, "incompatible language and task margins")

    _keys(changes, ("page_recall", *("learned_" + name for name in before)))
    _effect(changes["page_recall"], 0, "pages", (0, 0))
    for name, value in after.items():
        token = name in ("masked_nll", "causal_nll")
        # Even if all resampled arithmetic answers have three tokens, the other
        # three tasks have four. Account for this varying denominator.
        repeats = 4 * 1999 / 1920 if token else 4
        if name in _LOSSES:
            limits = _support(before[name], value, repeats, False)
        else:
            # Both task and language margins constrain the same draw. Update
            # queries alone contribute to the stale response rate.
            bounds = [
                _balanced_support(
                    (
                        (row[name], new[group][k][name])
                        for k, row in old[group].items()
                        if name in row
                    ),
                    repeats,
                )
                for group in ("tasks", "languages")
            ]
            limits = max(x[0] for x in bounds), min(x[1] for x in bounds)
        _effect(
            changes["learned_" + name],
            value - before[name],
            "tokens" if token else "answers",
            limits,
        )
    return dict(
        legacy_exact=_count(before["exact"], 512),
        aligned_exact=total,
        exact_delta=changes["learned_exact"]["estimate"],
        causal_nll_delta=changes["learned_causal_nll"]["estimate"],
    )


def _probe(packet, domains):
    _keys(packet, _ARMS)
    old, new, changes = (packet[k] for k in _ARMS)
    for block in (old, new, changes):
        _keys(block, _PROBES)
    for arm in (old, new):
        for key in _PROBES:
            row = arm[key]
            _keys(row, ("overall", "languages"))
            _keys(row["languages"], _LANGUAGES)
            for lang, score in row["languages"].items():
                if key == "nll":
                    _require(_number(score) >= 0, "negative probe loss")
                    target = domains[lang]["mean_nll"]
                else:
                    _count(score, 20, signed=key == "net")
                    target = domains[lang][key] / 20
                if arm is old or key in _ROUTES:
                    _close(score, target)
            if key == "nll":
                _require(_number(row["overall"]) >= 0, "negative probe loss")
            else:
                _count(row["overall"], 40, signed=key == "net")
            _close(row["overall"], math.fsum(row["languages"].values()) / 2)
        for lang in _LANGUAGES:
            rates = {k: arm[k]["languages"][lang] for k in _PROBES}
            _close(rates["net"], rates["exact"] - rates["removed"])
            _require(rates["latest"] + rates["stale"] <= 1 + _EPS, "impossible latest answers")
            _require(
                rates["nll"] + 1e-6 >= (1 - rates["first"]) * math.log(2),
                "impossible first-slot loss",
            )

    def limits(key):
        if key == "nll":
            return _support(old[key]["overall"], new[key]["overall"], 2, False)
        return _balanced_support(
            ((old[key]["languages"][k], new[key]["languages"][k]) for k in _LANGUAGES), 2
        )

    for key in _PROBES:
        if key == "net":
            a, b = limits("exact"), limits("removed")
            bounds = (a[0] - b[1], a[1] - b[0])
        else:
            bounds = (0, 0) if key in _ROUTES else limits(key)
        _effect(changes[key], new[key]["overall"] - old[key]["overall"], "documents", bounds)
    # The same draw underlies every probe contrast. The net difference is
    # always between exact minus the largest and smallest removal differences.
    low, high = limits("removed")
    for net, exact in zip(changes["net"]["ci95"], changes["exact"]["ci95"], strict=True):
        _require(exact - high - _EPS <= net <= exact - low + _EPS, "unpaired net interval")
    return dict(
        legacy_exact=_count(old["exact"]["overall"], 40),
        aligned_exact=_count(new["exact"]["overall"], 40),
        net_delta=changes["net"]["estimate"],
        first_nll_delta=changes["nll"]["estimate"],
    )


def check(summary, report):
    """Verify decoded aggregate and public S24 report objects without reading any private files."""
    canonical = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _require(sha256(canonical.encode()).hexdigest() == _REPORT, "unexpected S24 report")
    positions = _work(summary)
    results = summary["results"]
    endpoint = report["intervals"][-1]["development"]
    return dict(
        committed_positions=positions,
        paired_routes=results["prefill"]["paired_routes"],
        latent_changed=results["prefill"]["latent_changed"],
        latent_max_abs=results["prefill"]["latent_max_abs"],
        linked=_linked(results["linked"], endpoint["linked"]),
        single_key=_probe(results["single_key"], endpoint["domains"]),
    )
