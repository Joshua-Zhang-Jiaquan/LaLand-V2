"""Consistency checks on public, case-free short-reader development summaries."""

from math import isclose, isfinite, log

GROUPS = ("english", "chinese")
SLOTS = ("all", "first", "later")
BASES = ("short", "long")
SCOPES = ("native", "local", "buffer", "full", "exchange")
PATHS = tuple(f"{b}.{s}" for b in BASES for s in SCOPES)
PRIMARY = "short.full"
CONTROLS = {
    "native_long": "long.native",
    "same_index": "long.full",
    "local": "short.local",
    "distance": "short.buffer",
    "exchange": "short.exchange",
}
CHANGES = {"local": "changed_local", "distance": "changed_buffer", "exchange": "changed_exchange"}
BOOTSTRAP = dict(
    pairs=20,
    groups=list(GROUPS),
    per_group=10,
    draws=10000,
    seed=42,
    generator="PCG64",
    band="within slot, max absolute centered error",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def keys(row, names):
    require(type(row) is dict and set(row) == set(names), "incomplete or unexpected fields")


def number(value, lower=-1e40):
    require(type(value) is float and isfinite(value) and lower <= value <= 1e40, "bad estimate")
    return value


def count(n, cap):
    require(type(n) is int and 0 <= n <= cap, "bad count")
    return n


def near(x, y):
    return isclose(x, y, abs_tol=2e-12, rel_tol=2e-12)


def at_most(x, y):
    require(x <= y or near(x, y), "impossible aggregate bound")


def interval(pair, floor=-1e40):
    require(type(pair) is list and len(pair) == 2, "interval shape")
    require(number(pair[0], floor) <= number(pair[1], floor), "reversed interval")
    return pair


def values(row):
    return (row["mean"], *(row["by_domain"][d] for d in GROUPS))


def estimate(row, *, effect=False, signed=False, units=10):
    fields = {"mean", "ci95", "by_domain"}
    if effect:
        fields.update(
            ("positive", "negative", "tied", "median", "removed", "without_largest", "band95")
        )
    keys(row, fields)
    keys(row["by_domain"], GROUPS)
    floor = -1e40 if effect or signed else 0
    m, en, zh = [number(x, floor) for x in values(row)]
    require(near(m, (en + zh) / 2), "unbalanced languages")
    lo, hi = interval(row["ci95"], floor)
    if not (effect or signed):
        # At most ten copies of each reciprocal pair or twenty in window_gain.
        at_most(hi, units * m)
    return m, lo, hi


def signs(row, control, primary):
    p, n, t = (count(row[k], 20) for k in ("positive", "negative", "tied"))
    cut = count(row["removed"], 3)
    require(p + n + t == 20 and cut == min(p, 3), "wrong pair signs or clipping count")
    m, en, zh = values(row)
    med = number(row["median"])
    rest = number(row["without_largest"])
    for direction, have, other in ((1, p, n), (-1, n, p)):
        means = [direction * v for v in (en, zh)]
        need = sum(v > 0 for v in means)
        require(need <= have <= 18 + need, "impossible group signs")
        if not other:
            require((direction * m > 0) if have else m == 0, "wrong gain sign")
            require(all(v >= 0 for v in means), "wrong language sign")
            require(all(direction * v >= 0 for v in row["ci95"]), "wrong interval sign")
        if have >= 10 and other < 10:
            require(direction * med > 0, "wrong median sign")
    if max(p, n) < 10:
        require(med == 0, "tied median required")
    if not cut:
        require(near(rest, m), "changed untrimmed mean")
    # Bound the sum of the removed positives using each stratum and nonnegative losses.
    removed = 20 * m - (20 - cut) * rest
    at_most(rest, m)
    at_most(removed, 20 * control["mean"])
    at_most(cut * max(0, en, zh, med), removed)
    # No remaining positive can exceed the mean of the removed positives.
    # A negative median forces at least ten negatives of at least its size.
    ceiling = p * removed / cut if cut else 0
    at_most(10 * (max(0, en) + max(0, zh)), ceiling)
    at_most(20 * m + 10 * max(0, -med), ceiling)
    if not n:
        at_most(removed + (10 - cut) * max(0, med), 20 * m)
    if p == cut:
        require(rest < 0 if n else rest == 0, "wrong residual after all positives removed")
    elif not n:
        require(rest > 0, "lost positive residual")
    at_most(10 * max(0, med), 20 * control["mean"])
    at_most(10 * max(0, -med), 20 * primary["mean"])


def verify_slot(slot, data, counts):
    keys(data, ("paths", "contrasts", "radius"))
    paths, effects = data["paths"], data["contrasts"]
    radius = number(data["radius"], 0)
    keys(paths, PATHS)
    keys(effects, CONTROLS)
    for path in paths.values():
        estimate(path)
    # The posterior starts at 1/2 once per 256 targets. Its sequence regret
    # against P is at most log(2). Every individual mixture assigns >= P/2.
    penalty = log(2) / (256 if slot == "all" else 1)
    for base in BASES:
        native = paths[base + ".native"]
        for policy in SCOPES[1:]:
            path = paths[base + "." + policy]
            for a, b in zip(
                (*values(path), *path["ci95"]), (*values(native), *native["ci95"]), strict=True
            ):
                at_most(a, b + penalty)
        for name, field in CHANGES.items():
            crop, full = paths[base + "." + CONTROLS[name].split(".")[1]], paths[base + ".full"]
            if counts["all"][field] == 0:
                require(crop == full, "no changed distributions but different losses")
            for lang in GROUPS:
                if not counts[lang][field]:
                    require(
                        crop["by_domain"][lang] == full["by_domain"][lang], "inert group differs"
                    )
    target = paths[PRIMARY]
    ceiling = 0.0
    for name, key in CONTROLS.items():
        row, control = effects[name], paths[key]
        m, lo, hi = estimate(row, effect=True)
        for gain, left, right in zip(values(row), values(control), values(target), strict=True):
            require(near(gain, left - right), "gain disagrees with path means")
        band = interval(row["band95"])
        require(band == [m - radius, m + radius], "incorrect simultaneous band")
        # Percentile intervals may extend beyond the common band, but must intersect it.
        at_most(lo, band[1])
        at_most(band[0], hi)
        at_most(hi, 10 * control["mean"])
        at_most(-lo, 10 * target["mean"])
        ceiling = max(ceiling, 10 * control["mean"] - m, 10 * target["mean"] + m)
        signs(row, control, target)
        if name in CHANGES:
            require(20 - row["tied"] <= counts["all"][CHANGES[name]], "too many affected pairs")
        if row["tied"] == 20:
            require(lo == hi == 0 and control == target, "tied pairs changed a level")
    at_most(radius, ceiling)
    if all(r["tied"] == 20 for r in effects.values()):
        require(radius == 0, "all ties require zero radius")


def verify_results(result):
    """Check the observable identities. No resampling of aggregate means."""
    keys(result, ("bootstrap", "counts", "criteria", "native", "outcomes"))
    bootstrap = result["bootstrap"]
    require(
        bootstrap == BOOTSTRAP and all(type(bootstrap[k]) is type(v) for k, v in BOOTSTRAP.items()),
        "different resampling",
    )
    counts = result["counts"]
    keys(counts, ("all", *GROUPS))
    fields = (*CHANGES.values(), "true_remote", "any_remote")
    for name, row in counts.items():
        keys(row, fields)
        for k in fields:
            count(row[k], 10240 if name == "all" else 5120)
        require(row["true_remote"] <= row["any_remote"], "remote count ordering")
    for k in fields:
        require(counts["all"][k] == sum(counts[d][k] for d in GROUPS), "counts do not add")
    outcomes = result["outcomes"]
    keys(outcomes, SLOTS)
    for slot in SLOTS:
        verify_slot(slot, outcomes[slot], counts)
    for section in ("paths", "contrasts"):
        for key in outcomes["all"][section]:
            bins = [values(outcomes[s][section][key]) for s in SLOTS]
            for total, first, later in zip(*bins, strict=True):
                require(near(total, (first + 31 * later) / 32), "invalid first/later split")
    native = result["native"]
    keys(native, BASES)
    for base, row in native.items():
        keys(row, ("cpu", "gpu", "mean_cpu_minus_gpu", "mean_abs", "max_abs"))
        cpu, gpu, mae, peak = [number(row[k], 0) for k in ("cpu", "gpu", "mean_abs", "max_abs")]
        signed = number(row["mean_cpu_minus_gpu"])
        require(
            near(cpu, outcomes["all"]["paths"][base + ".native"]["mean"])
            and near(cpu - gpu, signed),
            "changed anchor",
        )
        at_most(abs(signed), mae)
        at_most(mae, cpu + gpu)
        at_most(mae, peak)
        at_most(peak, 20 * (mae + abs(signed)))
    gains = outcomes["all"]["contrasts"]
    wins = [name for name in CONTROLS if gains[name]["band95"][0] > 0]
    rules = result["criteria"]
    keys(rules, ("positive_lower_band", "all_five", "useful_beyond_131k"))
    require(
        rules["positive_lower_band"] == wins
        and rules["all_five"] is (len(wins) == 5)
        and rules["useful_beyond_131k"] is ("distance" in wins and "exchange" in wins),
        "wrong decision or comparison order",
    )
