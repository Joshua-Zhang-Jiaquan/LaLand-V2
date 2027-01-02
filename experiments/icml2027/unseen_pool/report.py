"""Paired, whole-history inference for external-pool refinement on the 16K panel."""

from math import isclose, isfinite

import numpy as np

PATHS = ("S", "O", "F", "B", "M", "D", "U")
WIDTHS = (4, 16)
_METRICS = ("full", "first", "group", "conditional")
_DOMAINS = ("English", "Chinese", "math", "QA")
_ARMS = tuple((w, p) for w in WIDTHS for p in PATHS)
_EFFECTS = tuple((p, w, m) for p in PATHS[:-1] for w in (*WIDTHS, "16-4") for m in _METRICS)
_GATES = (("primary", "B", "16-4"), ("B16", "B", 16), ("O16", "O", 16), ("F16", "F", 16))
_METADATA = dict(documents=64, targets=16384, first_targets=1240, seed=177313, draws=20000)
_TOL = 2.e-6


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x, dtype):
    _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
             and x.shape == (64, 256) and x.dtype == dtype, "invalid panel array")
    a = np.asarray(x)
    if dtype == np.float64:
        _require(np.isfinite(a).all() and (a >= 0).all(), "invalid NLL")
    return a


def _bootstrap(nums, counts):
    """One shared set of width_trial draws. The selected count varies across draws."""
    den = np.where([m == "full" for _, _, m in _EFFECTS], 256, counts[:, None])
    mean = nums.sum(0) / den.sum(0)
    # A ratio r is constant under stratified sampling when num_i - r * den_i
    # is constant within each stratum. Equal within-domain rates alone do not
    # suffice, because the relative target counts of the domains can change.
    # Allow rounding on the 64-document sum relative to the largest numerator.
    residual = (nums - mean * den).reshape(16, 4, -1)
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(nums), axis=0)
    fixed = (np.ptp(residual, axis=0) <= tolerance).all(0)
    rng = np.random.Generator(np.random.PCG64(_METADATA["seed"]))
    boot = np.empty((_METADATA["draws"], len(_EFFECTS)))
    for start in range(0, len(boot), 200):
        block = boot[start:start+200]
        n = len(block)
        indices = 4 * rng.integers(16, size=(n, 4, 16)) + np.arange(4)[None, :, None]
        cells = indices + 64 * np.arange(n)[:, None, None]
        freq = np.bincount(cells.ravel(), minlength=64*n).reshape(n, 64).astype(np.float64)
        totals = freq @ den
        _require((totals > 0).all(), "bootstrap draw contains no first occurrences")
        block[:] = (freq @ nums) / totals
    fixed |= np.ptp(boot, axis=0) == 0.
    sd = boot.std(0, ddof=1)
    fixed |= sd == 0.
    sd[fixed] = 0.
    boot[:, fixed] = mean[fixed]
    low, high = np.quantile(boot, [.025, .975], axis=0, method="linear")
    critical = None
    if (~fixed).any():
        # Reuse the draws after computing the pointwise intervals.
        boot -= mean
        boot /= np.where(fixed, 1., sd)
        np.abs(boot, out=boot)
        critical = float(np.quantile(boot.max(1), .95, method="linear"))
    rows = []
    for j, (p, w, metric) in enumerate(_EFFECTS):
        half = 0. if fixed[j] else critical * float(sd[j])
        rows.append(dict(left=p, right="U", width=w, metric=metric, mean=float(mean[j]),
                         sd=float(sd[j]), pointwise=[float(low[j]), float(high[j])],
                         simultaneous=[float(mean[j]-half), float(mean[j]+half)],
                         descriptive=bool(fixed[j])))
    return critical, rows


def _checks(rows):
    indexed = dict(zip(_EFFECTS, rows, strict=True))
    checks = {}
    for name, p, w in _GATES:
        e = indexed[p, w, "conditional"]
        checks[name] = not e["descriptive"] and e["mean"] >= .010 and e["simultaneous"][0] > 0.
    checks["all_pass"] = all(checks.values())
    return checks


def summarize(loss, hit, group, first):
    """Return only JSON aggregates. All first occurrences refer to the full prefix."""
    first = _array(first, np.bool_)
    counts = first.sum(1)
    strata = counts.reshape(16, 4).sum(0)
    _require(counts.sum() == _METADATA["first_targets"] and (strata > 0).all(),
             "invalid first-occurrence roster")
    for inputs in (loss, hit, group):
        _require(isinstance(inputs, dict) and set(inputs) == set(_ARMS)
                 and all(type(w) is int and type(p) is str for w, p in inputs), "wrong set of arms")
    arms, views = [], {}
    for w, p in _ARMS:
        a = _array(loss[w, p], np.float64)
        h = _array(hit[w, p], np.bool_)
        g = _array(group[w, p], np.float64)
        _require(not g[~first].any(), "nonzero group loss outside first occurrences")
        raw = np.where(first, a, 0.)
        cond = raw - g
        _require((cond >= -_TOL).all(), "target exceeds its group")
        views[w, p] = (a, raw, g, cond)
        arms.append(dict(width=w, path=p, full=float(a.mean()), hits=int(h.sum()),
                         first=float(a[first].mean()), first_hits=int(h[first].sum()),
                         group=float(g[first].mean()), conditional=float(cond[first].mean())))

    def differences(w, path):
        pairs = zip(views[w, path], views[w, "U"], strict=True)
        return np.column_stack([(left - right).sum(1) for left, right in pairs])

    parts = []
    for p in PATHS[:-1]:
        small, large = (differences(w, p) for w in WIDTHS)
        parts.extend((small, large, large - small))
    critical, effects = _bootstrap(np.column_stack(parts), counts)
    return validate(dict(**_METADATA, first_by_domain=dict(zip(_DOMAINS, map(int, strata))),
                         critical=critical, arms=arms, effects=effects, checks=_checks(effects)))


def _keys(x, keys):
    _require(type(x) is dict and set(x) == set(keys), "wrong summary fields")


def _number(x):
    _require(type(x) is float and isfinite(x), "invalid finite float")
    return x


def _integer(x, low, high):
    _require(type(x) is int and low <= x <= high, "invalid count")
    return x


def _same(a, b):
    _require(isclose(a, b, rel_tol=2.e-12, abs_tol=2.e-12), "inconsistent estimate")


def _identity(d):
    _same(d["first"], d["group"] + d["conditional"])


def validate(summary):
    """Check public identities and decisions. Recreating the draws requires paired inputs."""
    s = summary
    _keys(s, (*_METADATA, "first_by_domain", "critical", "arms", "effects", "checks"))
    for key, value in _METADATA.items():
        _integer(s[key], value, value)
    _keys(s["first_by_domain"], _DOMAINS)
    n, selected = s["targets"], s["first_targets"]
    _require(sum(_integer(x, 1, 4096) for x in s["first_by_domain"].values()) == selected,
             "first counts disagree")
    critical = s["critical"]
    _require(critical is None or _number(critical) > 0., "invalid family critical value")
    _require(type(s["arms"]) is list and len(s["arms"]) == len(_ARMS)
             and type(s["effects"]) is list and len(s["effects"]) == len(_EFFECTS), "missing rows")
    levels = {}
    for (w, p), a in zip(_ARMS, s["arms"], strict=True):
        _keys(a, ("width", "path", "hits", "first_hits", *_METRICS))
        _require(type(a["width"]) is int and a["width"] == w and a["path"] == p, "arm order")
        hits = _integer(a["hits"], 0, n)
        _integer(a["first_hits"], max(0, hits-(n-selected)), min(selected, hits))
        for metric in _METRICS:
            floor = -_TOL if metric == "conditional" else 0.
            _require(_number(a[metric]) >= floor, "invalid level")
        _identity(a)
        _require(a["full"] * n + 1.e-9 >= a["first"] * selected, "inconsistent full loss")
        levels[w, p] = a

    estimates = {}
    varying = False
    for (p, w, m), e in zip(_EFFECTS, s["effects"], strict=True):
        _keys(e, ("left", "right", "width", "metric", "mean", "sd",
                  "pointwise", "simultaneous", "descriptive"))
        _require(type(e["width"]) is type(w) and (e["left"], e["right"], e["width"], e["metric"])
                 == (p, "U", w, m), "effect order")
        y, sd = _number(e["mean"]), _number(e["sd"])
        fixed = e["descriptive"]
        _require(type(fixed) is bool and sd >= 0. and fixed == (sd == 0.), "invalid spread")
        varying |= not fixed
        _require(fixed or critical is not None, "missing family critical value")
        if w == "16-4":
            _same(y, estimates[p, 16][m] - estimates[p, 4][m])
        else:
            _same(y, levels[w, p][m] - levels[w, "U"][m])
        estimates.setdefault((p, w), {})[m] = y
        for label in ("pointwise", "simultaneous"):
            pair = e[label]
            _require(type(pair) is list and len(pair) == 2 and _number(pair[0]) <= _number(pair[1]),
                     "invalid interval")
            if fixed:
                _require(pair == [y, y], "constant has an interval")
        if not fixed:
            _same(e["simultaneous"][0], y - sd * critical)
            _same(e["simultaneous"][1], y + sd * critical)
    for values in estimates.values():
        _identity(values)
    _require(varying == (critical is not None), "unexpected critical value")
    checks = _checks(s["effects"])
    _keys(s["checks"], checks)
    _require(all(s["checks"][k] is v for k, v in checks.items()), "decision mismatch")
    return s


def _ci(pair):
    return f"[{pair[0]:+.6f}, {pair[1]:+.6f}]"


def render(summary):
    """Render a deterministic aggregate Markdown report."""
    s = validate(summary)
    critical = "undefined (all constant)" if s["critical"] is None else f'{s["critical"]:.8f}'
    counts = ", ".join(f'{d} {s["first_by_domain"][d]}' for d in _DOMAINS)
    decision = "All four checks passed." if s["checks"]["all_pass"] else "The four checks did not all pass."
    lines = [
        "# Refreshing the candidate pool on first occurrences",
        "",
        "## Decision",
        "",
        f"**{decision}** Each check requires a nonconstant conditional loss reduction of at least "
        "0.010 nats per first occurrence and a simultaneous lower limit above zero. "
        "Decisions use unrounded values.",
        "",
        "| Conditional contrast | External history | Gain | Simultaneous 95% | Pass |",
        "|---|---|---:|---:|---|",
    ]
    by_key = dict(zip(_EFFECTS, s["effects"], strict=True))
    for name, p, w in _GATES:
        row = by_key[p, w, "conditional"]
        history = "16K − 4K (primary)" if w == "16-4" else "16K"
        ok = "yes" if s["checks"][name] else "no"
        lines.append(f'| {p} − U | {history} | {row["mean"]:+.6f} | {_ci(row["simultaneous"])} | {ok} |')
    lines.extend([
        "",
        "## Forecasts",
        "",
        "The neural history stays at 16K. Only external history changes. "
        "S uses one sparse lookup. O and F fit separate one-update and two-update fixed-pool scorers. "
        "B, M, D and U share U's weights. B keeps the initial pool. M refreshes listed mass only. "
        "D refreshes within-list proportions only. U refreshes both.",
        "",
        "All paths score 16,384 targets across the same 64 development histories. "
        f"First occurrences use the full committed prefix at either width, giving 1,240 targets ({counts}). "
        "Hits are correct greedy predictions. All losses are in nats per target of the indicated set.",
        "",
        "First is raw loss on first occurrences. Group is the loss of predicting that the next ID "
        "has never appeared in this prefix. Conditional is first minus group, the loss of the "
        "observed ID given that it is new. Conditional scores retain rounding errors down to −0.000002.",
        "",
        "| External | Path | Full | Hits | First | First hits | Group | Conditional |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for a in s["arms"]:
        lines.append(f'| {a["width"]}K | {a["path"]} | {a["full"]:.6f} | {a["hits"]:,} | '
                     f'{a["first"]:.6f} | {a["first_hits"]:,} | {a["group"]:.6f} | {a["conditional"]:.6f} |')
    lines.extend([
        "",
        "## Paired effects",
        "",
        "Positive gains favor U. The 16K − 4K interaction subtracts the 4K gain from the 16K gain. "
        "All 72 effects share the same 20,000 draws of whole histories within domains "
        "(PCG64 seed 177313). Each draw pools selected loss sums and divides by its own selected count. "
        "This weights targets equally even when histories supply different numbers of first occurrences.",
        "",
        "Pointwise limits are percentile intervals. Simultaneous limits use the 95th percentile of "
        f"the maximum absolute standardized deviation across varying effects, here {critical}. "
        "A dagger marks a constant contrast. These intervals describe a reused panel at one seed. "
        "The comparison establishes neither inference speed nor transfer beyond 16K.",
        "",
        "| Left − U | External | Loss | Gain | Bootstrap SD | Pointwise 95% | Simultaneous 95% |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for e in s["effects"]:
        mark = "†" if e["descriptive"] else ""
        history = "16K − 4K" if e["width"] == "16-4" else f'{e["width"]}K'
        lines.append(f'| {e["left"]} − U | {history} | {e["metric"]}{mark} | {e["mean"]:+.6f} | '
                     f'{e["sd"]:.6f} | {_ci(e["pointwise"])} | {_ci(e["simultaneous"])} |')
    return "\n".join(lines) + "\n"
