"""Independent document audit from the two realized endpoint losses alone.

Products use exp(min(K, A) - loss) per eligible token. That shared factor
cancels from pre-observation odds, predictive ratios and prefix comparisons.
Supply a fresh 256-token trace to verify(). No observations are retained.
"""

from decimal import Context, Decimal, DecimalException, MAX_EMAX, MIN_EMIN, Underflow, localcontext
from numbers import Integral, Real

PATHS = ("keep", "return", "half", "pooled", "split", "switch", "safe")
_CAPS = dict(pooled_excess=2, split_excess=4, meta_excess=3, pair_excess=12)
_ZERO = Decimal(0)
_ONE = Decimal(1)
_HALF = Decimal("0.5")
_TOL = Decimal("2e-10")
_N = 256


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _number(x, rate):
    _require(isinstance(x, Real) and not isinstance(x, bool), "expected a real scalar")
    d = Decimal.from_float(float(x))
    _require(d.is_finite() and d >= 0 and (not rate or d <= 1), "invalid loss or rate")
    return d


def _share(weights):
    return weights[0] / sum(weights)


def _step(weights, factors, switch=False):
    a, b = (w * f for w, f in zip(weights, factors, strict=True))
    if switch:
        # A symmetric Markov transition transports joint likelihood, after
        # observing this eligible token and only for its own gate.
        return (31 * a + b) / 32, (a + 31 * b) / 32
    return a, b


def _evidence(half, pooled, split, switching):
    split_z = sum(split[0]) * sum(split[1])
    switch_z = sum(switching[0]) * sum(switching[1])
    return half, sum(pooled), split_z, switch_z, (half + split_z + switch_z) / 3


def _audit(losses, rates, gates, eligible):
    initial = (_HALF, _HALF)
    pooled = initial
    split = [initial, initial]
    switching = [initial, initial]
    evidence = (_ONE,) * 5
    total = dict.fromkeys(PATHS, _ZERO)
    endpoints = [[_ZERO, _ZERO], [_ZERO, _ZERO]]
    limits = {k: Decimal(n).ln() for k, n in _CAPS.items()}
    maxima = dict.fromkeys(("rate_error", "loss_error", *_CAPS), _ZERO)

    for j in range(_N):
        g, active = gates[j], eligible[j]
        _require(g is None or (isinstance(g, Integral) and type(g) is not bool and g in (0, 1)),
                 f"invalid gate at step {j}")
        _require(type(active) is bool and (not active or g is not None),
                 f"invalid eligibility at step {j}")
        observed = [_number(losses[p][j], False) for p in PATHS]
        shift = min(observed[:2])
        relative = [x - shift for x in observed]
        expected_rates = [_ONE, _ZERO, _HALF]
        if active:
            s, w = _share(split[g]), _share(switching[g])
            z_half, _, z_split, z_switch, z_safe = evidence
            meta = (z_half / 2 + z_split * s + z_switch * w) / (3 * z_safe)
            expected_rates.extend((_share(pooled), s, w, meta))
        else:
            _require(observed[0] == observed[1], f"different inactive endpoints at step {j}")
            expected_rates.extend((_HALF,) * 4)
        for path, expected in zip(PATHS, expected_rates, strict=True):
            error = abs(_number(rates[path][j], True) - expected)
            _require(error <= _TOL, f"{path} pre-observation rate at step {j}")
            maxima["rate_error"] = max(maxima["rate_error"], error)

        if active:
            factors = tuple((-x).exp() for x in relative[:2])
            pooled = _step(pooled, factors)
            split[g] = _step(split[g], factors)
            switching[g] = _step(switching[g], factors, switch=True)
            half = evidence[0] * sum(factors) / 2
            updated = _evidence(half, pooled, split, switching)
            # Predictive probability is the ratio of successive marginal
            # likelihoods. No reported rate or derived loss drives this update.
            offsets = [(before / after).ln()
                       for before, after in zip(evidence, updated, strict=True)]
            evidence = updated
            for i in (0, 1):
                endpoints[g][i] += relative[i]
        else:
            offsets = [_ZERO] * 5

        for p, x, expected in zip(PATHS[2:], relative[2:], offsets, strict=True):
            error = abs(x - expected)
            _require(error <= _TOL, f"{p} loss at step {j}")
            maxima["loss_error"] = max(maxima["loss_error"], error)

        # Check the actual submitted trajectory, including inactive steps.
        # Tolerance applies once per complete prefix, never once per token.
        for p, x in zip(PATHS, relative, strict=True):
            total[p] += x
        fixed = sum(min(pair) for pair in endpoints)
        excess = dict(
            pooled_excess=total["pooled"] - min(total["keep"], total["return"]),
            split_excess=total["split"] - fixed,
            meta_excess=total["safe"] - min(total[k] for k in ("split", "switch", "half")),
            pair_excess=total["safe"] - fixed,
        )
        for k, value in excess.items():
            _require(value <= limits[k] + _TOL, f"{k} bound after step {j}")
            maxima[k] = max(maxima[k], value)
    return {k: float(v) for k, v in maxima.items()}


def verify(losses, rates, gates, eligible):
    """Verify one document and return nonnegative worst errors and prefix excesses.

    Losses are natural-log losses. Rates are probabilities of keep. Both
    mappings must provide a length-256 numeric sequence for every PATHS key.
    Gates are None, 0 (exact) or 1 (short). Eligibility uses plain bools.
    The reported maxima include the empty prefix. Violations raise ValueError.
    """
    try:
        for mapping in (losses, rates):
            _require(isinstance(mapping, dict) and set(mapping) == set(PATHS), "wrong paths")
        vectors = (gates, eligible, *losses.values(), *rates.values())
        _require(all(len(v) == _N for v in vectors), "expected 256 observations")
        with localcontext(Context(prec=64, Emax=MAX_EMAX, Emin=MIN_EMIN)) as ctx:
            ctx.traps[Underflow] = True
            return _audit(losses, rates, gates, eligible)
    except (DecimalException, OverflowError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("invalid or unrepresentable vote trace") from exc
