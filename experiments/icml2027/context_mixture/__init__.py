"""Two context views of one reader, with a fresh prior at each suffix."""

import math

import numpy as np

from window_gain import ARMS, DRAWS, STRATA, fractions, require

TARGETS = 256
MAX_EXCESS = math.log(2.0) / TARGETS
CONTRASTS = ("short_minus_mix", "full_minus_mix", "gain_over_F1")


def _losses(x):
    a = np.asarray(x)
    require(
        a.dtype.kind in "fiu" and a.size and np.isfinite(a).all() and (a >= 0).all(),
        "expected finite nonnegative losses",
    )
    return a.astype(np.float64, copy=False)


def sequence_loss(short, full):
    """Reconstruct mean mixture loss from the two means over 256 identical targets."""
    s, l = _losses(short), _losses(full)
    require(s.shape == l.shape, "unpaired suffix means")
    oracle = np.minimum(s, l)
    excess = (math.log(2.0) - np.log1p(np.exp(-TARGETS * np.abs(s - l)))) / TARGETS
    require(np.all((excess >= -1e-15) & (excess <= MAX_EXCESS)), "excess out of bounds")
    return oracle + excess


class Predictor:
    """Reference streaming API on finite log probabilities, one instance per suffix."""

    def __init__(self):
        self.accepted = 0
        self._odds = 0.0

    def _weights(self):
        require(self.accepted < TARGETS, "start a new suffix")
        return -np.logaddexp(0.0, [-self._odds, self._odds])

    def predict(self, short, full):
        """Return the normalized mixture in log space, without observing a target."""
        a, b = _losses(-np.asarray(short, dtype=np.float64)), _losses(
            -np.asarray(full, dtype=np.float64)
        )
        require(a.ndim == 1 and a.shape == b.shape and len(a) > 1, "unpaired log probabilities")
        for x in (a, b):
            require(abs(float(np.logaddexp.reduce(-x))) <= 1e-6, "unnormalized input")
        s, l = self._weights()
        return np.logaddexp(s - a, l - b)

    def observe(self, short_nll, full_nll):
        """Score the accepted token before incorporating its evidence for the next one."""
        x = _losses([short_nll, full_nll])
        require(x.shape == (2,), "one accepted token required")
        score = -float(np.logaddexp.reduce(self._weights() - x))
        updated = self._odds + float(x[1]) - float(x[0])
        require(math.isfinite(updated), "overflow in context odds")
        self._odds = updated
        self.accepted += 1
        return score


def _statistics(s, l, domains):
    m = sequence_loss(s, l)
    oracle = np.minimum(s, l)
    gain, rescue = s - m, l - m
    count = len(domains)

    def means(x):
        return dict(zip(domains, x.reshape(count, -1).mean(axis=1).tolist(), strict=True))

    return (
        dict(
            short=float(s.mean()),
            full=float(l.mean()),
            mixture=float(m.mean()),
            hindsight=float(oracle.mean()),
            excess=float((m - oracle).mean()),
            gain=float(gain.mean()),
            rescue=float(rescue.mean()),
            domain_gain=means(gain),
            domain_rescue=means(rescue),
            wins=int((gain > 0).sum()),
            losses=int((gain < 0).sum()),
            ties=int((gain == 0).sum()),
            median=float(np.median(gain)),
            omit_three=float(np.sort(gain)[:-3].mean()),
        ),
        gain,
        rescue,
    )


def panel(values, ordinary):
    """Aggregate paired document scores. Call after verifying identities and file digests."""
    require(type(ordinary) is bool and set(values) == set(ARMS), "wrong panel")
    domains, n = (STRATA, 64) if ordinary else (STRATA[:2], 20)
    size = len(domains) * n
    levels = {}
    gains, rescues = {}, {}
    for a in ARMS:
        x = _losses(values[a])
        require(x.shape == (size, 2), "missing or additional rows")
        levels[a], gains[a], rescues[a] = _statistics(x[:, 0], x[:, 1], domains)

    y = np.column_stack((gains["F2"], rescues["F2"], gains["F2"] - gains["F1"]))
    point = y.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(42))
    boot = np.zeros((DRAWS, len(CONTRASTS)))
    for block in y.reshape(len(domains), n, len(CONTRASTS)):
        boot += fractions(n, rng) @ block / len(domains)
    low, high = np.quantile(boot, (0.025, 0.975), axis=0)
    margin = float(np.quantile(np.abs(boot - point).max(axis=1), 0.95))
    intervals = {
        key: dict(
            mean=float(point[i]),
            percentile=[float(low[i]), float(high[i])],
            simultaneous=[float(point[i] - margin), float(point[i] + margin)],
        )
        for i, key in enumerate(CONTRASTS)
    }
    return dict(
        documents=size,
        targets=size * TARGETS,
        levels=levels,
        comparisons=intervals,
        simultaneous_radius=margin,
        beats_both=bool(np.all(point[:2] > margin)),
        extra_gain_supported=bool(np.all(point > margin)),
    )
