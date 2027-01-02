"""Recompute the two final address heads without a ragged matrix-vector tail."""

import numpy as np

from confirmation_training.binding import bind
import sketch_intervention as intervention
import sketch_law as law
import sketch_prefix as prefix
from sketch_trial.addresses import labels
from sketch_trial.evaluate import evaluate
from sketch_trial.projection import require

LIMIT = 1e-12
CAP = 12.
N = 256
WIDTH = 40


def _forward(b, theta):
    """Keep the same bounded logit law. Sum the 40 products in feature order."""
    require(b.X.shape == (len(b.words), WIDTH) and b.X.dtype == np.float32,
            "expected 40 single-precision features")
    theta = law._array(theta, np.float64, (WIDTH,), "theta")
    require(np.isfinite(theta).all() and law._BOUND == CAP, "invalid linear head")
    # Separate multiply and add calls. No fused accumulation or batch-size dependent
    # GEMV tail. Pad only workspace for the two transcendental functions.
    n = len(b.words)
    raw = np.zeros((n + 31) // 32 * 32, np.float64)
    delta = raw[:n]
    term = np.empty(n, np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for j, coefficient in enumerate(theta):
            np.multiply(b.X[:, j], coefficient, dtype=np.float64, out=term)
            np.add(delta, term, out=delta)
    require(np.isfinite(delta).all(), "nonfinite linear predictor")
    raw /= CAP
    np.tanh(raw, out=raw)
    raw *= CAP
    q = np.zeros_like(raw)
    np.add(b.logp, delta, out=q[:n])
    np.exp(q, out=q)
    q = q[:n]
    z = b._rest + b._scale * b._sum(q)
    require(np.isfinite(z).all() and (z > 0).all(), "invalid normalizer")
    q *= (b._scale / z)[b._row]
    return delta, q, z


predict = bind(law.predict, _forward=_forward)


def _exact(left, right, label):
    require(left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes() == right.tobytes(), "different " + label)


def _gap(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype == np.float64,
            "different score layouts")
    error = float(np.max(np.abs(left - right), initial=0.))
    require(error <= LIMIT, "unexplained departure from the original law")
    return error


def _equivalent(keys, positions, scores):
    """Invoke every existing equality check. Compare all matching rows as well."""
    result = intervention._audit(keys, positions, scores)
    pairs = 0
    for a, b in (("F", "R"), ("F", "P"), ("P", "R")):
        same = np.all(positions[a] == positions[b], axis=1)
        pairs += int(same.sum())
        left, right = (scores[k + "F"][0].batch for k in (a, b))
        # Select the same logical positions in each independently packed batch.
        _exact(np.diff(left.ptr)[same], np.diff(right.ptr)[same], "candidate counts")
        l, r = same[left._row], same[right._row]
        for field in ("words", "logp", "X"):
            _exact(getattr(left, field)[l], getattr(right, field)[r], field)
        for head in ("F", "R"):
            one, two = (scores[k + head][1] for k in (a, b))
            for field in ("delta", "listed"):
                _exact(getattr(one, field)[l], getattr(two, field)[r], field)
            for field in ("pred", "logz", "residual", "adjustment", "scale"):
                _exact(getattr(one, field)[same], getattr(two, field)[same], field)
    return result, pairs


def measure(words, states, trace, transform, weights):
    """Run the complete prefix, primary and crossed checks, including the original law."""
    require(set(weights) == set("LSFR") and len({id(t) for t in weights.values()}) == 4,
            "require separate fixed heads")
    args = words, states, trace, transform, weights
    original = law.predict

    def final(batch, theta):
        if theta is weights["F"] or theta is weights["R"]:
            return predict(batch, theta)
        require(theta is weights["S"] or theta is weights["L"], "unexpected head")
        return original(batch, theta)

    # The S head, all address construction, feature selection, masks and labels
    # are unchanged. The training objective and the original package are untouched.
    forecasts = bind(prefix.forecasts, predict=final)
    checks = bind(prefix.audit, forecasts=forecasts)(*args)
    fields = ("delta", "listed", "logz", "scale", "residual", "adjustment")
    gap = dict.fromkeys(fields, 0.)
    counter = dict(F=0, R=0)
    paired = []
    records = []

    def audited(batch, theta):
        revised = final(batch, theta)
        if theta is weights["F"] or theta is weights["R"]:
            counter["F" if theta is weights["F"] else "R"] += 1
            raw = original(batch, theta)
            _exact(raw.pred, revised.pred, "original winner")
            for name in fields:
                gap[name] = max(gap[name], _gap(getattr(raw, name), getattr(revised, name)))
            records.append((raw, revised))
        return revised

    def audit(keys, positions, scores):
        result, count = _equivalent(keys, positions, scores)
        paired.append(count)
        return result

    primary, controls = bind(evaluate, predict=audited)(*args, verify=True)
    requests = bind(intervention._requests, predict=audited)
    secondary = bind(intervention.run, _requests=requests, _audit=audit)(*args, primary)
    # Per head there is one primary, three crossed and one cropped forecast.
    require(counter == {"F": 5, "R": 5} and len(paired) == 1, "missing comparisons")
    # Compare observed scores only after all forecasts and interventions are fixed.
    gap["nll"] = 0.
    outcomes = labels(words, trace)
    for raw, revised in records:
        first, second = (s.observe(*outcomes) for s in (raw, revised))
        _exact(first.hit, second.hit, "original hits")
        _exact(first.clipped, second.clipped, "original clipping")
        gap["nll"] = max(gap["nll"], _gap(first.nll, second.nll))
    proof = dict(targets=N * len(records), same_postings=paired[0],
                 heads_compared=2 * paired[0], maximum=gap)
    return checks, primary, controls, secondary, proof
