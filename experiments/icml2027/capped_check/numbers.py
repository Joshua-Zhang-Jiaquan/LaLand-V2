"""Recompute pair-level contrasts, percentile bounds and exact sign sensitivity."""

import math

import numpy as np

LANGUAGES = ("english", "chinese")
TOL = 1e-12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def contrasts(loss, medium, short):
    """Keep the twenty reciprocal pairs intact from the first reduction onward.

    Each pair has two target documents. The donated condition changes only
    their histories. One paired observation includes 512 target positions.
    """
    for a, shape in (
        (loss, (20, 2, 2, 2, 3, 2, 256)),
        (medium, (20, 2, 2, 256)),
        (short, (20, 2, 256)),
    ):
        require(a.shape == shape and np.isfinite(a).all() and a.min() >= 0, "invalid observations")
    # Collapse members and tokens before differencing the conditions.
    data, mid, crop = [z.mean((1, -1), dtype=np.float64) for z in (loss, medium, short)]
    result = {}
    for policy, name in enumerate(("native", "cue")):
        for head, mode in enumerate(("live", "off")):
            local = data[:, 0, policy, :, head]
            donor = data[:, 1, policy, :, head]
            shift = donor - local
            standard, cap, recent = local.T
            d_standard, d_cap, d_recent = donor.T
            values = dict(
                capped_gain=standard - cap,
                donated_gain=d_standard - d_cap,
                gain_change=shift[:, 0] - shift[:, 1],
                remote_contribution=recent - cap,
                recent_gain=standard - recent,
                donated_remote_contribution=d_recent - d_cap,
                remote_by_history=shift[:, 1] - shift[:, 2],
            )
            if not head:
                values.update(loss4=crop, loss16=mid[:, policy])
            for i, rule in enumerate(("baseline", "capped", "recent")):
                values[rule + "_loss"] = local[:, i]
                values[rule + "_swap"] = shift[:, i]
                if not head:
                    values[rule + "_over4"] = crop - local[:, i]
                    values[rule + "_over16"] = mid[:, policy] - local[:, i]
            result[name + "_" + mode] = values
    return result


def sign_test(x):
    """Enumerate all 2^20 signed pair assignments in bounded batches."""
    require(x.shape == (20,) and np.isfinite(x).all(), "expected twenty pair differences")
    threshold = abs(math.fsum(x)) - TOL
    bits = np.arange(20, dtype=np.uint32)
    extreme = 0
    for start in range(0, 1 << 20, 1 << 14):
        indexes = np.arange(start, start + (1 << 14), dtype=np.uint32)
        signs = 1.0 - 2.0 * ((indexes[:, None] >> bits) & 1)
        extreme += int(np.count_nonzero(np.abs(signs @ x) >= threshold))
    return dict(assignments=1 << 20, extreme=extreme, two_sided=extreme / (1 << 20))


def summary(x, draws):
    # Stratify before sampling. Each draw contains ten complete pairs from
    # each language, sampled with replacement using the same indices in all cells.
    sample = x[:10][draws[0]].mean(1) / 2 + x[10:][draws[1]].mean(1) / 2
    positive = int((x > TOL).sum())
    negative = int((x < -TOL).sum())
    return dict(
        mean=math.fsum(x) / 20,
        by_domain=dict(english=math.fsum(x[:10]) / 10, chinese=math.fsum(x[10:]) / 10),
        ci95=np.percentile(sample, (2.5, 97.5), method="linear").tolist(),
        positive=positive,
        negative=negative,
        tied=20 - positive - negative,
    )


def decide(cue):
    primary = cue["capped_gain"]["ci95"][0] > 0
    return dict(
        primary=primary,
        long=primary and cue["capped_over16"]["ci95"][0] > 0 and cue["capped_swap"]["ci95"][0] > 0,
        older_contribution=cue["remote_contribution"]["ci95"][0] > 0,
    )


def recompute(loss, medium, short):
    paired = contrasts(loss, medium, short)
    draws = np.random.Generator(np.random.PCG64(42)).integers(10, size=(2, 10000, 10))
    scores = {
        group: {k: summary(v, draws) for k, v in values.items()}
        for group, values in paired.items()
    }
    return dict(
        scores=scores,
        primary="cue_live.capped_gain",
        sign=sign_test(paired["cue_live"]["capped_gain"]),
        decision=decide(scores["cue_live"]),
        pairs=20, targets=10240, seed=42, draws=10000, domains=list(LANGUAGES),
    )


def compare(expected, actual, key="report"):
    """Exact schema and integer checks. Only floating estimates permit roundoff."""
    require(type(expected) is type(actual), "type mismatch at " + key)
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), "inventory mismatch at " + key)
        for k, v in expected.items():
            compare(v, actual[k], key + "." + k)
    elif isinstance(expected, list):
        require(len(expected) == len(actual), "wrong length at " + key)
        for a, b in zip(expected, actual, strict=True):
            compare(a, b, key)
    elif isinstance(expected, float):
        require(math.isclose(expected, actual, abs_tol=TOL, rel_tol=0), "numerical mismatch at " + key)
    else:
        require(expected == actual, "decision, count or binding mismatch at " + key)
