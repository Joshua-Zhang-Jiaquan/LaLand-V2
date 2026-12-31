"""Post hoc causal decisions from the two authenticated prefix loss trajectories."""

from hashlib import sha256
import math
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def choose(first_short, first_long):
    """No access to any of the subsequent 224 scores."""

    def total(x):
        require(
            x.shape == (36, 2, 32)
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and x.min() >= 0,
            "expected first block",
        )
        return x.sum(-1)

    return total(first_long) < total(first_short)


def rows(short, full, donated):
    for x in (short, full, donated):
        require(
            x.shape == (36, 2, 8, 32)
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and x.min() >= 0,
            "invalid paired panel",
        )
    a = choose(short[:, :, 0], full[:, :, 0])
    b = choose(short[:, :, 0], donated[:, :, 0])

    def later(x):
        return x[:, :, 1:].sum(axis=(-1, -2)) / 256

    def mean(x):
        return x.mean(axis=(-1, -2))

    advantage = later(short - full)
    changed = later(short - donated)
    primary = a * advantage
    exchange = b * changed
    constant = mean(short - full)
    blend = mean(-np.logaddexp(-short, -full) + math.log(2) - short)
    data = dict(
        use_full=a.astype(np.float64),
        use_donated=b.astype(np.float64),
        flips=(a != b).astype(np.float64),
        short=mean(short),
        full=mean(full),
        blend=mean(short) + blend,
        selected=mean(short) - primary,
        donated_selected=mean(short) - exchange,
        versus_short=primary,
        versus_full=primary - constant,
        versus_blend=primary + blend,
        exchange=primary - exchange,
        exchange_fixed=a * (advantage - changed),
        reroute=(a.astype(float) - b.astype(float)) * changed,
        later_only=primary * (8 / 7),
        ceiling_vs_short=np.maximum(advantage, 0.0),
        later_gain=advantage,
    )
    require(
        np.allclose(
            data["exchange"],
            data["exchange_fixed"] + data["reroute"],
            atol=1e-13,
            rtol=0,
        ),
        "exchange decomposition",
    )
    return data


def summarize(data):
    """First record is the pooled estimate, then the two domains, then bootstrap draws."""
    rng = np.random.default_rng(42)
    require(
        all(x.shape == (36, 2) and np.isfinite(x).all() for x in data.values()),
        "unpaired observations",
    )
    pairs = np.stack([x.mean(1) for x in data.values()], axis=-1)
    domains = []
    start = 0
    for n in (3, 33):
        ids = rng.integers(n, size=(10000, n))
        weights = np.zeros((10000, n))
        np.add.at(weights, (np.arange(10000)[:, None], ids), 1.0 / n)
        m = pairs[start : start + n]
        matrix = np.vstack((m.mean(0), weights @ m))
        group = dict(zip(data, matrix.T, strict=True))
        group["versus_frequency"] = (
            group["versus_short"] - group["use_full"] * group["later_gain"]
        )
        domains.append(group)
        start += n
    a, b = domains
    return {
        k: np.concatenate(
            (
                np.array([(a[k][0] + 11 * b[k][0]) / 12, a[k][0], b[k][0]]),
                (a[k][1:] + 11 * b[k][1:]) / 12,
            )
        )
        for k in a
        if k != "later_gain"
    }


def describe(matrix):
    out = {}
    for k, v in matrix.items():
        require(v.shape == (10003,) and np.isfinite(v).all(), "invalid bootstrap")
        out[k] = dict(
            mean=float(v[0]),
            by_domain={"en": float(v[1]), "math": float(v[2])},
            ci95=np.quantile(v[3:], [0.025, 0.975]).tolist(),
        )
    return out


def policy(scores):
    require(
        set(scores)
        >= set(("versus_short", "versus_full", "versus_frequency", "exchange")),
        "incomplete estimate",
    )
    useful = all(
        scores[k]["ci95"][0] > 0
        for k in ("versus_short", "versus_full", "versus_frequency")
    )
    return dict(
        both_widths_and_frequency=useful,
        older_content=useful and scores["exchange"]["ci95"][0] > 0,
    )


def evaluate(verified):
    result = {}
    draws = {}
    for key, index in (("live", 2), ("off", 2), ("live", 1), ("off", 1)):
        tag = ("native" if key == "live" else "pointer_off") + f"_{index}"
        short, full, swap = [
            verified[key + "_" + n] for n in ("short", "full", "donated")
        ]
        if index == 1:
            short, full, swap = [
                x + verified[key + "_feedback_" + n]
                for x, n in zip(
                    (short, full, swap), ("short", "full", "donated"), strict=True
                )
            ]
        d = rows(short, full, swap)
        draws[tag] = summarize(d)
        result[tag] = dict(
            count={k: int(d[k].sum()) for k in ("use_full", "use_donated", "flips")},
            contrasts=describe(draws[tag]),
        )
    return result, draws


def signature(path):
    require(path.is_file() and not path.is_symlink(), "missing input")
    return sha256(path.read_bytes()).hexdigest()
