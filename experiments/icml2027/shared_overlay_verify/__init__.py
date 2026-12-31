"""Independent bits-per-byte audit of already authenticated shared-panel losses."""

from math import fsum, isfinite, log
from statistics import quantiles

import numpy as np

SIZES = {"english": 4479, "chinese": 3867, "math": 3721, "qa": 3245}
READERS = ("F2", "Qwen", "F2_off")
RULES = ("base", "fixed", "static", "posterior")
LN2 = log(2)
HEADER = dict(
    documents=16,
    target_bytes=15312,
    draws=10000,
    seed=42,
    method="equal-domain-ratio-of-sums",
    units="bits per UTF-8 target byte",
    primary="narrowing.posterior",
    signs=dict(
        gains="base minus enhanced",
        gaps="F2 minus Qwen, positive favors Qwen",
        narrowing="F2 gain minus Qwen gain, positive favors F2 relative improvement",
        fixed_to_posterior="fixed minus posterior, narrowing is F2 change minus Qwen change",
        pointer_gain="F2_off minus F2, positive favors the trained pointer",
    ),
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fp64_sum(seq):
    # Python 3.12+ sum() compensates floats. The reference counts signs after
    # plain left-to-right addition of three or four terms in each omission.
    result = 0.0
    for x in seq:
        result += x
    return result


def panel(meta, terms):
    require(type(meta) is list and len(meta) == 16, "expected sixteen documents")
    groups = {name: [] for name in SIZES}
    sizes = []
    for i, doc in enumerate(meta):
        require(
            type(doc) is dict
            and type(doc.get("domain")) is str
            and doc["domain"] in groups
            and type(doc.get("nbytes")) is int
            and doc["nbytes"] > 0,
            "invalid metadata",
        )
        groups[doc["domain"]].append(i)
        sizes.append(doc["nbytes"])
    for name, ids in groups.items():
        require(
            len(ids) == 4 and sum(sizes[i] for i in ids) == SIZES[name], "wrong domain coverage"
        )
    require(type(terms) is dict and terms.keys() == set(READERS), "wrong readers")
    totals, rounded = {}, {}
    for reader in READERS:
        data = terms[reader]
        require(type(data) is dict and data.keys() == set(RULES), "wrong cache rules")
        for rule, x in data.items():
            require(
                type(x) is np.ndarray
                and x.shape == (16, 256)
                and x.dtype == np.float64
                and np.isfinite(x).all()
                and x.min() >= (0 if rule == "base" else -1e-12),
                "invalid token losses",
            )
            values = [fsum(row) for row in x]
            require(all(isfinite(v) and v > 0 for v in values), "invalid document total")
            totals[reader, rule] = values
            # Preserve exact signs from the registered FP64 document reductions only.
            means = x.mean(axis=1).tolist()
            bits = [m * (256 / LN2) for m in means]
            omissions = []
            for omitted in range(16):
                rates = []
                for ids in groups.values():
                    kept = [i for i in ids if i != omitted]
                    rates.append(fp64_sum(bits[i] for i in kept) / sum(sizes[i] for i in kept))
                omissions.append(fp64_sum(rates) / 4)
            rounded[reader, rule] = means + omissions
    return groups, sizes, totals, rounded


def contrasts():
    """Specify each statistic as one endpoint, A−B or (A−B)−(C−D)."""
    for name in READERS:
        for rule in RULES:
            yield ("scores", name, rule), ((name, rule),)
            if rule != "base":
                yield ("gains", name, rule), ((name, "base"), (name, rule))
        yield ("fixed_to_posterior", name), ((name, "fixed"), (name, "posterior"))
    for rule in RULES:
        yield ("pointer_gain", rule), (("F2_off", rule), ("F2", rule))
        yield ("gaps", rule), (("F2", rule), ("Qwen", rule))
        if rule != "base":
            yield ("narrowing", rule), (
                ("F2", "base"),
                ("F2", rule),
                ("Qwen", "base"),
                ("Qwen", rule),
            )
    yield ("fixed_to_posterior", "narrowing"), (
        ("F2", "fixed"),
        ("F2", "posterior"),
        ("Qwen", "fixed"),
        ("Qwen", "posterior"),
    )


def weights(groups, sizes):
    """Count resampled copies of each document, including its contribution to bytes."""
    slots = np.random.Generator(np.random.PCG64(42)).integers(4, size=160000).reshape(10000, 16)
    weights = np.empty((16, 10000))
    for d, ids in enumerate(groups.values()):
        draw = slots[:, 4 * d : 4 * d + 4]
        denominator = np.zeros(10000)
        for k, i in enumerate(ids):
            weights[i] = np.count_nonzero(draw == k, axis=1)
            denominator += weights[i] * sizes[i]
        for i in ids:
            weights[i] /= 4 * LN2 * denominator
    return weights


def signs(values):
    return dict(
        positive=sum(x > 0 for x in values),
        negative=sum(x < 0 for x in values),
        ties=sum(x == 0 for x in values),
    )


def rounded_value(a, b=0, c=0, d=0):
    return (a - b) - (c - d)


def estimate(keys, groups, sizes, totals, rounded, coeff):
    # Form signed document numerators before any weighting or bootstrap.
    x = [
        fsum(s * v for s, v in zip((1, -1, -1, 1), row))
        for row in zip(*(totals[k] for k in keys), strict=True)
    ]
    exact_signs = [rounded_value(*row) for row in zip(*(rounded[k] for k in keys), strict=True)]

    def rate(ids):
        return fsum(x[i] for i in ids) / (LN2 * sum(sizes[i] for i in ids))

    domain = {name: rate(ids) for name, ids in groups.items()}
    omit = [
        fsum(rate([j for j in ids if i != j]) for ids in groups.values()) / 4 for i in range(16)
    ]
    bootstrap = np.zeros(10000)
    for weight, nats in zip(coeff, x, strict=True):
        bootstrap += weight * nats
    cuts = quantiles(bootstrap.tolist(), n=40, method="inclusive")
    return dict(
        mean=fsum(domain.values()) / 4,
        ci95=[cuts[0], cuts[-1]],
        by_domain=domain,
        **signs(exact_signs[:16]),
        leave_one_out=dict(min=min(omit), max=max(omit), **signs(exact_signs[16:])),
    )


def compare(actual, expected, path="summary"):
    require(type(actual) is type(expected), f"incorrect type in {path}")
    if type(expected) is dict:
        require(actual.keys() == expected.keys(), f"wrong inventory in {path}")
        for key, ref in expected.items():
            compare(actual[key], ref, path + "." + key)
    elif type(expected) is list:
        require(len(actual) == len(expected), f"missing limits in {path}")
        for item, ref in zip(actual, expected, strict=True):
            compare(item, ref, path)
    elif type(expected) is float:
        require(
            isfinite(actual) and abs(actual - expected) <= 1e-12, f"numerical mismatch in {path}"
        )
    else:
        require(actual == expected, f"incorrect value in {path}")


def verify(meta, terms, summary):
    """Return the verified Boolean decision. Invalid inputs or discrepancies raise ValueError."""
    expected = dict(HEADER)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            data = panel(meta, terms)
            coeff = weights(*data[:2])
            for path, keys in contrasts():
                ref = expected
                for key in path[:-1]:
                    ref = ref.setdefault(key, {})
                ref[path[-1]] = estimate(keys, *data, coeff)
    except (FloatingPointError, OverflowError) as err:
        raise ValueError("nonfinite BPB calculation") from err
    decision = expected["narrowing"]["posterior"]["ci95"][0] > 0
    expected["evidence_of_narrowing"] = decision
    compare(summary, expected)
    require(
        (summary["narrowing"]["posterior"]["ci95"][0] > 0) == decision,
        "decision changed at the zero boundary",
    )
    return decision
