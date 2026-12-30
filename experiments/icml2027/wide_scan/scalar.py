"""Scalar cancellation diagnostic for one mass coordinate and a complete query.

All 16 tokens on a page share one rounded key. A vector ±8 e_0 has unit RMS
before the normalization epsilon, and its leading coordinate rounds back to
±8 in BF16. For either sign, the two-sided softmax has four distinct entries.
Compute each analytic entry including sqrt(32) once, round it to FP32, and
multiply by 16 exactly. Query features use the same rounding without the
page factor. Gate logits are exact BF16. Round the exponential, one plus the
exponential, its reciprocal, both gate constants, the product and the final
sum separately to FP32.

Promote the shared page and gate terms *before* multiplication. Use binary64
operations for chronological scans, promoted-write coefficients and their
subtraction. There are no signed values, trained parameters or hardware paths.
This isolates one arithmetic order and does not simulate a parallel scan.
"""

import argparse
from decimal import Decimal, localcontext
import json
import math
import struct

PAGES = (4, 64, 1024, 4096, 8192, 16384, 32768)
DIM = 64
TOKENS = 16
QUERY_RELATIVE_LIMIT = 5e-6
# First coordinate and remaining coordinates, for phi(x) and phi(-x).
MULTIPLICITY = (1, DIM - 1, 1, DIM - 1)


def f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def gate(floor, logit):
    sigmoid = f32(1.0 / f32(1.0 + f32(math.exp(-logit))))
    return f32(f32(floor) + f32(f32(1.0 - floor) * sigmoid))


def feature(x):
    """Four coordinates of the positive map, stored as promoted FP32 numbers."""
    out = []
    for sign in (x, -x):
        lead = math.exp(sign)
        scale = math.sqrt(DIM / 2) / (lead + (DIM - 1))
        out.extend((f32(lead * scale), f32(scale)))
    return tuple(out)


def terms():
    query = feature(8)
    return dict(
        query=query,
        retained=tuple(TOKENS * x for x in feature(-8)),
        selected=tuple(TOKENS * x for x in query),
        forget=gate(0.8, -10),
        low=gate(1e-4, -12),
        high=gate(1e-4, 8),
    )


def dot(query, state):
    """Sum the 128 binary64 products without storing 128 copies."""
    return math.fsum(
        q * s
        for q, s, n in zip(query, state, MULTIPLICITY, strict=True)
        for _ in range(n)
    )


def reference(p, values):
    """Geometric sum over p-3 retained writes, including all three final decays."""
    with localcontext() as ctx:
        ctx.prec = 80
        f = Decimal.from_float(values["forget"])
        w = Decimal.from_float(values["low"])
        weight = w * f**3 * (1 - f ** (p - 3)) / (1 - f)
        state = tuple(Decimal.from_float(x) * weight for x in values["retained"])
        mass = sum(
            n * Decimal.from_float(q) * s
            for n, q, s in zip(MULTIPLICITY, values["query"], state, strict=True)
        )
        return state[0], mass


def scan(p, values):
    """Chronological multiply then add, with no fused operations or tiled reduction."""
    if type(p) is not int or not 4 <= p <= PAGES[-1]:
        raise ValueError("expected between 4 and 32768 committed pages")
    f = values["forget"]
    log_f = math.log(f)
    small = tuple(values["low"] * z for z in values["retained"])
    strong = tuple(values["high"] * z for z in values["selected"])
    s = (0.0,) * len(MULTIPLICITY)
    prefix = 0.0
    for _ in range(p - 3):
        s = tuple(f * x + a for x, a in zip(s, small, strict=True))
        prefix += log_f
    positive = s
    # Omit the last three writes on the positive path. Both promoted pages
    # enter the full scan. The recent page contributes only its decay.
    logs = []
    for j in range(3):
        prefix += log_f
        positive = tuple(f * x for x in positive)
        s = tuple(f * x for x in s)
        if j != 2:
            logs.append(prefix)
            s = tuple(x + a for x, a in zip(s, strong, strict=True))
    return s, positive, prefix, tuple(reversed(logs))


def residuals(p, values):
    """Each selected write is subtracted once, at ages one and two respectively.

    Native refers to the ordering of log additions only. The reordered path
    first takes the difference of the same two wide log prefixes.
    """
    old, kept, end, starts = scan(p, values)
    w, f = values["high"], values["forget"]
    log_w = math.log(w)
    coefficients = {
        "native": [math.exp((log_w - s) + end) for s in starts],
        "reordered": [math.exp(log_w + (end - s)) for s in starts],
        "powers": [w * f**age for age in (1, 2)],
    }
    states = {
        name: tuple(
            total - (u * z + v * z)
            for total, z in zip(old, values["selected"], strict=True)
        )
        for name, (u, v) in coefficients.items()
    }
    return end, coefficients, dict(**states, positive=kept)


def relative(observed, expected):
    """Round the relative error after comparison with the 80-digit reference."""
    with localcontext() as ctx:
        ctx.prec = 80
        return float(abs(Decimal.from_float(observed) - expected) / expected)


def measure(p, values):
    end, coefficients, states = residuals(p, values)
    coord, mass = reference(p, values)
    methods = {}
    for key, state in states.items():
        q = dot(values["query"], state)
        methods[key] = dict(
            coordinate=state[0],
            query=q,
            coordinate_rel=relative(state[0], coord),
            query_rel=relative(q, mass),
            nonpositive_features=sum(
                n for n, x in zip(MULTIPLICITY, state, strict=True) if x <= 0
            ),
        )
    return dict(
        pages=p,
        positions=p * TOKENS,
        prefix_log=end,
        coefficients=coefficients,
        reference=dict(coordinate=str(coord), query=str(mass)),
        methods=methods,
    )


def audit():
    values = terms()
    rows = [measure(p, values) for p in PAGES]
    summary = {}
    for name in rows[0]["methods"]:
        col = [row["methods"][name] for row in rows]
        summary[name] = dict(
            max_coordinate_rel=max(m["coordinate_rel"] for m in col),
            max_query_rel=max(m["query_rel"] for m in col),
            nonpositive_feature_pages=[p for p, x in zip(PAGES, col) if x["nonpositive_features"]],
            nonpositive_query_pages=[p for p, x in zip(PAGES, col) if x["query"] <= 0],
            query_limit_misses=[
                p for p, x in zip(PAGES, col) if x["query_rel"] >= QUERY_RELATIVE_LIMIT
            ],
        )
    return dict(
        protocol="scalar-mass-prefix-logs-v1",
        synthetic=True,
        arithmetic="binary64_chronological",
        gate_rounding="binary32_per_operation",
        feature_rounding="binary32_after_scale",
        hardware_qualified=False,
        dimension=DIM,
        page_size=TOKENS,
        multiplicity=MULTIPLICITY,
        reference_precision=80,
        query_relative_limit=QUERY_RELATIVE_LIMIT,
        ages=[1, 2],
        terms=values,
        rows=rows,
        summary=summary,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.parse_args()
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
