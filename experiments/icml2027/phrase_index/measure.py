"""Post-decision scoring and matched family contrasts for a fixed synthetic panel."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from layout_transfer import panel as base
from .reader import ARMS, CONTEXTS, METERS, need

PARENT = "7263d41e5560646c9328309cd9ad1ad010bbfecb276871641fb1c6f63bd1b231"
ORIGINAL = Path(__file__).resolve().parents[3] / "results/icml2027/screens/layout-panel.json"
SEED = 20261230
DRAWS = 10000
N = 45


def pinned():
    raw = ORIGINAL.read_bytes()
    need(sha256(raw).hexdigest() == PARENT, "changed short baseline")
    return json.loads(raw)


def measure(label, pred):
    r, ids, accepted = pred.route, pred.ids, pred.accept
    width = 4 - ids.count(-1)
    need(not accepted or width == 4, "ineligible acceptance")
    used = r.protected[: 1 + pred.use]
    selected = r.protected if accepted else r.lexical
    out = dict(
        abstain=width == 0,
        partial=0 < width < 4,
        full=width == 4,
        used_two=pred.use,
        accepted=accepted,
        bank_changed=selected != r.lexical,
    )
    if not label.required:
        need(label.condition in base.MISSING and ids != label.answer, "hidden answer leak")
        out.update(
            foil_address=ids == label.removed_foil,
            unsupported_full=width == 4,
            unsupported_accepted=accepted,
        )
    else:
        required = set(label.required)
        reply = label.required[-1]
        complete = required.issubset(r.protected)
        support = required.issubset(used)
        exact = ids == label.answer
        out.update(
            lexical=required.issubset(r.lexical),
            lexical_reply=reply in r.lexical,
            nominated=required.issubset(r.candidates),
            protected=complete,
            joint=required.issubset(selected),
            reply_first=reply == r.protected[0],
            reply_second=reply == r.protected[1],
            route_complete=complete,
            support_complete=support,
            address_exact=exact,
            accepted_exact=accepted and exact,
            accepted_wrong=accepted and not exact,
            missed_route=not complete,
            discarded_support=complete and not support,
            wrong_address=support and not exact,
            correct_with_support=support and exact,
            correct_without_support=not support and exact,
        )
        if label.old:
            out.update(stale_address=ids == label.old, stale_accepted=accepted and ids == label.old)
    return {k: int(v) for k, v in out.items()}


def paired(x, y):
    """Report y minus x, including discordances and the common denominator."""
    x, y = np.asarray(x), np.asarray(y)
    need(
        x.shape == y.shape
        and x.ndim == 2
        and x.size > 0
        and np.isin(x, (0, 1)).all()
        and np.isin(y, (0, 1)).all(),
        "invalid panel",
    )
    wins = int((y > x).sum())
    losses = int((y < x).sum())
    return dict(n=x.size, gains=wins, losses=losses, delta=(wins - losses) / x.size)


def primary(a, b):
    """Two computations, including an integer family-count bootstrap."""
    a, b = np.asarray(a), np.asarray(b)
    need(a.shape == b.shape == (16, N), "missing family")
    out = paired(a, b)
    d = b.astype(np.int64) - a.astype(np.int64)
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(16, size=(DRAWS, 16))
    values = d.mean(1)[ids].mean(1)
    ci = np.quantile(values, [0.025, 0.975], method="linear")
    # Independent scalar family sums, re-draw and accumulate multiplicities.
    totals = [
        sum(int(q) - int(p) for p, q in zip(s, t, strict=True)) for s, t in zip(a, b, strict=True)
    ]
    gen = np.random.Generator(np.random.PCG64(SEED))
    boot = []
    for _ in range(DRAWS):
        count = Counter(gen.integers(0, len(totals), size=len(totals)).tolist())
        boot.append(sum(n * totals[i] for i, n in count.items()) / d.size)
    need(
        np.allclose(boot, values, atol=5e-16, rtol=0)
        and sum(totals) / d.size == out["delta"]
        and abs(float(np.mean(d)) - out["delta"]) <= 5e-16,
        "family disagreement",
    )
    boot.sort()
    for p, q in zip((0.025, 0.975), ci, strict=True):
        k = p * (DRAWS - 1)
        i = int(k)
        need(abs(boot[i] + (k - i) * (boot[i + 1] - boot[i]) - q) <= 5e-16, "quantile disagreement")
    return dict(**out, ci95=ci.tolist(), families=len(totals), seed=SEED, draws=DRAWS)


def work():
    return {k: {a: Counter() for a in ARMS} for k in CONTEXTS}


def new_table():
    return {c: {k: {a: {} for a in ARMS} for k in CONTEXTS} for c in base.CONDITIONS}


def record(table, costs, label, context, predictions):
    need(context in CONTEXTS and tuple(predictions) == ARMS, "missing method")
    slot = label.offset * 9 + label.shift
    for arm, p in predictions.items():
        metrics = table[label.condition][context][arm]
        for k, v in measure(label, p).items():
            vector = metrics.setdefault(k, [-1] * N)
            need(0 <= slot < N and vector[slot] < 0, "repeated observation")
            vector[slot] = v
        costs[context][arm].update(p.route.work)
        costs[context][arm].update(cases=1, candidates=len(p.route.candidates))


def verify_parent(cells, reference):
    baseline = reference["methods"]["protected_selected"]["conditions"]
    for condition, registered in baseline.items():
        current = cells[condition]["short"]["P0R0"]
        need(registered["cases"] == 16 * N, "changed parent size")
        for metric, count in registered["counts"].items():
            observed = current[metric].sum(0).reshape(5, 9)
            need(
                observed.sum() == count and observed.tolist() == registered["by_layout"][metric],
                "short baseline did not reproduce",
            )


def summarize(packets):
    need(len(packets) == 16, "incomplete panel")
    costs = work()
    cells = new_table()
    for family in packets:
        for ctx, work_items in costs.items():
            for arm, meter in work_items.items():
                row = family["work"][ctx][arm]
                need(
                    set(row) == set(METERS) | {"cases", "candidates"}
                    and row["cases"] == 315
                    and all(type(v) is int and v >= 0 for v in row.values()),
                    "partial work",
                )
                meter.update(row)
    totals = new_table()
    for condition, contexts in cells.items():
        for ctx, arms in contexts.items():
            for arm, metrics in arms.items():
                rows = [f["metrics"][condition][ctx][arm] for f in packets]
                need(all(set(row) == set(rows[0]) for row in rows), "schema drift")
                counts = totals[condition][ctx][arm]
                counts["n"] = 16 * N
                for name in rows[0]:
                    data = np.array([row[name] for row in rows])
                    need(
                        data.shape == (16, N)
                        and data.dtype.kind == "i"
                        and np.isin(data, (0, 1)).all(),
                        "missing observations",
                    )
                    metrics[name] = data
                    counts[name] = int(data.sum())
                n = counts["accepted"]
                counts["exact_given_accept"] = (
                    counts["accepted_exact"] / n if n and "accepted_exact" in counts else None
                )
    verify_parent(cells, pinned())
    effects = {}
    for cond in ("direct", "indirect"):
        raw = cells[cond]
        effects[cond] = {}
        for metric in (
            "lexical",
            "protected",
            "joint",
            "support_complete",
            "address_exact",
            "accepted_exact",
        ):
            x = {k: {a: v[metric] for a, v in r.items()} for k, r in raw.items()}
            cx = x["crowded"]
            l, a, b, h = [cx[k] for k in ARMS]
            effects[cond][metric] = dict(
                crowded=dict(
                    posting=paired(l, b),
                    ranking=paired(l, a),
                    both=paired(l, h),
                    interaction=float((h - b - a + l).mean()),
                ),
                neutral_minus_short={k: paired(x["short"][k], x["neutral"][k]) for k in ARMS},
                crowded_minus_neutral={k: paired(x["neutral"][k], cx[k]) for k in ARMS},
            )
    d = cells["direct"]
    result = primary(d["crowded"]["P0R0"]["lexical"], d["crowded"]["P1R1"]["lexical"])
    control = paired(d["neutral"]["P0R0"]["lexical"], d["neutral"]["P1R1"]["lexical"])
    need(
        all(result[k] == v for k, v in effects["direct"]["lexical"]["crowded"]["both"].items()),
        "primary and secondary disagreement",
    )
    return dict(
        primary=result,
        neutral=control,
        consider_natural_followup=bool(result["ci95"][0] > 0 and control["losses"] == 0),
        effects=effects,
        counts=totals,
        work=costs,
    )
