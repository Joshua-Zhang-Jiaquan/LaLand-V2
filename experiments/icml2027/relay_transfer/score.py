"""Aggregate a frozen, private synthetic replay. No reader runs in this module."""

import math
from typing import NamedTuple

import numpy as np

from . import panel

MODES = ("actual", "intermediate", "reversed")
CONTRASTS = (("intermediate", "actual"), ("reversed", "actual"), ("intermediate", "reversed"))
ROLES = ("payload", "other", "foil", "conflict", "tail")
DRAWS = 10000
COUNT = (4 + len(panel.NEGATIVES)) * panel.FAMILIES + len(panel.CROWD) * len(panel.CROWD_FAMILIES)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


class _Prediction(NamedTuple):
    ids: tuple
    confidence: float


class _Trial(NamedTuple):
    address: tuple
    eligible: bool
    predictions: dict


class _Row(NamedTuple):
    trial: _Trial
    label: panel.Label


def _numbers(values, length, limit):
    _check(
        type(values) is list
        and len(values) == length
        and all(type(v) is int and 0 <= v < limit for v in values),
        "invalid ID array",
    )
    return tuple(values)


def _freeze(record):
    _check(
        type(record) is dict and set(record) == {"address", "eligible", "predictions"},
        "wrong record",
    )
    address = _numbers(record["address"], 2, panel.WIDTH // panel.PAGE - 1)
    gate = record["eligible"]
    _check(address[0] != address[1] and type(gate) is bool, "invalid historical pair or mask")
    raw = record["predictions"]
    _check(type(raw) is dict and set(raw) == set(MODES), "wrong methods")
    outputs = {}
    for mode in MODES:
        item = raw[mode]
        _check(type(item) is dict and set(item) == {"ids", "confidence"}, "wrong method schema")
        p = item["confidence"]
        # A normalized maximum cannot be below uniform, modulo rounding.
        _check(
            type(p) is float and math.isfinite(p) and 1 - 1e-5 <= p * panel.VOCAB and p <= 1,
            "invalid maximum first-token probability",
        )
        outputs[mode] = _Prediction(_numbers(item["ids"], 4, panel.VOCAB), p)
    _check(gate or len(set(outputs.values())) == 1, "intervention changed a vetoed prediction")
    return _Trial(address, gate, outputs)


def _cue(prefix, address):
    """Independently enumerate the gate using only the chosen pages and visible query."""
    doc = prefix.reshape(-1, panel.PAGE)
    recent, a, b = (tuple(doc[i]) for i in (-1, *address))
    if any(recent[-4:] == b[i : i + 4] for i in range(13)):
        return ()
    for n in range(12, 3, -1):
        ends = [j + n for j in range(13 - n) if a[j : j + n] == recent[-n:]]
        if ends:
            break
    if len(ends) != 1:
        return ()
    seen = set(zip(recent, recent[1:]))
    for n in range(panel.PAGE - ends[0], 3, -1):
        run = a[ends[0] : ends[0] + n]
        hits = sum(b[i : i + n] == run for i in range(panel.PAGE - n))
        if hits:
            return run if hits == 1 and not seen.intersection(zip(run, run[1:])) else ()
    return ()


def _rows(records):
    _check(type(records) is list and len(records) == COUNT, "expected the full frozen replay")
    # Copy every result into scalar/tuple values before generating any score data.
    fixed = tuple(map(_freeze, records))
    panel.registered()
    groups = {c: [] for c in panel.CONDITIONS}
    for trial, (prefix, label) in zip(fixed, panel.cases(), strict=True):
        cue = _cue(prefix, trial.address)
        _check(trial.eligible == bool(cue), "eligibility disagrees with the ordered prefix")
        if cue == cue[::-1]:
            p = trial.predictions
            _check(p["intermediate"] == p["reversed"], "identical cues produced different outputs")
        groups[label.condition].append(_Row(trial, label))
    return groups


def _weights(crowd=False):
    """One shared draw matrix for all outcomes and arms of the same experiment."""
    rng = np.random.default_rng(panel.SEED)
    n = len(panel.CROWD_FAMILIES) if crowd else panel.FAMILIES
    strata = 1 if crowd else len(panel.STRATA)
    width = n // strata
    replicate = rng.integers(width, size=(DRAWS, strata, width))
    # Family f belongs to stratum f % strata.
    sampled = (replicate * strata + np.arange(strata)[None, :, None]).reshape(DRAWS, n)
    weights = np.zeros((DRAWS, n))
    np.add.at(weights, (np.arange(DRAWS)[:, None], sampled), 1.0 / n)
    return weights


def _ci(values, weights):
    per_family = values.reshape(weights.shape[1], -1).mean(axis=1)
    boot = np.einsum("ij,j->i", weights, per_family)
    return np.quantile(boot, [0.025, 0.975]).tolist()


def _change(new, old, weights):
    delta = new.astype(float) - old
    return dict(
        delta=float(delta.mean()),
        ci95=_ci(delta, weights),
        increased=int((delta > 0).sum()),
        decreased=int((delta < 0).sum()),
    )


def _conditional(success, available):
    n = int(available.sum())
    count = int((success & available).sum())
    return dict(count=count, total=n, rate=count / n if n else None)


def _signals(rows):
    positive = bool(rows[0].label.answer)
    route = dict(
        eligible=np.array([r.trial.eligible for r in rows]),
        tail_available=np.array([bool(r.label.tail) for r in rows]),
    )
    for name in ("anchor", "reply", "other_reply", "foil_page", "conflict_page"):
        route[name + "_selected"] = np.array(
            [getattr(r.label, name) in r.trial.address for r in rows]
        )
    if positive:
        route["complete"] = np.array([set(r.trial.address) == set(r.label.required) for r in rows])
        route["ordered"] = np.array([r.trial.address == r.label.required for r in rows])
        route["eligible_complete"] = route["eligible"] & route["complete"]
        route["eligible_incomplete"] = route["eligible"] & ~route["complete"]
    methods = {}
    for mode in MODES:
        predicted = [r.trial.predictions[mode] for r in rows]
        confidence = np.array([p.confidence for p in predicted])
        cols = dict(confidence=confidence, high_confidence=confidence >= 0.9)
        for name in ROLES:
            cols[name] = np.array(
                [p.ids == getattr(r.label, name) for p, r in zip(predicted, rows, strict=True)]
            )
        if positive:
            cols["exact"] = cols["payload"]
            cols["first"] = np.array(
                [p.ids[0] == r.label.answer[0] for p, r in zip(predicted, rows, strict=True)]
            )
        methods[mode] = cols
    return route, methods


def _primary(rows, weights):
    expected = [(f, x, q) for f in range(panel.FAMILIES) for x in (0, 1) for q in (0, 1)]
    _check(
        [(r.label.family, r.label.x, r.label.q) for r in rows] == expected, "wrong crossover order"
    )
    route, methods = _signals(rows)

    def both(values):
        return values.reshape(panel.FAMILIES, 2, 2).all(axis=1)

    available = both(route["complete"])
    active = both(route["eligible"])
    success = {m: both(v["exact"]) for m, v in methods.items()}
    result = {}
    for mode, hits in success.items():
        # Ordered (family, swap, key). Compare the two worlds of each key.
        predictions = [r.trial.predictions[mode].ids for r in rows]
        identical = sum(predictions[i] == predictions[i + 2] for i in range(len(rows)) if i % 4 < 2)
        result[mode] = dict(
            exact_both=int(hits.sum()),
            rate=float(hits.mean()),
            ci95=_ci(hits, weights),
            unchanged=identical,
            all_four_families=int(hits.all(-1).sum()),
            given_complete=_conditional(hits, available),
            given_eligible=_conditional(hits, active),
        )
    effects = {}
    for new, old in CONTRASTS:
        change = _change(success[new], success[old], weights)
        diff = success[new].sum(1) - success[old].sum(1)
        effects[f"{new}_minus_{old}"] = dict(
            delta=change["delta"],
            ci95=change["ci95"],
            wins=change["increased"],
            losses=change["decreased"],
            families_improved=int((diff > 0).sum()),
            families_worse=int((diff < 0).sum()),
        )
    return dict(
        families=panel.FAMILIES,
        queries=len(rows),
        key_pairs=len(rows) // 2,
        methods=result,
        effects=effects,
    )


def _contrasts(left, right, weights):
    return {k: _change(v, right[k], weights) for k, v in left.items() if k in right}


def _summary(rows, weights=None):
    route, methods = _signals(rows)
    out = dict(
        queries=len(rows),
        families=len({r.label.family for r in rows}),
        **{k: int(v.sum()) for k, v in route.items()},
        activation_rate=float(route["eligible"].mean()),
        methods={},
    )
    for mode, v in methods.items():
        entry = {}
        if "exact" in v:
            entry.update(
                exact=int(v["exact"].sum()),
                exact_rate=float(v["exact"].mean()),
                first=int(v["first"].sum()),
                first_rate=float(v["first"].mean()),
                given_complete=_conditional(v["exact"], route["complete"]),
                given_eligible=_conditional(v["exact"], route["eligible"]),
                given_ordered=_conditional(v["exact"], route["ordered"]),
                given_eligible_complete=_conditional(v["exact"], route["eligible_complete"]),
            )
        if weights is not None:
            counts = {k: int(v[k].sum()) for k in ROLES}
            entry.update(
                commitments=dict(**counts, unmatched=len(rows) - sum(counts.values())),
                tail_given_available=_conditional(v["tail"], route["tail_available"]),
                confidence=float(v["confidence"].mean()),
                max_confidence=float(v["confidence"].max()),
                high_confidence=int(v["high_confidence"].sum()),
                high_rate=float(v["high_confidence"].mean()),
                changed=sum(
                    r.trial.predictions[mode].ids != r.trial.predictions["actual"].ids for r in rows
                ),
            )
        out["methods"][mode] = entry
    if weights is not None:
        out["effects"] = {
            f"{a}_minus_{b}": _contrasts(methods[a], methods[b], weights) for a, b in CONTRASTS
        }
    return out


def _paired(new, old, weights):
    _check(
        [(r.label.family, r.label.q, r.label.x) for r in new]
        == [(r.label.family, r.label.q, r.label.x) for r in old],
        "unmatched family controls",
    )
    left, a = _signals(new)
    right, b = _signals(old)
    return dict(
        families=len(new),
        route=_contrasts(left, right, weights),
        methods={m: _contrasts(a[m], b[m], weights) for m in MODES},
    )


def _topology(main):
    def split(predicate):
        return _summary([r for r in main if predicate(r.label)])

    return dict(
        strata={str(i): split(lambda label: label.stratum == i) for i in range(len(panel.STRATA))},
        near=split(lambda label: abs(label.anchor - label.reply) < 128),
        distant=split(lambda label: abs(label.anchor - label.reply) >= 128),
        anchor_earlier=split(lambda label: label.anchor < label.reply),
        anchor_later=split(lambda label: label.anchor > label.reply),
        full_tail=split(lambda label: bool(label.tail)),
        short_tail=split(lambda label: not label.tail),
    )


def aggregate(records):
    """Return only aggregate counts, rates and paired family-level intervals.

    Caller must bind the ordered records to the model, reader and panel digest.
    The result schema alone cannot certify inference provenance or trial order.
    """
    groups = _rows(records)
    full, small = _weights(), _weights(crowd=True)
    main = groups["main"]
    reference = [r for r in main if r.label.q == r.label.x == 0]
    restricted = [r for r in reference if r.label.family in panel.CROWD_FAMILIES]

    def weights(name):
        return small if name in panel.CROWD else full

    return dict(
        split="synthetic-development",
        version=panel.VERSION,
        panel_sha256=panel.PIN,
        cases=COUNT,
        bootstrap=dict(
            seed=panel.SEED,
            draws=DRAWS,
            unit="family",
            strata=len(panel.STRATA),
            crowd_strata=1,
            pointwise=True,
        ),
        primary=_primary(main, full),
        conditions={c: _summary(rows, weights(c)) for c, rows in groups.items()},
        controls={
            f"{c}_minus_main": _paired(
                groups[c], restricted if c in panel.CROWD else reference, weights(c)
            )
            for c in panel.CONDITIONS
            if c != "main"
        },
        crowd=_paired(groups["crowd_late"], groups["crowd_early"], small),
        topology=_topology(main),
    )
