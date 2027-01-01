"""Anonymous recomputable reductions of the two separate four-card D2 studies."""

from copy import deepcopy
import json
from math import isfinite
from statistics import median

from decoder_unit import validate as du
from vocab_unit import validate as vu

__all__ = ["aggregate", "verify", "render"]
DECODER = ("eager", "graph")
VOCAB = vu.ARMS
STAGES = ("before_graph", "capture", "verification", *DECODER)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _fields(row, names):
    _require(type(row) is dict and set(row) == set(names), "wrong anonymous fields")


def _four(items):
    _require(type(items) is list and len(items) == 4, "require four reports per study")


def _positive(x):
    return type(x) is int and 0 < x < 2**63


def _peaks(readings):
    return {k: max(r[k] for r in readings) for k in ("allocated", "reserved")}


def _ns(ms, calls=1):
    span = ms * calls * 1e6
    _require(isfinite(span) and _positive(round(span)), "invalid decoder duration")
    return round(span)


def _decoder(report):
    """Verify every private pair before discarding individual measurements."""
    du.verify(report, expected_mode=du.GPU)
    orders = {}
    pairs = report["paired"]
    for first in DECODER:
        rows = [row for row in pairs if row["order"][0] == first]
        clocks = {}
        for arm in DECODER:
            # Each decoder time was divided by four for publication per call.
            # Recover the original integer host window and round the event span.
            clocks[arm] = {
                k: [_ns(row[arm][t], du.CALLS) for row in rows]
                for k, t in zip(("wall_ns", "event_ns"), du.TIMERS, strict=True)
            }
        deltas = [x - y for x, y in zip(*(clocks[a]["wall_ns"] for a in DECODER), strict=True)]
        orders[first] = dict(
            faster=sum(d > 0 for d in deltas),
            tied=sum(d == 0 for d in deltas),
            slower=sum(d < 0 for d in deltas),
            **{a: {k: sum(seq) for k, seq in clocks[a].items()} for a in DECODER},
        )

    def peaks(readings):
        return _peaks([dict(allocated=r["peak_allocated_bytes"], reserved=r["peak_reserved_bytes"])
                       for r in readings])

    setup = report["setup"]
    memory = dict(
        before_graph=peaks([setup["eager_before_graph"]]),
        capture=peaks([setup["capture"]]),
        verification=peaks([report["verification_memory"]]),
        **{a: peaks([r[a] for r in pairs]) for a in DECODER},
    )
    return dict(orders=orders, memory=memory, capture_ns=_ns(setup["capture"]["wall_ms"]))


def _vocabulary(report):
    vu.verify(report)
    _require(report["protocol"]["device"] == "h100", "hardware measures required")
    return deepcopy(dict(orders=report["orders"], memory=report["memory"]))


def _decoder_card(card):
    _fields(card, ("orders", "memory", "capture_ns"))
    _require(_positive(card["capture_ns"]), "missing capture duration")
    _fields(card["memory"], STAGES)
    for peak in card["memory"].values():
        _fields(peak, ("allocated", "reserved"))
        _require(all(map(_positive, peak.values())) and peak["allocated"] <= peak["reserved"],
                 "bad decoder memory")
    _fields(card["orders"], DECODER)
    n = len(du.ORDERS) // 2
    for group in card["orders"].values():
        _fields(group, (*vu.COUNTS, *DECODER))
        _require(all(type(group[k]) is int and 0 <= group[k] <= n for k in vu.COUNTS)
                 and sum(group[k] for k in vu.COUNTS) == n, "unbalanced decoder order")
        for arm in DECODER:
            _fields(group[arm], ("wall_ns", "event_ns"))
            _require(all(_positive(x) and x >= n for x in group[arm].values()),
                     "invalid decoder clock")
        d = group["eager"]["wall_ns"] - group["graph"]["wall_ns"]
        _require((group["faster"] or d <= -group["slower"])
                 and (group["slower"] or d >= group["faster"]),
                 "decoder wins contradict elapsed time")


def _sum(arms, groups):
    counts = {k: sum(g[k] for g in groups) for k in vu.COUNTS}
    pairs = sum(counts.values())
    calls = pairs * (du.CALLS if arms == DECODER else 1)
    clocks = {a: {k: sum(g[a][k] for g in groups) for k in groups[0][a]} for a in arms}
    ref, alt = arms
    ratios = {k: value / clocks[alt][k] for k, value in clocks[ref].items()}
    return dict(pairs=pairs, calls_per_path=calls, **counts, **clocks, ratios=ratios)


def _faster(arms, values):
    a, b = arms
    return values[b]["wall_ns"] < values[a]["wall_ns"]


def _study(arms, cards, checks=None):
    _four(cards)
    cards = sorted(cards, key=_json)
    if arms == DECODER:
        for card in cards:
            _decoder_card(card)
        protocol = dict(version="decoder-unit-v1", mode=du.GPU, shape=du.shape(du.GPU),
                        policy=du.policy(), calls_per_window=du.CALLS, warmups=du.WARMUPS)
        checks = du.CHECKS.copy()
        memory = {k: _peaks([c["memory"][k] for c in cards]) for k in STAGES}
        memory["total_capture_ns"] = sum(c["capture_ns"] for c in cards)
    else:
        protocol = vu.protocol("h100")
        for card in cards:
            _fields(card, ("orders", "memory"))
            _fields(card["orders"], VOCAB)
            # Reuse the original verifier on each public vocabulary aggregate.
            total = vu.combine(list(card["orders"].values()))
            vu.verify(dict(protocol=protocol, checks=checks, all=total, **card))
        memory = {k: max(c["memory"][k] for c in cards)
                  for k in ("allocated", "active", "reserved", "board")}
    per_device = [_sum(arms, list(c["orders"].values())) for c in cards]
    orders = {a: _sum(arms, [c["orders"][a] for c in cards]) for a in arms}
    ratios = [r["ratios"]["wall_ns"] for r in per_device]
    faster = sum(_faster(arms, r) for r in per_device)
    return dict(
        protocol=protocol, checks=checks, cards=cards, orders=orders, all=_sum(arms, per_device),
        memory=memory, wall_ratio_range=[min(ratios), median(ratios), max(ratios)],
        faster_cards=faster,
        green=faster == 4 and all(_faster(arms, r) for r in orders.values()),
    )


def _build(decoder, vocabulary, checks):
    return dict(
        version="d2-unit-summary-v1", generated=True, training_credit=False, approved=False,
        decoder=_study(DECODER, decoder), vocabulary=_study(VOCAB, vocabulary, checks),
    )


def aggregate(decoder, vocabulary):
    """Supply authenticated even-rank decoder and odd-rank vocabulary lists, in order."""
    _four(decoder)
    _four(vocabulary)
    result = _build([_decoder(r) for r in decoder], [_vocabulary(r) for r in vocabulary],
                    deepcopy(vocabulary[0]["checks"]))
    return verify(result)


def verify(report):
    """Recompute from anonymous card totals. The caller authenticates private source receipts."""
    try:
        d, v = report["decoder"], report["vocabulary"]
        expected = _build(d["cards"], v["cards"], v["checks"])
        _require(_json(report) == _json(expected), "changed public totals or fields")
        return report
    except (KeyError, TypeError, IndexError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("invalid card evidence") from exc


def render(report):
    from .table import markdown

    return markdown(verify(report))
