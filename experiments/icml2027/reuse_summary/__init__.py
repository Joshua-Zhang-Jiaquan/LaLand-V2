"""Anonymous, independently recomputable, generated teacher and decoder comparisons."""

import json
from math import fsum, isfinite

from encoder_unit import validate as enc
from refresh_unit import validate as dec

__all__ = ["aggregate", "verify", "render"]

DESIGN = "f5b5151953656bd5df2766f9ba52743adcedf81e5173f880aceabc3101cb9135"
ENCODER = "31efd36c04198fea8eaa1c25963e4fee87ec19afe03a0eff44f68b2ced0fecfa"
ODD = (1, 3, 5, 7)
PEAKS = ("peak_allocated_bytes", "peak_reserved_bytes")
TEACHER = (("native", "cast"), ("native", "captured"), ("cast", "captured"))
CONTROL = (("cast", "staged"), ("staged", "captured"))


def _check(ok, why="invalid component evidence"):
    if not ok:
        raise ValueError(why)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _fields(obj, names):
    _check(type(obj) is dict and obj.keys() == set(names), "wrong public fields")


def _four(seq):
    _check(type(seq) is list and len(seq) == 4, "four ordered elements required")


def _reading(s):
    # All worker wall times originate from integer perf_counter_ns differences.
    out = {k: s[k] for k in PEAKS}
    if "wall_ms" in s:
        ns = round(s["wall_ms"] * 1_000_000)
        _check(ns / 1_000_000 == s["wall_ms"], "unrecoverable wall nanoseconds")
        out["wall_ns"] = ns
    if "event_ms" in s:
        out["event_ms"] = s["event_ms"]
    return out


def _card(report, teacher):
    """Preserve order and both clocks while projecting out rank and content commitments."""
    setup = {k: _reading(s) for k, s in report["setup"].items()}
    if teacher:
        checks = {k: setup.pop(k) for k in ("initial", "final")}
        pairs = report["windows"]
    else:
        checks = {"verification": _reading(report["verification_memory"])}
        pairs = report["paired"]
    windows = []
    for p in pairs:
        rows = p["rows"].copy() if teacher else [p["row"]]
        times = p["paths"] if teacher else p
        windows.append(dict(order=p["order"].copy(), rows=rows,
                            paths={k: _reading(times[k]) for k in p["order"]}))
    return dict(setup=setup, verification=checks, windows=windows)


def _check_cards(cards, teacher, capacity):
    """Check the entire anonymous rotation and the measured phases separately."""
    _four(cards)
    if teacher:
        paths, ranks, spec = enc.PATHS, enc.RANKS, enc.shape(enc.GPU)
        setup = ("fixture", "staged", "captured", "close")
        checks = ("initial", "final")
        minimum = 4 * spec["parameters"] + 2 * spec["row_bytes"]
        live = minimum + 4 * spec["target_bytes"]
        orders = enc.orders
        limit = 1200
    else:
        paths, ranks, spec = dec.ARMS, ODD, dec.shape(dec.GPU)
        setup = ("common", "graph", "refresh")
        checks = ("verification",)
        minimum = 4 * spec["parameters"] + 2 * spec["segments"] * spec["input_bytes"]
        live = minimum + spec["payload_bytes"]
        orders = dec.orders
        limit = dec.LIMIT_SECONDS

    def check_row(obs, floor, wall=True, event=False):
        _fields(obs, (*PEAKS, *(("wall_ns",) if wall else ()), *(("event_ms",) if event else ())))
        a, r = (obs[k] for k in PEAKS)
        _check(type(a) is type(r) is int and floor <= a <= r and 1000 * r <= 947 * capacity,
               "allocator evidence violates measured workload or cap")
        if event:
            t = obs["event_ms"]
            _check(type(t) is float and 0 < t < limit * 1000, "invalid event span")
        if wall:
            ns = obs["wall_ns"]
            _check(type(ns) is int and ns > 0, "missing wall duration")
            return ns
        return 0

    actual = []
    for card in cards:
        _fields(card, ("setup", "verification", "windows"))
        _fields(card["setup"], setup)
        _fields(card["verification"], checks)
        elapsed = sum(check_row(obs, live if k == "refresh" else minimum)
                      for k, obs in card["setup"].items())
        elapsed += sum(check_row(v, live, wall=teacher) for v in card["verification"].values())
        windows = card["windows"]
        _four(windows)
        for i, w in enumerate(windows):
            _fields(w, ("order", "rows", "paths"))
            _fields(w["paths"], paths)
            enc.same(w["rows"], [i % 2, 1 - i % 2] if teacher else [i % 2])
            _check(type(w["order"]) is list and all(type(x) is str for x in w["order"]))
            elapsed += sum(check_row(x, live, event=True) for x in w["paths"].values())
        _check(elapsed < limit * 10**9, "reported sections exceed duration limit")
        actual.append([w["order"] for w in windows])
    _check(sorted(actual) == sorted([[list(x) for x in orders(r)] for r in ranks]),
           "missing or unbalanced run order")


def _total(windows, a, b):
    def totals(path):
        return dict(wall_ns=sum(w["paths"][path]["wall_ns"] for w in windows),
                    event_ms=fsum(w["paths"][path]["event_ms"] for w in windows))

    ref, alt = totals(a), totals(b)
    delta = [w["paths"][a]["wall_ns"] - w["paths"][b]["wall_ns"] for w in windows]
    ratios = dict(wall=ref["wall_ns"] / alt["wall_ns"], event=ref["event_ms"] / alt["event_ms"])
    _check(all(isfinite(x) and x > 0 for x in ratios.values()))
    return dict(windows=len(windows), calls_per_path=sum(len(w["rows"]) for w in windows),
                reference=ref, candidate=alt, ratios=ratios, wins=sum(d > 0 for d in delta),
                ties=delta.count(0), losses=sum(d < 0 for d in delta))


def _faster(group):
    return group["candidate"]["wall_ns"] < group["reference"]["wall_ns"]


def _comparison(cards, a, b, *, diagnostic=False):
    windows = [w for card in cards for w in card["windows"]]
    per_card = [_total(card["windows"], a, b) for card in cards]
    orders = {}
    for first, second, label in ((a, b, "reference_first"), (b, a, "candidate_first")):
        group = [w for w in windows if w["order"].index(first) < w["order"].index(second)]
        _check(len(group) == 8)
        orders[label] = _total(group, a, b)
    wins = sum(_faster(x) for x in per_card)
    result = dict(reference=a, candidate=b, cards=per_card, orders=orders,
                  all=_total(windows, a, b), faster_cards=wins)
    if not diagnostic:
        result["passed"] = wins == 4 and all(_faster(x) for x in orders.values())
    return result


def _peaks(rows):
    return {k: max(obs[k] for obs in rows) for k in PEAKS}


def _branch(cards, teacher, capacity):
    _check_cards(cards, teacher, capacity)
    cards = sorted(cards, key=canonical)
    outside = {}
    for phase in ("setup", "verification"):
        outside[phase] = {}
        for name in cards[0][phase]:
            values = [c[phase][name] for c in cards]
            total = sum(v["wall_ns"] for v in values) if "wall_ns" in values[0] else None
            outside[phase][name] = dict(**_peaks(values), wall_ns=total)
    paths = enc.PATHS if teacher else dec.ARMS
    memory = {k: _peaks([w["paths"][k] for card in cards for w in card["windows"]])
              for k in paths}
    if teacher:
        protocol = dict(design=ENCODER, version=enc.VERSION, shape=enc.shape(enc.GPU),
                        counts=enc.counters(enc.GPU), rows_per_window=2, cross_card_exact=True)
    else:
        protocol = dict(design=dec.DESIGN, version=dec.VERSION, shape=dec.shape(dec.GPU),
                        checks=dec.checks(dec.GPU), rows_per_window=1)
    comparisons = {
        b + "_vs_" + a: _comparison(cards, a, b)
        for a, b in (TEACHER if teacher else (dec.ARMS,))
    }
    diagnostics = {
        b + "_vs_" + a: _comparison(cards, a, b, diagnostic=True)
        for a, b in (CONTROL if teacher else ())
    }
    return dict(protocol=protocol, cards=cards, outside=outside, timed_peaks=memory,
                comparisons=comparisons, diagnostics=diagnostics)


def _build(even, odd, capacity):
    _check(type(capacity) is int and 75 << 30 <= capacity <= 81 << 30)
    teacher, decoder = _branch(even, True, capacity), _branch(odd, False, capacity)
    tests = teacher["comparisons"]
    cast = tests["cast_vs_native"]["passed"]
    capture = tests["captured_vs_native"]["passed"] and (
        not cast or tests["captured_vs_cast"]["passed"]
    )
    refresh = decoder["comparisons"]["refresh_vs_graph"]["passed"]
    decision = dict(teacher="captured" if capture else "cast" if cast else "native",
                    decoder="refresh" if refresh else "graph",
                    integration_candidate=capture or cast or refresh)
    return dict(
        version="reuse-summary-v1", design=DESIGN, synthetic=True, approved=False,
        seed=42, credit_hours=0, capacity_bytes=capacity, policy=enc.policy(),
        unmeasured=["eager_decoder", "integrated_update"], decision=decision,
        teacher=teacher, decoder=decoder,
    )


def aggregate(even, odd):
    """Reduce two authenticated, rank-ordered GPU lists after rechecking both studies."""
    try:
        _four(even)
        _four(odd)
        enc.validate_group(even)
        for rank, record in zip(ODD, odd):
            dec.validate(record, rank)
            _check(record["mode"] == dec.GPU, "hardware evidence required")
        return verify(_build([_card(r, True) for r in even], [_card(r, False) for r in odd],
                             even[0]["capacity"]))
    except (KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError("invalid component receipts") from exc


def verify(public):
    """Replay every decision from anonymous public windows. Private checks stay external."""
    try:
        expected = _build(public["teacher"]["cards"], public["decoder"]["cards"],
                          public["capacity_bytes"])
        _check(canonical(public) == canonical(expected), "changed component results")
        return public
    except (KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError("invalid public component evidence") from exc


def render(public):
    from .table import markdown

    return markdown(verify(public))
