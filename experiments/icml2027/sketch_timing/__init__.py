"""Registered 16-document timing summary, independent of the timed numerical process."""

import math
from copy import deepcopy

from .layout import _CLOCKS, _DOMAINS, _MODES, _PHASES
from .report import render

__all__ = ["order", "record", "summarize", "render"]
_BYTES = dict(index_bytes=7_424_072, index_array_bytes=7_424_048,
              fixed_bytes=2_314_544, resolver_bytes=992_280)
_TIMES = ("calls", "clocks", "zero_ticks", "totals")
_FIELDS = ("audit", "unit", *_BYTES, "dictionary_bytes", *_TIMES)
_ATOL = 1e-12


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(d, fields):
    _check(type(d) is dict and d.keys() == set(fields), "missing or unexpected public fields")


def _uint(n):
    return type(n) is int and n >= 0


def order(i):
    """Registered policy order for zero-based interleaved document i."""
    _check(_uint(i) and i < 16, "expected a document index in [0, 16)")
    block, domain = divmod(i, 4)
    k = (block + domain) % 4
    return _MODES[k:] + _MODES[:k]


def _expected_calls(mode):
    calls = dict.fromkeys(_PHASES, 256)
    calls.update(init=1, trace_setup=1, prompt_projection=63, prefill=63, release=1)
    if mode != "R":
        calls["feedback"] = 0
    if mode in ("L", "S"):
        calls.update(second_retrieval=0, second_features=0, second_prediction=0)
    return calls


def _validate(r, mode):
    _check(type(r) is dict and mode in _MODES, "invalid timing record")
    _keys(r, (*_FIELDS, "generated") if "generated" in r else _FIELDS)
    _check(r["unit"] == "ns" and type(r.get("generated", False)) is bool, "invalid units or origin")
    audit = r["audit"]
    _keys(audit, ("mode", "targets", "passes", "max_abs_law", "max_abs_nll"))
    passes = 2 if mode in ("F", "R") else 1
    _check(audit["mode"] == mode and _uint(audit["targets"]) and audit["targets"] == 256
           and _uint(audit["passes"]) and audit["passes"] == passes, "wrong policy, order or audit")
    for key in ("max_abs_law", "max_abs_nll"):
        error = audit[key]
        _check(type(error) in (float, int) and 0 <= error <= _ATOL and math.isfinite(error),
               "failed numerical verification")

    for key, n in _BYTES.items():
        _check(_uint(r[key]) and r[key] == n, "invalid byte inventory")
    size = r["dictionary_bytes"]
    _check(_uint(size) and size % 1024 == 0 and 1 <= size // 1024 <= 16383,
           "invalid dictionary bytes")
    counts = r["calls"]
    _keys(counts, _PHASES)
    _check(counts == _expected_calls(mode) and all(map(_uint, counts.values())), "wrong phase counts")
    for field in ("clocks", "zero_ticks", "totals"):
        _keys(r[field], _CLOCKS)
    for clock in _CLOCKS:
        elapsed, zero = r["clocks"][clock], r["zero_ticks"][clock]
        _keys(elapsed, _PHASES)
        _keys(zero, _PHASES)
        for k, n in counts.items():
            z, t = zero[k], elapsed[k]
            _check(_uint(z) and _uint(t) and z <= n and (t == 0) == (z == n) and t >= n - z,
                   "invalid phase time or zero-tick count")
        total = r["totals"][clock]
        _check(_uint(total) and total > 0 and total == sum(elapsed.values()), "inconsistent clock total")


def record(run, checked, *, generated=None):
    """Extract the public fields after an independent, successful verify call."""
    r = dict(unit="ns", audit=checked)
    if generated is not None:
        r["generated"] = generated
    for k in (*_BYTES, "dictionary_bytes", *_TIMES):
        r[k] = getattr(run, k)
    _validate(r, run.mode)
    return deepcopy(r)


def _admit(records):
    _check(isinstance(records, (tuple, list)) and len(records) in (16, 64),
           "expected 16 groups or 64 ordered records")
    groups = records if len(records) == 16 else [records[i:i + 4] for i in range(0, 64, 4)]
    buckets = {m: [] for m in _MODES}
    origins = set()
    for i, group in enumerate(groups):
        _check(isinstance(group, (tuple, list)) and len(group) == 4, "incomplete document")
        for mode, r in zip(order(i), group):
            _validate(r, mode)
            origins.add(r.get("generated"))
            buckets[mode].append(r)
        _check(len({r["dictionary_bytes"] for r in group}) == 1, "different dictionaries in a document")
    _check(len(origins) == 1, "inconsistent generated flags")
    return buckets, origins.pop()


def _retained(mode):
    # Run holds NLL, five Boolean flags and code(s). Run.pred aliases final.pred.
    two = mode in ("F", "R")
    per_target = 8 + 5 + 8 + (8 if two else 0)
    widths = ([79] if two else []) + [dict(L=47, S=79, F=111, R=111)[mode]]
    for cap in widths:
        # Each _Log records two FP64 matrices, six int32 and four FP64 vectors.
        per_target += 2 * cap * 8 + 6 * 4 + 4 * 8
    return dict(array_bytes=256 * per_target, digest_ascii_bytes=64 * len(widths))


def _policy(rows):
    def combine(field, clock):
        return {k: sum(r[field][clock][k] for r in rows) for k in _PHASES}

    clocks = {c: combine("clocks", c) for c in _CLOCKS}
    totals = {c: sum(t.values()) for c, t in clocks.items()}
    return dict(requests=len(rows), totals=totals,
                mean_ms={c: ns / (len(rows) * 1e6) for c, ns in totals.items()},
                calls={k: sum(r["calls"][k] for r in rows) for k in _PHASES}, clocks=clocks,
                zero_ticks={c: combine("zero_ticks", c) for c in _CLOCKS},
                audit=dict(requests=len(rows), targets=sum(r["audit"]["targets"] for r in rows),
                           passes=sum(r["audit"]["passes"] for r in rows),
                           max_abs_law=max(r["audit"]["max_abs_law"] for r in rows),
                           max_abs_nll=max(r["audit"]["max_abs_nll"] for r in rows)))


def _contrast(a, b):
    delta = [x - y for x, y in zip(a, b, strict=True)]
    n = len(delta)
    mean = sum(delta) / (1e6 * n)
    return dict(requests=n, ratio=sum(a) / sum(b), delta_ms=mean, abs_delta_ms=abs(mean),
                mean_absolute_ms=sum(map(abs, delta)) / (1e6 * n),
                wins=sum(x < 0 for x in delta), ties=delta.count(0), losses=sum(x > 0 for x in delta))


def _disagree(differences):
    return len({(v > 0) - (v < 0) for v in differences}) > 1


def _compare(buckets, left, right):
    clocks = {}
    for c in _CLOCKS:
        a = [r["totals"][c] for r in buckets[left]]
        b = [r["totals"][c] for r in buckets[right]]
        clocks[c] = _contrast(a, b)
        clocks[c]["domains"] = {d: _contrast(a[i::4], b[i::4]) for i, d in enumerate(_DOMAINS)}
    documents = sum(_disagree(a["totals"][c] - b["totals"][c] for c in _CLOCKS)
                    for a, b in zip(buckets[left], buckets[right]))
    domains = sum(_disagree(x["domains"][d]["delta_ms"] for x in clocks.values()) for d in _DOMAINS)
    return dict(left=left, right=right, clocks=clocks, discordant_documents=documents,
                discordant_domains=domains, discordant_overall=_disagree(x["delta_ms"] for x in clocks.values()))


def _clock_pair(rows, left, right):
    pairs = [(r["totals"][left], r["totals"][right]) for r in rows]
    ratios = [x / y for x, y in pairs]
    return dict(left=left, right=right, ratio=sum(x for x, y in pairs) / sum(y for x, y in pairs),
                min_ratio=min(ratios), max_ratio=max(ratios),
                max_abs_ns=max(abs(x - y) for x, y in pairs),
                gap_over_5pct=sum(20 * max(x, y) > 21 * min(x, y) for x, y in pairs))


def summarize(records):
    """Reduce 16 consecutive groups of four verified public records, without reordering."""
    buckets, generated = _admit(records)
    policies = {m: _policy(rows) for m, rows in buckets.items()}
    sizes = [r["dictionary_bytes"] for r in buckets["L"]]
    memory = dict(_BYTES, dictionary_bytes=dict(min=min(sizes), max=max(sizes), total=sum(sizes),
                                                mean=sum(sizes)/len(sizes)),
                  retained={m: _retained(m) for m in _MODES})
    comparisons = [_compare(buckets, a, b) for a, b in (("R", "F"), ("R", "S"), ("S", "L"))]
    rows = [r for group in buckets.values() for r in group]
    pairs = [_clock_pair(rows, a, b) for a, b in (("cpu", "thread"), ("wall", "cpu"), ("wall", "thread"))]
    zero = {c: sum(sum(p["zero_ticks"][c].values()) for p in policies.values()) for c in _CLOCKS}
    diagnostics = dict(zero_ticks=zero, coarse=any(zero.values()), clock_pairs=pairs,
                       magnitude_warning=any(p["gap_over_5pct"] for p in pairs),
                       order_warning=any(p["discordant_documents"] or p["discordant_domains"]
                                         or p["discordant_overall"] for p in comparisons))
    return dict(documents=16, requests=64, generated=generated, unit="ns", policies=policies,
                memory=memory, comparisons=comparisons, diagnostics=diagnostics)
