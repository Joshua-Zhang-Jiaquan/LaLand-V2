"""Independent consistency checks for the public MAIN-BOUNDEDCPU reduction."""

from math import isfinite
import re

CLOCKS = {"cpu": "Process CPU", "thread": "Thread CPU", "wall": "Wall"}
MODES = ("S", "R")
ARMS = ("original", "projection", "features", "both")
PAIRS = (("original", "projection"), ("original", "features"), ("original", "both"),
         ("features", "both"), ("projection", "both"))
DOMAINS = ("English", "Chinese", "math", "QA")
PHASES = ("init", "trace_setup", "prompt_projection", "prefill", "native_row",
          "query_projection", "first_retrieval", "first_features", "first_prediction",
          "feedback", "second_retrieval", "second_features", "second_prediction",
          "observe", "commit", "trace_commit", "record", "release")
DIGESTS = ("primary_sha256", "manifest_sha256", "records_sha256", "source")
_LIMITS = [
    "One pass per cell on the first 16 development documents.",
    "Timers cover extra reader work given states and scores. Neural costs are excluded.",
    "Any zero ticks mean unresolved intervals. Shared-host wall times may disagree.",
    "Working array sizes exclude temporary copies, masks, libraries and runtime overhead.",
]


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _keys(data, fields):
    _check(type(data) is dict and data.keys() == set(fields), "invalid aggregate fields")


def _nat(x):
    return type(x) is int and x >= 0


def _real(x):
    return type(x) is float and isfinite(x)


def _match(data, expected):
    _keys(data, expected)
    _check(all(type(data[k]) is type(v) and data[k] == v for k, v in expected.items()),
           "inconsistent counters or layout")


def _memory(m):
    _keys(m, ("shared_layout", "dictionary_range", "state_input", "added_persistent_array_bytes",
              "retained_arrays", "packed_max_arrays", "projected_input_block",
              "projection_output_block"))
    _match(m["shared_layout"], dict(index_bytes=7424072, index_array_bytes=7424048,
                                   fixed_bytes=2314544, resolver_bytes=992280))
    _match(m["retained_arrays"], dict(S=343296, R=814336))
    _match(m["packed_max_arrays"], dict(S=18668, R=26220))
    sizes = m["dictionary_range"]
    _check(type(sizes) is list and len(sizes) == 2 and all(_nat(n) and n % 1024 == 0 for n in sizes)
           and 0 < sizes[0] <= sizes[1] <= 1024 * 16383, "invalid dictionary range")
    _check(_nat(m["state_input"]) and m["state_input"] in (20971520, 41943040)
           and _nat(m["added_persistent_array_bytes"]) and not m["added_persistent_array_bytes"]
           and _nat(m["projected_input_block"]) and m["projected_input_block"] == 256*640*8
           and _nat(m["projection_output_block"]) and m["projection_output_block"] == 256*64*8,
           "invalid state or projection bytes")


def _timing(cell, mode, zeros):
    _keys(cell, ("times", "calls"))
    calls = dict.fromkeys(PHASES, 4096)
    calls.update(init=16, trace_setup=16, prompt_projection=1008, prefill=1008, release=16)
    if mode == "S":
        calls.update(feedback=0, second_retrieval=0, second_features=0, second_prediction=0)
    _match(cell["calls"], calls)
    _keys(cell["times"], CLOCKS)
    for c, t in cell["times"].items():
        _keys(t, ("total_ns", "ms_per_request", "phase_ns", "zero_ticks"))
        ticks, ns = t["zero_ticks"], t["phase_ns"]
        _keys(ticks, PHASES)
        _keys(ns, PHASES)
        for k, n in calls.items():
            _check(_nat(ticks[k]) and _nat(ns[k]) and ticks[k] <= n
                   and (ns[k] == 0) == (ticks[k] == n), "inconsistent zero ticks")
        total = t["total_ns"]
        _check(_nat(total) and total == sum(ns.values()) > 0 and _real(t["ms_per_request"])
               and t["ms_per_request"] == total/16e6, "inconsistent request time")
        zeros[c] += sum(ticks.values())


def _policy(p, mode, zeros, warnings):
    _keys(p, ("timings", "changes", "interaction_ms_per_request"))
    cells = p["timings"]
    _keys(cells, ARMS)
    for cell in cells.values():
        _timing(cell, mode, zeros)
    totals = {c: {a: cells[a]["times"][c]["total_ns"] for a in ARMS} for c in CLOCKS}
    _keys(p["changes"], ("_to_".join(pair) for pair in PAIRS))
    for left, right in PAIRS:
        name = left + "_to_" + right
        change = p["changes"][name]
        _keys(change, ("clocks", "discordant"))
        _keys(change["clocks"], CLOCKS)
        signs = set()
        for c, v in change["clocks"].items():
            _keys(v, ("speedup", "saved_ms_per_request", "wins", "ties", "domain_speedup"))
            a, b = totals[c][left], totals[c][right]
            signs.add((a > b) - (a < b))
            _check(_real(v["speedup"]) and v["speedup"] == a/b
                   and _real(v["saved_ms_per_request"]) and v["saved_ms_per_request"] == (a-b)/16e6,
                   "inconsistent ratio or savings")
            wins, ties = v["wins"], v["ties"]
            _check(_nat(wins) and _nat(ties) and wins+ties <= 16 and (a <= b or wins > 0)
                   and (a >= b or wins+ties < 16) and (a != b or ties == 16 or 0 < wins < 16-ties),
                   "inconsistent paired counts")
            _keys(v["domain_speedup"], DOMAINS)
            ratios = v["domain_speedup"].values()
            _check(all(_real(x) and x > 0 for x in ratios) and min(ratios) <= a/b <= max(ratios),
                   "inconsistent domain ratios")
        _check(change["discordant"] is (len(signs) > 1), "inconsistent clock directions")
        if change["discordant"]:
            warnings.append((mode, name))
    _keys(p["interaction_ms_per_request"], CLOCKS)
    for c, v in p["interaction_ms_per_request"].items():
        o, pr, f, b = (totals[c][a] for a in ARMS)
        _check(_real(v) and v == (o+b-pr-f)/16e6, "incorrect interaction")


def _order(i):
    block, domain = divmod(i, 4)
    arms = [(k+block+domain) % 4 for k in range(4)]
    return [ARMS[j]+"/"+m for j in arms
            for m in ("RS" if (block + domain//2 + j//2) % 2 else "SR")]


def validate(s):
    counts = dict(documents=16, requests=128, targets_per_cell=4096, prompt_rows=258048)
    _keys(s, (*counts, *DIGESTS, "order", "eligible_prompt_rows", "memory_bytes", "audit_maxima",
              "policies", "zero_ticks", "discordant", "limits"))
    _match({k: s[k] for k in counts}, counts)
    _check(all(type(s[k]) is str and re.fullmatch("[a-f0-9]{64}", s[k]) for k in DIGESTS),
           "invalid digest")
    _check(s["order"] == [_order(i) for i in range(16)] and s["limits"] == _LIMITS,
           "wrong schedule or scope")
    _check(_nat(s["eligible_prompt_rows"]) and s["eligible_prompt_rows"] <= s["prompt_rows"],
           "invalid eligibility")
    _memory(s["memory_bytes"])
    _keys(s["audit_maxima"], ("max_abs_law", "max_abs_nll"))
    _check(all(_real(v) and 0 <= v <= 1e-12 for v in s["audit_maxima"].values()), "failed audit")
    _keys(s["policies"], MODES)
    zeros, warnings = dict.fromkeys(CLOCKS, 0), []
    for m in MODES:
        _policy(s["policies"][m], m, zeros, warnings)
    _match(s["zero_ticks"], zeros)
    flags = s["discordant"]
    _check(type(flags) is list and all(type(v) in (list, tuple) for v in flags)
           and list(map(tuple, flags)) == warnings, "incorrect disagreement list")
