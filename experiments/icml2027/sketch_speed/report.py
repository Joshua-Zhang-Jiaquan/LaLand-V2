"""Deterministic reduction of a complete, externally authenticated set of receipts."""

import math
from types import SimpleNamespace

import sketch_clock as clock
from sketch_clock.audit import ATOL, _check_times
from sketch_trial.projection import require

from ._proof import ARMS, CLOCKS, DOCUMENTS, DOMAINS, MODES, digest, order, sources, valid

_CONTRASTS = (("original", "projection"), ("original", "features"), ("original", "both"),
              ("features", "both"), ("projection", "both"))


def _inputs(x):
    keys = ("row", "suffix", "trace", "states", "fit")
    require(set(x) == {*keys, "state_bytes", "dictionary_bytes"} and all(valid(x[k]) for k in keys),
            "invalid input checksums")
    n = x["dictionary_bytes"]
    require(type(n) is int and 0 < n <= clock.N*(clock.LENGTH-1)*4 and n % (clock.N*4) == 0
            and type(x["state_bytes"]) is int
            and x["state_bytes"] in (clock.LENGTH*clock.WIDTH*2, clock.LENGTH*clock.WIDTH*4),
            "unexpected trace sizes")


def _memory(mode, dictionary_bytes):
    # S has one log, R has both the S log and R log plus the second code array.
    retained = 21 + 56 + 16*clock.CAP["S"]
    if mode == "R":
        retained += 8 + 56 + 16*clock.CAP["R"]
    return dict(index_bytes=7424072, index_array_bytes=7424048, fixed_bytes=2314544,
                resolver_bytes=992280, dictionary_bytes=dictionary_bytes,
                retained_arrays=clock.N*retained)


def _cell(row, expected):
    mode = row["mode"]
    require(set(row) == {"arm", "mode", "calls", "clocks", "zero_ticks", "memory", "audit",
                         "outcome", "first_pass", "codes"}, "wrong cell schema")
    _check_times(SimpleNamespace(**row))
    require(all(valid(row[k]) for k in ("outcome", "first_pass", "codes")),
            "missing output checksums")
    require(row["memory"] == _memory(mode, expected["dictionary_bytes"])
            and all(type(v) is int for v in row["memory"].values()), "wrong allocation")
    a = row["audit"]
    require(set(a) == {"mode", "targets", "passes", "max_abs_law", "max_abs_nll"}
            and a["mode"] == mode and type(a["targets"]) is int and a["targets"] == clock.N
            and type(a["passes"]) is int and a["passes"] == 1+(mode == "R")
            and all(type(a[k]) is float and math.isfinite(a[k]) and 0 <= a[k] <= ATOL
                    for k in ("max_abs_law", "max_abs_nll")), "failed independent replay")


def check_document(record, i, expected, pin):
    _inputs(expected)
    require(set(record) == {"document", "source", "inputs", "series", "projection", "sha256"}
            and record["sha256"] == digest({k: v for k, v in record.items() if k != "sha256"}),
            "damaged document")
    require(type(record["document"]) is int and record["document"] == i
            and record["source"] == pin and digest(record["inputs"]) == digest(expected),
            "document binding mismatch")
    projection = record["projection"]
    require(set(projection) == {"sha256", "eligible_prompt_rows"} and valid(projection["sha256"])
            and type(projection["eligible_prompt_rows"]) is int
            and 0 <= projection["eligible_prompt_rows"] <= clock.PROMPT, "bad projection audit")
    rows = record["series"]
    require([(r["arm"], r["mode"]) for r in rows] == order(i), "invalid or missing slot")
    for r in rows:
        _cell(r, expected)
    require(len({(r["first_pass"], r["codes"]) for r in rows}) == 1, "different S or prefix codes")
    for mode in MODES:
        require(len({(r["outcome"], digest(r["audit"])) for r in rows if r["mode"] == mode}) == 1,
                "different serial outcome")


def _total(row, c):
    return sum(row["clocks"][c].values())


def _describe(rows):
    def sums(key, c):
        return {k: sum(r[key][c][k] for r in rows) for k in clock.PHASES}

    out = {}
    for c in CLOCKS:
        phase = sums("clocks", c)
        total = sum(phase.values())
        out[c] = dict(total_ns=total, ms_per_request=total / (len(rows)*1e6),
                      phase_ns=phase, zero_ticks=sums("zero_ticks", c))
    return dict(times=out, calls={k: sum(r["calls"][k] for r in rows) for k in clock.PHASES})


def _comparison(left, right):
    out, directions = {}, set()
    for c in CLOCKS:
        a = [_total(row, c) for row in left]
        b = [_total(row, c) for row in right]
        delta = sum(a)-sum(b)
        directions.add((delta > 0) - (delta < 0))
        out[c] = dict(speedup=sum(a)/sum(b), saved_ms_per_request=delta/(len(a)*1e6),
                      wins=sum(x > y for x, y in zip(a, b, strict=True)),
                      ties=sum(x == y for x, y in zip(a, b, strict=True)),
                      domain_speedup={d: sum(a[j::4])/sum(b[j::4]) for j, d in enumerate(DOMAINS)})
    return dict(clocks=out, discordant=len(directions) != 1)


def _policy(cells, mode):
    series = {a: cells[a, mode] for a in ARMS}
    timings = {a: _describe(v) for a, v in series.items()}
    changes = {a+"_to_"+b: _comparison(series[a], series[b]) for a, b in _CONTRASTS}
    interaction = {}
    for c in CLOCKS:
        o, p, f, b = (timings[a]["times"][c]["total_ns"] for a in ARMS)
        interaction[c] = (o+b-p-f) / (DOCUMENTS*1e6)
    return dict(timings=timings, changes=changes, interaction_ms_per_request=interaction)


def aggregate(records, primary):
    """Validate every slot and reduce in the fixed, interleaved document order."""
    require(set(primary) == {"inputs", "sha256"} and valid(primary["sha256"])
            and len(records) == len(primary["inputs"]) == DOCUMENTS, "need both complete panels")
    pin = sources()
    inputs = primary["inputs"]
    cells = {(a, m): [] for a in ARMS for m in MODES}
    for i, (r, x) in enumerate(zip(records, inputs, strict=True)):
        check_document(r, i, x, pin)
        for cell in r["series"]:
            cells[cell["arm"], cell["mode"]].append(cell)
    require(all(len({x[k] for x in inputs}) == DOCUMENTS for k in ("row", "suffix"))
            and len({x["fit"] for x in inputs}) == len({x["state_bytes"] for x in inputs}) == 1,
            "duplicate rows or inconsistent precision or fit")

    policies = {mode: _policy(cells, mode) for mode in MODES}
    all_rows = [cell for r in records for cell in r["series"]]
    zero = {c: sum(sum(r["zero_ticks"][c].values()) for r in all_rows) for c in CLOCKS}
    discord = [(m, k) for m in MODES for k, v in policies[m]["changes"].items() if v["discordant"]]
    maxima = {k: max(r["audit"][k] for r in all_rows) for k in ("max_abs_law", "max_abs_nll")}
    sizes = [x["dictionary_bytes"] for x in inputs]
    common = _memory("S", 0)
    del common["dictionary_bytes"], common["retained_arrays"]
    memory = dict(shared_layout=common, dictionary_range=[min(sizes), max(sizes)],
                  state_input=inputs[0]["state_bytes"], added_persistent_array_bytes=0,
                  retained_arrays={m: _memory(m, 0)["retained_arrays"] for m in MODES},
                  packed_max_arrays={m: 236*clock.CAP[m]+24 for m in MODES},
                  projected_input_block=clock.CHUNK*clock.WIDTH*8,
                  projection_output_block=clock.CHUNK*64*8)
    return dict(documents=DOCUMENTS, requests=len(all_rows), targets_per_cell=DOCUMENTS*clock.N,
                primary_sha256=primary["sha256"], manifest_sha256=digest(primary),
                records_sha256=digest(records), source=pin,
                order=[["/".join(p) for p in order(i)] for i in range(DOCUMENTS)],
                eligible_prompt_rows=sum(r["projection"]["eligible_prompt_rows"] for r in records),
                prompt_rows=DOCUMENTS*clock.PROMPT, memory_bytes=memory, audit_maxima=maxima,
                policies=policies, zero_ticks=zero, discordant=discord,
                limits=["One pass per cell on the first 16 development documents.",
                        "Timers cover extra reader work given states and scores. Neural costs are excluded.",
                        "Any zero ticks mean unresolved intervals. Shared-host wall times may disagree.",
                        "Working array sizes exclude temporary copies, masks, libraries and runtime overhead."])
