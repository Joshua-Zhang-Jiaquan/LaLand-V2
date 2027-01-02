"""Aggregate-only Markdown for the registered shared-index GR replay."""

__all__ = ["render"]

_CLOCKS = {"process": "Process CPU", "thread": "Thread CPU", "wall": "Wall"}
_PREFILL = ("init", "trace_setup", "prompt_projection", "global_prefill", "local_prefill")
_SERIAL = ("native_row", "query_projection", "global_retrieval", "global_lexical",
           "local_retrieval", "local_lexical", "first_prediction", "feedback",
           "second_retrieval", "second_prediction", "composition", "observe",
           "commit", "trace_commit", "record")
_CLOSE = ("release", "return")
_PHASES = _PREFILL + _SERIAL + _CLOSE
_EACH = {k: 256 if k in _SERIAL else 15 if k == "prompt_projection" else 1 for k in _PHASES}
_WORK = ("targets", "projections", "index_bytes", "resolver_bytes", "changed_codes",
         "global_slots", "local_slots", "entries", "max_width", "clipped_entries",
         "clipped_rows", "adjusted_rows")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _keys(obj, keys):
    _check(type(obj) is dict and obj.keys() == set(keys), "wrong summary fields")


def _nat(x):
    return type(x) is int and x >= 0


def _work(w):
    _keys(w, _WORK)
    _check(all(_nat(v) for v in w.values()), "expected nonnegative integer work counts")
    n = w["targets"]
    _check(n == 64*256 and w["projections"] == 64*4096, "incomplete replay")
    _check(w["index_bytes"] == 7333976 and w["resolver_bytes"] == 992280, "wrong storage")
    g, local = w["global_slots"], w["local_slots"]
    _check(g <= 32*n and local <= 96*n and w["changed_codes"] <= min(local, n),
           "impossible posting or feedback counts")
    size, width = w["entries"], w["max_width"]
    _check(15 <= width <= 143 and 15*(n-1)+width <= size <= min(n*width, 15*n+g+local),
           "inconsistent candidate widths")
    rows, entries = w["clipped_rows"], w["clipped_entries"]
    _check(rows <= n and rows <= entries <= min(rows*width, size-15*(n-rows))
           and w["adjusted_rows"] <= n, "inconsistent clipping or mass repair counts")


def _clock(c):
    _keys(c, ("requests_ns", "phases"))
    ns, phases = c["requests_ns"], c["phases"]
    _check(type(ns) is list and len(ns) == 16 and all(_nat(x) and x > 0 for x in ns),
           "need 16 positive integer request times")
    _keys(phases, _PHASES)
    for k, expected in _EACH.items():
        p = phases[k]
        _keys(p, ("calls", "zero", "ns"))
        _check(all(_nat(v) for v in p.values()) and p["calls"] == 16*expected,
               f"invalid {k} phase counts")
        resolved = p["calls"] - p["zero"]
        _check(0 <= resolved <= p["ns"] and (resolved == 0) == (p["ns"] == 0),
               f"inconsistent {k} clock ticks")
    _check(sum(ns) == sum(p["ns"] for p in phases.values()), "phase times do not reconcile")
    # Every resolved mark costs at least one integer ns. Even assigning all
    # zero ticks to the shortest requests cannot account for a smaller time.
    elapsed = 0
    for count, dt in enumerate(sorted(ns), 1):
        elapsed += dt
        minimum = sum(max(0, count*n - phases[k]["zero"]) for k, n in _EACH.items())
        _check(elapsed >= minimum, "request shorter than its possible resolved calls")


def _validate(s):
    _keys(s, ("documents", "timed", "work", "max_abs_law", "max_abs_nll", "clocks"))
    _check(_nat(s["documents"]) and s["documents"] == 64 and _nat(s["timed"])
           and s["timed"] == 16, "incorrect panel sizes")
    for k in ("max_abs_law", "max_abs_nll"):
        _check(type(s[k]) in (float, int) and 0 <= s[k] <= 1e-12, "failed replay tolerance")
    _work(s["work"])
    _keys(s["clocks"], _CLOCKS)
    for clock in s["clocks"].values():
        _clock(clock)


def _ms(ns, divisor=1):
    # Divisors 1, 2 and 16 divide 10000. Retain sub-ns means and medians exactly.
    whole, fraction = divmod(ns*10000//divisor, 10**10)
    digits = f"{fraction:010d}"
    return f"{whole}.{digits[:6]}{digits[6:].rstrip('0')}"


def _times(out, clocks):
    out.extend(["## Complete requests", "",
                "All times are milliseconds. Each total sums the same 16 requests. "
                "The median averages the eighth and ninth sorted request times.", "",
                "| Clock | Total ms | Mean ms/request | Median ms/request | Zero ticks |",
                "| --- | ---: | ---: | ---: | ---: |"])
    segments = []
    for c, name in _CLOCKS.items():
        t = clocks[c]
        ns, p = sorted(t["requests_ns"]), t["phases"]
        zero = sum(v["zero"] for v in p.values())
        out.append(f"| {name} | {_ms(sum(ns))} | {_ms(sum(ns), 16)} | "
                   f"{_ms(ns[7]+ns[8], 2)} | {zero:,} |")
        times = [_ms(sum(p[k]["ns"] for k in group)) for group in (_PREFILL, _SERIAL, _CLOSE)]
        segments.append(f"| {name} | " + " | ".join(times) + " |")
    out.extend(["", "## Time by stage", "",
                "Prefill runs from initialization through local ingestion. Serial work starts "
                "with the native score row and ends after recording each accepted token. "
                "Closing covers index release and the return to the caller.", "",
                "| Clock | Prefill ms | Serial ms | Closing ms |",
                "| --- | ---: | ---: | ---: |", *segments, "",
                "## Phase totals", "",
                "Calls and times sum over all timed requests. Each clock includes synchronous "
                "marking overhead. A zero tick means the clock did not advance during a call, "
                "so that interval remains unresolved. Shared-host contention can affect wall time.", "",
                "| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros "
                "| Wall ms | Wall zeros |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for k in _PHASES:
        parts = [f"`{k}`", f"{16*_EACH[k]:,}"]
        for c in _CLOCKS:
            p = clocks[c]["phases"][k]
            parts.extend((_ms(p["ns"]), f"{p['zero']:,}"))
        out.append("| " + " | ".join(parts) + " |")
    out.extend(["", "Each clock's phase total equals the sum of its request times. "
                "Per-request reconciliation and mark order require the original recorder.", ""])


def _activity(out, s):
    w = s["work"]
    out.extend(["## Checks across 64 documents", "",
                "The reference comparison covers exact discrete decisions and a 1e-12 "
                "absolute tolerance for continuous values. The supplied maximum absolute "
                f"errors are {s['max_abs_law']:.6g} for the forecast and "
                f"{s['max_abs_nll']:.6g} nats for target loss.", "",
                "| Quantity | Count |", "| --- | ---: |"])
    for key, title in (("targets", "Accepted predictions"), ("projections", "Projected local states"),
                       ("changed_codes", "Revised codes differing from the initial code"),
                       ("global_slots", "Eligible global postings"),
                       ("local_slots", "Eligible local postings across both reads"),
                       ("entries", "Listed words across all final forecasts"),
                       ("max_width", "Largest final candidate list"),
                       ("clipped_entries", "Clipped log corrections"),
                       ("clipped_rows", "Forecasts with clipped corrections"),
                       ("adjusted_rows", "Forecasts with a native mass repair")):
        out.append(f"| {title} | {w[key]:,} |")
    out.extend(["", "Posting counts exclude padding and the reserved native ID. They can "
                "include the same position in multiple channels. Final lists deduplicate words. "
                "A changed code need not change the retrieved evidence.", ""])


def render(summary):
    """Validate the public counters and return deterministic Markdown with a trailing newline."""
    _validate(summary)
    out = ["# CPU replay cost of the shared GR index", "",
           "The correctness panel covers 64 development histories. Timing uses the first 16, "
           "four per domain, with one single-thread CPU replay each. Every request starts "
           "with 12,288 older IDs and 3,840 local prompt tokens, then scores 256 tokens. "
           "Only the local 4,096 positions supply pre-emission states.", ""]
    _times(out, summary["clocks"])
    _activity(out, summary)
    out.extend(["## Storage per request", "",
                "| Component | Bytes |", "| --- | ---: |",
                "| Shared native index including header and unused slots | 7,333,976 |",
                "| Offline ID-to-column resolver | 992,280 |",
                "| Reusable signs, transform and four heads | 2,314,544 |",
                "| Supplied 16K uint32 IDs | 65,536 |",
                "| Supplied 4K states at width 640 in BF16 | 5,242,880 |",
                "| Supplied FP32 dictionary | 1,024 × U |",
                "| Supplied word IDs and first positions | 8 × U |",
                "| Other replay trace fields | 58,368 |",
                "| Four returned result arrays | 3,584 |",
                "| Temporary 3,840 prompt codes | 30,720 |",
                "| Temporary FP64 projection input block | 1,310,720 |",
                "| Temporary FP64 projection output block | 131,072 |", "",
                "U counts distinct IDs before the final token. The dictionary has 256 rows "
                "and U columns. The aggregate omits the actual column counts. The trace figures "
                "use the crossed capture layout and count only fields consumed by replay. "
                "FP32 states would use 10,485,760 bytes in place of BF16.", "",
                "Projection processes 15 blocks of 256 prompt states. The arrays above have "
                "different lifetimes. Temporary conversion buffers, candidate arrays, object "
                "overhead and allocator costs are outside this inventory. The table cannot "
                "establish peak memory.", "",
                "## Scope", "",
                "The clock covers replay with per-step retention disabled, including trace "
                "adaptation, index construction, prediction, scoring, acceptance, recording and "
                "release. Compilation, warm-up, retained-step checks, neural state creation, "
                "vocabulary projection, entropy and top-16 selection are outside the clock. "
                "This single implementation on precomputed inputs cannot establish serving "
                "latency, GPU throughput or a speedup over earlier unpaired runs.", ""])
    return "\n".join(out)
