"""Render one public sketch_speed.aggregate result using only the standard library."""

from ._check import ARMS, CLOCKS, DIGESTS, DOMAINS, MODES, PAIRS, PHASES, validate

__all__ = ["render"]


def _table(out, columns, rows, labels=1):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    out.extend((line(columns), line(["---"] * labels + ["---:"] * (len(columns)-labels))))
    out.extend(line(row) for row in rows)
    out.append("")


def _number(value, boundary=0.):
    shown = f"{value:.6f}"
    # Keep a small difference visible when rounding would imply a tie.
    return repr(value) if float(shown) == boundary != value else shown


def _ms(ns):
    return f"{ns//1000000}.{ns%1000000:06d}"


def _comparisons(out, policies):
    out.extend(["## Paired comparisons", "",
                "Each ratio divides summed baseline time by summed candidate time. Above 1 favors "
                "the candidate. Savings are baseline minus candidate in ms per request. A win "
                "means the candidate took less time on that document. Ties use exact totals.", ""])
    for c, name in CLOCKS.items():
        out.extend([f"### {name}", ""])
        records = []
        for m in MODES:
            for a, b in PAIRS:
                row = policies[m]["changes"][a+"_to_"+b]["clocks"][c]
                w, t = row["wins"], row["ties"]
                records.append((m, a, b, _number(row["speedup"], 1.),
                                _number(row["saved_ms_per_request"]), w, t, 16-w-t))
        _table(out, ("Policy", "Baseline", "Candidate", "Ratio", "Saved ms/request",
                     "Wins", "Ties", "Losses"), records, 3)

    out.extend(["<details>", "<summary>Domain ratios over four documents each</summary>", "",
                "Each domain uses the same baseline divided by candidate convention.", ""])
    for c, name in CLOCKS.items():
        out.extend([f"**{name}**", ""])
        _table(out, ("Policy", "Baseline", "Candidate", *DOMAINS),
               ((m, a, b, *(_number(ratios[d], 1.) for d in DOMAINS))
                for m in MODES for a, b in PAIRS
                for ratios in (policies[m]["changes"][a+"_to_"+b]["clocks"][c]["domain_speedup"],)),
               3)
    out.extend(["</details>", "", "### Interaction", "",
                "Interaction equals original + both − projection − features in ms per request. "
                "A positive value means the combined saving falls short of the sum of the two "
                "individual savings. A negative value means it exceeds that sum.", ""])
    _table(out, ("Policy", *CLOCKS.values()),
           ((m, *(_number(policies[m]["interaction_ms_per_request"][c]) for c in CLOCKS))
            for m in MODES))


def _diagnostics(out, s):
    out.extend(["## Clock checks", "",
                "A zero tick means the clock failed to advance during a call. Its duration is "
                "unresolved. Inactive phases have zero calls and contribute no zero ticks.", ""])
    _table(out, ("Clock", "Zero ticks across 128 requests"),
           ((name, s["zero_ticks"][c]) for c, name in CLOCKS.items()))
    if any(s["zero_ticks"].values()):
        out.extend(["**Timing warning.** Some intervals were below clock resolution. "
                    "The phase tables identify the affected measurements.", ""])
    if s["discordant"]:
        out.extend(["**Direction warning.** The three clocks disagree on whether the candidate "
                    "was faster, slower or tied in the following comparisons.", ""])
        for m, pair in s["discordant"]:
            a, b = pair.split("_to_")
            out.append(f"- {m} with {a} as baseline and {b} as candidate")
        out.append("")
    else:
        out.extend(["All three clocks agree on the direction of each pooled comparison.", ""])
    out.extend(["Shared-host contention can affect wall time. The rotation balances request "
                "positions. The preceding request may still influence each measurement.", ""])


def _memory(out, m):
    layout = m["shared_layout"]
    low, high = m["dictionary_range"]
    precision = "BF16" if m["state_input"] == 20971520 else "FP32"
    out.extend(["## Array inventory", "",
                "Sizes are bytes for one request. The index includes its native arrays. "
                "Fixed arrays can be reused. Inputs, recorded results and temporary blocks "
                "have different lifetimes. These figures exclude runtime overhead, libraries, "
                "masks, alignment copies and other scratch space. Peak memory was unmeasured.", ""])
    _table(out, ("Component", "Bytes"), [
        ("16K index including header", layout["index_bytes"]),
        ("Native arrays within that index", layout["index_array_bytes"]),
        ("Fixed projection, transform and weights", layout["fixed_bytes"]),
        ("Offline score resolver", layout["resolver_bytes"]),
        ("Offline dictionary range", f"{low}–{high}"),
        (f"Offline state input ({precision})", m["state_input"]),
        ("Added persistent arrays", m["added_persistent_array_bytes"]),
        ("FP64 projection input block", m["projected_input_block"]),
        ("FP64 projection output block", m["projection_output_block"])])
    _table(out, ("Policy", "Retained diagnostic bytes", "Maximum native packing array bytes"),
           ((mode, m["retained_arrays"][mode], m["packed_max_arrays"][mode]) for mode in MODES))


def _phases(out, policies):
    out.extend(["## Phase totals", "",
                "Each table sums 16 requests. Times are milliseconds, with one nanosecond "
                "shown as 0.000001 ms. Each zero count is the number of unresolved calls.", ""])
    for m in MODES:
        for a in ARMS:
            out.extend(["<details>", f"<summary>{m} · {a}</summary>", ""])
            cell = policies[m]["timings"][a]
            times = cell["times"]
            rows = []
            for k in PHASES:
                fields = [f"`{k}`", cell["calls"][k]]
                for c in CLOCKS:
                    fields.extend((_ms(times[c]["phase_ns"][k]), times[c]["zero_ticks"][k]))
                rows.append(fields)
            total = ["Total", sum(cell["calls"].values())]
            for c in CLOCKS:
                total.extend((_ms(times[c]["total_ns"]), sum(times[c]["zero_ticks"].values())))
            _table(out, ("Phase", "Calls", "Process CPU ms", "Process zeros", "Thread CPU ms",
                         "Thread zeros", "Wall ms", "Wall zeros"), [*rows, total])
            out.extend(["</details>", ""])


def render(summary):
    """Check and render a complete in-memory or JSON-decoded public timing aggregate."""
    validate(summary)
    p = summary["policies"]
    n, total = summary["eligible_prompt_rows"], summary["prompt_rows"]
    audit = summary["audit_maxima"]
    out = ["# CPU cost of the bounded reader", "",
           "This supplementary comparison measures reader overhead given F2 states and scores. "
           "It covers the first 16 development documents, four per domain, with a single CPU "
           "thread and one pass per combination. Each of the 128 requests uses a fresh 16K index, "
           "a 16,128-token prompt and 256 accepted tokens. Each implementation scores the "
           "same 4,096 targets under each policy.", "",
           "**S** performs one external search. **R** performs S once and uses feedback for "
           "a second search. **Original** uses the registered reader. **Projection** uses "
           "matrix multiplication on prompt rows that pass an FP64 exactness check. "
           "**Features** packs candidate features in C++. **Both** applies the two changes.", "",
           "## Mean milliseconds per request", ""]
    _table(out, ("Policy", "Implementation", *CLOCKS.values()),
           ((m, a, *(_number(p[m]["timings"][a]["times"][c]["ms_per_request"]) for c in CLOCKS))
            for m in MODES for a in ARMS), 2)
    _diagnostics(out, summary)
    _comparisons(out, p)
    out.extend(["## Checks and scope", "",
                f"The numerical guard found {n:,} of {total:,} prompt rows eligible "
                f"({100*n/total:.2f}%). Eligible batches can still fall back to the original "
                "projection. Single-token suffix calls use the original path.", "",
                "The reducer requires byte agreement across implementations within a policy "
                "and between S and the first pass of R. Against the independent batch replay "
                f"the maximum absolute errors were {audit['max_abs_law']:.6g} for the law "
                f"and {audit['max_abs_nll']:.6g} nats for target loss. The limit is 1e-12.", "",
                "The clocks include index creation through release, trace adaptation, prompt "
                "projection, ranking, scoring, acceptance and result recording. They exclude "
                "compilation, generated warm-up, input binding, independent verification and "
                "the neural work that supplies states, scores, leading words and entropy. "
                "These single-pass timings cannot establish serving latency, accuracy gains "
                "or longer-context scaling. The primary timing study remains separate.", ""])
    _memory(out, summary["memory_bytes"])
    _phases(out, p)
    out.extend(["## Aggregate bindings", "",
                "The reducer reports SHA-256 digests below. Verifying the underlying receipts "
                "requires their authenticated records.", ""])
    _table(out, ("Binding", "SHA-256"), ((k, f"`{summary[k]}`") for k in DIGESTS), 2)
    return "\n".join(out)
