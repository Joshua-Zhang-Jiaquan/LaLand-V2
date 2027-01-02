"""Public Markdown tables for the fixed serial timing report."""

from .layout import _CLOCKS, _DOMAINS, _MODES, _PHASES


def _table(out, headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    out.extend([line(headers), line(["---"] * len(headers))])
    out.extend(line(row) for row in rows)
    out.append("")


def _ms(nanoseconds):
    return f"{nanoseconds / 1e6:.6f}"


def _yes(x):
    return "yes" if x else "no"


def _name(pair):
    return pair["left"] + "/" + pair["right"]


def _comparison(out, pairs, by_domain=False):
    headers = (["Domain"] if by_domain else []) + [
        "Pair", "Clock", "Ratio", "Δ ms", "∣Δ∣ ms",
        "Mean absolute ms", "Wins", "Ties", "Losses"]
    rows = []
    for p in pairs:
        for c in _CLOCKS:
            v = p["clocks"][c]
            for domain in (_DOMAINS if by_domain else (None,)):
                x = v["domains"][domain] if domain else v
                rows.append(([domain] if domain else []) + [
                    _name(p), c, f'{x["ratio"]:.6f}', f'{x["delta_ms"]:+.6f}',
                    f'{x["abs_delta_ms"]:.6f}', f'{x["mean_absolute_ms"]:.6f}',
                    x["wins"], x["ties"], x["losses"]])
    _table(out, headers, rows)


def _diagnostics(out, summary):
    d = summary["diagnostics"]
    out.extend(["## Clock checks", "",
                f'**Zero ticks** {_yes(d["coarse"])}. **Clock gap over 5%** {_yes(d["magnitude_warning"])}. '
                f'**Different policy orderings** {_yes(d["order_warning"])}.', "",
                "A zero tick flags a measured interval with no clock advance. The gap count "
                "uses a descriptive warning when the larger clock exceeds the smaller by "
                "more than 5% on the same request. Inter-clock ratios divide the first clock "
                "by the second. Wall time is sensitive to contention on the shared host.", ""])
    _table(out, ["Clock", "Zero ticks"], ([c, d["zero_ticks"][c]] for c in _CLOCKS))
    _table(out, ["Clocks", "Total ratio", "Min ratio", "Max ratio", "Max gap ms", "Gaps >5% (of 64)"],
           ([_name(p), f'{p["ratio"]:.6f}', f'{p["min_ratio"]:.6f}', f'{p["max_ratio"]:.6f}',
             _ms(p["max_abs_ns"]), p["gap_over_5pct"]] for p in d["clock_pairs"]))
    out.extend(["An ordering differs if any two clocks disagree on faster, tied or slower "
                "for the same policy pair. All observations remain in the totals.", ""])
    _table(out, ["Pair", "Documents of 16", "Domains of 4", "Overall disagreement"],
           ([_name(p), p["discordant_documents"], p["discordant_domains"], _yes(p["discordant_overall"])]
            for p in summary["comparisons"]))


def render(summary):
    """Return aggregate Markdown. No per-request records or identifiers are included."""
    s = summary
    p = s["policies"]
    out = ["# Incremental CPU cost of the bounded reader", ""]
    if s["generated"]:
        out.extend(["**Generated input only.** These tables exercise the reporting path.", ""])
    out.extend(["All 64 requests contribute to the comparison. Each policy has 16 documents "
                "with a 16,128-position prompt and 256 accepted predictions. The clocks cover "
                "initialization through index release, including the trace adapter and result "
                "records. Verification runs separately. The three clocks are process CPU "
                "(cpu), thread CPU (thread) and elapsed time (wall).", "",
                "## Request time", ""])
    _table(out, ["Mode", "Clock", "Requests", "Total ms", "Mean ms/request"],
           ([m, c, p[m]["requests"], _ms(p[m]["totals"][c]), f'{p[m]["mean_ms"][c]:.6f}']
            for m in _MODES for c in _CLOCKS))
    out.extend(["Ratios divide summed times in the order shown. Below one favors the first "
                "mode. Δ is the signed difference of mean request times, first minus second. "
                "∣Δ∣ is its magnitude. Mean absolute ms averages the magnitudes of the paired "
                "request differences. Wins count documents where the first mode was faster.", ""])
    _comparison(out, s["comparisons"])
    out.extend(["<details>", "<summary>Domain comparisons, four documents each</summary>", ""])
    _comparison(out, s["comparisons"], True)
    out.extend(["</details>", ""])
    _diagnostics(out, s)
    out.extend(["## Verification", "",
                "Each request requires a matching verification record. The numerical tolerance "
                "is 1e−12. The reducer relies on the caller to bind the exact discrete checks "
                "to the correct inputs and runs.", ""])
    _table(out, ["Mode", "Verifications", "Targets", "Reader passes", "Max law error", "Max NLL error"],
           ([m, a["requests"], a["targets"], a["passes"], f'{a["max_abs_law"]:.6g}',
             f'{a["max_abs_nll"]:.6g}'] for m in _MODES for a in (p[m]["audit"],)))
    mem = s["memory"]
    sizes = mem["dictionary_bytes"]
    out.extend(["## Storage", "",
                "Per-request bytes refer to separate array payloads. The native array count "
                "is included in the index. Dictionary statistics count each document once.", ""])
    _table(out, ["Component", "Bytes"], [
        ("Native index at 16K", mem["index_bytes"]),
        ("Of which native arrays", mem["index_array_bytes"]),
        ("Fixed projection, transform and coefficients", mem["fixed_bytes"]),
        ("Offline score-column resolver", mem["resolver_bytes"]),
        ("Offline dictionary, minimum", sizes["min"]),
        ("Offline dictionary, mean", sizes["mean"]),
        ("Offline dictionary, maximum", sizes["max"]),
        ("Offline dictionaries, sum over 16 documents", sizes["total"])])
    _table(out, ["Mode", "Retained diagnostic arrays, bytes", "Digest text, ASCII bytes"],
           ([m, mem["retained"][m]["array_bytes"], mem["retained"][m]["digest_ascii_bytes"]]
            for m in _MODES))
    out.extend(["Retained diagnostics are derived from the frozen Run layout. These counts "
                "exclude Python containers, allocator overhead, the supplied state matrix and "
                "temporary workspaces. They are not peak memory measurements.", "",
                "## Phase totals", "",
                "Each row sums 16 requests. Inactive phases have zero calls.", ""])
    for m in _MODES:
        info = p[m]
        out.extend(["<details>", f"<summary>{m} elapsed milliseconds and zero ticks</summary>", ""])
        _table(out, ["Phase", "Calls", "CPU ms", "Thread ms", "Wall ms", "CPU zeros",
                     "Thread zeros", "Wall zeros"],
               ([k, info["calls"][k], *(_ms(info["clocks"][c][k]) for c in _CLOCKS),
                 *(info["zero_ticks"][c][k] for c in _CLOCKS)] for k in _PHASES))
        out.extend(["</details>", ""])
    out.append("These partial CPU timings omit neural emissions, access outside the supplied trace, "
               "vocabulary normalization, native leading-ID search and entropy computation. "
               "They cannot establish training speed, full model service latency or 524K performance. "
               "They do not select a configuration or change quality criteria.")
    return "\n".join(out) + "\n"
