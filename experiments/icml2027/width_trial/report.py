"""Render only aggregate fields of the fixed width study."""

_DOMAINS = ("English", "Chinese", "math", "QA")


def _label(k):
    if k.startswith("C") and "_" in k:
        return "C(" + k[1:].replace("_", ",") + ")"
    if k.startswith(("N", "R")):
        return f"{k[0]}({k[1:]})"
    return k


def _span(bounds):
    return f"[{bounds[0]:.6f}, {bounds[1]:.6f}]"


def _table(out, columns, rows):
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    out.extend((line(columns), line(["---"] * len(columns))))
    out.extend(line(row) for row in rows)
    out.append("")


def _check(passed):
    return "pass" if passed else "fail"


def _view(row):
    return row["model"] + (f' {row["width"]}K' if "width" in row else "")


def _effect(r):
    return _label(r["left"]) + " − " + _label(r["right"])


def _section(out, result, offer):
    critical = result["critical"]
    value = f"{critical:.6f}" if critical is not None else "undefined (all fixed)"
    out.extend([f'The simultaneous family includes {len(result["effects"])} comparisons. '
                f"The standardized critical value is {value}.", ""])
    _table(out, ["View", "Reader", "NLL", *_DOMAINS] + (["Top one %"] if offer else []),
           ([_view(r), _label(r["reader"] if offer else r["path"]), f'{r["mean"]:.6f}',
             *(f'{r["domains"][d]:.6f}' for d in _DOMAINS)]
            + ([f'{100*r["hit_rate"]:.4f}'] if offer else []) for r in result["losses"]))
    _table(out, ["View", "Loss contrast", "Mean", "Bootstrap SD", "Pointwise 95%", "Joint 95%"],
           ([_view(r), _effect(r), f'{r["mean"]:.6f}', f'{r["sd"]:.6f}', _span(r["pointwise"]),
             "Fixed, descriptive" if r["descriptive"] else _span(r["simultaneous"])]
            for r in result["effects"]))


def render(histories_result, offers_result):
    """Return public Markdown for the two registered families. No document inputs."""
    h, o = histories_result, offers_result
    out = ["# Neural and lookup history on the shifted development sample", "",
           "Each view scores 256 targets on each of 64 documents. Losses are nats per target. "
           "Positive contrasts favor the reader on the right. Widths include the targets. "
           "C uses neural width first and lookup width second. Only loss is available for C(4,16).", "",
           "Each family uses 20,000 paired document resamples stratified by domain, NumPy PCG64 "
           "seed 177313 and linear quantiles. Fixed contrasts cannot pass a directional check. "
           "Checks use unrounded values.", "", "## History", ""]
    _section(out, h, False)
    _table(out, ["Check", "Result"], [
        ("F1 lookup gain at both neural widths", _check(h["checks"]["F1_longer_lookup"])),
        ("F2 lookup gain at both neural widths", _check(h["checks"]["F2_longer_lookup"])),
        ("F2 short neural path quality criteria", _check(h["checks"]["F2_useful_cost"]))])
    out.extend(["The lookup checks require both joint lower limits above zero. The short path "
                "requires a positive joint lower limit against N(16) and a joint upper limit "
                "below 0.01 for C(4,16) − C(16,16). Serving cost requires separate timing.", "",
                "### Difference in gains over native", "",
                "Subtract F1's gain from F2's gain at the same width. The checkpoints were "
                "trained separately, so these differences cannot isolate the second query.", ""])
    _table(out, ["Gain", "F2 − F1", "Pointwise 95%"],
           ([_label(r["native"]) + " − " + _label(r["path"]), f'{r["mean"]:.6f}',
             _span(r["pointwise"])] for r in h["interactions"]))
    out.extend(["## Offered successors", ""])
    _section(out, o, True)
    _table(out, ["View", "Exact", "Short", "Empty", "Offers", "Peak", "Multi", "Multi %",
                 "With history", "Eligible"],
           ([_view(c), c["exact"], c["short"], c["empty"], c["native_accesses"], c["max_offers"],
             c["multi"], f'{100*c["multi"]/o["targets"]:.4f}', c["with_history"], c["eligible"]]
            for c in o["counts"]))
    out.extend(["Offers count distinct positive additions per prediction, summed over the suffixes. "
                "Multi requires at least two. Eligible also requires the accepted ID among them. "
                "All positions contribute to the losses. Ambiguity flags possible top-one changes "
                "from FP32 candidate rounding. Change counts compare each reader with original.", ""])
    _table(out, ["View", "Reader", "Ambiguous", "Forecast changed", "Loss changed", "Top changed"],
           ([_view(c), k, c["ambiguous"][k], c["changed"][k], c["loss_changed"][k], c["top_changed"][k]]
            for c in o["counts"] for k in ("original", "counts", "expected")))
    _table(out, ["View", "Expected versus", "Corrections", "Regressions", "Hit change (pp)"],
           ([_view(r), r["left"], r["corrections"], r["regressions"], f'{r["hit_pp"]:.4f}']
            for r in o["effects"]))
    _table(out, ["F2 16K check", "Result"], [
        ("Both joint lower limits above zero", _check(o["checks"]["F2_16K_offer_support"])),
        ("Also both mean gains at least 0.001", _check(o["checks"]["F2_16K_practical"]))])
    out.append("Hit differences are descriptive. The intervals reflect familiar development documents "
               "and one training seed. These results cannot establish quality at 262K or 524K.")
    return "\n".join(out) + "\n"
