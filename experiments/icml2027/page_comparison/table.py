"""Render the sealed, case-free page comparison as Markdown."""
import argparse
from pathlib import Path

from . import summary as s

ORDER = tuple(f"{arm} {op}" for arm in s.ARMS for op in ("original", *s.OPS))


def _check(r):
    s.need(r["version"] == s.VERSION and r["baseline"] == s.BASELINE
           and r["generated_only"] is True and r["device"] == "cpu"
           and r["seed"] == 42 and r["updates"] == 192 and r["parameters"] == 58851
           and set(r["training"]) == set(ORDER) and set(r["two_record"]) == {"640", "1280"})
    s.need(r["design"] == s.design.inventory() and r["secondary"] == s.binding.inventory())
    for t in r["training"].values():
        s._controls(t["max_error"], {"future", "permutation", "no_memory"})
        s._controls(t["binding_error"], {"future", "no_memory"})
        s.need(t["final_state"] != s._sha(r["before"]))
    for key in ("sha256", "final_state"):
        s.need(len({s._sha(t[key]) for t in r["training"].values()}) == len(ORDER))
    for four, panel in [(True, r["four_record"]), *((False, p) for p in r["two_record"].values())]:
        s.need(set(panel["scores"]) == set(ORDER))
        for fit in ORDER:
            s.need(set(panel["scores"][fit]) == set(s.modes(fit, four)))
        s.need(set(panel["contrasts"]) == {s.name(*pair) for pair in s.comparisons(four)})
    p = r["four_record"]
    for left, right in s.comparisons(True):
        a, b = (p["scores"][f][m] for f, m in (left, right))
        pair = p["contrasts"][s.name(left, right)]
        for key in ("correct", "fixed_queries", "fixed_archives", "nll"):
            s.need(pair["delta"][key] == a[key] - b[key])
        for metric, key in s.LAYOUT_METRICS.items():
            x = pair[metric]
            s.need(set(x) == {"both", "left_only", "right_only", "neither"}
                   and all(type(v) is int and v >= 0 for v in x.values()) and sum(x.values()) == 12
                   and x["both"] + x["left_only"] == a[key]
                   and x["both"] + x["right_only"] == b[key])


def _row(*items):
    return "| " + " | ".join(map(str, items)) + " |"


def _title(*items):
    return _row(*items) + "\n" + _row(*(["---"] * len(items)))


def _counts(x):
    return "/".join(str(x[k]) for k in ("both", "left_only", "right_only", "neither"))


def _interval(x):
    lo, hi = x["ci95"]
    return f'{x["mean"]:+.4g} [{lo:.4g}, {hi:.4g}]'


def render(r):
    _check(r)
    p = r["four_record"]
    lengths = [r["two_record"][k] for k in ("640", "1280")]
    lines = [
        "# Comparing two retrieved pages",
        "",
        "Six generated CPU fits share 58,851 starting parameters, seed 42 and 192 updates. "
        "P1 uses one state transition and P2 uses two. The copy head stays off.",
        "",
        "## Does P2 Product solve more four-record layouts?",
        "",
        "Each of 12 layouts requires all 16 answers. Greedy scoring uses the entire vocabulary. "
        "Strict scoring requires all binary signs to be correct, with ties counted as failures.",
        "",
        _title("Rule", "P2 Sum", "P2 Squares", "P2 Product", "More than both?",
               "Product alone in P2", "P1 Product", "More than P1 Product?"),
    ]
    for metric, key in s.LAYOUT_METRICS.items():
        a, b, c, d = (p["scores"][fit]["intact"][key] for fit in s.QUESTION_FITS)
        q = p["questions"][metric]
        s.need(q["more_than_both"] is (c > max(a, b)) and q["more_than_one_step"] is (c > d)
               and type(q["product_only"]) is int and 0 <= q["product_only"] <= c)
        lines.append(_row(metric, a, b, c, "yes" if c > max(a, b) else "no", q["product_only"],
                          d, "yes" if c > d else "no"))
    if not any(cell["intact"]["perfect_layouts"] for cell in p["scores"].values()):
        lines.extend(["", "No intact reader solved a full layout by greedy decoding. "
                      "The mechanism remains unresolved even if two-record answers improve."])
    lines.extend([
        "", "## Four-record results at 1,280 tokens", "",
        "A fixed query crosses four assignments. A fixed archive crosses four queries. "
        "The last column summarizes the 12 minimum signed margins as minimum, mean and maximum. "
        "Hits count intact reads selecting both requested pages. Misses remain in every score.",
        "",
        "Residual off removes only the new term at fitted weights. For modified P2, the feedback "
        "check restores that term and disables state feedback. Original fits are separate.",
        "",
        _title("Fit", "Pass", "Correct /192", "NLL", "Hits /192", "Fixed queries /48",
               "Fixed archives /48", "Greedy /12", "Strict /12", "Layout minima"),
    ])
    for fit in ORDER:
        for mode in s.modes(fit, True):
            x = p["scores"][fit][mode]
            minima = ", ".join(f'{x["layout_minimum"][k]:.4g}' for k in ("low", "mean", "high"))
            lines.append(_row(fit, mode.replace("_", " "), x["correct"], f'{x["nll"]:.7f}',
                              x["hits"] if x["hits"] is not None else "—", x["fixed_queries"],
                              x["fixed_archives"], x["perfect_layouts"], x["strict_layouts"], minima))
    lines.extend([
        "", "<details><summary>Matched differences across all 12 layouts</summary>", "",
        "Counts give both successful, left only, right only and neither. Differences subtract "
        "the right condition from the left. Both original readers had zero successes by either "
        "rule, so each original comparison has a known pairing. These counts are descriptive.",
        "", _title("Contrast", "Greedy", "Strict", "Δ correct", "Δ NLL"),
    ])
    for pair in s.comparisons(True):
        key = s.name(*pair)
        x = p["contrasts"][key]
        lines.append(_row(key.replace("_", " "), _counts(x["greedy"]), _counts(x["strict"]),
                          f'{x["delta"]["correct"]:+d}', f'{x["delta"]["nll"]:+.5g}'))
    lines.extend([
        "", "</details>", "", "## Two-record results", "",
        "Each count group gives correct answers out of 96, then complete greedy and strict "
        "quartets out of 24. Hits give both pages selected out of 96 at each length.",
        "", _title("Fit", "Pass", "640 counts", "NLL", "Signed margin", "1,280 counts",
                   "NLL", "Signed margin", "Hits at 640 and 1,280"),
    ])
    for fit in ORDER:
        for mode in s.modes(fit, False):
            cells = [panel["scores"][fit][mode] for panel in lengths]
            values = []
            for x in cells:
                counts = f'{x["greedy_correct"]}, {x["greedy_families"]}, {x["strict_families"]}'
                values.extend([counts, f'{x["nll"]:.7f}', f'{x["signed_margin"]:.5g}'])
            hits = ", ".join(str(x["hit_rows"]) for x in cells) if mode == "intact" else "—"
            lines.append(_row(fit, mode.replace("_", " "), *values, hits))
    lines.extend([
        "", "<details><summary>Paired differences across all 24 families</summary>", "",
        "Pointwise 95% intervals resample 24 whole families 10,000 times at seed 42. "
        "They describe case variation conditional on seed 42. The aggregate also contains "
        "intervals for complete quartets and signed margins. Differences between new fits and "
        "originals have no interval because the original family scores are unavailable.",
        "", _title("Contrast", "640 Δ accuracy", "640 Δ NLL", "1,280 Δ accuracy", "1,280 Δ NLL"),
    ])
    for pair in s.comparisons(False):
        key = s.name(*pair)
        entries = [_interval(panel["contrasts"][key][k]) for panel in lengths
                   for k in ("accuracy", "nll")]
        lines.append(_row(key.replace("_", " "), *entries))
    lines.extend(["", "</details>", "", "## Fit diagnostics", "",
                  _title("Fit", "Training misses /768",
                  "Clipped /192", "Mean NLL on final 32 updates", "Largest control error")])
    for fit in ORDER:
        t = r["training"][fit]
        error = max(*t["max_error"].values(), *t["binding_error"].values())
        lines.append(_row(fit, t["misses"], t["clipped"], f'{t["mean_nll_32"][-1]:.7f}',
                          f"{error:.5g}"))
    lines.extend(["", "This single-seed exercise reuses generated layouts with known keys and "
                  "matched offsets. It cannot establish language quality, general reasoning, "
                  "524K behavior or speed. It gives no production training credit.", "",
                  f'Original aggregate SHA256 `{r["baseline"]}`.'])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(s.read(args.aggregate, args.sha256)))
