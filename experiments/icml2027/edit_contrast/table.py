"""Render an authenticated edit-contrast aggregate without case-level data."""
import argparse
from pathlib import Path

from equality_probe.summary import _controls, _sha, need
from page_comparison.table import _counts, _row, _title
from . import summary as s


def _check(r):
    need(r["version"] == s.VERSION and r["registration"] == s.DESIGN
         and r["device"] == "cpu" and r["generated_only"] is True
         and (r["seed"], r["parameters"], r["updates"]) == (42, 58851, 192)
         and r["design"] == s.design.inventory() and r["secondary"] == s.binding.inventory()
         and set(r["training"]) == set(s.FITS) and set(r["two_record"]) == {"640", "1280"})
    for k in ("sha256", "final_state"):
        need(len({_sha(x[k]) for x in r["training"].values()}) == 12)
    for t in r["training"].values():
        need(t["final_state"] != _sha(r["before"]) and len(t["blocks"]) == 6
             and sum(b["clipped"] for b in t["blocks"]) == t["clipped"])
        _controls(t["max_error"], {"future", "no_memory", "permutation"})
        _controls(t["binding_error"], {"future", "no_memory"})
    for panel, count in ((r["four_record"], 12), (r["two_record"]["640"], 24),
                         (r["two_record"]["1280"], 24)):
        four = count == 12
        scores = panel["scores"]
        need(set(scores) == set(s.FITS))
        for fit in s.FITS:
            need(set(scores[fit]) == set(s.modes(fit, four)))
        need(set(panel["contrasts"]) == {s.pages.name(*p) for p in s.comparisons(four)})
        for left, right in s.comparisons(four):
            a, b = (scores[f][m] for f, m in (left, right))
            pair = panel["contrasts"][s.pages.name(left, right)]
            need(all(pair["delta"][k] == a[k] - b[k] for k in ("correct", "nll")))
            for rule in s.RULES:
                x = pair[rule]
                need(set(x) == {"both", "left_only", "right_only", "neither"}
                     and all(type(v) is int and v >= 0 for v in x.values())
                     and sum(x.values()) == count
                     and x["both"] + x["left_only"] == a[rule]
                     and x["both"] + x["right_only"] == b[rule])


def _outcomes(r, controls):
    layouts = [_title("Fit", "Correct /192", "NLL", "Hits /192", "Fixed query /48",
                      "Fixed archive /48", "Greedy /12", "Strict /12")]
    short = [_title("Fit", "640 counts", "NLL", "Signed margin", "1,280 counts",
                    "NLL", "Signed margin", "Hits /96 at each length")]
    for fit in s.FITS:
        passes = s.modes(fit, False)[1:] if controls else ("intact",)
        for m in passes:
            label = fit if not controls else fit + " · " + m.replace("_", " ")
            if m in s.modes(fit, True):
                x = r["four_record"]["scores"][fit][m]
                layouts.append(_row(label, x["correct"], f'{x["nll"]:.7f}',
                                    "—" if controls else x["hits"], x["fixed_queries"],
                                    x["fixed_archives"], x["greedy"], x["strict"]))
            cols, hits = [], []
            for n in ("640", "1280"):
                x = r["two_record"][n]["scores"][fit][m]
                cols.extend([f'{x["correct"]}, {x["greedy"]}, {x["strict"]}',
                             f'{x["nll"]:.7f}', f'{x["signed_margin"]:.5g}'])
                hits.append(str(x["hits"]))
            short.append(_row(label, *cols, "—" if controls else ", ".join(hits)))
    return [*layouts, "", *short]


def _cell(panel, name):
    x = panel["contrasts"].get(name)
    if x is None:
        return "—"
    return _counts(x["greedy"]) + " · " + _counts(x["strict"])


def render(r):
    _check(r)
    four = r["four_record"]
    ce, unit, scaled = (four["scores"][f"P2 Product {v}"]["intact"]["greedy"] for v in s.LOSSES)
    decision = "met" if scaled > max(ce, unit) else "missed"
    text = [
        "# Does scaling the training contrast improve page comparison?", "",
        f"**P2 Product {decision} the primary criterion.** Scaled solved {scaled}/12 complete "
        f"layouts by greedy decoding, Unit solved {unit}/12 and CE solved {ce}/12.", "",
        "The primary comparison uses full-vocabulary greedy decoding. "
        "A complete layout requires 16 correct answers. The secondary strict rule requires "
        "all 16 binary margins to favor the correct answer, with ties counted as failures.", "",
        "P1 uses one state transition and P2 uses two. Product adds a comparison between pages. "
        "CE uses vocabulary loss alone. Unit and Scaled add a centered contrast during training. "
        "Unit fixes temperature at one. Scaled uses the detached spread with a floor of 0.001.", "",
        "Scaled must solve strictly more layouts than CE and Unit separately. "
        "Scaled alone counts layouts it solved while both alternatives failed. Paired counts give "
        "both successful, left only, right only and neither, in that order.", "",
        _title("Reader", "Rule", "CE", "Unit", "Scaled", "More than both?", "Scaled alone",
               "Scaled vs CE", "Scaled vs Unit"),
    ]
    for reader in s.READERS:
        for rule in s.RULES:
            ce, unit, scaled = (four["scores"][f"{reader} {v}"]["intact"][rule] for v in s.LOSSES)
            q = four["questions"][reader][rule]
            need(q["more_than_both"] is (scaled > max(ce, unit))
                 and type(q["scaled_only"]) is int and 0 <= q["scaled_only"] <= scaled)
            pairs = [_counts(four["contrasts"][f"{reader} Scaled - {reader} {v}"][rule])
                     for v in ("CE", "Unit")]
            text.append(_row(reader, rule, ce, unit, scaled, "yes" if q["more_than_both"] else "no",
                             q["scaled_only"], *pairs))
    if not any(x["intact"]["greedy"] for x in four["scores"].values()):
        text.extend(["", "No intact fit solved a complete layout by greedy decoding. "
                     "A two-record gain alone leaves the hypothesis unresolved."])
    text.extend([
        "", "## Answers at the final update", "",
        "The four-record task crosses 12 layouts with four queries and four assignments at "
        "1,280 tokens. Each fixed query or archive requires four correct answers. The two-record "
        "table reports correct answers out of 96 and complete greedy and strict quartets out of "
        "24 at each length. Hits require both requested pages. Misses stay in the scores.", "",
        *_outcomes(r, False), "",
        "The four-record feedback check was unavailable for plain P2 trained with CE. "
        "The two-record check is available.", "",
        "<details><summary>Controls at the same fitted weights</summary>", "",
        "Residual off removes only the Product term. The Product feedback check restores that term. "
        "Hits are shown for intact readers only.", "",
        *_outcomes(r, True), "", "</details>", "",
        "<details><summary>Matched differences by loss, reader and control</summary>", "",
        "Each cell gives paired greedy and strict counts, separated by a dot. The joint unit is a "
        "layout for four records and a background for two records. A dash marks an unavailable "
        "comparison. The aggregate includes differences in correct counts and NLL, plus matched "
        "changes from 640 to 1,280 on the same backgrounds.", "",
        _title("Left vs right", "Four records", "Two records at 640", "Two records at 1,280"),
    ])
    for pair in s.comparisons(False):
        key = s.pages.name(*pair)
        text.append(_row(key.replace("_", " "), _cell(four, key),
                         *(_cell(r["two_record"][n], key) for n in ("640", "1280"))))
    text.extend([
        "", "</details>", "", "## Training diagnostics", "",
        "All 12 CPU fits used the same 58,851 starting parameters and seed 42. CE, auxiliary loss "
        "before weighting, temperature and signed margin average updates 161–192. Clip counts "
        "use gradient norms above one. Below floor counts Scaled updates with spread below 0.001. "
        "Counts cover all 192 updates. The aggregate records each 32-update block. "
        "CE fits have no auxiliary log.", "",
        _title("Fit", "CE", "Auxiliary", "Temperature", "Signed margin", "Clips", "Below floor",
               "Misses /768", "Max control error"),
    ])
    for fit in s.FITS:
        t = r["training"][fit]
        last = t["blocks"][-1]
        values = [f"{last[k]:.6g}" if k in last else "—"
                  for k in ("ce", "auxiliary", "temperature", "signed")]
        floor = sum(x["floored"] for x in t["blocks"]) if "floored" in last else "—"
        error = max(*t["max_error"].values(), *t["binding_error"].values())
        text.append(_row(fit, *values, t["clipped"], floor, t["misses"], f"{error:.4g}"))
    text.extend(["", "These reused generated layouts support descriptive comparisons only. "
                 "Counting can solve the two-record task. Ordinary text does not automatically "
                 "provide matched training quartets. These results cannot establish language gains, "
                 "524K recall or a speedup, and do not select a model for scaling."])
    return "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(s.pages.read(args.aggregate, args.sha256)))
