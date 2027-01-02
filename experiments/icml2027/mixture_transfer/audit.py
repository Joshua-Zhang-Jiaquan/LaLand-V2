"""Verify the training-selected mixture and the released aggregate comparisons.

The bootstrap limits and unadjusted probabilities are supplied statistics.
This program does not have access to the private document vectors.
"""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from context_trial.report import PIN, check
from . import mix_choice, combine

HERE = Path(__file__).resolve().parent
PICK = "d4a3c48e811deecaeb69c32b83500197413d8010f9e7122b053988e351603de3"
PRIMARY = "c2dc21a4d7e56a54bc4a93199d9858bdc3db6a87a83f8d78b4b070650cbc7a34"
HEADS = "edee89dad2d4765718821fb4d19e912b520d2dd0bcea37ddd0ca70cb17885bca"
DOMAINS = ("English", "Chinese", "Math", "QA")
ARM = "credit.final"
CHOSEN = ARM + ".constant2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    require(math.isclose(x, y, abs_tol=1.e-11, rel_tol=0.), "aggregate mismatch")


def read(name, pin):
    raw = (HERE / name).read_bytes()
    require(sha256(raw).hexdigest() == pin, "source changed")
    return json.loads(raw)


def convex(values, reader):
    curve = [values["contextual"], *(values[reader + "." + name] for name in combine.STATIC),
             values[reader + ".sparse"]]
    for a, b, c in zip(curve, curve[1:], curve[2:]):
        require(2*b <= a+c+1.e-11, "loss must be convex in mixture probability")
    return curve


def reconcile(selection, report, heads, earlier):
    require(report["selection"] == PICK and selection["identity"] == HEADS
            and report["id"] == selection["id"] and heads["params"] == 46338
            and set(heads["heads"]) == set(combine.ARMS), "wrong source or heads")
    require(report["group"] == "primary" and report["histories"] == 64
            and report["targets"] == 16384 and earlier["step"] == 11778
            and report["reference"] == earlier["archive"], "wrong panel")
    reference = check(earlier)
    validation = selection["validation"]
    pick = mix_choice.selected(validation)
    require(len(validation) == 137 and selection["n"] == 48*512 and pick == selection["policy"]
            and pick["candidate"] == CHOSEN == report["chosen"]
            and min(validation, key=validation.get) == CHOSEN, "selection mismatch")
    names, pairs = mix_choice.controls(pick)
    scores = report["means"]
    tests = report["comparisons"]
    require(len(names) == 28 and len(pairs) == 39 and list(names) == selection["controls"]
            and {k: list(v) for k, v in pairs.items()} == selection["comparisons"]
            and set(names) == set(scores) and set(pairs) == set(tests), "missing control")
    for name in mix_choice.EARLY:
        close(scores[name], reference["nll"][name])
    for source in combine.READS:
        convex(validation, source)
    convex(scores, ARM)
    adjusted = 0.
    for j, name in enumerate(sorted(pairs, key=lambda k: tests[k]["p"])):
        a, b = pairs[name]
        x = tests[name]
        require(set(x["domains"]) == set("0123") and 0. < x["p"] <= 1.
                and len(x["ci95"]) == 2 and all(map(math.isfinite, x["ci95"]))
                and x["ci95"][0] <= x["ci95"][1], "invalid reported statistics")
        close(x["p"]*100001, round(x["p"]*100001))
        adjusted = min(1., max(adjusted, x["p"]*(len(pairs)-j)))
        close(adjusted, x["holm"])
        close(min(1., 2.*adjusted), x["adjusted"])
        close(scores[b]-scores[a], x["mean"])
        close(mean(x["domains"].values()), x["mean"])
        sizes = [x[k] for k in ("wins", "ties", "losses")]
        require(all(type(t) is int and t >= 0 for t in sizes) and sum(sizes) == 64
                and x["without_best"] <= x["mean"] + 1.e-12, "invalid document counts")
        require(x["meets"] == (x["mean"] >= .01 and x["ci95"][0] > 0.
                               and x["adjusted"] < .05), "incorrect threshold decision")
    unresolved = [b for k, (a, b) in pairs.items() if a == CHOSEN and not tests[k]["meets"]]
    require(set(unresolved) == set(report["unresolved"]) and len(unresolved) == 9,
            "incorrect uncertainty list")
    return validation, scores, tests


def records():
    return (read("mix-choice.json", PICK), read("mix-primary.json", PRIMARY),
            read("mix-heads.json", HEADS), read("../context_trial/result.json", PIN))


def render():
    val, means, checks = reconcile(*records())
    lines = ["# One decoder with two external probability distributions", "",
             "## Fixed Credit fraction", "",
             "A 25% weight on Credit won the training-side selection. The lowest observed "
             "development loss occurred at 37.5%. The choice remains 25%.", "",
             "| Credit weight | Selection NLL | Development NLL |",
             "|---:|---:|---:|"]
    for j, (a, b) in enumerate(zip(convex(val, ARM), convex(means, ARM), strict=True)):
        lines.append(f"| {12.5*j:g}% | {a:.6f} | {b:.6f} |")
    lines += ["", "## All paired losses", "",
              "Positive values favor the left system. Intervals are pointwise. "
              "Adjusted probabilities account for all 39 comparisons and both planned groups.",
              "", "| Left | Right | Gain | 95% interval | Adjusted p | Wins / ties / losses | "
              "Omit best | Pass |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for k, v in checks.items():
        a, b = k.split(" vs ")
        lo, hi = v["ci95"]
        lines.append(f"| {a} | {b} | {v['mean']:.6f} | [{lo:.6f}, {hi:.6f}] | "
                     f"{v['adjusted']:.6f} | {v['wins']} / {v['ties']} / {v['losses']} | "
                     f"{v['without_best']:.6f} | {'Yes' if v['meets'] else 'No'} |")
    lines += ["", "## Gain by domain at the frozen weight", "",
              "Each domain contributes 16 documents. These averages are descriptive.",
              "", "| Comparator | " + " | ".join(DOMAINS) + " |", "|---|---:|---:|---:|---:|"]
    for k, v in checks.items():
        a, b = k.split(" vs ")
        if a == CHOSEN:
            lines.append("| " + b + " | " + " | ".join(
                f"{v['domains'][str(i)]:.6f}" for i in range(4)) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
