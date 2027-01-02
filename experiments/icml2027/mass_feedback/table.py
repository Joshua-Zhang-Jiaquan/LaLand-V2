"""Render aggregate evidence without exposing document or token predictions."""

from argparse import ArgumentParser
from pathlib import Path

from history_strata import GROUPS
from relay_pair.ingest import pinned
from width_trial import _DOMAINS
from .collect import DESIGN, PIN
from .groups import require
from .replay import READERS, PAIRS
from .state import POLICIES

LABEL = {"contextual": "Contextual", "context_alternative": "Separate"}
NAME = dict(original="Original", static="Static tree", listed="Listed", novel="Novel", tree="Tree")


def number(x):
    return "—" if x is None else f"{x:.6f}"


def intervals(r, k):
    return "[" + ", ".join(number(x) for x in r[k]) + "]"


def report(data, timings):
    for field in ("receipt", "source", "design", "frozen"):
        require(data[field] == timings[field], "timing panel mismatch")
    require(data["design"] == DESIGN and data["frozen"] == PIN, "evidence mismatch")
    result = data["comparison"]
    levels, effects = result["levels"], result["effects"]
    require(result["targets"] == 16384 and result["documents"] == 64
            and result["draws"] == 20000 and result["seed"] == 177313, "changed protocol")
    order = [(reader, p) for reader in READERS for p in POLICIES]
    require([(x["reader"], x["policy"]) for x in levels] == order
            and [(x["reader"], x["policy"]) for x in timings["clocks"]] == order
            and [(x["reader"], x["left"], x["right"]) for x in effects]
            == [(r, a, b) for r in READERS for a, b in PAIRS], "missing comparisons")
    lines = ["# Causal odds adjustments on the 16K panel"]
    add = lines.append

    def table(names):
        add("")
        add("| " + " | ".join(names) + " |")
        add("|" + "|".join(["---"] * len(names)) + "|")

    def row(*entries):
        add("| " + " | ".join(number(x) if type(x) is float else str(x) for x in entries) + " |")

    def pair(e):
        return LABEL[e["reader"]], NAME[e["left"]], NAME[e["right"]]

    add("")
    add("64 reused documents, 256 predictions each. Lower loss and higher top one are better. "
        "Only accepted outcomes since the first scored position update a state. "
        "Separate uses the alternative address scores.")
    add("")
    add("## Absolute scores")
    add("")
    add("Observed first appearances account for " + number(100*result["observed_novelty"]["mean"])
        + "% of targets. The unseen column gives predicted probability in percent. "
        "Between-group loss plus within-group loss equals total loss. All losses are in nats.")
    table(["Source", "Policy", "Loss", "Top one (%)", "Between", "Within", "Unseen (%)",
           "Loss on unseen", "State bytes"])
    for v in levels:
        row(LABEL[v["reader"]], NAME[v["policy"]], v["loss"]["mean"], v["points"]["mean"],
            v["between"]["mean"], v["conditional"]["mean"], 100*v["novelty"]["mean"],
            v["unseen_loss"], v["state_bytes"])
    add("")
    add("## Decisions from the stated thresholds")
    table(["Source", "Useful Tree vs Original", "Improves over Static tree"])
    for r in READERS:
        decision = result["verdicts"][r]
        row(LABEL[r], *("Yes" if decision[k] else "No" for k in ("useful_tree", "adaptation")))
    for k, what in (("loss", "Loss reduction in nats"), ("points", "Top-one increase in percentage points")):
        add("")
        add("## " + what)
        add("")
        add("Positive means the right policy improves on the left. The simultaneous intervals "
            "cover all ten comparisons for this metric. Fixed contrasts remain descriptive.")
        table(["Source", "Left", "Right", "Gain", "Pointwise 95%", "Simultaneous 95%",
               "Fixed", *_DOMAINS])
        for e in effects:
            q = e[k]
            row(*pair(e), q["mean"], intervals(q, "pointwise"), intervals(q, "simultaneous"),
                "Yes" if q["descriptive"] else "No", *(q["domains"][d] for d in _DOMAINS))
    add("")
    add("## Corrections and history")
    add("")
    add("The four contributions sum to the overall loss gain. The last column instead divides "
        "by the number of previously unseen targets. The short boundary is 4K including "
        "the 256 scored tokens. The most recent previous occurrence sets the category.")
    table(["Source", "Left", "Right", "Corrections", "Regressions", "Older only",
           "Retained prompt", "Suffix", "Unseen", "Per unseen"])
    for e in effects:
        row(*pair(e), e["corrected"], e["regressed"],
            *(e["history"][k]["contribution"] for k in GROUPS), e["history"]["unseen"]["inside"])
    add("")
    add("## Maximum excess loss by sequence")
    add("")
    add("Excess is cumulative adjusted loss minus cumulative original loss. The prefix "
        "maximum includes every nonempty scored prefix. A fixed prior reapplied at each token "
        "has no document-level guarantee of this form.")
    table(["Source", "Policy", "Prefix maximum", "At 256", "Bound"])
    for v in levels:
        row(LABEL[v["reader"]], NAME[v["policy"]], v["max_prefix_excess"],
            v["max_document_excess"], number(v["upper_bound"]))
    add("")
    add("## State update timings")
    add("")
    add("Five complete process CPU sweeps in microseconds per token. The rows "
        "include state construction, reading grouped inputs, prediction and update. "
        "Delta subtracts the Original adapter. No model execution, search, or forecast "
        "extraction enters this clock. These are development timings on prepared arrays.")
    table(["Source", "Policy", "Mean", "Median sweep", "90th percentile", "Delta"])
    for v in timings["clocks"]:
        require(v["documents"] == 64 and v["targets"] == 16384, "bad timing sample")
        row(LABEL[v["reader"]], NAME[v["policy"]], v["mean_us"], v["median_us"], v["p90_us"], v["delta_us"])
    add("")
    add("Intervals use 20,000 document bootstrap draws stratified by the four domains. "
        "Seed 177313 is shared across policies. Resampling holds the fitted readers and "
        "the development history fixed.")
    return "\n".join(lines) + "\n"


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("comparison", type=Path)
    p.add_argument("sha256")
    p.add_argument("timings", type=Path)
    p.add_argument("timing_sha256")
    a = p.parse_args()
    print(report(pinned(a.comparison, a.sha256), pinned(a.timings, a.timing_sha256)), end="")


if __name__ == "__main__":
    main()
