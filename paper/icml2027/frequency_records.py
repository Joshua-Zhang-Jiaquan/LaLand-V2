"""Verify lexical frequency experiments using the public training aggregates alone."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/frequency.tex"
SOURCES = {
    "prefix_counts": "fb36caf8d1ecf769d1ab83a79b18f453a47d642aa69cc32ecd09915b2405f60b",
    "guarded_counts": "8ba6cac172f10b8dff97844d1ea17b37ac4fcc2c7f4f25033e33102dce35fbad",
}
DESIGNS = {
    "prefix_counts": "6ac8cf2e46df229cd10a88d4d0b9922bb7b87c8b1fae2e69f64b7a2b4f9036d4",
    "guarded_counts": "cfa84522cdcbe6af50c52ca3d8e8c72ff735299fecf09f80a0c5a70393ecbf7c",
}
GRID = [0.0, -0.5, 0.5, -1.0, 1.0]
ROWS = 3072
LINKED = 16384


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(root=INPUTS):
    records = {}
    for name, pin in SOURCES.items():
        design = (root / name / "DESIGN.md").read_bytes()
        need(sha256(design).hexdigest() == DESIGNS[name], "changed design " + name)
        blob = (root / name / "evidence.json").read_bytes()
        need(sha256(blob).hexdigest() == pin, "changed aggregate " + name)
        records[name] = json.loads(blob)
    return records


def count(x, limit):
    return type(x) is int and 0 <= x <= limit


def near(x, y):
    need(math.isfinite(x) and abs(x - y) < 5e-12, "inconsistent lexical loss")


def average(scores):
    common = scores["fallback"]["inactive"]
    for s in scores.values():
        need(s["inactive"] == common and min(s.values()) > 0, "changed fallback")
        near(s["all"], (s["active"] + 7 * common) / 8)


def provenance(prior, study):
    a, b = prior["source"], study["source"]
    for source, key in ((a, "prefix_counts"), (b, "guarded_counts")):
        need(
            source["design"] == DESIGNS[key]
            and source["split"] == "training"
            and source["neural_checkpoint"] is False
            and source["eligible_for_nomination"] is False
            and source["exploratory"] is True,
            "scope",
        )
    encoded = json.dumps(a, sort_keys=True, separators=(",", ":")).encode()
    need(
        b["precursor"] == sha256(encoded).hexdigest()
        and b["original_result"] == SOURCES["prefix_counts"]
        and a["selector"] == b["selector"]
        and a["lookup_gate"] == b["gate"]
        and a["width"] == 16384
        and a["theta"] == GRID
        and b["theta"] == -1
        and prior["consider_neural_check"] is False
        and study["four_negative_limits"] is True,
        "fixed procedures",
    )
    inv = study["inventory"]
    roles = ("fit", "cal", "out", "first", "second")
    pairs = {f"{x}_vs_{y}" for x, y in combinations(roles, 2)}
    need(
        set(inv["distinct"]) == set(roles)
        and all(v["row"] == 4096 for v in inv["distinct"].values())
        and set(inv["shared"]) == pairs
        and all(v == dict(row=0, doc=0, hash=0, prefix=0) for v in inv["shared"].values())
        and set(study["results"]) == set(b["packets"]) == {"first", "second"},
        "packet separation",
    )
    metrics = prior["fit"]["metrics"]
    average(metrics)
    for name, target in (("counts", -1), ("shuffle", 0)):
        scores = [metrics[f"{name}_{i}"]["all"] for i in range(len(GRID))]
        need(
            GRID[scores.index(min(scores))] == prior["fit"]["fitted"][name] == target
            and metrics["counts_0"] == metrics["shuffle_0"],
            "fitted exponent",
        )


def contrast(item, treatment, control):
    # Interval endpoints come from the sealed aggregate. Marginal means give the
    # paired estimate but cannot recover row-level resampling uncertainty.
    delta = treatment["all"] - control["all"]
    near(delta, item["change"])
    near(delta, (treatment["active"] - control["active"]) / 8)
    low, high = item["interval95"]
    better, worse = item["lower_loss"], item["higher_loss"]
    need(
        math.isfinite(low) and low <= delta <= high < 0
        and count(better, ROWS) and count(worse, ROWS) and better + worse <= ROWS,
        "paired loss summary",
    )
    return rf"\({1000*delta:.3f}\,[{1000*low:.3f},{1000*high:.3f}]\)"


def ordinary(data, guarded):
    need(
        data["rows"] == ROWS
        and data["blocks"] == ROWS * 8
        and data["tokens"] == ROWS * 256
        and data["active"] == data["blocks"] * 4
        and data["inactive"] == data["blocks"] * 28
        and data["draws"] == 10000
        and data["seed"] == 25094,
        "ordinary denominators or resampling",
    )
    s, pairs = data["scores"], data["paired"]
    key = "guarded" if guarded else "counts"
    arms = {"fallback", "native", "counts", "shuffle"}
    if guarded:
        arms = {"fallback", "native", "raw", "guarded", "shuffle"}
    need(set(s) == arms and set(pairs) == {"native", "shuffle"}, "lexical arms")
    average(s)
    if not guarded:
        need(
            s["shuffle"] == s["native"] and pairs["shuffle"] == pairs["native"],
            "fitted shuffle was original",
        )
    contrasts = [contrast(pairs[c], s[key], s[c]) for c in ("native", "shuffle")]
    worse = pairs["native"]["higher_loss"]
    need(2 * worse > ROWS, "row majority")
    return [
        f"{s['native']['all']:.6f}",
        f"{s[key]['all']:.6f}",
        contrasts[0],
        contrasts[1] if guarded else "---",
        f"{worse:,}",
    ]


TEMPLATE = r"""\section{Prefix frequency and the decision to copy}
\label{app:frequency}
Can prefix counts improve the standalone reader in
Appendix~\ref{app:placement}? We used unedited training data for this
exploratory comparison. At each block boundary let \(C_y\) count
earlier occurrences of ID \(y\) in the same row, excluding the query page
and both retrieved pages even if the reader drops one. Set
\(N=\sum_y C_y\) and \(V=248{,}070\). The shared lexical fallback is
\(b_y=(C_y+1/V)/(N+1)\).

\paragraph{Adjustment.}
For each of the first four slots, multiply each address weight by
\((1+C_y)^\theta\) for its ID and renormalize within each page to
preserve page mass. With the pooled ID mass \(A_y\) and total copy mass
\(M\) of Appendix~\ref{app:address}, score \((1-M/2)b_y+A_y/2\).
The remaining 28 slots use \(b_y\). All slots share the same prefix.
The original uses \(\theta=0\). A shuffle permutes counts across distinct
retained IDs once per block and leaves the fallback unchanged.

On a separate training packet we minimized suffix loss over
\(\{0,-0.5,0.5,-1,1\}\). Real counts selected \(-1\) and shuffled
counts selected zero, duplicating the original. On the previously
examined training packet the direct adjustment lowered mean lexical loss
but lost @prior_loss@ exact linked answers. We then fixed \(\theta=-1\) for
both real and shuffled counts on two new training packets. In each
slot where the standalone proposal or abstention changed, the guard
restored both pages' original weights before seeing any target.

\begin{table}[!ht]
\centering
\caption{Lexical negative log likelihood per token in nats. Changes are
rule minus control in thousandths of a nat, with paired 95\% percentile
intervals from 10,000 bootstrap resamples of whole rows within each
packet. The dash marks the duplicated control. The last column counts
rows where the rule raised loss relative to the original.}
\label{tab:frequency}
\small
\setlength{\tabcolsep}{3.2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Rule & Original & Rule NLL & Change vs.\ original & Change vs.\ shuffle & Rows worse\\
\midrule
@rows@
\bottomrule
\end{tabular*}
\end{table}

\paragraph{What the mean conceals.}
Each packet contributes the last 256 tokens of 3,072 ordinary rows
of length 16,384. On all three packets loss increased on most rows,
yet the mean fell (Table~\ref{tab:frequency}). Without the guard the two
later losses were @first_direct@ and @second_direct@. With real
counts the guard restored @first_restored@ and @second_restored@ of 98,304
active slots, respectively.

Each packet also contains 16,384 linked questions. The unrestricted
adjustment lost @first_loss@ and @second_loss@ exact answers on the two later
packets. All losses across the three packets were indirect answers,
with no offsetting wins. In the first replication, incorrect acceptances
rose from @base_errors@ to @direct_errors@ without restoration. The guard preserves
the original proposals and lookup decisions by design.

A 32-bit count per ID costs 992,280 bytes per stream. Each committed
block adds 32 increments. Adjusting the addresses adds up to 32 counter
reads and no further page search. Comparing proposals adds work. A neural
mixture can still change its top token. Measuring that effect and end-to-end
speed requires a separate experiment.
"""


def linked(data, guarded, labels):
    raw = "raw" if guarded else "counts"
    unchanged = ("guarded", "shuffle") if guarded else ("shuffle",)
    tasks = data["tasks"]
    need(
        set(tasks) == {"span", "update", "related", "math"}
        and data["labels"] == labels
        and data["first"]["scores"]["native"]["questions"] == 1024
        and data["all"]["scores"]["native"]["questions"] == LINKED,
        "linked coverage",
    )
    for cut in (data["all"], data["first"], *tasks.values()):
        scores, changes = cut["scores"], cut["vs_native"]
        native = scores["native"]
        n = native["questions"]
        need(
            set(scores) == {"native", raw, *unchanged}
            and set(changes) == {raw, *unchanged}
            and all(
                scores[k] == native and changes[k] == dict(losses=0, wins=0)
                for k in unchanged
            ),
            "proposal preservation",
        )
        for row in scores.values():
            need(
                all(count(z, n) for z in row.values())
                and row["questions"] == n
                and row["accepted_exact"] <= row["exact"]
                and row["accepted_exact"] + row["accepted_wrong"] <= row["complete"],
                "proposal accounting",
            )
        change = changes[raw]
        need(
            count(change["losses"], n)
            and change["wins"] == 0
            and native["exact"] - scores[raw]["exact"] == change["losses"],
            "unrestricted changes",
        )
    all_scores = data["all"]["scores"]
    for arm, values in all_scores.items():
        for field, value in values.items():
            need(sum(t["scores"][arm][field] for t in tasks.values()) == value, "task totals")
    losses = data["all"]["vs_native"][raw]["losses"]
    need(
        data["first"]["vs_native"][raw]["losses"] == 0
        and losses == tasks["related"]["vs_native"][raw]["losses"]
        and sum(t["vs_native"][raw]["losses"] for t in tasks.values()) == losses,
        "linked losses by task",
    )
    return losses


def restorations(packet):
    for scope, n in (("linked", 4 * LINKED), ("ordinary", 32 * ROWS)):
        reversions = packet[scope]["reverts"]
        need(
            set(reversions) == {"guarded", "shuffle"}
            and all(count(v, n) and v > 0 for v in reversions.values())
            and packet["linked"]["slots"] == 4 * LINKED,
            "restored slots",
        )
    return packet["ordinary"]["reverts"]["guarded"]


def build(records):
    need(set(records) == set(SOURCES), "study roster")
    direct, guarded = records["prefix_counts"], records["guarded_counts"]
    provenance(direct, guarded)
    rows = []
    values = {}
    names = (("prior", "Direct"), ("first", "Guard 1"), ("second", "Guard 2"))
    for i, (key, label) in enumerate(names):
        d = direct if not i else guarded["results"][key]
        fields = ordinary(d["ordinary"], bool(i))
        rows.append(" & ".join([label, *fields]) + r"\\")
        labels = guarded["source"]["packets"][key]["labels"] if i else 64302
        values[key + "_loss"] = linked(d["linked"], bool(i), labels)
        if i:
            values[key + "_restored"] = restorations(d)
            values[key + "_direct"] = f"{d['ordinary']['scores']['raw']['all']:.6f}"
    first = guarded["results"]["first"]["linked"]["all"]["scores"]
    values["base_errors"] = first["native"]["accepted_wrong"]
    values["direct_errors"] = first["raw"]["accepted_wrong"]
    need(values["direct_errors"] > values["base_errors"], "erroneous acceptances")
    values["rows"] = "\n".join(rows)
    need(set(re.findall(r"@([a-z_]+)@", TEMPLATE)) == set(values), "missing frequency field")
    return re.sub(r"@([a-z_]+)@", lambda m: str(values[m[1]]), TEMPLATE)


def verify():
    text = build(read())
    need(text == TEX.read_text(), "frequency appendix drift")
    return text


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(build(read()))
    verify()
    print("Verified lexical frequency changes and three linked comparisons")
