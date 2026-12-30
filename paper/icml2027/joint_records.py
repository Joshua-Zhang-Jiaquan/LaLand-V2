"""Cross-check the development switch and phrase intervention with public totals."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SCREENS = REPO / "results/icml2027/screens"
SOURCES = {
    "joint-direct.json": "5d8f9713d3bad3cc319067a1029b84377fdf1847895f9143e655e3aea86921d1",
    "phrase-natural.json": "67274caa87f44aa7c33afa6636108585552612b5991b69e7f3ce6c5b70bf6b55",
    "joint-generation.json": "f1172c2b0ac746eb3e0d4e246f05d945c7ce29ca8d037739af6a54406b9a97c4",
    "joint-text.json": "8c7af900d50d264003734efeff2410e919c7e561848bad4fdfbaec0d6d8b914b",
    "phrase.json": "bb6fbaa13d726512b250dd55aa90aa4737762c501d999b6bf480165a86ac604e",
}
LABELS = {
    "lexical_neural": "Lexical",
    "always": "Protected + IDs",
    "lookup": "Protected + lookup",
    "joint": "Joint",
}
TEX = ROOT / "results/joint.tex"
PHRASE = ROOT / "results/phrase.tex"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def load():
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from route_results import report, release

        release.load()
        from phrase_results import report as phrases, natural as transfer

        need(report.review(), "joint criteria changed")
        phrases.load()
        transfer.load()
    finally:
        sys.path.pop(0)
    out = {}
    for name, pin in SOURCES.items():
        raw = (SCREENS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin, name)
        out[name] = json.loads(raw)
    return out


def render(d):
    g, t = (d["joint-" + k + ".json"] for k in ("generation", "text"))
    for doc in (g, t):
        s = doc["source"]
        need(
            s["eligible_for_nomination"] is False
            and s["scheduled_training"] is False
            and s["split"] == "development"
            and s["exploratory"] is True
            and doc["development_component_passed"] is True,
            "scope or status changed",
        )
    execution = d["joint-direct.json"]["execution"]
    run = execution["overall"]
    expected = g["results"]["totals"]
    need(
        execution["passed"] is True
        and run["queries"] == sum(x["queries"] for x in expected.values()) == 752
        and run["mismatched_queries"] == 0
        and run["max_causal_nll_error"] == run["max_first_nll_error"] == 0
        and run["bank_preparations"] == run["index_queries"] == run["queries"]
        and run["pointer_extra_lookups"] == run["queries"]
        and all(
            execution[k][v] == x["joint_" + v]
            for k, x in expected.items()
            for v in ("first", "exact")
        ),
        "direct execution changed",
    )
    linked = g["results"]["linked"]
    tasks = {k: r["counts"] for k, r in linked["tasks"].items()}
    net = g["results"]["single"]["net"]["counts"]
    totals = g["results"]["totals"]["linked"]
    cells = linked["overall"]["metrics"]
    text = t["results"]
    rows = []
    for arm, label in LABELS.items():
        a, b = (totals[arm + "_" + name] for name in ("exact", "first"))
        for metric, total in (("exact", a), ("first", b)):
            need(
                total == sum(v[arm + "_" + metric] for v in tasks.values())
                and total / 512 == cells[metric]["cells"][arm]["estimate"],
                "linked counts",
            )
        answer = cells["causal_nll"]["cells"][arm]["estimate"]
        short, long = (text[n]["full"]["cells"][arm]["estimate"] for n in ("4096", "16384"))
        rows.append(rf"{label} & {a} & {b} & {answer:.3f} & {short:.4f} & {long:.4f} \\")
    gain = g["results"]["reproduction"]
    task = {k: v["joint_exact"] - v["lexical_neural_exact"] for k, v in tasks.items()}
    need(
        gain["queries"] == 512
        and gain["documents"] == 32
        and gain["losses"] == 0
        and gain["wins"]
        == sum(task.values())
        == totals["joint_exact"] - totals["lexical_neural_exact"]
        and task["span"] == task["math"] == 0
        and gain["estimate"] == gain["wins"] / 512
        and net["queries"] == 40
        and net["joint_net_exact"] == net["lexical_neural_net_exact"]
        and totals["accepted"] == gain["accepted"] == sum(v["accepted"] for v in tasks.values()),
        "task attribution",
    )
    gap = cells["causal_nll"]["contrasts"]["joint_minus_lookup"]
    diff = totals["joint_exact"] - totals["lookup_exact"]
    need(diff > 0 and gap["estimate"] > 0 and gap["ci95"][0] > 0, "likelihood distinction")
    change = text["4096"]["full"]["contrasts"]["joint_minus_lexical_neural"]
    long = text["16384"]["full"]["contrasts"]["joint_minus_lexical_neural"]
    need(
        long["estimate"] == 0
        and long["ci95"] == [0.0, 0.0]
        and change["ci95"][0] == 0
        and math.isclose(
            change["estimate"],
            text["4096"]["full"]["cells"]["joint"]["estimate"]
            - text["4096"]["full"]["cells"]["lexical_neural"]["estimate"],
            abs_tol=1e-12,
        )
        and t["execution"]["max_block_nll_error"] == 0,
        "ordinary costs",
    )
    joined = "\n".join(rows)
    return rf"""\paragraph{{Switching the neural pages as well.}}
We also used the fixed lookup to choose which two pages to read.
On acceptance the joint rule uses the protected pair and mixes
in the ID reader. On rejection it restores the lexical pair
and uses only the neural prediction. This exploratory comparison
recombines recorded outcomes on the same development documents
(Table~\ref{{tab:joint}}). Direct CPU generation in BF16 on all
{run['queries']} prompts ({execution['linked']['queries']} linked and {execution['single']['queries']} single-key presentations)
reproduced the page choices, correctness indicators and both measured
losses exactly. Each prompt needed one bank and an extra pointer
lookup. This check cannot establish a latency gain or identical
incorrect completions.

\begin{{table}}[!ht]
\caption{{Joint decision on the lexical checkpoint. Exact and first-ID
counts use 512 linked queries. Answer loss weights the {totals['answer_tokens']:,}
scored tokens equally. The final columns give ordinary suffix
loss at 4K and 16K. All losses are nats per token.}}
\label{{tab:joint}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{lrrrrr}}
\toprule
Rule & Exact & First & Answer & 4K & 16K \\
\midrule
{joined}
\bottomrule
\end{{tabular}}
\end{{table}}

The joint rule accepted {gain['accepted']} linked queries. Relative to the lexical
checkpoint it gained {gain['wins']} exact answers and lost none, a change
of {100*gain['estimate']:.2f} points [{100*gain['ci95'][0]:.2f}, {100*gain['ci95'][1]:.2f}].
Of these gains, {task['related']} involved indirect lookups and {task['update']} involved
updates. Net original single-key recovery stayed at {net['joint_net_exact']} of 40.
Compared with keeping the protected pair on rejection, the joint
rule gained {diff} exact answers while increasing causal answer loss by
{gap['estimate']:.4f} [{gap['ci95'][0]:.4f}, {gap['ci95'][1]:.4f}]. Ordinary loss relative
to the lexical checkpoint increased by {change['estimate']:.7f}
[0, {change['ci95'][1]:.7f}] at 4K and was unchanged at 16K. This panel
reuses previously observed question formats. Independent layouts
and a fresh sample would be needed to assess transfer.
"""


def natural(d):
    doc = d["phrase-natural.json"]
    r = doc["results"]
    p = r["primary"]
    cells = r["lengths"]["16384"]["overall"]["arms"]
    a, b = (cells[k]["counts"] for k in ("P0R0", "P1R0"))
    delta = {}
    for length, group in r["lengths"].items():
        arms = group["overall"]["arms"]
        delta[length] = arms["P1R0"]["counts"]["four"] - arms["P0R0"]["counts"]["four"]
    need(
        doc["source"]["language_model"] is False
        and doc["source"]["eligible_for_nomination"] is False
        and doc["source"]["split"] == "development"
        and p == r["lengths"]["16384"]["contrasts"]["P1R0"]["all"]["lexical"]
        and p["n"] == 2048
        and p["gains"] - p["losses"] == b["lexical"] - a["lexical"] == p["delta"] * 2048
        and a["eligible"] == b["eligible"] == 105
        and p["ci95"][0] < 0 < p["ci95"][1]
        and delta == {"4096": -2, "16384": -1}
        and r["decision"]["replay_justified"] is False,
        "natural posting decision",
    )
    return rf"""
\paragraph{{Does the same posting help on ordinary text?}}
We fixed the lexical ranking and repeated the posting comparison
on eight suffix boundaries in each of 256 development documents.
At 16K, only {a['eligible']} of {p['n']:,} prefixes had an earlier page containing
both the last eight IDs and the next four true IDs in sequence.
We used the continuation only for grading. The new index retrieved
this evidence on {b['lexical']} queries versus {a['lexical']}, gaining {p['gains']} and losing {p['losses']}.
The change across all prefixes was {100*p['delta']:.3f} percentage points
\([{100*p['ci95'][0]:.3f},{100*p['ci95'][1]:.3f}]\) under paired document resampling.
Coverage of the next four IDs without a key requirement fell by
one query at 16K and two at 4K. We kept the original layout and
did not run a model with these postings.
"""


def phrase(d):
    doc = d["phrase.json"]
    source = doc["source"]
    need(
        source["split"] == "synthetic-development"
        and source["method_outputs"] == 60480
        and source["eligible_for_nomination"] is False
        and source["families"] == 16,
        "phrase scope",
    )
    r = doc["results"]
    p = r["primary"]
    cells = r["counts"]["direct"]["crowded"]
    orig, rank, posting, both = (cells[a] for a in ("P0R0", "P0R1", "P1R0", "P1R1"))
    work = r["work"]["crowded"]
    pct = 100 * (work["P1R0"]["lexical_updates"] / work["P0R0"]["lexical_updates"] - 1)
    need(
        p["n"] == p["gains"] == 720
        and p["losses"] == 0
        and p["ci95"] == [1.0, 1.0]
        and orig["lexical"] == rank["lexical"] == 0
        and posting["lexical"] == both["lexical"] == both["address_exact"] == 720
        and all(v["accepted"] == 0 for k in r["counts"].values() for v in k["crowded"].values())
        and all(v["protected"] == 0 for v in r["counts"]["indirect"]["crowded"].values())
        and all(v["lexical_bytes"] == 2 * 1048576 * v["cases"] for v in work.values()),
        "retrieval attribution",
    )
    return rf"""\paragraph{{An intact phrase under recent competition.}}
In a separate synthetic experiment we sampled 16 families of unique
IDs. Each direct example put an eight-ID key and a four-ID reply
on an earlier page. We used five reply offsets and nine query shifts
per family. We inserted 768 new pages immediately before the final
visible page. In one version, four recent pages repeated seven of
the eight key IDs. Each adjacent pair recurred at
least twice without an intact key. Keeping the two latest pages per
unigram and bigram then recovered the direct reply page in 0 of 720
queries, down from 720 with the neutral insertion. Giving exact
matches priority in reranking did not restore any missing page.

We instead replaced the second unigram posting with the latest
posting for each hashed eight-ID sequence. The direct index stayed
at 2\,MiB. Bucket-page updates rose by {pct:.0f}\%. Both rankings now
retained the reply in all 720 queries. All 16 families had the
same result. We chose the phrase width to match the generator.
The frozen gate accepted no proposal under this interference, and
the protected search recovered both pages of an indirect query in
zero cases. The result concerns candidate availability only.
""" + natural(
        d
    )


def verify():
    data = load()
    need(TEX.read_text() == render(data) and PHRASE.read_text() == phrase(data), "stale inserts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        records = load()
        TEX.write_text(render(records))
        PHRASE.write_text(phrase(records))
    verify()
