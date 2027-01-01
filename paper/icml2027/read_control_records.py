"""Reconcile an inference intervention and two separate generated equality controls."""

import sys
from math import isclose, log

from cycle_four_records import BASE, ROOT, need

sys.path.insert(0, str(BASE))
try:
    import endpoint_correction as correction
    from pair_access import table as access
    from pair_probability import table as probability
finally:
    sys.path.pop(0)

ARTICLE = ROOT / "results/read_controls.tex"
FIXED = "endpoint_correction/evidence/F2.json"
ONCE = "pair_access/result.json"
PASS = "pair_probability/result.json"
WINDOW = "window_gain/evidence/windows-11778.json"
BOUNDARY = "boundary_snapshot/evidence/F2-11778.json"
SOURCES = {
    FIXED: "a36c4b258ffcc1525bf0d637df8d8bd399e7795835b9610798f4ccbae0fd4e38",
    ONCE: "56e37c5ae10e354f42188421403e74e16c783df5fa778f5b5990f7f35d329856",
    PASS: "537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8",
}
SHARED = {
    WINDOW: "c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776",
    BOUNDARY: "e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623",
}
VIEWS = {
    "binding": "Original",
    "fresh": "Fresh",
    "common": "Move together",
    "split": "Move apart",
    "unseen": "Unseen values",
    "distractors": "Distractors",
}


def load():
    records = {k: correction.fetch(BASE / k, h) for k, h in (SOURCES | SHARED).items()}
    correction.validate(records[FIXED])
    access.verify(records[ONCE])
    # Replays generated layout, lexical selection and feature counts without fitting.
    probability.verify(records[PASS])
    return records


def close(a, b):
    need(isclose(a, b, rel_tol=0, abs_tol=2e-12))


def estimate(row):
    lo, hi = row["ci95"]
    need(lo < 0 < hi)
    return rf"\({row['mean']:+.6f}\,[{lo:+.6f},{hi:+.6f}]\)"


def intervention(data):
    d, w, b = data[FIXED], data[WINDOW], data[BOUNDARY]
    h, p = d["header"], w["results"]["ordinary"]
    need(h["arm"] == b["arm"] == "F2" and h["boundary"] == SHARED[BOUNDARY]
         and h["source"] == b["sidecars"]["development"]
         and h["checkpoint"] == w["readers"]["F2"]["checkpoint"] == b["checkpoint"]
         and w["split"] == "development" and w["positions"] == b["positions"] == 10**10
         and w["step"] == b["step"] == h["step"] == 11778
         and w["seed"] == b["seed"] == h["seed"] == 42
         and p["cases"] == h["cases"] and p["cap"] == 16384
         and p["documents"] == p["suffix"] == 256)
    nll = p["metrics"]["nll"]
    summary = d["summary"]
    gains = summary["gains"]
    for width, view in (("short", "4k"), ("long", "full")):
        drift, scores = d["drift"][width], summary["losses"][width]
        close(drift["training_report"], nll["F2_" + view]["mean"])
        close(drift["cpu_minus_report"], scores["live"]["mean"] - drift["training_report"])
        effects = gains[width]
        close(effects["total"]["mean"], scores["neither"]["mean"] - scores["live"]["mean"])
        close(effects["total"]["mean"], sum(effects[k]["mean"]
                                            for k in ("state", "bias", "interaction")))
    long = gains["long"]["total"]
    change = gains["change"]["total"]
    close(change["mean"], long["mean"] - gains["short"]["total"]["mean"])
    need(long["positive"] + long["negative"] == 256 and long["tied"] == 0)
    for term in ("state", "bias"):
        lo, hi = gains["long"][term]["ci95"]
        need(lo < 0 < hi)
    shift = d["drift"]["long"]["cpu_minus_report"]
    need(abs(shift) > abs(long["mean"]))
    return rf"""\subsection{{Second-query correction and raw-page access}}
\label{{app:read-controls}}
\paragraph{{Second query at fixed weights.}}
We froze F2 after 10B positions. At each block we kept the first
query and selected pages fixed and switched the second query's
state and pointer-bias corrections independently. We scored
the same final 256 tokens in each of 256 development documents
using CPU BF16. At 16K, loss with both corrections off minus
loss with both on was {estimate(long)} nats per token.
Correction helped {long['positive']} documents and hurt {long['negative']}.
The 16K effect minus the 4K effect was {estimate(change)}.
At 16K the intervals for each correction alone also spanned zero.
With direct copying disabled, the loss difference for both
corrections together was {estimate(gains['long']['no_pointer'])}.
Brackets show pointwise 95\% bootstrap intervals from 10,000 paired
resamples of whole documents within four domains at one seed.
The corrected 16K CPU mean differed from its GPU counterpart by
\({shift:+.6f}\), larger in magnitude than the estimated effect.
This comparison leaves open how training with two queries changed
the weights (Table~\ref{{tab:query}}).
"""


def page_controls(data):
    first, fit = data[ONCE], data[PASS]
    need(all(first[k] == fit[k] for k in ("seed", "two", "four")))
    for r in (first, fit):
        need(r["generated"] is True and r["select"] is False
             and r["fitting"]["both_pages"] == r["fitting"]["rows"] == 768)
        need(all(r["panels"][k]["both_pages"] == r["panels"][k]["rows"] == 192
                 for k in VIEWS if k in r["panels"]))
    scores = first["panels"]["binding"]["scores"]
    pair, add = scores["pair"], scores["add_shared"]
    need(pair["correct"] == 192 and add["correct"] == 96
         and add["strict"] == 0 and pair["nll"] > add["nll"])
    for which in ("first", "second"):
        close(scores["pair_drop_" + which]["nll"], log(96))
    heads = fit["fitting"]["heads"]
    need(all(h["updates"] == 192 for h in heads.values()))
    need([heads[k]["work"]["visits"] for k in ("aligned", "cross")] == [16*768, 256*768])
    rows = []
    for key, label in VIEWS.items():
        block = fit["panels"][key]
        model = block["scores"]
        gain = block["contrasts"]["add_minus_aligned"]
        close(gain["mean"], model["add"]["nll"] - model["aligned"]["nll"])
        need(gain["tied"] == 0 and gain["positive"] + gain["negative"] == 12
             and model["add"]["strict"] == 0 and model["add"]["correct"] == 96)
        if key in ("split", "unseen"):
            need(gain["negative"] == 12 and model["aligned"]["correct"] == 96)
        if key in ("binding", "fresh", "common"):
            need(gain["positive"] == model["aligned"]["complete"] == 12)
        cells = [label] + [f"{model[k]['nll']:.4f}" for k in ("add", "aligned", "shifted", "cross")]
        cells.extend([rf"\({gain['mean']:+.4f}\)", str(gain["positive"]),
                      str(model["aligned"]["complete"]), str(model["cross"]["complete"])])
        rows.append(" & ".join(cells) + r" \\")
    return rf"""
\paragraph{{Equality from raw pages.}}
In a separate generated task, small 96-way classifiers bypassed the
neural reader and decoder. Given two names, they predicted whether
the named values matched. Lexical lookup found both 16-token pages
on every row. After one full-batch update, an aligned classifier
ranked every original answer first yet incurred {pair['nll']:.3f}
nats per answer. An additive classifier pooling across slots scored
{add['nll']:.3f} despite tying the two answer logits.
Hiding either page made the pair classifier uniform by construction.

We then fit fresh classifiers on the same 768 examples in 192
updates, with intercepts and normalized feature counts.
The additive head counts individual tokens. The aligned head
pairs tokens at matching offsets. The shifted head first rotates
the second page by one slot. The cross head uses all 256 pairs (Table~\ref{{tab:raw-pages}}).

\begin{{table}}[!ht]
\caption{{Generated four-record inputs of 1,280 tokens. Losses are nats
per answer. Gain is additive minus aligned loss. Wins count layouts
with lower aligned loss. Complete requires all 16 answers correct
across four assignments and four questions. Each count is out of 12.}}
\label{{tab:raw-pages}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{4}}{{c}}{{Loss}} & & & \multicolumn{{2}}{{c}}{{Complete}} \\
\cmidrule(lr){{2-5}}\cmidrule(l){{8-9}}
Condition & Additive & Aligned & Shifted & Cross & Gain & Wins & Aligned & Cross \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

The primary comparison used the original layouts, which had
appeared in earlier diagnostics.
The other rows reuse the same 12 fresh layouts. Moving both
values to a common new slot preserved aligned features.
Separating them or introducing unseen value IDs reduced aligned
accuracy to half and reversed the loss advantage on every layout.
Distractors inserted both familiar values on each page.
Memorizing familiar value pairs could explain the successes.
These comparisons share layouts and a single seed.
The aggregates lack layout-level dispersion for intervals.
They cannot establish transfer to language modeling or a speed gain.
"""


def render(data):
    return intervention(data) + page_controls(data)


def verify():
    need(ARTICLE.read_text() == render(load()))


if __name__ == "__main__":
    print(render(load()), end="")
