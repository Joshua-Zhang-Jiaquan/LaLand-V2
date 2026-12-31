"""Rebuild the anonymous index control, including its counterexample at equal budget."""

import json
from pathlib import Path
import math
from argparse import ArgumentParser
from hashlib import sha256
from cycle_four_records import ROOT, BASE, need, effect, equal

C, D, S, G, R = [
    p + "/evidence/step-11394.json"
    for p in (
        "cache_131",
        "dual_history",
        "strict_compare",
        "guard_replay",
        "guard_risk",
    )
]
SOURCES = {
    C: "597a6fc5503291b1e40caaa3a844d3c807acc2310d7b34901a598c36c21e3429",
    D: "67c866dce66097918c2ba10bc2b15f1f8e3001f5219dcdd3710dcd29e8edd9f9",
    S: "1151aedc9b43190144a7f0b5436588092175f6834f9c49bd9e72c3554101e25e",
    G: "006e9dfda36f00e354eedc3be1cd564df543845b1c6417790155aa995e2852cd",
    R: "8601b709ce6467910282474adf60eb1c084b1b8daf90301ecccd04fe00953ede",
}
TEX = ROOT / "results/guarded.tex"


def load():
    result = {}
    for key, pin in SOURCES.items():
        path = BASE / key
        need(path.is_file() and not path.is_symlink())
        data = path.read_bytes()
        need(sha256(data).hexdigest() == pin)
        result[key] = json.loads(data)
    return result


def control(effect):
    a, b = effect["ci95"]
    need(math.isfinite(a) and a <= effect["mean"] <= b and math.isfinite(b))
    need({*effect["by_domain"]} == {"en", "math"})
    equal(
        (effect["by_domain"]["en"] + 11 * effect["by_domain"]["math"]) / 12,
        effect["mean"],
    )
    need(effect["positives"] + effect["negatives"] + effect["ties"] == 36)


def consistency(items):
    need(set(items) == set(SOURCES))
    for k, v in items.items():
        need(
            v["arm"] == "F2"
            and v["seed"] == 42
            and v["split"] == ("training" if k in (C, D) else "training diagnostic")
            and [t["step"] for t in v["results"]] == [10882, 11394]
        )
        if k not in (C, D):
            need(v["eligible_for_selection"] is False)
        if k != R:
            need(v["primary"] == 11394)
    cache, dual, strict, guard, risk = [items[k] for k in (C, D, S, G, R)]
    need(cache["minimum_distance"] == dual["min_distance"] == 65537)
    need(dual["cache_131"] == strict["cache"] == guard["cache"] == SOURCES[C])
    need(guard["original"] == strict["parent"] == SOURCES[D])
    need(guard["parent"] == SOURCES[S] and risk["parent"] == SOURCES[G])
    equal(guard["excess_bound_nats"], math.log(2) / 4)
    for i in range(2):
        c, d, s, g = (
            v["results"][i]["comparisons"] for v in (cache, dual, strict, guard)
        )
        r = risk["results"][i]
        for entry in (c, d, s, g, r):
            need(
                entry["pairs"] == 36
                and entry["cluster_counts"] == {"en": 3, "math": 33}
                and entry["targets"] == 18432
            )
        for k in (c, d, s, g):
            need(k["draws"] == 10000 and k["seed"] == 42)
        need(
            r["recipients"] == 72 and max(r["max_sequence_error_nats"].values()) < 1e-9
        )
        for name in ("neural65", "neural131"):
            for k, tag in ((d, "original"), (s, "strict"), (g, "guarded")):
                scores = k["scores"][name]["over_buffer"]
                stats = k["recipient_risk"][name]
                evidence = r["scores"][name][tag]
                equal(scores["mean"], evidence["mean"])
                equal(-stats["mean_increase"], evidence["mean"])
                for key in (
                    "mean_positive_increase",
                    "max_positive_increase",
                    "regressions",
                    "recipients",
                ):
                    equal(stats[key], evidence[key])
                for key in ("ties", "positives", "negatives"):
                    need(evidence[key] == scores[key])
                control(scores)
            f = c["scores"][name]["posterior_length"]
            control(f)
            equal(f["mean"], -d["full_recipient_risk"][name]["mean_increase"])
            rr = r["scores"][name]
            gg = g["scores"][name]
            for field in (
                "swap",
                "reduced_harm",
                "over_full_budget",
                "over_strict_budget",
            ):
                control(gg[field])
            equal(
                gg["reduced_harm"]["mean"],
                rr["original"]["mean_positive_increase"]
                - rr["guarded"]["mean_positive_increase"],
            )
            for alt in ("full_budget", "strict_budget"):
                equal(
                    rr["guarded"]["mean"] - rr[alt]["mean"], gg["over_" + alt]["mean"]
                )
            bounded = rr["guarded"]
            need(
                0
                <= bounded["mean_positive_increase"]
                <= bounded["max_positive_increase"]
                <= math.log(2) / 1024 + 1e-12
            )
            need(0 < bounded["top_one_share"] <= bounded["top_three_share"] <= 1)
    native = g["scores"]["neural65"]
    need(guard["results"][-1]["decision"] == dict(joint=True, split_advantage=False))
    need(all(native[t]["ci95"][0] > 0 for t in ("over_buffer", "swap", "reduced_harm")))
    need(native["over_full_budget"]["ci95"][1] < 0)
    return c, d, s, g, r


def render(items):
    c, d, s, g, r = consistency(items)
    rules = [
        (
            "Full",
            c["scores"]["neural65"]["posterior_length"],
            d["full_recipient_risk"]["neural65"],
        )
    ]
    for label, data in (("Equal, full", d), ("Equal, strict", s), ("Guarded", g)):
        rules.append(
            (
                label,
                data["scores"]["neural65"]["over_buffer"],
                data["recipient_risk"]["neural65"],
            )
        )
    body = "\n".join(
        rf"{label} & {effect(v)} & {info['regressions']} & {info['mean_positive_increase']:.6f} \\"
        for label, v, info in rules
    )
    scores = g["scores"]["neural65"]
    p = r["scores"]["neural65"]["guarded"]
    matched = scores["over_full_budget"]
    lo, hi = matched["ci95"]
    need(p["median"] < 0 and p["mean_without_top_three"] > 0)
    return rf"""\subsection{{Does access to older exact matches help most histories?}}
\label{{app:guarded}}
We kept F2's neural computation fixed at 65K after 131K
training. We compared two exact continuation indices using
the same 36 pairs as Table~\ref{{tab:source-change}}. The
buffered predictor \(B\) keeps the last 65,792 positions and
\(F\) uses all 131,072. Each index includes the scored suffix,
appended only as its targets become visible. \(S\) uses a
distant match only when it extends the best buffered match
and exceeds four tokens. The indices share one ordered lookup.
Each supplies the continuation posterior in
Appendix~\ref{{app:reach}}.

An equal mixture assigns half the sequence probability to
\(B\) and half to \(F\) or \(S\). A guarded mixture instead
assigns \(\beta=2^{{-1/4}}\) to \(B\) and divides the rest
equally between \(F\) and \(S\). All predictions use weights
updated from the previous targets. Since its cumulative
probability is at least \(\beta\) times that of \(B\),
the guarded mixture loses at most a quarter bit against
\(B\) over any prefix of one continuation. Individual target
losses can increase by more.

\begin{{table}}[!ht]
\centering
\caption{{The baseline is \(B\). Gain is the reduction in
mean NLL. Worse counts histories with an increase among 72.
Harm averages the positive part of the increase in per-history
mean NLL across all 72. Units are nats per target.}}
\label{{tab:guarded}}
\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{lrrr}}
\toprule
Policy & Gain [95\%] & Worse & Harm \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}

Exchanging the distant text raised guarded loss by
{effect(scores["swap"])}. The three pairs with the largest
gains account for {100*p["top_three_share"]:.1f}\% of positive
pair gains. Excluding them leaves a mean gain of
{p["mean_without_top_three"]:.5f} and the median across the
original pairs is {p["median"]:+.5f}.

Keeping \(\beta\) fixed and allocating the remainder entirely
to \(F\) lowered loss relative to splitting by
\({-matched["mean"]:.7f}\;[{-hi:.7f},{-lo:.7f}]\).
Thus the mean gain over \(B\) does not demonstrate a benefit
from the stricter alternative. These exploratory comparisons
reuse training data and multiple related policies. Neither the
intervals nor the loss bound imply an advantage on new text.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
