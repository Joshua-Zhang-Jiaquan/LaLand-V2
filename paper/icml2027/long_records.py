"""Check long training, the ordinary exposure and cost controls, and paired distance effects."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

from cycle_four_records import ARMS, BASE, ROOT, equal, estimate, effect, need, LANGS
import reach_records as previous

TEX = ROOT / "results/long_training.tex"
STEPS = (11002, 11008, 11136, 11264, 11392, 11394)
END = STEPS[-1]
W0 = "window_gain/evidence/windows-11002.json"
W = "window_gain/evidence/windows-11394.json"
D = "within_width/evidence/step-11394.json"
Q = "shared_stages/evidence/all-11394.json"
T = "terminal_cost/evidence/step-11394.json"
S = "source_131/evidence/step-11394.json"
CHANGE = "source_131/evidence/change-11394.json"
M = "wide_language/margin-11394.json"
A = "wide_language/evidence/all-11394.json"
FILES = (W0, W, D, Q, T, S, CHANGE, M, A)
SOURCES = {
    W0: "fa153f380c599bfdc27bcc1835cba314aa2ba4b26fd36f8dacfd6100121f3758",
    W: "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    D: "b37dcb52e36e8e2c554728ec2370487c966d23e43fe00cc4f0037f7869bc859d",
    Q: "27942ffe1dc242d74af05c2a193329386726150268798498e9bf8e8fb47d2682",
    T: "a26f269ec17099d23b0137fd8dc4ec070ac3e9313d1c6885620a84c7972620fd",
    S: "e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b",
    CHANGE: "a655343f8159305cd2d71da3965d5f8ec0152418a170bdf8124804ecc013b670",
    M: "72ff95856b97ae7271902bd742412b1e120b7c8e46622ce06e8dbcca590364f2",
    A: "77211a06eac2d5098e0d2cb8adff4a31b2f58932a1a5bb1568a0ef1a86626029",
}


def load():
    need(set(FILES) == set(SOURCES) and len(set(SOURCES.values())) == len(FILES))
    data = {}
    for name, pin in SOURCES.items():
        p = BASE / name
        need(p.is_file() and not p.is_symlink())
        blob = p.read_bytes()
        need(sha256(blob).hexdigest() == pin)
        data[name] = json.loads(blob)
    data[previous.S] = previous.load()[previous.S]
    return data


def position(step):
    return 6_778_774_528 + (step - 10882) * 2_097_152


def window(w, step):
    need(
        (w["split"], w["step"], w["seed"], w["cap"], w["positions"])
        == ("development", step, 42, 131072, position(step))
    )
    v = w["results"]
    need(v["draws"] == 10000 and set(w["readers"]) == set(ARMS))
    need(len({r["checkpoint"] for r in w["readers"].values()}) == 4)
    for name, n, width, domains in (
        ("ordinary", 256, 16384, ("english", "chinese", "math", "qa")),
        ("constructed", 40, 131072, LANGS),
    ):
        part = v[name]
        need((part["documents"], part["cap"]) == (n, width))
        values = part["metrics"]["nll"]
        for a in ARMS:
            for suffix in ("_4k", "_full", "_gain"):
                estimate(values[a + suffix], domains)
            equal(
                values[a + "_4k"]["mean"] - values[a + "_full"]["mean"],
                values[a + "_gain"]["mean"],
            )
        for family in "FH":
            key = family + "2_vs_" + family + "1"
            for suffix, sign in (("_full", -1), ("_gain", 1)):
                contrast = values[key + suffix]
                estimate(contrast, domains)
                equal(
                    contrast["mean"],
                    sign
                    * (
                        values[family + "2" + suffix]["mean"]
                        - values[family + "1" + suffix]["mean"]
                    ),
                )
    return v


def panels(data):
    w0, w, d, q, a = (data[k] for k in (W0, W, D, Q, A))
    old = window(w0, STEPS[0])
    new = window(w, END)
    need(
        (
            d["training_seed"],
            d["split"],
            d["cap"],
            d["profile"],
            d["step"],
            d["updates"],
        )
        == (42, "development", 131072, STEPS[0], END, 392)
    )
    need(d["additional_positions"] == position(END) - position(STEPS[0]))
    need(
        d["sources"]["profile"]["window_gain"] == SOURCES[W0]
        and d["sources"]["end"]["window_gain"] == SOURCES[W]
    )
    for panel in ("ordinary", "constructed", "injected"):
        need(old[panel]["cases"] == new[panel]["cases"] == d["cases"][panel])
    need(d["bootstrap"]["draws"] == q["draws"] == 10000)
    need(q["split"] == "development" and q["step"] == END and q["seed"] == 42)
    need(
        (q["documents"], q["bytes"], q["targets"]) == (16, 15312, 4096)
        and q["units"] == "bits per UTF-8 target byte"
    )
    need(a["results"]["cases"] == new["ordinary"]["cases"])
    need(tuple(r["arm"] for r in a["current"]["observations"]) == ARMS)
    for r in a["current"]["observations"]:
        arm = r["arm"]
        src = d["sources"]["end"]["readers"][arm]
        head = q["readers"][arm]["header"]
        h = head["identity"]
        need(w["readers"][arm]["reported_gate"] and not w["readers"][arm]["blocked"])
        need(
            src["checkpoint"]
            == w["readers"][arm]["checkpoint"]
            == r["sha256"]
            == h["checkpoint"]
        )
        need(src["boundary"] == r["boundary"] == head["boundary"])
        need(src["development"] == r["dev"])
        need(
            h["arm"] == arm
            and h["step"] == r["step"] == END
            and h["cycle"] == 4
            and h["seed"] == 42
            and h["positions"] == r["positions"] == position(END)
        )
        equal(new["ordinary"]["metrics"]["nll"][arm + "_full"]["mean"], r["nll"])
        movement = d["results"]["constructed"]["gain"]["readers"][arm]
        controls = d["results"]["revision"]["exact_controls"][arm]
        for panel, group in ((old, "profile"), (new, "end")):
            recall = panel["injected"]["arms"][arm]
            for key in ("exact", "removed", "unrelated", "net"):
                for tag in ("all", *LANGS):
                    count = recall[tag][key]
                    need(type(count) is int and 0 <= count <= recall[tag]["n"])
                    need(count == controls[key][tag][group])
                need(recall["all"][key] == sum(recall[l][key] for l in LANGS))
            equal(
                panel["constructed"]["metrics"]["nll"][arm + "_gain"]["mean"],
                movement[group]["mean"],
            )
        equal(
            movement["change"]["mean"],
            movement["end"]["mean"] - movement["profile"]["mean"],
        )
        y = new["injected"]["arms"][arm]["all"]
        need(y["n"] == 40 and 0 <= y["latest"] <= y["n"] - y["stale"] <= y["n"])
        equal(
            y["latest"] / 40,
            d["results"]["revision"]["latest"]["readers"][arm]["end"]["mean"],
        )
        g = q["readers"][arm]
        equal(
            g["gap"]["base"]["mean"],
            g["native"]["base"]["mean"] - q["qwen"]["base"]["mean"],
        )
    return new


def paired(o, d):
    m, t, a = (d[k] for k in (M, T, A))
    need(m["split"] == t["split"] == "development" and m["target"] == 0.005)
    need(m["cases"] == t["ordered"] == a["results"]["cases"])
    need(m["draws"] == t["draws"] == 10000 and m["seed"] == t["seed"] == 42)
    need(m["training_width"] == t["trained_width"] == 131072)
    need(m["primary_score_width"] == 16384 and m["short_width"] == 4096)
    need(m["documents"] == t["parents"] == 256 and tuple(m["steps"]) == STEPS)
    need(
        t["step"] == END
        and t["positions"] == position(END)
        and not t["primary"]
        and not t["eligible_for_selection"]
    )
    need(t["inputs"]["all-11394.json"] == SOURCES[A])
    for name, series in m["metrics"].items():
        need(name in ("absolute", "relative", "context") and series["critical"] > 0)
        for step, row in zip(STEPS, series["observations"], strict=True):
            need(row["step"] == step and row["se"] > 0)
            for sign, bound in zip((-1, 1), row["band95"], strict=True):
                equal(bound, row["estimate"] + sign * row["se"] * series["critical"])
    for f in "FH":
        term = f + "2_vs_" + f + "1"
        for key in ("credited_hours", "trainer_hours"):
            pair = t["results"][f][key]
            one, two = (t["costs"][str(END)][f + a][key] for a in "12")
            equal(pair["budget"], min(one, two))
            equal(pair["relative_overhead"], two / one - 1)
            same = pair["effects"]["same"]
            for metric, suffix in (("long", "_full"), ("context", "_gain")):
                equal(same[metric]["mean"], o[term + suffix]["mean"])
                for x, y in zip(
                    same[metric]["ci95"], o[term + suffix]["ci95"], strict=True
                ):
                    equal(x, y)
            equal(
                same["relative"]["mean"], same["long"]["mean"] / o[f + "1_full"]["mean"]
            )
            if f == "F":
                for name, metric in (
                    ("absolute", "long"),
                    ("context", "context"),
                    ("relative", "relative"),
                ):
                    item = m["metrics"][name]["observations"][-1]
                    equal(item["estimate"], same[metric]["mean"])
                    for x, y in zip(item["ci95"], same[metric]["ci95"], strict=True):
                        equal(x, y)
            if not pair["bracketed"]:
                need(set(pair["effects"]) == {"same"} and pair["caution"])
                continue
            need(sum(int(b["exact"]) for b in pair["brackets"].values()) >= 1)
            for arm, bracket in pair["brackets"].items():
                costs = [
                    t["costs"][str(bracket[s])][arm][key] for s in ("earlier", "later")
                ]
                z = bracket["later_weight"]
                need(0 <= z <= 1)
                equal((1 - z) * costs[0] + z * costs[1], pair["budget"])
            for j in ("before", "after", "interpolated"):
                score = pair["effects"][j]
                equal(
                    score["long"]["mean"],
                    score["one_long"]["mean"] - score["two_long"]["mean"],
                )
                equal(
                    score["relative"]["mean"],
                    score["long"]["mean"] / score["one_long"]["mean"],
                )
    return t["results"]["F"]


def distant(d):
    s0, s, delta = (d[k] for k in (previous.S, S, CHANGE))
    need(delta["split"] == "training" and delta["steps"] == [10882, END])
    need(delta["reports"] == [previous.SOURCES[previous.S], SOURCES[S]])
    need(delta["ordered_agree"] and s0["ordered"] == s["ordered"])
    b = s["binding"]
    need(b["arm"] == "F2" and b["seed"] == 42 and b["step"] == END)
    need(b["split"] == "training" and b["not_before"] == END + 1)
    need(b["trained"] == b["scored"] == 131072)
    need(b["checkpoint"] == d[W]["readers"]["F2"]["checkpoint"])
    need(s0["binding"]["gate_chains"]["F2"] == b["gate_chains"]["F2"][:-1])
    checks = [x["results"]["zero_control"] for x in (s0, s)]
    need(delta["results"]["controls"] == checks and all(x["exact"] for x in checks))
    for source in (s0, s):
        x = source["results"]
        need(
            x["cluster_counts"] == {"en": 3, "math": 33}
            and x["draws"] == 10000
            and x["pairs"] == 36
            and x["targets"] == 18432
        )
        effects = x["effects"]["all"]
        for metric, ref in (
            ("live_length", "live_short"),
            ("live_identity", "live_donated"),
        ):
            equal(
                effects[metric]["mean"],
                effects[ref]["mean"] - effects["live_full"]["mean"],
            )
    earlier, later, change = [x["results"]["effects"]["all"] for x in (s0, s, delta)]
    for k in ("live_length", "live_identity", "linear", "live_feedback_full"):
        for table in (earlier, later, change):
            v = table[k]
            equal(
                (3 * v["by_domain"]["en"] + 33 * v["by_domain"]["math"]) / 36, v["mean"]
            )
            lo, hi = v["ci95"]
            need(math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
        equal(change[k]["mean"], later[k]["mean"] - earlier[k]["mean"])
    return later, change


def percent(cell, key="mean", interval="ci95"):
    lo, hi = cell[interval]
    return rf"\({100*cell[key]:+.3f}\%\;[{100*lo:+.3f},{100*hi:+.3f}]\)"


def cost_text(comparison):
    out = []
    for k, desc in (
        ("credited_hours", "retained optimizer time"),
        ("trainer_hours", "recorded trainer time"),
    ):
        data = comparison[k]
        budget = data["budget"]
        out.append(rf"At {budget:.2f} aggregate H100-hours of {desc},")
        if not data["bracketed"]:
            out.append("the two recorded trajectories had no overlap at this stage.")
            continue
        nonexact = [(a, v) for a, v in data["brackets"].items() if not v["exact"]]
        e = data["effects"]
        if not nonexact:
            out.append(
                f"the two endpoints coincided and the relative gain was {percent(e['same']['relative'])}."
            )
            continue
        ((a, b),) = nonexact
        lo, hi = b["earlier"], b["later"]
        out.append(
            rf"""we interpolated {a}'s document losses
between steps {lo:,} and {hi:,}. The estimated relative
reduction was {percent(e["interpolated"]["relative"])}.
Using the two observed checkpoints gave
\({100*e["before"]["relative"]["mean"]:+.3f}\%\) and
\({100*e["after"]["relative"]["mean"]:+.3f}\%\), respectively."""
        )
        if data["first_interval"]:
            out.append("This bracket spans the first 120 updates at the new width.")
        if data["observed_signs_disagree"]:
            out.append("The two observed signs disagree.")
    return "\n".join(out)


def render(data):
    v = panels(data)
    o = v["ordinary"]["metrics"]["nll"]
    history = v["constructed"]["metrics"]["nll"]
    c = paired(o, data)
    latest, changed = distant(data)
    q = data[Q]
    rel = data[M]["metrics"]["relative"]["observations"][-1]
    y = v["injected"]["arms"]
    n = [y[a]["all"] for a in ARMS]
    need(
        all(
            t["n"] == t["exact"] == 40 and t["removed"] == 0
            for t in n
        )
    )
    unrelated = [t["unrelated"] for t in n]
    need(unrelated == [40, 40, 40, 39])
    gap = min(t["min_gap"] for t in n)
    lines = []
    for a in ARMS:
        lines.append(
            rf"""{a} & {o[a+"_full"]["mean"]:.5f} & {history[a+"_full"]["mean"]:.5f} & """
            + effect(history[a + "_gain"])
            + rf""" & {y[a]["all"]["latest"]}/40 \\"""
        )
    model = "\n".join(lines)
    terms = (
        ("Length", "live_length"),
        ("Exchange", "live_identity"),
        ("Linear memory", "linear"),
        ("Second read", "live_feedback_full"),
    )
    changes = "\n".join(
        name + " & " + effect(latest[k]) + " & " + effect(changed[k]) + r" \\"
        for name, k in terms
    )
    return rf"""\subsection{{Does training at 131K change the value of history?}}
\label{{app:long-training}}
After 512 more updates on 131,072-position sequences, each
reader had seen {position(END):,} positions. We kept the same
four models and training seed. We compare ordinary prediction,
controlled edits to packed histories and continuous records
separately.

\begin{{table}}[!ht]
\centering
\caption{{Step 11,394. Mean NLL in nats for the last 256 targets.
Text uses 256 ordinary 16K documents. Packed compares a full
131K history with its final 4K on 40 constructed histories.
Latest counts exact answers after a revision.}}
\label{{tab:long-training}}
\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{lrrrc}}
\toprule
Reader & Text & Packed & 4K minus 131K [95\%] & Latest \\
\midrule
{model}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Ordinary prediction.}}
In Table~\ref{{tab:long-training}}, F1 minus F2 loss on ordinary
text was {effect(o["F2_vs_F1_full"])}.
The additional gain from extending 4K to 16K was
{effect(o["F2_vs_F1_gain"])} for F2 relative to F1.
The relative 16K loss reduction was
{percent(rel,"estimate","band95")} with an approximate
simultaneous 95\% band over six fixed observations during
this stage. We used the maximum absolute centered deviation
in bootstrap standard errors, resampling documents jointly
across observations. The band omits training variation and earlier model search.

\paragraph{{Common training cost.}}
The second flat query changed retained optimizer time by
\({100*c["credited_hours"]["relative_overhead"]:+.2f}\%\)
at equal exposure. We fixed the cheaper endpoint within
each clock.
{cost_text(c)}
The intervals condition on the observed times and ignore
interpolation error. These clocks measure training.
On 16 shared texts the native F2 and
Qwen3.5-4B losses were {q["readers"]["F2"]["native"]["base"]["mean"]:.5f}
and {q["qwen"]["base"]["mean"]:.5f} bits per UTF-8 target byte.

\paragraph{{History interventions.}}
All four readers recovered all 40 intact values and none
after removal. With an unrelated key edited, F1, F2 and H1
remained correct in all 40 cases and H2 in {unrelated[-1]}.
The shortest original gap was
{gap:,} positions. These recall counts cannot establish retrieval
at the full window length. Table~\ref{{tab:source-change}}
instead repeats the continuous-record comparison from
Appendix~\ref{{app:reach}} before any of its scheduled packets
entered training.

\begin{{table}}[!ht]
\centering
\caption{{F2 on 36 pairs of continuous training histories.
Each row gives the effect at step 11,394 and its paired change
since step 10,882 in nats per target. Positive estimates favor
longer input, the original prefix, the original linear state or
the second query, respectively.}}
\label{{tab:source-change}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrr}}
\toprule
Contrast & At 131K [95\%] & Change [95\%] \\
\midrule
{changes}
\bottomrule
\end{{tabular}}
\end{{table}}

Length compares 65K and 131K. Exchange replaces text more
than 65,536 positions away. To isolate linear memory, we fixed
the ordered sparse pages and disabled the copy pointer. Removing
both linear paths as well eliminated every exchange effect on
the target losses at both checkpoints. Second read disables
the query correction at fixed weights on the intact 131K history.

With the exception of the simultaneous band, intervals use
the pointwise percentiles of 10,000 joint bootstrap draws
within domain or language. We resampled the two directions
of each exchange as one unit. The 33 math and three English
pairs are training data with possible duplication. Repeated
development observations cannot replace held-out tests.
"""


def verify():
    need(TEX.read_text(encoding="utf-8") == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()), encoding="utf-8")
    verify()
