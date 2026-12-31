"""Regenerate the end-of-65K manuscript evidence from eight immutable summaries."""

from argparse import ArgumentParser
from hashlib import sha256
import json

from cycle_four_records import ARMS, BASE, ROOT, equal, estimate, effect, need, LANGS

TEX = ROOT / "results/reach.tex"
W = "window_gain/evidence/windows-10882.json"
R = "retained_context/evidence/step-10882.json"
D = "within_width/evidence/step-10882.json"
Q = "shared_stages/evidence/all-10882.json"
T = "cost_language/evidence/step-10752.json"
S = "source_131/evidence/step-10882.json"
C = "cache_131/evidence/step-10882.json"
P = "scope_mix/evidence/step-10882.json"

SOURCES = {
    W: "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
    R: "6594c4c1063b1cddfbe7ea1761c44e30334c64dfefb4f24edf30483543cc5581",
    D: "5abb981c1be4c203923e912a7f075ea3879d17318963549e2301d4cce010a99e",
    Q: "cf328d3dcac04e01068e0106b0ce5d236ad5fce3170092a1313cb0b7b62f40f1",
    T: "d6ee0e7eae49c558717533765c9d2524bf06a24be1e3774109764a44d1654c0b",
    S: "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
    C: "aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f",
    P: "671f1e822796d2f03639c550eb5d980a5e8a869121022f9352e71e52e3736cfe",
}


def load():
    out = {}
    for k, pin in SOURCES.items():
        f = BASE / k
        need(f.is_file() and not f.is_symlink())
        raw = f.read_bytes()
        need(sha256(raw).hexdigest() == pin)
        out[k] = json.loads(raw)
    return out


def panels(data):
    w, r, d, q, t = (data[k] for k in (W, R, D, Q, T))
    v = w["results"]
    u = d["results"]
    need(
        w["split"]
        == r["split"]
        == d["split"]
        == q["split"]
        == t["split"]
        == "development"
    )
    need(
        w["seed"]
        == d["training_seed"]
        == q["seed"]
        == t["seed"]
        == r["results"]["seed"]
        == 42
    )
    need(w["step"] == d["step"] == q["step"] == r["steps"][-1] == 10882)
    need(w["cap"] == t["trained_width"] == d["cap"] == r["training"] == 65536)
    need(w["positions"] == 6778774528 and d["profile"] == 8954 and d["updates"] == 1928)
    need(
        v["draws"]
        == r["results"]["draws"]
        == q["draws"]
        == d["bootstrap"]["draws"]
        == t["draws"]
        == 10000
    )
    need(r["additional_positions"] == 2147483648 and r["steps"][0] == 8834)
    need(r["inputs"]["10882"] == SOURCES[W] == d["sources"]["end"]["window_gain"])
    need(r["order"] == d["cases"]["ordinary"] == v["ordinary"]["cases"] == t["ordered"])
    need(
        d["cases"]["constructed"] == v["constructed"]["cases"]
        and d["cases"]["injected"] == v["injected"]["cases"]
    )
    need(
        (
            v["ordinary"]["documents"],
            v["ordinary"]["cap"],
            v["constructed"]["documents"],
            v["constructed"]["cap"],
        )
        == (256, 16384, 40, 65536)
    )
    need(
        (q["documents"], q["bytes"], q["targets"]) == (16, 15312, 4096)
        and q["units"] == "bits per UTF-8 target byte"
    )
    need(set(w["readers"]) == set(q["readers"]) == set(ARMS))
    need(len({s["checkpoint"] for s in w["readers"].values()}) == 4)
    ordinary = v["ordinary"]["metrics"]["nll"]
    long = v["constructed"]["metrics"]["nll"]
    for a in ARMS:
        reader = w["readers"][a]
        g = q["readers"][a]
        h = g["header"]["identity"]
        src = d["sources"]["end"]["readers"][a]
        need(reader["reported_gate"] and not reader["blocked"])
        need(
            src["checkpoint"] == reader["checkpoint"] == h["checkpoint"]
            and h["arm"] == a
        )
        need(
            h["positions"] == w["positions"]
            and h["step"] == w["step"]
            and h["seed"] == 42
        )
        need(src["boundary"] == g["header"]["boundary"])
        for cells, names in (
            (ordinary, ("english", "chinese", "math", "qa")),
            (long, LANGS),
        ):
            for k in ("_4k", "_full", "_gain"):
                estimate(cells[a + k], names)
            equal(
                cells[a + "_4k"]["mean"] - cells[a + "_full"]["mean"],
                cells[a + "_gain"]["mean"],
            )
        m = r["results"]["metric"]["nll"]["all"][a]
        equal(m["final_long"]["mean"], ordinary[a + "_full"]["mean"])
        equal(m["final_context"]["mean"], ordinary[a + "_gain"]["mean"])
        equal(
            m["progress_long"]["mean"] - m["progress_short"]["mean"],
            m["change"]["mean"],
        )
        need(m["final_context"]["ci95"][0] < 0 < m["final_context"]["ci95"][1])
        packed = u["constructed"]["gain"]["readers"][a]
        equal(packed["end"]["mean"], long[a + "_gain"]["mean"])
        equal(
            packed["end"]["mean"] - packed["profile"]["mean"], packed["change"]["mean"]
        )
        need(packed["end"]["ci95"][1] < 0 < packed["change"]["ci95"][0])
        y = v["injected"]["arms"][a]["all"]
        need((y["n"], y["exact"], y["unrelated"], y["removed"]) == (40, 40, 40, 0))
        equal(y["latest"] / 40, u["revision"]["latest"]["readers"][a]["end"]["mean"])
        for k in ("base", "fixed", "posterior"):
            equal(g["gap"][k]["mean"], g["native"][k]["mean"] - q["qwen"][k]["mean"])
            need(g["gap"][k]["positive"] == 16)
    for l, b in (("F2", "F1"), ("H2", "H1")):
        for k in ("_full", "_gain"):
            effect_name = l + "_vs_" + b + k
            estimate(ordinary[effect_name])
            sign = 1 if k == "_gain" else -1
            equal(
                ordinary[effect_name]["mean"],
                sign * (ordinary[l + k]["mean"] - ordinary[b + k]["mean"]),
            )
    need(
        ordinary["F2_vs_F1_full"]["ci95"][0] > 0
        and ordinary["H2_vs_H1_full"]["ci95"][1] < 0
    )
    need(
        ordinary["F2_vs_F1_gain"]["ci95"][0] < 0 < ordinary["F2_vs_F1_gain"]["ci95"][1]
    )
    need(q["qwen"]["fixed"]["mean"] > q["qwen"]["base"]["mean"])
    revision = u["revision"]["latest"]
    cell = revision["contrasts"]["H1_vs_F2"]["end"]
    equal(
        cell["mean"],
        revision["readers"]["H1"]["end"]["mean"]
        - revision["readers"]["F2"]["end"]["mean"],
    )
    need(
        cell["ci95"][0] > 0
        and revision["contrasts"]["H1_vs_F2"]["change"]["ci95"][0] < 0
    )
    need(
        r["results"]["f2_specific"] is False
        and r["results"]["f2_positive_level_and_change"] is False
    )


def clocks(t):
    need(
        (t["step"], t["trained_width"], t["scored_width"], t["parents"], t["targets"])
        == (10752, 65536, 16384, 256, 65536)
    )
    for family in ("F", "H"):
        for k in ("credited_hours", "trainer_hours"):
            row = t["results"][family][k]
            need(
                row["bracketed"]
                and row["treated_step"] == row["earlier"] == 10752
                and row["later"] == 10880
            )
            left, right = row["earlier_cost"], row["later_cost"]
            need(left < row["cost"] < right and row["baseline_cost"] == left)
            w = (row["cost"] - left) / (right - left)
            equal(w, row["later_weight"])
            equal(row["relative_overhead"], row["cost"] / left - 1)
            vals = row["effects"]
            need(vals["same"] == vals["before"])
            for field in ("long", "short", "context"):
                for name in ("before", "after", "interpolated"):
                    estimate(vals[name][field])
                equal(
                    (1 - w) * vals["before"][field]["mean"]
                    + w * vals["after"][field]["mean"],
                    vals["interpolated"][field]["mean"],
                )
            need(row["positive_both_observed"] is False)
            if family == "F":
                need(
                    vals["interpolated"]["long"]["ci95"][0] > 0
                    and vals["after"]["long"]["ci95"][0]
                    < 0
                    < vals["after"]["long"]["ci95"][1]
                )
            else:
                need(vals["interpolated"]["long"]["ci95"][1] < 0)


def sparse(data):
    s, c, p = (data[k] for k in (S, C, P))
    b = s["binding"]
    need(
        b["arm"] == "F2"
        and b["seed"] == 42
        and b["split"] == c["split"] == p["split"] == "training"
    )
    need(
        (b["trained"], b["scored"], b["step"], b["not_before"])
        == (65536, 131072, 10882, 11395)
    )
    need(c["minimum_distance"] == 65537 and c["primary"] == p["primary_step"] == 11394)
    (link,) = c["inputs"]
    (z,) = c["results"]
    need(z["step"] == 10882 and not z["primary"] and not any(z["criteria"].values()))
    (alt,) = p["endpoints"]
    ptr = alt["archive"]["binding"]
    need(ptr["native"] == b and ptr["source"] == link["source"] == SOURCES[S])
    need(
        s["receipt"] == ptr["source_receipt"] == link["receipt"]
        and s["ordered"] == ptr["ordered"]
    )
    need(
        b["checkpoint"] == link["checkpoint"] == data[W]["readers"]["F2"]["checkpoint"]
    )
    need(b["gate_chains"]["F2"][-1] == data[R]["gates"]["F2"])
    base = s["results"]["effects"]["all"]
    need(
        s["results"]["zero_control"]
        == dict(blocks_with_changed_input=0, exact=True, max_abs=0, targets_different=0)
    )
    table = z["comparisons"]
    need(
        table["cluster_counts"] == dict(en=3, math=33)
        and table["targets"] == 18432
        and table["draws"] == 10000
    )
    q = table["scores"]["neural65"]
    mixed = p["results"]["current"]["effects"]["all"]
    equal(table["scores"]["scope"]["base"]["mean"], base["live_length"]["mean"])
    equal(
        q["older_correct"]["mean"] + q["remaining"]["mean"],
        q["posterior_length"]["mean"],
    )
    equal(q["posterior_length"]["mean"] - q["fixed_length"]["mean"], q["extra"]["mean"])
    for cell in (
        base["live_length"],
        base["live_identity"],
        base["linear"],
        base["live_feedback_full"],
        mixed["original_global_gain"],
        mixed["original_restricted_gain"],
        q["posterior_length"],
        q["posterior_swap"],
    ):
        equal(
            (3 * cell["by_domain"]["en"] + 33 * cell["by_domain"]["math"]) / 36,
            cell["mean"],
        )
        need(cell["ci95"][0] <= cell["mean"] <= cell["ci95"][1])
    for cell in (
        base["live_length"],
        base["live_identity"],
        base["live_feedback_full"],
        q["posterior_length"],
        q["posterior_swap"],
    ):
        need(cell["ci95"][0] < 0 < cell["ci95"][1])
    need(
        base["linear"]["ci95"][0] > 0
        and mixed["original_global_gain"]["ci95"][0] > 0
        and mixed["original_restricted_gain"]["ci95"][0] < 0
    )


def render(data):
    panels(data)
    clocks(data[T])
    sparse(data)
    w = data[W]["results"]
    o = w["ordinary"]["metrics"]["nll"]
    long = w["constructed"]["metrics"]["nll"]
    latest = data[D]["results"]["revision"]["latest"]["contrasts"]["H1_vs_F2"]["end"]
    change = data[R]["results"]["metric"]["nll"]["all"]["F2"]
    q = data[Q]
    t = data[T]["results"]["F"]["credited_hours"]
    cost = t["effects"]
    base = data[S]["results"]["effects"]["all"]
    mixed = data[P]["results"]["current"]["effects"]["all"]
    cache = data[C]["results"][0]["comparisons"]["scores"]["neural65"]
    length = cache["posterior_length"]
    need(length["positives"] + length["negatives"] + length["ties"] == 36)
    need(w["constructed"]["suffix"] == w["ordinary"]["suffix"] == 256)
    need(change["change"]["ci95"][0] > 0 and cache["posterior_gain"]["ci95"][0] > 0)
    for values in (o, long):
        need(min(ARMS, key=lambda arm: values[arm + "_full"]["mean"]) == "F2")
    rows = []
    for a in ARMS:
        n = w["injected"]["arms"][a]["all"]["latest"]
        rows.append(
            rf"{a} & {o[a+'_full']['mean']:.5f} & {long[a+'_full']['mean']:.5f} & "
            rf"\({long[a+'_gain']['mean']:+.5f}\) & {n}/40 \\"
        )
    tab = "\n".join(rows)
    contrasts = [
        ("65K vs. 131K", base["live_length"]),
        ("Swapped vs. intact", base["live_identity"]),
        ("Swap, linear path", base["linear"]),
        ("One vs. two reads", base["live_feedback_full"]),
        ("Global pointer vs. mixture", mixed["original_global_gain"]),
        ("Recent pointer vs. mixture", mixed["original_restricted_gain"]),
        ("Buffered cache vs. full cache", length),
        ("Swapped vs. intact cache", cache["posterior_swap"]),
    ]
    delta = "\n".join(rf"{k} & {effect(c)} \\" for k, c in contrasts)
    return rf"""\subsection{{Language quality and use of distant history}}
\label{{app:reach}}
At the end of 65K training (step 10,882), each reader had seen
{data[W]['positions'] / 1e9:.3f} billion positions. We kept the prediction
targets fixed within each comparison. All intervals below use 10,000
paired bootstrap draws within domain or language. They describe
variation across examples for a single training seed.

\begin{{table}}[!ht]
\centering
\caption{{End of 65K training. Text and packed give mean NLL in nats
on the last 256 tokens of 256 ordinary 16K documents and 40 packed
65K rows, respectively. Gain is 4K minus 65K NLL on the packed rows.
Latest counts exact recoveries after a value changed.}}
\label{{tab:reach}}
\small
\setlength{{\tabcolsep}}{{7pt}}
\begin{{tabular}}{{lrrrr}}
\toprule
Reader & 16K text & 65K packed & 4K minus 65K & Latest \\
\midrule
{tab}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{What improved?}}
F2 had the lowest mean loss in both text columns of
Table~\ref{{tab:reach}}. On ordinary text, F1 minus F2 at 16K was
{effect(o['F2_vs_F1_full'])} nats. For F2 alone, the benefit of
16K over 4K increased by {effect(change['change'])} since step 8,834.
Its final level was {effect(change['final_context'])} and the
difference in benefit relative to F1 was
{effect(o['F2_vs_F1_gain'])}. Both intervals include zero. On packed
rows the longer input still increased loss for all four readers.
H1's advantage over F2 in recovering the latest value was
{effect(latest)} in absolute probability. All four recovered
every intact value. On a separate shared panel of 16 texts,
Qwen3.5-4B had lower native loss than F2 on every text, averaging
{q['qwen']['base']['mean']:.5f} versus
{q['readers']['F2']['native']['base']['mean']:.5f} bits per UTF-8 target byte.

\paragraph{{Cost sensitivity.}}
F2 used {t['cost']:.3f} aggregate H100 hours for optimizer updates
through step 10,752, {100*t['relative_overhead']:.2f}\% more than F1.
Interpolating F1's per-document scores between steps 10,752 and
10,880 at the same optimizer time gave an estimated 16K advantage
of {effect(cost['interpolated']['long'])} for F2. Holding that F2
checkpoint fixed against the later observed F1 gave
{effect(cost['after']['long'])}. The estimate passes the interpolation
criterion and fails the requirement for positive lower limits at
both observed endpoints. This clock excludes inference and idle time.

\paragraph{{Can distant writes affect the prediction?}}
Before any 131K training, we took 36 pairs of uninterrupted histories
from later training packets (33 mathematics, three English). These
diagnostics cannot be used for model selection or held-out claims.
We scored the last 256 tokens of each history, then swapped the
first 65,280 tokens within each pair. This keeps 65,792 positions
fixed and separates every replaced token from every target by
at least 65,537 positions. The resampling unit is a pair.

\begin{{table}}[!ht]
\centering
\caption{{F2 at step 10,882 on 18,432 targets. Entries give first
minus second NLL or swapped minus intact NLL in nats, with 95\%
intervals. The last two rows fix the neural input at 65K.}}
\label{{tab:remote}}
\small
\setlength{{\tabcolsep}}{{8pt}}
\begin{{tabular}}{{lr}}
\toprule
Intervention & Difference [95\% interval] \\
\midrule
{delta}
\bottomrule
\end{{tabular}}
\end{{table}}

The native swap and length effects in Table~\ref{{tab:remote}} are
uncertain. Holding the ordered sparse reads fixed and disabling the
copy pointer isolates a positive swap penalty through linear memory.
Disabling linear memory as well left every target loss unchanged.
Removing the second query at fixed weights had little effect.

We also averaged pointer predictions over global and recent pages
using one 131K decoder. Restricting the ranking to recent pages
changes the pointer's choices while leaving the decoder state
intact. The mixture improved on the global pointer. Its comparison
with the recent pointer remains uncertain.

An online posterior cache reduced 65K neural loss by
{effect(cache['posterior_gain'])} with the full 131K index.
Extending the index from 65,792 to 131,072 helped only
{length['positives']} pairs, hurt {length['negatives']} and tied on
{length['ties']}. The extension and swap intervals both include zero.
The large overall cache benefit therefore gives little evidence
about the value of its oldest entries.
"""


def verify():
    need(TEX.read_text(encoding="utf-8") == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()), encoding="utf-8")
    verify()
