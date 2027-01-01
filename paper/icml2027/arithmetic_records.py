"""Reconcile generation and two offline regradings of the same arithmetic families."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/arithmetic.tex"
STEP, SPAN = 11650, 262144
PANEL = "c3524ad79914e1c355aeadae5d1fdc4608aaf789bca5cfd71e58e195dedf1768"
ARMS = ("F1", "F2")
SINGLE = {a: f"sums_262/evidence/{a}-{STEP}.json" for a in ARMS}
ANCHOR = {a: f"boundary_snapshot/evidence/{a}-{STEP}.json" for a in ARMS}
PAIR = "sums_262/evidence/paired-11650.json"
DIGITS, MATCH = "digit_loss/errors.json", "answer_assignment/results.json"
SOURCES = {
    SINGLE["F1"]: "a06093aee30de49c35b996691d672d34015d4821690ce2a38790f8de0862fb70",
    SINGLE["F2"]: "16cdf9b804747ca8bebf6e546bb051cff02b2e6ccd9b449879f599dca91d2aed",
    PAIR: "daa1084562d1cbafc446531ff16c642a9447636a260432544fba289e97acb113",
    DIGITS: "50784f11d38955ccf1dc7892e5b1c5edb4ccc798c55c5f36bbfe53915404828b",
    MATCH: "365a4d56524a6848a684018d3164eab23caf947922c1f706d81adde4a2512c3b",
}
# These two receipts already appear in the intact-opening comparison.
BOUNDARIES = {
    ANCHOR["F1"]: "80638546077e02cbd4b681636d75250d03f12bac88c60522ae065aed1477c5dc",
    ANCHOR["F2"]: "52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d",
}
DESIGNS = {
    "sums_262/DESIGN.md": "3d20a14f98d3fc49ab5b7dd453f589552c5f7beaf15ad1e773b1c9e5124106cc",
    "digit_loss/DESIGN.md": "960305213c90660c0d22d00933005b2b241f04ff4bd7dbbd878e03facfc193db",
    "answer_assignment/DESIGN.md":
        "e5c07b43df215b403b8487f319e049998c396209ebcfbb8f740e1358071a225a",
}


def need(ok):
    if not ok:
        raise ValueError("inconsistent distant arithmetic evidence")


def load():
    data = {}
    for name, pin in (SOURCES | BOUNDARIES | DESIGNS).items():
        raw = (INPUTS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        if name not in DESIGNS:
            data[name] = json.loads(raw)
    return data


def close(x, y):
    need(type(x) in (int, float) and isfinite(x) and isclose(x, y, abs_tol=1e-11, rel_tol=0))


def fields(obj, **expected):
    need(all(type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items()))


def effect(cell, expected, *, fraction=False):
    if isinstance(cell, dict):
        cell = [cell["gain"], *cell["interval"]]
    point, low, high = cell
    close(point, expected)
    need(all(type(x) in (int, float) and isfinite(x) for x in (low, high)) and low <= high)
    if fraction:
        need(-1 <= low <= high <= 1 and -1 <= point <= 1)
    return tuple(cell)


def reader(data, arm):
    raw, bound = data[SINGLE[arm]], data[ANCHOR[arm]]
    errors = data[DIGITS]["readers"][arm]
    matches = data[MATCH]["readers"][arm]
    fields(bound, arm=arm, step=STEP, width=SPAN, seed=42, reported_gate=True, positions=8926258176)
    need(bound["sidecars"]["extra"] != bound["sidecars"]["development"])
    fields(raw, version="distant-sums-dev-v1", span=SPAN, panel=PANEL)
    fields(raw["identity"], arm=arm, step=STEP, cycle=4, seed=42,
           checkpoint=bound["checkpoint"], positions=bound["positions"])
    fields(errors, aggregate=SOURCES[SINGLE[arm]], boundary=BOUNDARIES[ANCHOR[arm]],
           checkpoint=bound["checkpoint"], receipt=raw["receipt"])
    outcomes = {}
    for mode in ("live", "linear_off"):
        levels = {}
        for lang, n in (("english", 20), ("chinese", 20), ("all", 40)):
            g = raw["results"][lang][mode]
            d = errors["by_language"][lang][mode]
            m = matches[lang][mode]
            fields(g, families=n, prompts=4 * n, both_pages=4 * n, target_on_selected_page=0,
                   alternative_on_selected_page=0)
            fields(d, prompts=4 * n, first=g["first"], exact=g["exact"])
            need(all(type(g[k]) is int for k in ("first", "joint", "exact", "joint_choice")))
            need(0 <= 4 * g["joint"] <= g["exact"] <= g["first"] <= 4 * n)
            need(g["exact"] <= 3 * n + g["joint"] and 0 <= g["joint_choice"] <= n)
            wrong = [d[f"wrong_{j}"] for j in (1, 2, 3)]
            need(all(type(x) is int and x >= 0 for x in wrong))
            need(g["first"] == 4 * n - wrong[0] and g["exact"] == 4 * n - sum(wrong))
            for j, x in enumerate(wrong, 1):
                fields(d, **{f"wrong_digit_{j}": x, f"non_digit_{j}": 0})
            close(d["first_nll"], g["first_nll"])
            close(g["first_nll"], d["digit_nll"] + d["family_nll"] + d["correct_nll"])
            for k in ("x_margin", "y_margin"):
                close(m[k], g[k])
            credit = m["assignment_credit"]
            need(type(credit) is float and 0 <= credit <= 1)
            need(m["assignment_nll"] >= (1 - credit) * log(2))
            # Four strictly correct individual maxima imply the correct unique permutation.
            need(g["joint_choice"] <= credit * n)
            levels[lang] = dict(first=g["first"], exact=g["exact"], joint=g["joint"],
                                choice=g["joint_choice"], loss=g["first_nll"],
                                credit=credit, d1=wrong[0], d2=wrong[1], d3=wrong[2])
        for k, x in levels["all"].items():
            scale = 2 if k in ("loss", "credit") else 1
            close(x, (levels["english"][k] + levels["chinese"][k]) / scale)
        outcomes[mode] = levels["all"]
    live, off = outcomes["live"], outcomes["linear_off"]
    change = off["loss"] - live["loss"]
    effect(raw["paired_interventions"]["linear_off"]["first_nll"], change)
    delta = effect(data[DIGITS]["contrasts"][arm]["linear_off"]["first_nll"], change)
    return dict(live, off=off["loss"], delta=delta)


def reconcile(data):
    one, two = (data[SINGLE[a]] for a in ARMS)
    need(one["implementation"] == two["implementation"])
    need(one["receipt"] != two["receipt"])
    need(one["identity"]["checkpoint"] != two["identity"]["checkpoint"])
    pair = data[PAIR]["paired_models"]
    need(data[PAIR] == dict(two, baseline=one["identity"], baseline_receipt=one["receipt"],
                             paired_models=pair))
    for name in (DIGITS, MATCH):
        fields(data[name], panel=PANEL, step=STEP, span=SPAN, training_seed=42,
               protocol=DESIGNS[name.split("/")[0] + "/DESIGN.md"],
               resampling=dict(draws=10000, per_language=20, unit="family",
                               seed=42, generator="PCG64"))
    need(data[MATCH]["digit_hash"] == SOURCES[DIGITS])
    a, b = (reader(data, arm) for arm in ARMS)
    exact = (b["exact"] - a["exact"]) / 160
    credit = b["credit"] - a["credit"]
    digits = data[DIGITS]["contrasts"]["F2_vs_F1"]
    effect(digits["first"], (b["first"] - a["first"]) / 160, fraction=True)
    effect(digits["exact"], exact, fraction=True)
    effect(digits["first_nll"], a["loss"] - b["loss"])
    point, lo, hi = effect(pair["first_nll"], a["loss"] - b["loss"])
    assignment = data[MATCH]["contrasts"]["F2_vs_F1"]["assignment_credit"]
    # Bootstrap intervals are specific to each analysis, even for identical means.
    return (
        a, b, effect(pair["exact"], exact, fraction=True),
        effect(assignment, credit, fraction=True), (-point, -hi, -lo),
    )


def interval(values, *, pp=False):
    fmt = ".1f" if pp else ".4f"
    point, lo, hi = (format(x * (100 if pp else 1), fmt) for x in values)
    return rf"\({point}\,[{lo},{hi}]\)"


def render(data):
    pins = SOURCES | BOUNDARIES
    need(data.keys() == pins.keys())
    for name, pin in pins.items():
        raw = (json.dumps(data[name], sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        need(sha256(raw).hexdigest() == pin)
    a, b, exact, credit, loss = reconcile(data)
    need(a["exact"] == a["joint"] * 4 == 8 and b["exact"] == 0)

    def errors(x):
        return f"{x['d1']}, {x['d2']}, {x['d3']}"

    def score(x):
        value = x["credit"] * 40
        close(value, round(value))
        return f"{value:.0f}/40"

    return rf"""\subsection{{Three-digit sums from two distant operands}}
\label{{app:arithmetic}}
At step {STEP:,}, we tested F1 and F2 on 20 English and 20
Chinese development backgrounds. On each background we
combined two versions of each operand to make a family
of four prompts with distinct leading answer digits.
Only two distant digit positions varied.
In a {SPAN:,}-position stream, gaps from evidence page end
to query page start ranged from 137,920 to 255,552.
All gaps were below {SPAN:,}.

\begin{{table}}[!ht]
\caption{{Greedy generation and offline scores on the same
families. Joint exact requires all four three-digit answers.
Errors count the first mistake by digit position.
NLL is in nats per leading digit.}}
\label{{tab:arithmetic}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
Measure & F1 & F2 \\
\midrule
First digit correct & {a['first']}/160 & {b['first']}/160 \\
Errors at 1, 2, 3 & {errors(a)} & {errors(b)} \\
Exact sums & {a['exact']}/160 & {b['exact']}/160 \\
Joint exact & {a['joint']}/40 & {b['joint']}/40 \\
Four individual wins & {a['choice']}/40 & {b['choice']}/40 \\
Assignment credit & {score(a)} & {score(b)} \\
First-digit NLL & {a['loss']:.4f} & {b['loss']:.4f} \\
NLL without linear memory & {a['off']:.4f} & {b['off']:.4f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

Both readers selected both operand pages on all 160 prompts.
The selected pages contained none of the four leading digits.
F1's eight successes came from two families
(Table~\ref{{tab:arithmetic}}). F2 minus F1 exact accuracy was
{interval(exact, pp=True)} percentage points. The corresponding
first-digit NLL difference was {interval(loss)} nats.
Disabling linear memory at inference increased leading-digit
NLL by {interval(a['delta'])} for F1 and
{interval(b['delta'])} for F2.

Only the offline scorer received the four correct leading
digits. Four individual wins require a unique correct maximum
among these digits on each prompt. Assignment ranks
all 24 permutations by summed log probability, splitting ties.
F2 minus F1 assignment credit was {interval(credit, pp=True)}
percentage points. This measures sensitivity to edits given
the answer set. It cannot establish unaided arithmetic.

We designed the error and assignment analyses after seeing
F1 and before seeing F2. All results are exploratory and use
one training seed (42).
Pointwise 95\% intervals use 10,000 paired draws of whole
families within language. We used resampling seed 2027 for
the two generation contrasts and 42 for the ablation and
assignment. We applied no multiplicity correction.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(render(load()))
    verify()
