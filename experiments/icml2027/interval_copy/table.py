"""Verify the public interval comparison and format a reader-facing report with stdlib only."""

from argparse import ArgumentParser
from itertools import product
import math
from pathlib import Path

from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
PIN = "006e9dfda36f00e354eedc3be1cd564df543845b1c6417790155aa995e2852cd"
DESIGN = "9f997b8c2e87f0eff67365969c3e16b1e5c6e11e383a8f18cf6aabfa84a196e6"
CAP = math.log(2) / 4
INPUTS = ("neural65", "neural131")
SLICES = ("earlier", "primary", "change")
COUNTS = ("active.intact", "hit.intact", "active.exchanged", "hit.exchanged")
RULES = {
    "buffer": "Buffered",
    "capped": "Clipped odds",
    "uncapped": "Unclipped odds",
    "fixed": "Fixed odds",
    "guarded": "Earlier split",
    "full_budget": "Earlier full only",
    "strict_budget": "Earlier strict only",
}
CONTROLS = tuple(RULES)[2:]
TESTS = (
    "capped.gain",
    "capped.exchange",
    "full_budget.reduction",
    "uncapped.over",
    "fixed.over",
)
SOURCES = (
    "interval_copy/__init__.py",
    "interval_copy/run.py",
    "interval_copy/scoring.py",
    "interval_copy/stats.py",
    "interval_reference/__init__.py",
    "guard_stats/__init__.py",
    "guard_replay/run.py",
    "dual_history/__init__.py",
    "dual_history/run.py",
    "history_guard/__init__.py",
    "suffix_cache/engine.py",
    "suffix_cache/index.py",
    "reader_transfer_131/effects.py",
)


def equal(a, b):
    check(abs(a - b) < 1e-11, "inconsistent arithmetic")


def moments(row):
    return row["mean"], row["by_domain"]["en"], row["by_domain"]["math"]


def integers(*values):
    check(all(type(x) is int and x >= 0 for x in values), "invalid count")


def check_counts(c, rows):
    check(set(c) == set(COUNTS) | set(RULES), "unexpected counts")
    for name in COUNTS:
        x = c[name]
        n = x["total"]
        integers(x["en"], x["math"], n, x["recipients"])
        check(
            x["en"] + x["math"] == n
            and x["en"] <= 6 * 256
            and x["math"] <= 66 * 256
            and math.ceil(x["en"] / 256) + math.ceil(x["math"] / 256)
            <= x["recipients"]
            <= min(6, x["en"]) + min(66, x["math"])
            and x["recipients"] <= n <= 256 * x["recipients"],
            "missing votes",
        )
        for m, k, size in zip(
            moments(rows[name]), ("total", "en", "math"), (72, 6, 66), strict=True
        ):
            equal(m, x[k] / size)
    for a, b in ((0, 1), (2, 3)):
        check(
            all(
                c[COUNTS[b]][k] <= c[COUNTS[a]][k]
                for k in ("en", "math", "total", "recipients")
            ),
            "hits exceed votes",
        )
    for key in RULES:
        x = c[key]
        integers(x["improved"], x["regressions"], x["intervals_above_cap"])
        check(
            x["improved"] + x["regressions"] <= 72 and x["intervals_above_cap"] <= 72,
            "recipient count",
        )
        check(
            all(
                type(x[k]) in (float, int) and math.isfinite(x[k]) and x[k] >= 0
                for k in ("max_harm", "max_interval", "max_exchanged")
            )
            and x["max_interval"] / 72 <= rows[key + ".worst"]["mean"] + 1e-12
            and x["max_harm"] / 72 <= rows[key + ".harm"]["mean"] + 1e-12
            and 0 <= rows[key + ".harm"]["mean"] <= x["max_harm"] + 1e-12
            and x["max_harm"] * 256 <= x["max_interval"] + 1e-10
            and 0 <= rows[key + ".worst"]["mean"] <= x["max_interval"] + 1e-12
            and (x["intervals_above_cap"] > 0) == (x["max_interval"] > CAP + 1e-9),
            "risk order",
        )
    check(
        max(c["capped"]["max_interval"], c["capped"]["max_exchanged"]) <= CAP + 1e-9
        and c["capped"]["intervals_above_cap"] == 0,
        "interval loss exceeds budget",
    )


def arithmetic(group):
    names = {
        k + "." + metric
        for k, metric in product(RULES, ("gain", "harm", "exchange", "worst", "loss"))
    }
    names |= {
        k + "." + metric for k, metric in product(CONTROLS, ("over", "reduction"))
    }
    names |= set(COUNTS)
    for stage in SLICES:
        rows = group[stage]
        check(set(rows) == names, "missing contrast")
        for name, x in rows.items():
            m, e, h = moments(x)
            a, b = x["ci95"]
            signs = [x[k] for k in ("positive", "negative", "ties")]
            integers(*signs)
            check(
                sum(signs) == 36 and math.isfinite(a) and math.isfinite(b) and a <= b,
                "paired interval",
            )
            equal(m, (e + 11 * h) / 12)
            if not x["positive"]:
                check(max(m, e, h, b) <= 1e-12 + 1e-20, "gain without positive pairs")
            if not x["negative"]:
                check(min(m, e, h, a) >= -1e-12 - 1e-20, "loss without negative pairs")
            if stage != "change" and (
                name in COUNTS or name.endswith((".worst", ".harm", ".loss"))
            ):
                check(
                    min(a, m, e, h) >= 0 and x["negative"] == 0,
                    "negative risk or count",
                )
            if stage == "change":
                for first, last, d in zip(
                    *(moments(group[t][name]) for t in SLICES), strict=True
                ):
                    equal(d, last - first)
        for i in range(3):

            def value(k):
                return moments(rows[k])[i]

            for k in RULES:
                equal(value(k + ".gain"), value("buffer.loss") - value(k + ".loss"))
            for k in CONTROLS:
                equal(value(k + ".over"), value(k + ".loss") - value("capped.loss"))
                equal(
                    value(k + ".reduction"), value(k + ".worst") - value("capped.worst")
                )
            for k in ("exchange", "worst", "harm"):
                equal(value("buffer." + k), 0)
        if stage != "change":
            check_counts(group[stage + "_counts"], rows)


def audit(data):
    ref = read(HERE.parent / "guard_replay/evidence/step-11394.json", PIN)
    expected = dict(
        version="interval-copy-v1",
        design=DESIGN,
        reference=PIN,
        source={k: file_hash(HERE.parent / k) for k in SOURCES},
        earlier=10882,
        primary=11394,
        seed=42,
        arm="F2",
        split="scheduled_training",
        eligible_for_selection=False,
        targets=18432,
        pairs=36,
        recipients=72,
        domains=dict(en=3, math=33),
        draws=10000,
        ordered=ref["ordered_postings"],
    )
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and set(data) == set(expected) | {"max_error", "results"}
        and digest({k: data[k] for k in expected}) == digest(expected),
        "wrong study or code",
    )
    err = data["max_error"]
    check(
        set(err) == {"buffer", "capped", "uncapped", "fixed", "odds"}
        and all(0 <= v <= 2e-10 for v in err.values()),
        "independent replay",
    )
    groups = data["results"]
    for width in INPUTS:
        r = groups[width]
        arithmetic(r)
        for t, old in zip(SLICES[:2], ref["results"], strict=True):
            scores = old["comparisons"]["scores"][width]
            for k, j in (("gain", "over_buffer"), ("exchange", "swap")):
                before = scores[j]
                after = r[t]["guarded." + k]
                for v, w in zip(
                    (*moments(before), *before["ci95"]),
                    (*moments(after), *after["ci95"]),
                    strict=True,
                ):
                    equal(v, w)
                check(
                    [after[k] for k in ("positive", "negative", "ties")]
                    == [before[k] for k in ("positives", "negatives", "ties")],
                    "old signs",
                )
            for control in ("full_budget", "strict_budget"):
                for full, split, d in zip(
                    moments(r[t][control + ".loss"]),
                    moments(r[t]["guarded.loss"]),
                    moments(scores["over_" + control]),
                    strict=True,
                ):
                    equal(full - split, d)
            risk = old["comparisons"]["recipient_risk"][width]
            observed = r[t + "_counts"]["guarded"]
            equal(r[t]["guarded.harm"]["mean"], risk["mean_positive_increase"])
            equal(observed["max_harm"], risk["max_positive_increase"])
            check(
                observed["regressions"] == risk["regressions"]
                and risk["recipients"] == 72,
                "old harm counts",
            )
            for key in COUNTS:
                check(
                    r[t + "_counts"][key] == groups["neural65"]["earlier_counts"][key],
                    "decision depends on base model",
                )
    tests = {key: groups["neural65"]["primary"][key]["ci95"][0] > 0 for key in TESTS}
    decision = dict(
        tests=tests,
        joint=all(tests[k] for k in TESTS[:3]),
        clipping_advantage=all(tests.values()),
    )
    check(digest(groups["decision"]) == digest(decision), "criterion drift")
    return groups


def greedy(record):
    expected = dict(
        step=10882,
        arm="F2",
        seed=42,
        cycle=4,
        inputs="synthetic IDs",
        device="cpu",
        method="interval-copy-v1",
        eligible_for_selection=False,
        checkpoint="91310f6eb6d88a54615ec5cfb73842962d868912c7b8f1d82a1c7d05d8003234",
    )
    check(
        digest({k: record[k] for k in expected}) == digest(expected),
        "wrong generated workload",
    )
    for (p, q), x in zip(
        product(("fp32", "bf16"), (1, 2)), record["results"], strict=True
    ):
        check(
            x["precision"] == p
            and x["queries"] == q
            and x["generated"] == 10
            and x["forced"] == 2
            and x["emissions"] == x["lookups"] == 12
            and x["logits"] == 248070 * 12
            and x["admitted"] > 0
            and x["replay_equal"] is True
            and x["greedy_mismatches"] == 0
            and x["native_base_id_match"] is True
            and 0 <= x["max_dense_nats"] < 1e-10
            and 0 <= x["max_normalization_error"] < 1e-11,
            "dense probability or replay",
        )
    return max(x["max_dense_nats"] for x in record["results"])


def fmt(x):
    a, b = x["ci95"]
    return f"{x['mean']:+.7f} [{a:+.7f}, {b:+.7f}]"


def render(pin, generated):
    d = read(HERE / "comparison.json", pin)
    g = audit(d)
    error = greedy(read(HERE / "greedy-10882.json", generated))
    x = g["neural65"]
    s = x["primary_counts"]
    decision = g["decision"]
    flag = lambda r: "passed" if r else "failed"
    yield "# What did the interval limit change?"
    yield ""
    yield (
        f"The three-part criterion **{flag(decision['joint'])}**. "
        f"The stronger likelihood criterion for clipping **{flag(decision['clipping_advantage'])}**. "
        "Both use F2 at update 11,394, a 65,536-position neural input and a 131,072-position sparse index."
    )
    yield ""
    yield (
        "Positive means favor the clipped predictor. The first three lines test the joint criterion. "
        "The next two compare mean likelihood with controls using exactly the same votes. "
        "Interval reductions use cumulative nats per recipient. Other differences use nats per target. "
        "Signs count reciprocal pairs."
    )
    yield ""
    yield "| Comparison | Mean [95% CI] | English | Math | + / − / tied |"
    yield "|---|---:|---:|---:|---:|"
    titles = {
        "capped.gain": "Gain over buffer",
        "capped.exchange": "Cost of exchanged prefix",
        "full_budget.reduction": "Worst interval reduction vs earlier full only",
        **{k + ".over": "Gain over " + RULES[k].lower() for k in CONTROLS},
        **{
            k + ".reduction": "Worst interval reduction vs " + RULES[k].lower()
            for k in CONTROLS
            if k != "full_budget"
        },
    }
    for key, name in titles.items():
        v = x["primary"][key]
        _, e, m = moments(v)
        yield f"| {name} | {fmt(v)} | {e:+.7f} | {m:+.7f} | {v['positive']} / {v['negative']} / {v['ties']} |"
    yield ""
    yield "## Primary losses and exposure to copying errors"
    yield ""
    yield (
        "Harm averages the positive part of each recipient’s mean increase over the buffer across all 72 recipients. "
        "Worst span sums excess nats over a contiguous part of the 256 targets. The threshold is "
        f"{CAP:.7f} nats. The count above it refers to recipients whose worst span crossed that threshold."
    )
    yield ""
    yield "| Predictor | Mean NLL | Hurt / improved | Mean harm | Max harm | Mean worst span | Largest span | Above threshold |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for k, label in RULES.items():
        a = s[k]
        y = x["primary"]
        yield (
            f"| {label} | {y[k+'.loss']['mean']:.7f} | {a['regressions']} / {a['improved']} | "
            f"{y[k+'.harm']['mean']:.7f} | {a['max_harm']:.7f} | {y[k+'.worst']['mean']:.7f} | "
            f"{a['max_interval']:.7f} | {a['intervals_above_cap']} |"
        )
    yield ""
    yield "| Prefix | Active targets | Correct votes | Recipients with activity | English active / correct | Math active / correct |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key in ("intact", "exchanged"):
        a, h = s["active." + key], s["hit." + key]
        yield (
            f"| {key.capitalize()} | {a['total']} | {h['total']} | {a['recipients']} | "
            f"{a['en']} / {h['en']} | {a['math']} / {h['math']} |"
        )
    for name, size in zip(INPUTS, ("65,536", "131,072"), strict=True):
        yield ""
        yield "## Neural input of " + size + " positions"
        yield ""
        yield "| Comparison | Step 10,882 | Step 11,394 | Paired change |"
        yield "|---|---:|---:|---:|"
        for k, title in titles.items():
            yield "| " + title + " | " + " | ".join(
                fmt(g[name][t][k]) for t in SLICES
            ) + " |"
    yield ""
    yield (
        "One seed, 18,432 targets per condition, 10,000 shared draws of 36 whole reciprocal pairs "
        "within domain. Three pairs are English and 33 are math. The intervals do not account for "
        "repeated use of training histories, multiplicity or changes of seed. "
        "All ceilings are relative to the buffered predictor within a single recipient."
    )
    yield ""
    yield (
        f"The largest difference from the [independent calculation](../interval_reference/__init__.py) "
        f"across log odds and losses was {max(d['max_error'].values()):.3g}. On [generated inputs](greedy-10882.json), "
        f"four greedy replays had zero token mismatches and maximum dense loss disagreement {error:.3g} nats. "
        "These are implementation checks."
    )
    yield ""
    yield "The [registered design](DESIGN.md) specifies the decisions. File digests use SHA-256."
    yield ""
    yield f"- [Paired aggregate](comparison.json) `{pin}`"
    yield f"- [Generated inputs report](greedy-10882.json) `{generated}`"


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--generated", required=True)
    args = parser.parse_args()
    print("\n".join(render(args.sha256, args.generated)))
