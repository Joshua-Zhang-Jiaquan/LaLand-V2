"""Authenticate the recorded panels, paired estimates and rule-specific loss limits."""

import ast
import math
from argparse import ArgumentParser
from pathlib import Path

from restart_audit import read, file_hash, digest, check

HERE = Path(__file__).resolve().parent
C = math.log(2) / 4
PRIMARY = ("buffer", "half", "cap", "truncated", "exchanged")
VIEWS = ("intact", "truncated", "exchanged")
NAMES = {
    "buffer": "Near posterior",
    "half": "Half allowance",
    "cap": "Cap alone",
    "truncated": "Remove distant history",
    "exchanged": "Exchange distant history",
    "uncapped": "Uncapped",
    "full": "Full posterior",
    "filtered": "Earlier eight-token rule",
    "proposal": "Component floor",
}
NEAR = ("buffer", "full", "uncapped", "cap", "half", "proposal")
TRAIN = "a661a7686681ce992db0d502e693c49cfe7f8b9154d283ac157bf9d1924cd8bd"
DENSE = "522ed5fa2dfa28a24f6fee01b2f60d23b3eb933328c6062faf7562403b7cfd91"
DESIGN = "450a3852ac99b699edb8f1236c3ba3441f1dceafe7121c4b7b23ce9ac5c4e9a2"


def equal(a, b):
    check(abs(a - b) <= 1e-10, "summary mismatch")


def values(x):
    return (x["mean"], *sorted_values(x["by_domain"]))


def sorted_values(domains):
    return tuple(domains[k] for k in sorted(domains))


def anchor(actual, ref):
    for a, b in zip(
        (*values(actual), *actual["ci95"]), (*values(ref), *ref["ci95"]), strict=True
    ):
        equal(a, b)


def summary(x, n, absolute):
    domains = ("en", "math") if n == 36 else ("english", "chinese")
    check(set(x["by_domain"]) == set(domains), "domain names")
    a, b = x["ci95"]
    m, e, h = values(x)
    signs = tuple(x[k] for k in ("positive", "negative", "ties"))
    check(
        all(type(v) is int and v >= 0 for v in signs)
        and sum(signs) == n
        and all(type(v) is float and math.isfinite(v) for v in (a, b, m, e, h))
        and a <= b,
        "missing pairs or confidence limits",
    )
    equal(m, (e + 11 * h) / 12 if n == 36 else (e + h) / 2)
    if absolute:
        check(min(a, e, h, m) >= 0 and signs[1] == 0, "negative absolute value")
    if not signs[0]:
        check(max(e, h, m, b) <= 1.001e-12, "impossible positive estimate")
    if not signs[1]:
        check(min(e, h, m, a) >= -1.001e-12, "impossible negative estimate")


def validate(r, n, is_primary):
    check(
        (r["pairs"], r["recipients"], r["targets"]) == (n, n * 2, n * 512),
        "panel mismatch",
    )
    observed = r["observed"]
    check(
        observed["targets"] == r["targets"]
        and observed["recipients"] == r["recipients"]
        and set(observed["max_error"]) == set(NEAR) | {"gap", "alpha", "allowance"}
        and all(0 <= v <= 2e-10 for v in observed["max_error"].values()),
        "reference error",
    )
    check(
        0
        <= observed["takes_full"]
        <= observed["partial_overlap"]
        <= observed["changed"]
        <= r["targets"]
        and 0 <= observed["largest_gap"] <= 1
        and 0 <= observed["lowest_allowance"] <= C,
        "impossible mixture",
    )
    weight = observed["mean_weight_over_changes"]
    check(
        (weight is None and not observed["changed"])
        or (type(weight) is float and 0 <= weight <= 1 and observed["changed"] > 0),
        "unexpected weights",
    )
    rules = NEAR + (("filtered",) if n == 36 else ())
    scores = r["levels"]
    check(set(rules) == set(scores) == set(r["risk"]), "policies")
    for key in rules:
        check(set(scores[key]) == set(r["risk"][key]) == set(VIEWS), "views")
        for view in VIEWS:
            x = scores[key][view]
            z = r["risk"][key][view]
            summary(x, n, True)
            summary(z["worst"], n, True)
            m = z["max_interval"]
            count = z["intervals_above_cap"]
            check(
                type(count) is int
                and 0 <= count <= 2 * n
                and math.isfinite(m)
                and m >= 0
                and (count > 0) == (m > C + 1e-9)
                and m / (2 * n) - 1e-10 <= z["worst"]["mean"] <= m + 1e-10
                and z["worst"]["mean"]
                >= 256 * (x["mean"] - scores["buffer"][view]["mean"]) - 1e-9,
                "span order",
            )
            if key not in ("full", "uncapped"):
                check(count == 0, "span limit exceeded")
            if key == "buffer" or (view == "truncated" and n == 36):
                anchor(x, scores["buffer"]["intact"])
                equal(m, 0)
    contrasts = r["contrasts"]
    check(
        set(contrasts) == (set(rules) - {"proposal"}) | {"truncated", "exchanged"},
        "contrasts",
    )
    for k, v in contrasts.items():
        summary(v, n, False)
        other = scores["proposal"][k] if k in VIEWS else scores[k]["intact"]
        for d, t, b in zip(
            values(v), values(other), values(scores["proposal"]["intact"]), strict=True
        ):
            equal(d, t - b)
        check(
            ("band95" in v) == (n == 20 and k in PRIMARY),
            "unexpected simultaneous limits",
        )
        if n == 20 and k in PRIMARY:
            radius = r["radius"]
            check(math.isfinite(radius) and radius >= 0, "band width")
            for endpoint, side in zip(v["band95"], (-1, 1), strict=True):
                equal(endpoint, v["mean"] + side * radius)
    check(
        ("criteria" in r) == is_primary and ("radius" in r) == (n == 20),
        "wrong panel decision",
    )
    if is_primary:
        wins = [k for k in PRIMARY if contrasts[k]["band95"][0] > 0]
        decision = dict(
            positive_lower_band=wins,
            all_five=len(wins) == 5,
            useful_beyond_131k=all(k in wins for k in PRIMARY[-2:]),
        )
        check(digest(decision) == digest(r["criteria"]), "different decision")


def audit(path, pin, dev=None):
    d = read(path, pin)
    digest(d)
    tree = ast.parse((HERE / "run.py").read_text())
    nodes = [
        s
        for s in tree.body
        if isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id == "SOURCES"
    ]
    files = ast.literal_eval(nodes[0].value)
    check(
        len(nodes) == 1
        and all((HERE.parent / k).resolve().is_relative_to(HERE.parent) for k in files)
        and d["code"] == {k: file_hash(HERE.parent / k) for k in files}
        and d["design"] == DESIGN == file_hash(HERE / "DESIGN.md"),
        "changed source or protocol",
    )
    check(
        (d["version"], d["cycle"], d["arm"], d["seed"], d["draws"])
        == ("mass-floor-v1", 4, "F2", 42, 10000)
        and d["eligible_for_selection"] is False,
        "wrong study",
    )
    groups = d["results"]
    if dev is None:
        prior = read(HERE.parent / "interval_copy/comparison.json", TRAIN)
        check(
            d["panel"] == "scheduled_training"
            and d["previous"] == TRAIN
            and d["ordered"] == prior["ordered"]
            and set(groups) == {"10882", "11394"}
            and d["cache"]
            == "597a6fc5503291b1e40caaa3a844d3c807acc2310d7b34901a598c36c21e3429",
            "wrong training data",
        )
        for step, stage in (("10882", "earlier"), ("11394", "primary")):
            check(
                set(groups[step]) == {"neural65", "neural131"}, "missing neural width"
            )
            for name, r in groups[step].items():
                validate(r, 36, False)
                ref = prior["results"][name][stage]
                for k, z in (
                    ("buffer", "buffer"),
                    ("filtered", "capped"),
                    ("uncapped", "full_budget"),
                ):
                    anchor(r["levels"][k]["intact"], ref[z + ".loss"])
                    anchor(r["risk"][k]["intact"]["worst"], ref[z + ".worst"])
    else:
        prior = read(dev, d["previous"])
        check(
            d["panel"] == "constructed_development"
            and d["ordered"] == prior["docs"]
            and prior["step"] == d["step"] == 11650
            and prior["select"] is False
            and all(
                prior[k] == d[k] for k in ("reader", "chain", "boundary", "seed", "arm")
            )
            and set(groups) == {"short", "long"},
            "wrong development panel",
        )
        for name, r in groups.items():
            validate(r, 20, name == "short")
            previous = prior["results"]["outcomes"]["all"]["paths"]
            anchor(r["levels"]["buffer"]["intact"], previous[name + ".local"])
            for v, z in zip(VIEWS, ("full", "buffer", "exchange"), strict=True):
                anchor(r["levels"]["full"][v], previous[name + "." + z])
    return groups


def display(x, key="ci95"):
    a, b = x[key]
    return f"{x['mean']:+.7f} [{a:+.7f}, {b:+.7f}]"


def render(path, pin, dev=None):
    groups = audit(path, pin, dev)
    if dev:
        main = groups["short"]
        d = main["criteria"]
        verdict = "passed" if d["all_five"] else "failed"
        remote = "supported" if d["useful_beyond_131k"] else "unresolved"
        yield "# Does a 4K neural reader benefit from the 262K continuation history?"
        yield ""
        yield (
            f"The joint criterion **{verdict}**. Evidence from beyond 131,072 positions is "
            f"**{remote}** under the two distance tests. The five registered contrasts use a "
            f"common simultaneous radius of {main['radius']:.7f} nats per target."
        )
        order = [("4K neural input", main), ("262K neural input", groups["long"])]
        domains = ("english", "chinese")
        panel = "The development panel includes 10 English and 10 Chinese reciprocal pairs with packed backgrounds."
    else:
        yield "# How much likelihood does the component floor retain on 131K training histories?"
        yield ""
        yield (
            "The 131K comparison is descriptive. These training histories were examined before the "
            "[new design](DESIGN.md). Truncation here gives the identical near posterior by construction."
        )
        order = [
            (f"Step {int(k):,} · {v} neural input", groups[k][key])
            for k in ("11394", "10882")
            for key, v in (("neural65", "65K"), ("neural131", "131K"))
        ]
        domains = ("en", "math")
        panel = "The training sample includes three English and 33 math reciprocal pairs. Math dominates these estimates."
    yield ""
    yield (
        "All contrasts subtract the proposed prediction loss from the named alternative. Positive values favor "
        "the proposal. Signs count entire pairs. A span is a contiguous part of one recipient’s 256 targets. "
        "Worst span is cumulative excess over the near posterior, in nats. The final column counts recipients "
        "whose maximum span exceeded a quarter bit."
    )
    for title, r in order:
        yield ""
        yield "## " + title
        yield ""
        a = r["observed"]
        yield (
            f"The sparse coefficient deficit exceeded the reporting tolerance on {a['changed']:,} of "
            f"{a['targets']:,} intact targets. On {a['takes_full']:,} of those targets the reader could "
            "use the full posterior directly."
        )
        yield ""
        band = " Simultaneous 95% |" if dev else ""
        domain = "English | Chinese" if dev else "English | Math"
        yield "| Alternative | Difference [95% CI] |" + band + " " + domain + " | + / − / tied |"
        yield "|---|---:|" + ("---:|" if dev else "") + "---:|---:|---:|"
        for name in (*PRIMARY, "uncapped", "full", "filtered"):
            if name not in r["contrasts"]:
                continue
            x = r["contrasts"][name]
            if "band95" in x:
                left, right = x["band95"]
                extra = f" [{left:+.7f}, {right:+.7f}] |"
            else:
                extra = " — |" if dev else ""
            a, b = [x["by_domain"][k] for k in domains]
            yield (
                f"| {NAMES[name]} | {display(x)} |{extra} {a:+.7f} | {b:+.7f} | "
                f"{x['positive']} / {x['negative']} / {x['ties']} |"
            )
        yield ""
        yield "| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |"
        yield "|---|---:|---:|---:|---:|---:|---:|"
        for name in (
            "proposal",
            "cap",
            "half",
            "uncapped",
            "full",
            "buffer",
            "filtered",
        ):
            if name not in r["levels"]:
                continue
            z = r["risk"][name]["intact"]
            row = " | ".join(f"{r['levels'][name][k]['mean']:.7f}" for k in VIEWS)
            yield (
                f"| {NAMES[name]} | {row} | {z['worst']['mean']:.7f} | "
                f"{z['max_interval']:.7f} | {z['intervals_above_cap']} |"
            )
    yield ""
    yield (
        panel
        + " All estimates condition on training seed 42 and use 10,000 paired draws within domain. "
        "The interval limit protects against cumulative increases relative to B, the near posterior, "
        "within a single continuous history. It does not guarantee lower mean NLL or correct generation."
    )
    yield ""
    yield f"Aggregate SHA-256 [`{pin}`]({path.name})."


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--development", type=Path)
    args = cli.parse_args()
    path = HERE / ("development.json" if args.development else "training.json")
    print("\n".join(render(path, args.sha256, args.development)))
