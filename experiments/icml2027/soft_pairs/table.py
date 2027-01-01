"""Verify one independently pinned, case-free public reduction and print Markdown."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite, log
from pathlib import Path

from pair_access.table import count, edges, keys, need, partition
from . import summary as s
from .preset import (STUDENTS, BRANCHES, DESIGN, EXPECTED, INITIAL, LIMIT, VIEWS,
                     conditions, encode, pin)


def _float(x):
    need(type(x) is float and isfinite(x))
    return x


def _fit(key, entry):
    arm, branch = s.ROSTER[key]
    keys(entry, ("index", "fit", "weights", "files", "start", "end", "parameters",
                 "extra", "updates", "misses", "clipped", "mean_nll_32"))
    keys(entry["files"], (f"{v}-{k}.json" for v, k in conditions(arm, branch)))
    need(all(pin(entry[k]) for k in ("index", "fit", "weights", "start", "end"))
         and all(pin(x) for x in entry["files"].values()))
    need(sha256(encode(dict(fit=entry["fit"], files=entry["files"]))).hexdigest() == entry["index"])
    extra = 0 if branch == "native" else 1280
    need(count(entry["extra"], extra) == extra
         and count(entry["parameters"], 58851+extra) == 58851+extra
         and count(entry["updates"], 192) == 192
         and (entry["start"] == INITIAL) == (branch == "native"))
    count(entry["misses"], 768)
    count(entry["clipped"], 192)
    need(all(_float(x) >= 0 for x in s.sequence(entry["mean_nll_32"], 6)))


def _score(x, kind, hits=None):
    keys(x, ("rows", "groups", "sets", "accuracy", "nll", "correct", "strict", "complete",
             "complete_strict", "fixed_question", "fixed_archive", "name_changes", "hits", "change"))
    need(count(x["rows"], 192) == 192 and count(x["groups"], 12) == 12)
    c, strict = (count(x[k], 192) for k in ("correct", "strict"))
    need(_float(x["accuracy"]) == c/192 and c-strict <= 96)
    partition(c, x["complete"], 12, 16)
    partition(strict, x["complete_strict"], 12, 16)
    edges(x)
    need(_float(x["nll"]) >= (192-min(c, strict))*log(2)/192-1e-12 and x["nll"] >= 0)
    seen = count(x["hits"], 192)
    if hits is not None:
        need(seen == (0 if kind == "no_memory" else hits))
    keys(x["change"], ("no_memory", "future", "permutation"))
    for k, d in x["change"].items():
        measured = kind == ("no_memory" if k == "no_memory" else "intact")
        need(0 <= _float(d) <= (LIMIT if measured else 0))


def _paired(x, a, b):
    keys(x, ("mean", "positive", "negative", "tied", "ci95", "extra_complete"))
    p, n, t = (count(x[k], 12) for k in ("positive", "negative", "tied"))
    need(p+n+t == 12 and type(x["extra_complete"]) is int
         and x["extra_complete"] == b["complete"]-a["complete"])
    mean = _float(x["mean"])
    lo, hi = map(_float, s.sequence(x["ci95"], 2))
    need(isclose(mean, a["nll"]-b["nll"], abs_tol=1e-12, rel_tol=1e-12)
         and -12*b["nll"]-1e-12 <= lo <= hi <= 12*a["nll"]+1e-12)
    if not n:
        need(lo >= 0 and (mean > 0 if p else mean == hi == 0))
    if not p:
        need(hi <= 0 and (mean < 0 if n else mean == lo == 0))
    need((p != 12 or lo > 0) and (n != 12 or hi < 0))


def verify(data):
    s.sources()
    keys(data, ("version", "design", "panel", "source", "seed", "generated", "credit_hours",
                "primary", "resampling", "fits", "views", "fixed", "tests"))
    need(data["version"] == s.VERSION and data["design"] == DESIGN
         and data["source"] == s.SOURCE and data["panel"] == EXPECTED
         and data["generated"] is True and data["primary"] == ["P2", "split"]
         and count(data["seed"], 42) == 42 and count(data["credit_hours"], 0) == 0)
    need(encode(data["resampling"]) == encode(dict(draws=10000, unit="layout", rng="PCG64", seed=42)))
    keys(data["fits"], s.ROSTER)
    for key, entry in data["fits"].items():
        _fit(key, entry)
    s.matched(data["fits"])
    keys(data["views"], VIEWS)
    for view in data["views"].values():
        keys(view, ("scores", "paired"))
        rows = view["scores"]
        keys(rows, s.ROSTER)
        for x in rows.values():
            _score(x, "intact", rows["P1-native"]["hits"])
        keys(view["paired"], (a+" minus "+b for a, b in s.PAIRS))
        for a, b in s.PAIRS:
            _paired(view["paired"][a+" minus "+b], rows[a], rows[b])
    split = data["views"]["split"]
    keys(data["fixed"], s.ROSTER)
    for key, variants in data["fixed"].items():
        keys(variants, (k for _, k in conditions(*s.ROSTER[key]) if k != "intact"))
        ref = split["scores"][key]
        for kind, obj in variants.items():
            keys(obj, ("score", "minus_intact"))
            _score(obj["score"], kind, ref["hits"])
            _paired(obj["minus_intact"], obj["score"], ref)
    keys(data["tests"], STUDENTS)
    for student in STUDENTS:
        joint = student+"-joint"
        controls = [student+"-native", student+"-marginal"]
        lower = min(split["paired"][c+" minus "+joint]["ci95"][0] for c in controls) > 0
        more = split["scores"][joint]["complete"] > max(split["scores"][c]["complete"]
                                                         for c in controls)
        x = data["tests"][student]
        keys(x, ("positive_lower_bounds", "more_complete", "passed"))
        need(x["positive_lower_bounds"] is lower and x["more_complete"] is more
             and x["passed"] is (more and lower))
    return data


def _effect(x):
    low, high = x["ci95"]
    return (f"{x['mean']:+.6g} [{low:+.6g}, {high:+.6g}] | "
            f"{x['positive']} / {x['negative']} / {x['tied']} | {x['extra_complete']:+d}")


def _observations(data):
    for view in VIEWS:
        for key, row in data["views"][view]["scores"].items():
            yield view, key, row
    for key, variants in data["fixed"].items():
        for kind, item in variants.items():
            yield "split, "+kind, key, item["score"]


def render(data):
    verify(data)
    status = {True: "pass", False: "fail"}
    flag = {True: "yes", False: "no"}
    p2 = data["tests"]["P2"]
    lines = [
        "# Coupling two retrieved pages for next-token prediction", "",
        "[Registered design](DESIGN.md) · [Reproduction](README.md) · [Full aggregate](result.json)", "",
        f"**P2 primary split-offset test — {status[p2['passed']]}.** Joint must have strictly positive "
        "lower limits for both loss gains and solve more complete layouts than each separately "
        "trained control. P1 repeats the criteria descriptively.", "",
        "| Student | Native /12 | Marginal /12 | Joint /12 | Both lower limits positive | More complete | Test |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    split = data["views"]["split"]["scores"]
    for arm in ("P2", "P1"):
        t = data["tests"][arm]
        solved = " | ".join(str(split[f"{arm}-{b}"]["complete"]) for b in BRANCHES)
        lines.append(f"| {arm} | {solved} | {flag[t['positive_lower_bounds']]} | "
                     f"{flag[t['more_complete']]} | {status[t['passed']]} |")
    lines += ["", "## Matched fits", "",
              "NLL uses all 96 vocabulary tokens in nats per answer. Greedy counts top-one wins. "
              "Strict counts correct signs against the other answer, with ties failing. Complete "
              "requires all 16 greedy answers on a layout. Hits count both requested pages. Every "
              "row contributes, even on a miss. Each view reuses the same 12 layouts.", "",
              "| View | Fit | NLL | Hits /192 | Greedy /192 | Strict /192 | Complete /12 | All strict /12 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v in VIEWS:
        for key in s.ROSTER:
            x = data["views"][v]["scores"][key]
            lines.append(f"| {v} | {key} | {x['nll']:.6f} | {x['hits']} | {x['correct']} | "
                         f"{x['strict']} | {x['complete']} | {x['complete_strict']} |")
    lines += ["", "Positive loss gains and extra complete layouts favor the second fit. "
              "Signs count layouts with positive, negative or exactly zero loss differences. "
              "The last three comparisons per view test P2 against P1 for each branch.", "",
              "| View | First − second | NLL gain [95%] | Layouts + / − / tied | Extra complete |",
              "|---|---|---:|---:|---:|"]
    for v in VIEWS:
        for a, b in s.PAIRS:
            x = data["views"][v]["paired"][a+" minus "+b]
            lines.append(f"| {v} | {a} − {b} | {_effect(x)} |")
    lines += ["", "## Fixed-weight interventions on split offsets", "",
              "Here the comparison is intervention minus intact NLL on the same fitted model. "
              "Positive favors intact. Off suppresses only the residual branch. Marginal "
              "replaces joint weights by the product of their marginals at inference. "
              "No feedback resets the second update to the initial state. No memory disables "
              "both history routes. These changes differ from independently training a control.", "",
              "| Fit | Intervention | NLL | Greedy /192 | Strict /192 | Complete /12 | "
              "Intact gain [95%] | Layouts + / − / tied | Extra complete |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in s.ROSTER:
        for _, kind in conditions(*s.ROSTER[key]):
            if kind != "intact":
                record = data["fixed"][key][kind]
                r = record["score"]
                lines.append(f"| {key} | {kind.replace('_', ' ')} | {r['nll']:.6f} | {r['correct']} | "
                             f"{r['strict']} | {r['complete']} | {_effect(record['minus_intact'])} |")
    lines += ["", "<details>", "<summary>Query changes at a fixed archive</summary>", "",
              "The first two counts require all four answers at a fixed question or archive. "
              "Changing one name flips the target and changing two preserves it. Flips count "
              "greedy answer changes. Both requires two correct endpoints. Edges overlap.", "",
              "| Panel | Fit | Question /48 | Archive /48 | One name flips /192 | Both /192 | "
              "Two names flips /96 | Both /96 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v, key, r in _observations(data):
        one, two = (r["name_changes"][k] for k in ("single", "double"))
        lines.append(f"| {v} | {key} | {r['fixed_question']} | {r['fixed_archive']} | "
                     f"{one['changed']} | {one['both_correct']} | {two['changed']} | {two['both_correct']} |")
    lines += ["", "</details>", "", "## Training and controls", "",
              "One seed, 192 AdamW updates and 768 generated training answers per fit. NLL columns "
              "average successive 32-update blocks. Clipped counts gradient norms above one.", "",
              "| Fit | Parameters | Extra | Misses /768 | Clipped | 1–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in s.ROSTER:
        x = data["fits"][key]
        means = " | ".join(f"{a:.5f}" for a in x["mean_nll_32"])
        lines.append(f"| {key} | {x['parameters']:,} | {x['extra']:,} | {x['misses']} | {x['clipped']} | {means} |")
    future, perm, disabled = [max(r["change"][k] for _, _, r in _observations(data))
                              for k in ("future", "permutation", "no_memory")]
    lines += ["", f"Maximum logit changes were {future:.5g} under future mutation and {perm:.5g} "
              "under permutation of the first quartet of each intact panel. With memory removed, "
              f"the largest within-quartet range was {disabled:.5g} across all split cases. "
              "The tolerance was 0.00002.", "",
              "Intervals are pointwise paired percentiles using the same 10,000 draws of 12 whole "
              "layouts with PCG64 seed 42. They omit training variation and multiple comparisons. "
              "Familiar values, offset changes, unfamiliar IDs and distractors probe different "
              "failure modes on one synthetic template. A joint advantage alone cannot identify "
              "a benefit of another transition. These results establish neither a language gain "
              "nor a speedup and confer no scaling approval."]
    return "\n".join(lines) + "\n"


def report(path, digest):
    def unique(pairs):
        data = dict(pairs)
        need(len(data) == len(pairs))
        return data

    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == digest)
    return render(json.loads(raw, object_pairs_hook=unique)) + f"\nAggregate SHA-256 `{digest}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256), end="")
