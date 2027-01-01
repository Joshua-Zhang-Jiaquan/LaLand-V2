"""Verify the public frozen-readout transfer aggregate without the numerical stack."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, isclose, log
from pathlib import Path
import re

from pair_access.table import count, edges, keys, need, partition

PLAN = "b710ae0fb57943dd0312ee355f7b1728f7e189f5ec2e8e055dcf27b9834da438"
PARENT = "12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369"
TRAINING = "654c4809cff6df945b616b9e198116e3562693407743cb441d5d05409e7dafa9"
HEADS = ("aligned", "add", "squares", "shifted", "cross", "pooled_add", "pooled_squares", "pooled_pair")
SETS = ("replica", "reused")
VIEWS = ("fresh", "common", "split", "unseen", "distractors")
CHANGES = {"offset": ("split", "common"), "names": ("unseen", "fresh"),
           "noise": ("distractors", "fresh")}


def _digest(value):
    need(type(value) is str and re.fullmatch("[a-f0-9]{64}", value))
    return value


def _source(path, pin):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs))
        return obj

    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == _digest(pin))
    return json.loads(raw, object_pairs_hook=unique)


def _frozen():
    here = Path(__file__).parent
    need(sha256((here/"DESIGN.md").read_bytes()).hexdigest() == PLAN)
    parent = _source(here.parent/"neural_pairs"/"result.json", PARENT)
    need(parent["capture"] == TRAINING)
    keys(parent["fits"], HEADS)
    return {h: _digest(parent["fits"][h]["digest"]) for h in HEADS}


def _number(x):
    need(type(x) is float and isfinite(x))
    return x


def _score(row):
    keys(row, ("rows", "groups", "sets", "correct", "strict", "near", "complete", "complete_strict",
               "fixed_question", "fixed_archive", "accuracy", "nll", "median_abs_margin", "name_changes"))
    need(count(row["rows"], 192) == 192 and count(row["groups"], 12) == 12)
    c, s, near = (count(row[k], 192) for k in ("correct", "strict", "near"))
    need(_number(row["accuracy"]) == c/192 and c-s <= min(near, 96))
    partition(c, row["complete"], 12, 16)
    partition(s, row["complete_strict"], 12, 16)
    need(row["complete"]-row["complete_strict"] <= near)
    edges(row)
    loss, margin = (_number(row[k]) for k in ("nll", "median_abs_margin"))
    need(loss >= 0 and loss >= max(192-c, 192-s, near)*log(2)/192 - 1e-12)
    need(margin >= 0 and (near >= 96 or margin > 1e-12) and (near <= 96 or margin <= 1e-12))


def _contrast(record, left, right):
    keys(record, ("mean", "ci95", "positive", "negative", "near"))
    p, n, near = (count(record[k], 12) for k in ("positive", "negative", "near"))
    need(0 <= 12-p-n <= near)
    mean = _number(record["mean"])
    # The scorer independently reconciles two NLL reductions to 1e-11 per head.
    need(isclose(mean, left-right, rel_tol=1e-12, abs_tol=2.1e-11))
    ci = record["ci95"]
    need(type(ci) is list and len(ci) == 2)
    low, high = map(_number, ci)
    # Each layout loss is nonnegative and at most twelve times its panel mean.
    need(-12*right-3e-10 <= low <= high <= 12*left+3e-10)
    if not n:
        need(low >= 0 and (mean > 0 if p else mean == high == 0))
    if not p:
        need(high <= 0 and (mean < 0 if n else mean == low == 0))
    need((p != 12 or low > 0) and (n != 12 or high < 0))
    if near == 12:
        need(max(abs(x) for x in (mean, low, high)) <= 1.000001e-12)


def verify(data, capture):
    keys(data, ("version", "capture", "training", "parent", "plan", "primary", "rows",
                "fitting_rows", "heads", "seed", "generated", "training_credit", "checks", "namespaces"))
    need(data["capture"] == _digest(capture) and capture != TRAINING and data["training"] == TRAINING
         and data["parent"] == PARENT and data["plan"] == PLAN and data["generated"] is True
         and data["primary"] == ["replica", "offset"])
    for k, n in dict(version=1, rows=1920, fitting_rows=768, seed=42, training_credit=0).items():
        need(count(data[k], n) == n)
    keys(data["checks"], ("permutations", "singletons"))
    need(count(data["checks"]["permutations"], 80) == 80
         and count(data["checks"]["singletons"], 15360) == 15360)
    need(data["heads"] == _frozen())
    keys(data["namespaces"], SETS)
    for record in data["namespaces"].values():
        keys(record, ("panels", "aligned_changes", "checks"))
        panels, changes, checks = record["panels"], record["aligned_changes"], record["checks"]
        keys(panels, VIEWS)
        keys(changes, CHANGES)
        keys(checks, ("signals", "offset_sensitive"))
        keys(checks["signals"], VIEWS)
        aligned = {}
        for view, p in panels.items():
            keys(p, ("scores", "minus_aligned"))
            keys(p["scores"], HEADS)
            keys(p["minus_aligned"], HEADS[1:])
            for s in p["scores"].values():
                _score(s)
            a = p["scores"]["aligned"]
            aligned[view] = a["nll"]
            for h, c in p["minus_aligned"].items():
                _contrast(c, p["scores"][h]["nll"], a["nll"])
            bits = checks["signals"][view]
            keys(bits, ("majority", "below_log_two"))
            need(bits["majority"] is (a["correct"] > 96)
                 and bits["below_log_two"] is (a["nll"] < log(2)))
        for key, (a, b) in CHANGES.items():
            _contrast(changes[key], aligned[a], aligned[b])
        need(checks["offset_sensitive"] is (changes["offset"]["ci95"][0] > 0))
    return data


def _interval(c):
    a, b = c["ci95"]
    return f"{c['mean']:+.6g} [{a:+.6g}, {b:+.6g}]"


def _signs(c):
    return f"{c['positive']} / {c['negative']} / {c['near']}"


def _details(panels, source):
    lines = ["<details>", f"<summary>{source.title()} · All eight heads and name changes</summary>", "",
             "Strict counts rows where the target logit beats the other answer token. Near counts "
             "absolute two-answer margins up to 1e-12. Complete requires every one of 16 answers "
             "in a layout to be correct. The strict and greedy tests use different criteria.", "",
             "| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Strict 4×4 /12 | "
             "Head − aligned [95%] | Layouts + / − / near |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VIEWS:
        for h in HEADS:
            r = panels[v]["scores"][h]
            c = panels[v]["minus_aligned"].get(h)
            lines.append(f"| {v} | {h.replace('_', ' ')} | {r['nll']:.6f} | {r['correct']} | "
                         f"{r['strict']} | {r['near']} | {r['complete']} | {r['complete_strict']} | "
                         f"{_interval(c) if c else 'reference'} | {_signs(c) if c else '—'} |")
    lines.extend(["", "At a fixed question or archive, success requires all four answers. "
                  "On a fixed archive, changing one queried name flips the target and changing "
                  "two preserves it. A flip counts a changed greedy answer. Both requires both "
                  "endpoints correct. Edges overlap.", "",
                  "| View | Head | Question /48 | Archive /48 | One name flips /192 | Both /192 | "
                  "Two names flips /96 | Both /96 | Median absolute margin |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for v in VIEWS:
        for h in HEADS:
            r = panels[v]["scores"][h]
            a, b = (r["name_changes"][k] for k in ("single", "double"))
            lines.append(f"| {v} | {h.replace('_', ' ')} | {r['fixed_question']} | {r['fixed_archive']} | "
                         f"{a['changed']} | {a['both_correct']} | {b['changed']} | {b['both_correct']} | "
                         f"{r['median_abs_margin']:.6g} |")
    return lines + ["", "</details>", ""]


def render(data, capture):
    verify(data, capture)
    ns = data["namespaces"]
    primary = ns["replica"]["aligned_changes"]["offset"]
    low, high = primary["ci95"]
    if low > 0:
        finding = "The lower limit is positive, meeting the registered criterion for sensitivity to offsets."
    elif high < 0:
        finding = "Loss decreased under different shifts, opposite to the registered direction."
    else:
        finding = "The interval includes zero. Sensitivity to offsets remains inconclusive."
    lines = ["# How frozen P2 readouts respond to changes in the retrieved pages", "",
             "[Design](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)", "",
             "On the primary replica layouts, aligned loss under different shifts minus "
             f"loss under a common shift was **{_interval(primary)} nats per answer**. {finding}", "",
             "## Within the aligned readout", "",
             "Positive means the first view had higher loss. Each comparison pairs the same 12 "
             "layouts. Signs count positive and negative layout differences. Near counts absolute "
             "differences up to 1e-12 and can overlap either sign.", "",
             "| Namespace | First − second | Mean difference [95%] | Layouts + / − / near |",
             "|---|---|---:|---:|"]
    for name in SETS:
        for k, (a, b) in CHANGES.items():
            c = ns[name]["aligned_changes"][k]
            lines.append(f"| {name} | {a} − {b} | {_interval(c)} | {_signs(c)} |")
    lines += ["", "Fresh uses the original last slot. Common moves both values together. "
              "Split moves them to different slots. Unseen changes the value IDs. Distractors "
              "adds familiar IDs elsewhere on each page.", "",
              "## Aligned performance and pooled comparison", "",
              "Greedy chooses among all 96 tokens. Majority requires more than 96 correct. "
              "The NLL check requires loss strictly below ln(2), the loss of splitting mass "
              "equally between two answers. Positive pooled pair minus aligned favors aligned. "
              "Beating pooled alone cannot establish transfer if either check fails.", "",
              "| Namespace | View | NLL | Greedy /192 | Complete /12 | Majority | Below ln(2) | "
              "Pooled pair − aligned [95%] | Layouts + / − / near |",
              "|---|---|---:|---:|---:|---|---|---:|---:|"]
    label = {True: "yes", False: "no"}
    for name in SETS:
        for v in VIEWS:
            p = ns[name]["panels"][v]
            r, c = p["scores"]["aligned"], p["minus_aligned"]["pooled_pair"]
            bits = ns[name]["checks"]["signals"][v]
            lines.append(f"| {name} | {v} | {r['nll']:.6f} | {r['correct']} | {r['complete']} | "
                         f"{label[bits['majority']]} | {label[bits['below_log_two']]} | "
                         f"{_interval(c)} | {_signs(c)} |")
    lines.append("")
    for name in SETS:
        lines.extend(_details(ns[name]["panels"], name))
    lines += ["## Scope and uncertainty", "",
              "The [eight readouts](../neural_pairs/DESIGN.md) use frozen neural values and "
              "preprocessing fitted only on the original 768 training examples. Each head "
              "scored 1,920 rows. The capture used two previously studied development namespaces. "
              "The five views within each namespace share the same 12 layouts.", "",
              "Intervals use 10,000 shared paired draws of whole layouts with PCG64 seed 42 "
              "and percentile limits. They are pointwise and omit training variation. The "
              "aggregate verifies means, counts, decisions and published fit fingerprints. "
              "Reconstructing intervals and individual predictions requires the private features. "
              "These results cannot establish multi-step inference, improvement to the trained "
              "decoder or language benchmark performance."]
    return "\n".join(lines) + "\n"


def report(path, pin, capture):
    text = render(_source(path, pin), capture)
    return text + f"\nTransfer manifest SHA-256 `{capture}`\n\nAggregate SHA-256 `{pin}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--capture", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256, args.capture), end="")
