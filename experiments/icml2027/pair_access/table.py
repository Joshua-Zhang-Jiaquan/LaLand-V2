"""Verify a witnessed aggregate and emit the CPU calibration as Markdown. No fitting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, log
from pathlib import Path
import re

PINS = {
    "design": "7f17b1de35de840f60be3baab7fe42e171bba9290ab7271145bcc923fe38517c",
    "two": "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b",
    "four": "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f",
}
LABELS = {
    "pair": "Aligned pairs", "add": "Additive", "pair_shared": "Pairs across offsets",
    "add_shared": "Additive across offsets", "shift": "Shift second page",
    "pair_drop_first": "Pairs, first hidden", "pair_drop_second": "Pairs, second hidden",
    "pair_drop_both": "Pairs, both hidden", "add_drop_first": "Additive, first hidden",
    "add_drop_second": "Additive, second hidden",
}
FITS = tuple(LABELS)[:5]
PANELS = {"640": "Two records at 640", "1280": "Two records at 1,280",
          "binding": "Four records at 1,280"}
FIELDS = {"rows", "correct", "accuracy", "nll", "groups", "complete", "strict", "complete_strict"}


def need(test):
    if not test:
        raise ValueError("inconsistent page access aggregate")


def keys(value, names):
    need(type(value) is dict and value.keys() == set(names))


def count(value, maximum):
    need(type(value) is int and 0 <= value <= maximum)
    return value


def partition(success, complete, groups, size):
    """An incomplete group contains at most size - 1 successes."""
    need(size * count(complete, groups) <= success <= groups * (size - 1) + complete)


def edges(row):
    """Each fixed archive has four questions on a square and two diagonals."""
    c, f = row["correct"], row["complete"]
    need(count(row["sets"], 48) == 48)
    for field in ("fixed_question", "fixed_archive"):
        partition(c, row[field], 48, 4)
        partition(row[field], f, 12, 4)
    archive = row["fixed_archive"]
    graph = row["name_changes"]
    keys(graph, ("single", "double"))
    both = 0
    for name, degree in (("single", 2), ("double", 1)):
        g, n = graph[name], 96 * degree
        keys(g, ("edges", "changed", "both_correct"))
        need(count(g["edges"], n) == n)
        flips = count(g["changed"], n)
        b = count(g["both_correct"], n)
        # Correct endpoints have different labels only on the square's sides.
        need(b <= (flips if name == "single" else n - flips))
        need(0 <= degree*c - 2*b <= n - b)
        need(2 * degree * archive <= b <= degree * (48 + archive))
        both += b
    side, diagonal = graph["single"]["changed"], graph["double"]["changed"]
    # At least two sides change in a nonconstant square. If both diagonals
    # preserve the ID then either all four sides or none of them flip.
    need(side != 1 and diagonal <= side and (diagonal or side % 4 == 0))
    # A fixed archive with k successes contributes choose(k,2) correct edges.
    rest, singles = 48 - archive, c - 4*archive
    for triples in range(rest + 1):
        doubles = both - 6*archive - 3*triples
        ones = singles - 3*triples - 2*doubles
        if min(doubles, ones) >= 0 and triples + doubles + ones <= rest:
            return
    raise ValueError("impossible number of edges with two correct endpoints")


def score(row, four):
    n, groups, size = (192, 12, 16) if four else (96, 24, 4)
    extra = {"sets", "fixed_question", "fixed_archive", "name_changes"} if four else set()
    keys(row, FIELDS | extra)
    need(count(row["rows"], n) == n and count(row["groups"], groups) == groups)
    c = count(row["correct"], n)
    s = count(row["strict"], c)
    # Only two IDs ever get positive counts. A binary tie can win on at
    # most the half of the cases labelled with the smaller of those two IDs.
    need(c - s <= n//2 and type(row["accuracy"]) is float and row["accuracy"] == c/n)
    partition(c, row["complete"], groups, size)
    partition(s, row["complete_strict"], groups, size)
    need(row["complete_strict"] <= row["complete"])
    loss = row["nll"]
    need(type(loss) is float and isfinite(loss) and loss >= (1-s/n) * log(2) - 1e-12)
    if four:
        edges(row)


def controls(scores, clean, four):
    for name, row in scores.items():
        score(row, four)
        if name.startswith("pair_drop"):
            need(row["correct"] == 0 and abs(row["nll"] - log(96)) < 1e-12)
            if four:
                need(all(g["changed"] == 0 for g in row["name_changes"].values()))
        if clean:
            # With both addresses correct, only the aligned value pair has a
            # target imbalance. Every other feature is balanced in training.
            if name in ("pair", "pair_shared"):
                need(row["strict"] == row["rows"])
            else:
                need(row["strict"] == 0 and row["nll"] <= log(96) + 1e-12)
            if name.startswith("add"):
                need(row["correct"] == row["rows"] // 2)
                if four:
                    need(all(g["changed"] == 0 for g in row["name_changes"].values()))
            if four and row["strict"] == 0:
                need(row["name_changes"]["single"]["both_correct"] == 0)
    if clean:
        # Sharing adds only balanced nuisance counts. Withholding an additive
        # feature removes votes for both target IDs against the other 94.
        for better, worse in (("pair_shared", "pair"), ("add_shared", "add"),
                              ("add", "add_drop_first"), ("add", "add_drop_second")):
            need(scores[better]["nll"] <= scores[worse]["nll"] + 1e-12)


def verify(data):
    keys(data, {*PINS, "version", "torch", "seed", "generated", "select", "training_credit",
                "checks", "fitting", "panels"})
    need(data["version"] == "pair-access-v1" and all(data[k] == h for k, h in PINS.items()))
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == PINS["design"])
    need(type(data["torch"]) is str and re.fullmatch(r"[0-9]+\.[0-9][a-zA-Z0-9+_.-]*", data["torch"]))
    need(data["generated"] is True and data["select"] is False
         and count(data["seed"], 42) == 42 and count(data["training_credit"], 0) == 0)
    fit = data["fitting"]
    keys(fit, ("rows", "both_pages", "coordinates"))
    need(count(fit["rows"], 768) == 768)
    fitted = count(fit["both_pages"], 768)
    coords = fit["coordinates"]
    keys(coords, FITS)
    for name, limit in zip(FITS, (768*16, 96*16, 96*97//2, 96, 768*16), strict=True):
        need(count(coords[name], limit) >= int(fitted > 0))
    for key in ("pair", "add"):
        need(coords[key + "_shared"] <= coords[key] <= 16*coords[key + "_shared"])
    keys(data["panels"], PANELS)
    for name, block in data["panels"].items():
        keys(block, ("rows", "both_pages", "scores"))
        n = 192 if name == "binding" else 96
        need(count(block["rows"], n) == n)
        seen = count(block["both_pages"], n)
        keys(block["scores"], LABELS)
        controls(block["scores"], fitted == 768 and seen == n, name == "binding")
    checks = data["checks"]
    keys(checks, ("direct", "audited_quartets"))
    need(count(checks["direct"], 1152) == fit["rows"] + sum(p["rows"] for p in data["panels"].values())
         and count(checks["audited_quartets"], 7) == 7)


def render(data):
    verify(data)
    fit = data["fitting"]
    lines = [
        "# Prediction from two selected raw pages", "",
        "[Design](DESIGN.md) · [Method and reproduction](README.md)", "",
        f"The lexical lookup selected both requested pages on **{fit['both_pages']}/768** "
        "generated fitting rows. Five linear heads took one full-batch gradient step "
        "from zero on all 96 vocabulary IDs. The five masking controls reused fitted heads. "
        "Every row counts, including any misses.", "",
        "NLL is in nats per answer. Strict counts rows where the correct answer outranks the other "
        "binary answer. Greedy uses all 96 IDs. Complete requires every greedy answer in a group "
        "to be correct. Complete strict applies the strict rule to every row. A group contains "
        "four assignments at two records or all 16 questions and assignments at four records.", "",
    ]
    for name, label in PANELS.items():
        panel = data["panels"][name]
        lines.extend([f"## {label}", "", f"Both pages selected on {panel['both_pages']}/{panel['rows']} rows.", "",
                      "| Head | NLL | Greedy | Strict | Complete | Complete strict |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key, title in LABELS.items():
            r = panel["scores"][key]
            lines.append(f"| {title} | {r['nll']:.6f} | {r['correct']}/{r['rows']} | "
                         f"{r['strict']}/{r['rows']} | {r['complete']}/{r['groups']} | "
                         f"{r['complete_strict']}/{r['groups']} |")
        lines.append("")
    lines.extend(["## Query changes on fixed archives", "",
                  "Changing one name flips the correct answer. Changing both preserves it. "
                  "Flip counts show changes in the greedy ID. Both correct requires correct "
                  "answers at both endpoints. The first two columns count complete sets of "
                  "four at fixed question or fixed archive. Edges overlap within each layout.", "",
                  "| Head | Question | Archive | One name, flips | Both correct | Two names, flips | Both correct |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for key, title in LABELS.items():
        row = data["panels"]["binding"]["scores"][key]
        one, two = (row["name_changes"][k] for k in ("single", "double"))
        lines.append(f"| {title} | {row['fixed_question']}/48 | {row['fixed_archive']}/48 | "
                     f"{one['changed']}/192 | {one['both_correct']}/192 | "
                     f"{two['changed']}/96 | {two['both_correct']}/96 |")
    lines.extend(["", "## Interpretation", "",
                  "A raw pair table can rank the right ID first yet have worse NLL than a model "
                  "concentrating probability on two tokens. A single update can leave substantial "
                  "mass on the other 94 IDs. Feature scale affects NLL. An answer tie fails the "
                  "strict check. Greedy ties go to the lowest ID, so a tie between the two leading "
                  "answers can score half correct. With either page hidden, the pair head has no "
                  "features and ties all 96 IDs, giving zero correct by construction.", "",
                  "These reused layouts test access to a fixed binary vocabulary and format. "
                  "The raw readout bypasses the learned writer, recurrent state and decoder. "
                  "Scores cannot establish generalization to unseen values, better language "
                  "modeling or faster inference.", "",
                  f"All {data['checks']['direct']:,} ordered selections were cross-checked against "
                  f"a chronological scan. Extra causal controls covered seven quartets. "
                  f"CPU selector with PyTorch {data['torch']}."])
    return "\n".join(lines) + "\n"


def report(path, pin):
    def unique(pairs):
        out = dict(pairs)
        need(len(out) == len(pairs))
        return out

    with Path(path).open("rb") as f:
        raw = f.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == pin)
    data = json.loads(raw, object_pairs_hook=unique)
    return render(data) + f"\nAggregate SHA-256 `{pin}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256), end="")
