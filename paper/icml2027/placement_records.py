"""Reconstruct paired placement results and recovery limits from training aggregates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "results/placement.tex"
BASELINE = "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
SOURCES = {
    "position_control": "8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973",
    "placement_bound": "272cd7d792a64dc388d418cc8ebac3634d492a1fef2bb67952708b1ffc291924",
}
DESIGNS = {
    "signature_gate": "169810d7b797d0f1f2fda7535448b3495ff9bbf7aeaf1bc3166bfffedf06d069",
    "position_control": "0663a51bd2b9602c7b5b852ec2b0294db62f213c35870d6fd6f338adbee49371",
    "placement_bound": "db33bca577b912b74c954e94aeb33d5dd9025f13ca2b4a8b1fb80b07bc3e4353",
}
TASKS = ("span", "update", "related", "math")
CUTS = ("total", "first", *TASKS)
LEVELS = ("selected", "raw")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, expected):
    blob = path.read_bytes()
    need(sha256(blob).hexdigest() == expected, "changed input " + path.name)
    return blob


def read(root=ROOT.parents[1]):
    experiments = root / "experiments/icml2027"
    for name, pin in DESIGNS.items():
        pinned(experiments / name / "DESIGN.md", pin)
    path = root / "results/icml2027/screens/signature-gate.json"
    records = {"signature_gate": json.loads(pinned(path, BASELINE))}
    for name, pin in SOURCES.items():
        records[name] = json.loads(pinned(experiments / name / "evidence.json", pin))
    return records


def provenance(records):
    for key, pin in DESIGNS.items():
        entry = records[key]
        meta = entry if key == "signature_gate" else entry["source"]
        need(
            meta["split"] == "training"
            and meta["exploratory"] is True
            and meta["eligible_for_nomination"] is False
            and entry["source"]["design"] == pin,
            "design or split",
        )
    original = records["signature_gate"]
    x, y = (records[k]["source"] for k in SOURCES)
    prior = json.dumps(original["source"], sort_keys=True, separators=(",", ":")).encode()
    need(
        x["original"] == BASELINE
        and x["fit"] == original["private_fit_sha256"]
        and x["previous"] == y["previous"] == sha256(prior).hexdigest()
        and x["views"] == [0, 1, 2, 3]
        and x["precision"] == "fp32"
        and x["negative_control"] == "bijective_id"
        and y["placement"] == SOURCES["position_control"]
        and y["training_only"] is True,
        "placement provenance",
    )


def counts(values, n):
    return all(type(z) is int and 0 <= z <= n for z in values)


def baseline(record, linked):
    v = record["views"][0]
    good = linked["accepted_correct"]["lookup"]
    bad = linked["accepted_wrong"]["lookup"]
    need(
        record["questions"] == linked["queries"]
        and v["complete"] == linked["eligible"]
        and v["complete_hit"] == linked["eligible_correct"]
        and v["lookup_hit"] == good
        and v["lookup_wrong"] == bad
        and v["lookup"] == good + bad,
        "original acceptance",
    )


def paired(row, n, k):
    """Check acceptance itself separately from accepted correct proposals."""
    views = row["views"]
    a = views[0]["lookup"]
    need(
        row["questions"] == n
        and len(views) == k
        and row["lookup_changed"] == 0
        and row["scored_top_changed"] == n,
        "paired coverage",
    )
    for j, v in enumerate(views):
        need(
            counts(v.values(), n)
            and v["complete"] == n
            and v["complete_hit"] == v["target_hit"] == (0 if j else n)
            and v["lookup"] == a
            and v["lookup_hit"] == (0 if j else a)
            and v["lookup_wrong"] == a - v["lookup_hit"],
            "changed recovery",
        )
    for key in ("target_hit", "lookup_hit", "lookup"):
        pairs = row["contrast"][key]
        need(
            counts(pairs.values(), n)
            and sum(pairs.values()) == n
            and views[0][key] == pairs["both"] + pairs["loss"]
            and views[1][key] == pairs["both"] + pairs["win"]
            and (key != "lookup" or pairs["both"] == a),
            "paired direction or decision",
        )
        if key != "lookup":
            hits = sum(v[key] for v in views)
            need(
                row["success_counts"][key] == dict(zero=n - hits, once=hits, multiple=0),
                "fixed address bound",
            )


def placement(base, trial):
    groups = trial["groups"]
    original, two, four = (groups[s] for s in ("all", "two", "four"))
    linked = base["linked"]
    margins = dict(total=linked["all"], first=linked["first_query"], **linked["by_task"])
    need(
        base["labels"] == trial["labels"] == 64302
        and trial["questions"] == original["total"]["questions"] == 16384
        and original["total"]["rows"] == original["first"]["questions"] == 1024
        and all(set(g) == set(CUTS) for g in (original, two, four)),
        "training replay",
    )
    for name in CUTS:
        baseline(original[name], margins[name])
        m = two[name]["questions"]
        need(
            m <= original[name]["questions"]
            and four[name]["rows"] == two[name]["rows"] <= original[name]["rows"]
            and two[name]["views"] == four[name]["views"][:2],
            "common placement subset",
        )
        paired(two[name], m, 2)
        paired(four[name], m, 4)
    g = four["total"]
    n = g["questions"]
    need(
        0 < g["rows"] <= n <= 16 * g["rows"]
        and n == sum(four[t]["questions"] for t in TASKS)
        and four["math"]["questions"] == 0,
        "row or task coverage",
    )
    for i, view in enumerate(g["views"]):
        need(
            all(sum(four[t]["views"][i][f] for t in TASKS) == v for f, v in view.items()),
            "view task totals",
        )
    pairs = two["total"]["contrast"]["lookup_hit"]
    net = pairs["win"] - pairs["loss"]
    need(
        net < 0 and trial["primary"] == dict(eligible=n, net=net, change=net / n),
        "primary contrast",
    )
    accepted = original["total"]["views"][0]
    support = linked["accepted_by_support"]["lookup"]["at_least_eight"]
    need(
        support["accepted"] == accepted["lookup"]
        and support["correct"] == accepted["lookup_hit"]
        and support["distinct_keys"] == 16,
        "signature usage",
    )
    return dict(
        ORIGINAL=accepted["lookup_hit"],
        ERRORS=accepted["lookup_wrong"],
        KEYS=support["distinct_keys"],
        QUESTIONS=trial["questions"],
        ROWS=g["rows"],
        ELIGIBLE=n,
        ACCEPTED=g["views"][0]["lookup"],
        WINS=pairs["win"],
        LOSSES=pairs["loss"],
        NEITHER=pairs["neither"],
        DROP=f"{-100*net/n:.2f}",
    )


def ceiling(hist, n, k):
    bins = hist["distinct"]
    need(len(bins) == k and counts(bins, n) and sum(bins) == n, "pattern histogram")
    bound = sum(d * v for d, v in enumerate(bins, start=1))
    need(
        hist["upper_count"] == bound
        and hist["upper_fraction"] == (bound / (n * k) if n else None)
        and hist["movable"] == n - bins[0],
        "recovery bound",
    )
    return bins, bound


def table(groups, results):
    rows = []
    for scope, k in (("two", 2), ("four", 4)):
        cuts = results[scope]
        need(set(cuts) == set(CUTS), "bound cuts")
        for key, cut in cuts.items():
            n = cut["questions"]
            paired_group = groups[scope][key]
            need(
                cut["views"] == k * n
                and n == paired_group["questions"]
                and cut["rows"] == paired_group["rows"],
                "bound population",
            )
            for level in LEVELS:
                bins, limit = ceiling(cut["levels"][level], n, k)
                if k == 4:
                    distinct = results["two"][key]["levels"][level]["movable"]
                    need(bins[3] <= distinct <= n - bins[0], "nested view counts")
                if level == "selected":
                    selected = bins
                else:
                    # Discarding a page can merge patterns, never split one.
                    need(
                        all(sum(selected[i:]) <= sum(bins[i:]) for i in range(1, k)),
                        "support refinement",
                    )
                if key == "total":
                    task_bins = [cuts[t]["levels"][level]["distinct"] for t in TASKS]
                    need(
                        bins == [sum(x) for x in zip(*task_bins, strict=True)],
                        "pattern task totals",
                    )
                    name = "Retained pages" if level == "selected" else "Both retrieved pages"
                    cells = [name, str(k), *(f"{v:,}" for v in bins), *(["---"] * (4 - k))]
                    cells.extend((f"{limit:,} / {n*k:,}", rf"{100*limit/(n*k):.2f}\%"))
                    rows.append(" & ".join(cells) + r"\\")
    return "\n".join(rows)


def build(records):
    provenance(records)
    trial, limits = (records[k]["results"] for k in SOURCES)
    values = placement(records["signature_gate"], trial)
    values["BOUNDS"] = table(trial["groups"], limits)
    text = (ROOT / "placement_template.tex").read_text()
    need(set(re.findall("@([A-Z_]+)@", text)) == set(values), "placement template")
    for field, value in values.items():
        text = text.replace("@" + field + "@", f"{value:,}" if type(value) is int else value)
    need("@" not in text, "missing label")
    return text


def verify():
    text = build(read())
    need(text == TEX.read_text(), "placement appendix drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(build(read()))
    verify()
    print("Verified training replay, paired moves and four equality bounds")
