"""Offline aggregate-only review of paired CPU generation and address readback."""

import argparse
import math
from pathlib import Path
import json

from data import check, read, sha
from evaluation import development as dev, linked
from content_reader import panel, report
from . import generate, address


ADDRESS = "88aafbeea92c3fd478fd54b1f8107c1cf2eb808059af9bee3eb675d6a1a9e1b6"


def validate(entry, width, stale):
    flags = {"addressed", "changed_companion", "use_both"}
    check(set(entry) == flags | {"tokens", "native", "mixed"}
          and all(type(entry[k]) is int and entry[k] in (0, 1) for k in flags)
          and entry["tokens"] == width and width in (3, 4), "wrong query schema")
    for mode in ("native", "mixed"):
        r = entry[mode]
        metrics = {"causal_nll", "first_nll", "masked_nll"}
        bits = {"first", "exact"} | ({"stale"} if stale else set())
        check(set(r) == metrics | bits and all(
            type(r[k]) is float and math.isfinite(r[k]) and r[k] >= 0 for k in metrics
        ) and all(type(r[k]) is int and r[k] in (0, 1) for k in bits)
              and r["exact"] + r.get("stale", 0) <= 1, "invalid generation scores")
        check(r["causal_nll"] * width + 1e-5 >= r["first_nll"], "invalid answer average")
    # For each token, the native probability retains at least half its weight.
    for key in ("causal_nll", "first_nll", "masked_nll"):
        check(entry["mixed"][key] - entry["native"][key] <= math.log(2) + 1e-5,
              "mixture exceeded maximum loss increment")


def numbers(rows):
    return dict(
        queries=len(rows),
        addressed=sum(r["addressed"] for r in rows),
        use_both=sum(r["use_both"] for r in rows),
        changed_companion=sum(r["changed_companion"] for r in rows),
        wins=sum(r["mixed"]["exact"] > r["native"]["exact"] for r in rows),
        losses=sum(r["mixed"]["exact"] < r["native"]["exact"] for r in rows),
        **{mode: dict(
            exact=sum(r[mode]["exact"] for r in rows),
            stale=sum(r[mode].get("stale", 0) for r in rows),
            first=sum(r[mode]["first"] for r in rows),
            answer_nll=sum(r[mode]["causal_nll"] * r["tokens"] for r in rows)
                       / sum(r["tokens"] for r in rows),
        ) for mode in ("native", "mixed")},
    )


def group(strata):
    """Resample complete documents inside language × task, preserving both arms."""
    check(len(set(map(len, strata))) == 1 and all(strata), "missing stratum")
    docs = [doc for layer in strata for doc in layer]
    rows = [r for doc in docs for r in doc]

    def deltas(doc):
        return {
            "exact": (sum(r["mixed"]["exact"] - r["native"]["exact"] for r in doc), len(doc)),
            "answer_nll": (
                sum((r["mixed"]["causal_nll"] - r["native"]["causal_nll"]) * r["tokens"]
                    for r in doc), sum(r["tokens"] for r in doc)),
        }
    return dict(totals=numbers(rows), paired=report.paired(docs, len(strata), deltas))


def summarize(raw, counts):
    docs, trials = raw["linked"], raw["single"]
    groups = [[[r for r in doc["answers"]] for doc in docs
               if doc["domain"] == lang and doc["task"] == task]
              for lang in linked.LANGUAGES for task in linked.TASKS]
    check(len(groups) == 8 and all(len(g) == 4 for g in groups), "linked inventory")
    link = dict(overall=group(groups), first=group([[[d[0]] for d in g] for g in groups]),
                tasks={task: group(groups[i::4]) for i, task in enumerate(linked.TASKS)},
                domains={name: group(groups[i*4:(i+1)*4])
                         for i, name in enumerate(linked.LANGUAGES)})
    single = {}
    for name in panel.CONDITIONS:
        layers = [[[r["scores"][name]] for r in trials if r["identity"]["domain"] == lang]
                  for lang in linked.LANGUAGES]
        check(all(len(g) == 20 for g in layers), "missing condition")
        single[name] = dict(**group(layers), domains={
            lang: numbers([r[0] for r in g])
            for lang, g in zip(linked.LANGUAGES, layers, strict=True)})
    for tag, summary in [
        ("linked", link["overall"]), ("first", link["first"]),
        *((f"task-{t}", v) for t, v in link["tasks"].items()), *single.items()
    ]:
        row = summary["totals"]
        check((row["queries"], row["addressed"], row["use_both"]) ==
              tuple(counts[tag][k] for k in ("queries", "selected", "use_both")),
              "independent address count disagrees")
    return dict(linked=link, single=single, unit="document", draws=report.DRAWS,
                stratified=True, sign="mixed minus native")


def replay(out, digest, root):
    check(sha(out / "complete.json") == digest, "generation receipt")
    stamp = read(out / "complete.json")
    check(stamp["source"] == generate.source() and
          sha(out / "private.json") == stamp["predictions"], "run changed")
    raw = read(out / "private.json")
    check(set(raw) == {"linked", "single"} and len(raw["linked"]) == 32
          and len(raw["single"]) == 40, "missing records")
    for doc, (identity, _, annotations) in zip(raw["linked"], linked.documents(root, 0, 1), strict=True):
        check(doc == dict(identity, answers=doc["answers"]), "linked data changed")
        for row, ann in zip(doc["answers"], annotations, strict=True):
            a, b = ann["answer"]
            validate(row, b-a, doc["task"] == "update")
    devdocs = dev.panel(root)
    for n, trial in enumerate(raw["single"]):
        d, j = divmod(n, 20)
        identity, _, _ = panel.inputs(devdocs[d, j], d, j)
        check(trial["identity"] == identity and set(trial["scores"]) == set(panel.CONDITIONS),
              "single-key data changed")
        for name, row in trial["scores"].items():
            validate(row, 4, name == "latest")
    path = Path(__file__).parent / "evidence/address.json"
    check(sha(path) == ADDRESS and read(path)["observer"] == sha(Path(address.__file__)),
          "independent address inventory changed")
    result = summarize(raw, read(path)["counts"])
    return dict(source=stamp["source"], verifier=sha(Path(__file__)),
                commitment=digest, address_commitment=ADDRESS, results=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--receipt", required=True)
    args = cli.parse_args()
    print(json.dumps(replay(args.run, args.receipt, args.data), allow_nan=False,
                     sort_keys=True, indent=2))
