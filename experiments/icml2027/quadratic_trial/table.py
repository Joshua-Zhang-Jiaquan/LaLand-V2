"""Regenerate the public comparison after checking the native anchor and paired arithmetic."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from pair_access.table import count, keys, need
from soft_pairs import table as audit, summary as core
from soft_pairs.preset import encode, pin
from .config import CONTROL, INITIAL, PARAMETERS, STUDIES, VIEWS, conditions
from .summary import SPEC, decision, original


def verify(d):
    native = original()
    keys(d, (*SPEC, "fits", "views", "fixed", "test"))
    need(encode({k: d[k] for k in SPEC}) == encode(SPEC))
    fits = d["fits"]
    keys(fits, STUDIES)
    need(fits["native"]["index"] == CONTROL and
         encode(fits["native"]) == encode(native["fits"]["P2-native"]))
    for k in STUDIES:
        row = fits[k]
        keys(row, fits["native"])
        keys(row["files"], (f"{v}-{mode}.json" for v, mode in conditions("P2", k)))
        need(all(pin(row[z]) for z in ("index", "fit", "start", "end", "weights")))
        need(all(pin(v) for v in row["files"].values()))
        need(sha256(encode(dict(fit=row["fit"], files=row["files"]))).hexdigest() == row["index"])
        extra = 0 if k == "native" else PARAMETERS
        need(count(row["extra"], extra) == extra and
             count(row["parameters"], 58851 + extra) == 58851 + extra)
        need(count(row["updates"], 192) == 192 and
             count(row["misses"], 768) == fits["native"]["misses"])
        count(row["clipped"], 192)
        need(all(audit._float(x) >= 0 for x in core.sequence(row["mean_nll_32"], 6)))
    starts = {f["start"] for f in fits.values()}
    need(len(starts) == 2 and fits["native"]["start"] == INITIAL and
         fits["additive"]["start"] == fits["distance"]["start"] != INITIAL)
    need(starts.isdisjoint(f["end"] for f in fits.values()))
    need(all(len({f[k] for f in fits.values()}) == 3 for k in ("weights", "index", "fit", "end")))
    files = [h for f in fits.values() for h in f["files"].values()]
    need(len(set(files)) == len(files) == 24)
    keys(d["views"], VIEWS)
    for v, panel in d["views"].items():
        keys(panel, ("scores", "versus_distance"))
        rows = panel["scores"]
        keys(rows, STUDIES)
        need(encode(rows["native"]) == encode(native["views"][v]["scores"]["P2-native"]))
        for x in rows.values():
            audit._score(x, "intact", rows["native"]["hits"])
        keys(panel["versus_distance"], STUDIES[:2])
        for k, x in panel["versus_distance"].items():
            audit._paired(x, rows[k], rows["distance"])
    keys(d["fixed"], STUDIES)
    need(encode(d["fixed"]["native"]) == encode(native["fixed"]["P2-native"]))
    for k, records in d["fixed"].items():
        row = d["views"]["split"]["scores"][k]
        keys(records, (z for _, z in conditions("P2", k) if z != "intact"))
        for kind, ctrl in records.items():
            keys(ctrl, ("score", "minus_intact"))
            audit._score(ctrl["score"], kind, row["hits"])
            audit._paired(ctrl["minus_intact"], ctrl["score"], row)
    need(encode(d["test"]) == encode(decision(d["views"])))


def effect(row):
    lo, hi = row["ci95"]
    return f"{row['mean']:+.7g} [{lo:+.7g}, {hi:+.7g}]"


def render(d):
    verify(d)
    outcome = "passed" if d["test"]["passed"] else "did not pass"
    lines = [
        "# Comparing the two historical pages in an end-to-end reader",
        "",
        "[Design](DESIGN.md) · [Aggregate](result.json) · [Quadratic features](../quadratic_read/README.md)",
        "",
        f"The P2 distance model **{outcome}** the split-offset test. The rule requires "
        "positive lower bounds on loss saved against both controls and more complete layouts "
        "than either. One layout requires all 16 greedy answers. Each panel has 12 layouts.",
        "",
        "## Independently trained models",
        "",
        "Loss is 96-way next-token NLL in nats. Strict compares only the two answer logits. "
        "The gain is control minus distance. Positive values favor the distance model.",
        "",
        "| Panel | Model | NLL | Retrieval /192 | Correct /192 | Strict /192 | Complete /12 | Gain [95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in VIEWS:
        panel = d["views"][v]
        for k in STUDIES:
            x = panel["scores"][k]
            gain = "—" if k == "distance" else effect(panel["versus_distance"][k])
            lines.append(f"| {v} | {k} | {x['nll']:.7f} | {x['hits']} | {x['correct']} | "
                         f"{x['strict']} | {x['complete']} | {gain} |")
    lines += [
        "",
        "## Interventions on the split panel",
        "",
        "Positive values indicate a higher loss after the intervention on the same trained model.",
        "",
        "| Trained | Intervention | NLL | Correct /192 | Complete /12 | Intervention − intact [95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k in STUDIES:
        for z, row in sorted(d["fixed"][k].items()):
            x = row["score"]
            lines.append(f"| {k} | {z} | {x['nll']:.7f} | {x['correct']} | "
                         f"{x['complete']} | {effect(row['minus_intact'])} |")
    lines += [
        "",
        "The native fit comes from the [matched control](../soft_pairs/TABLES.md). "
        "All intervals use 10,000 paired draws of whole layouts at seed 42. "
        "The same development layouts informed the design. These intervals omit training and "
        "selection uncertainty. The generated examples earn no training credit. No held-out benchmarks entered this comparison.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("file", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    raw = args.file.read_bytes()
    need(sha256(raw).hexdigest() == args.sha256)
    data = json.loads(raw)
    need((json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode() == raw)
    print(render(data))
