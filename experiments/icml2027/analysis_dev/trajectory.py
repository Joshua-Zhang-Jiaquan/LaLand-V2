"""Compare the four shared development checkpoints and the first training clock crossing."""

from pathlib import Path
import argparse
import math
from campaign.matrix import ANCHORS, catalog
from campaign.anchor import compare as choose
from ops.controller import digest, read, require, save
from ops.report import causal_development, history
from .screens import compare, schedules, verify_screen
from .scoring import effects

COMMON = (128, 256, 384, 512)


def crossing(meta):
    require(set(meta["cost_steps"]) == {"1.0"}, "wrong training clock")
    step = meta["cost_steps"]["1.0"]
    require(type(step) is int and 1 <= step <= 512 and step in meta["pins"], "unpinned crossing")
    return step


def collect(private, reports, entry):
    label, arch = entry
    _, ident = verify_screen(private, reports, label, arch)
    name = ident["arm"]
    run = private / "results" / name
    report = read(reports / (name + ".json"))
    meta = read(run / "step-000512.json")
    tick = crossing(meta)
    by_step = {v["last"]: v["development"] for v in report["intervals"]}
    log = history(run, 512)
    rows = {}
    for step in sorted({*COMMON, tick}):
        path = run / f"dev-{step}.json"
        dev = read(path)
        record = log[step - 1]
        require(
            record["dev_metric"] == "causal" and dev["split"] == "development"
            and record["dev"] == dev["causal"] and record["hours"] == dev["hours"]
            and dev["span"] == 16384
            and causal_development(dev, meta["recipe"]["model"]) == by_step[step],
            "changed or unmatched trajectory",
        )
        rows[step] = dev
    ck = run / f"step-{tick:06d}.pt"
    side = read(ck.with_suffix(".json"))
    require(
        side["step"] == tick and digest(ck) == side["sha256"]
        and side["tokens"] == tick * 524288 and crossing(side) == tick
        and side["hours"] == rows[tick]["hours"] >= 1.0
        and rows[tick]["retrieve"]
        and all(
            side[k] == meta[k] for k in
            ("source", "release_sha256", "seed", "inventory", "recipe", "config", "world")
        ),
        "clock receipt",
    )
    clock = dict(
        step=tick, positions=side["tokens"], hours=side["hours"], digest=side["sha256"],
        teacher=meta["recipe"].get("teacher_sha256") is not None,
    )
    return rows, ident, clock


def reading(row):
    data = dict(long_nll=row["causal"], short_nll=row["metrics"]["short"]["nll"])
    if row["retrieve"]:
        link = row["linked"]["overall"]
        data.update(
            complete=link["complete_hits"], correct=round(link["learned"]["exact"] * 512),
            net={d: row["domains"][d]["net"] for d in ("english", "chinese")},
        )
    return data


def paired(a, b):
    values = effects(a["rows"], b["rows"])
    require(
        a["panel"] == b["panel"] and a["tokenizer"] == b["tokenizer"]
        and a["protocol"] == b["protocol"]
        and math.isclose(values["long_nll"]["estimate"], a["causal"] - b["causal"], abs_tol=1e-9),
        "mismatched language measurement",
    )
    return dict(first=reading(a), second=reading(b), first_minus_second=values)


def build(private, reports, slots):
    decision = choose({k: read(reports / f"s{k}-s42.json") for k in ANCHORS})
    anchor = decision["anchor"]
    require(decision == read(private / "screen/anchor.json"), "unverified selection")
    require(tuple(slots) in schedules(anchor), "unregistered comparison")
    entries = {int(k[:2]): (k, v) for k, v in catalog(anchor).items()}
    (a, ia, ca), (b, ib, cb) = [collect(private, reports, entries[i]) for i in slots]
    require(all(ia[k] == ib[k] for k in ("screen", "data")), "different training streams")
    common = {str(k): paired(a[k], b[k]) for k in COMMON}
    ac, bc = a[ca["step"]], b[cb["step"]]
    clock = dict(
        first=ca, second=cb, threshold_hours=1,
        billed_ratio=max(ca["hours"], cb["hours"]) / min(ca["hours"], cb["hours"]),
        excludes_teacher_preparation=True,
        measurements=paired(ac, bc),
        effects=compare(ac, bc),
    )
    return dict(
        split="development", seed=42, exploratory=True, draws=10000,
        first=ia["arm"], second=ib["arm"], first_report=ia["report"], second_report=ib["report"],
        common=common, first_clock=clock, endpoint=compare(a[512], b[512]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("slots", type=int, nargs=2)
    args = parser.parse_args()
    save(args.out, build(args.private, args.reports, args.slots), exclusive=True)
