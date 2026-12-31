"""Verify one registered four-reader report quartet and release aggregates only."""

import argparse
import json
from math import isfinite
from pathlib import Path

from cycle_four import layout, campaign
from cycle_four_audit.gates import _file, TOKENS
from data import read
from evaluation.long_context import digest, is_hash

from . import check, describe, ARMS, DOMAINS, COUNT, DRAWS


def retrieval_due(step, meta):
    return step in campaign.PINS or step == meta["cost_steps"].get("24.0")


def take(root, step, arm, ticket, short_panel):
    recipe = campaign.Recipe(**campaign.design(arm, 120))
    check(
        ticket["recipes"][recipe.id] == digest(recipe.__dict__),
        "different initial recipe",
    )
    out = root / "results" / recipe.id
    with _file(out, "training.jsonl").open() as log:
        updates = []
        for i in range(1, step + 1):
            line = log.readline()
            check(line.endswith("\n"), "partial training entry")
            row = json.loads(line)
            check(row["step"] == i and row["tokens"] == TOKENS[i], "changed cursor")
            updates.append(row)
    hours = campaign.counted_hours(updates)
    entry = updates[-1]
    meta = read(_file(out, f"step-{step:06d}.json"))
    report = read(_file(out, f"dev-{step}.json"))
    # All registered pins include retrieval. The 24-hour cost pin may
    # independently coincide with a regular language-only checkpoint.
    expected_retrieve = retrieval_due(step, meta)
    panel = ticket["cases"] if expected_retrieve else short_panel
    check(
        meta["step"] == step
        and meta["tokens"] == entry["tokens"]
        and meta["recipe"] == recipe.fixed()
        and meta["seed"] == 42
        and meta["world"] == report["world"] == 8
        and meta["source"] == ticket["source"]
        and meta["release_sha256"] == ticket["release"]
        and is_hash(meta["sha256"])
        and entry["dev_metric"] == "causal"
        and entry["dev"] == report["causal"]
        and isfinite(entry["hours"])
        and 0 < hours <= entry["hours"] == report["hours"] == meta["hours"]
        and report["decoder"] == "ar"
        and report["split"] == "development"
        and report["retrieve"] is expected_retrieve
        and report["span"] == 16384
        and report["region_metric"] == "shortlist_induced_top4"
        and layout.cases(report) == panel == report["case_sha256"],
        "unlinked update, panel, release or checkpoint",
    )
    layout.summary(report)
    check(
        [(r["domain"], r["id"]) for r in report["rows"]]
        == [(d, i) for d in DOMAINS for i in range(COUNT)],
        "wrong row order",
    )
    loss = [[r["short"]["nll"], r["long"]["nll"]] for r in report["rows"]]
    return (
        dict(
            checkpoint=meta["sha256"],
            evidence=digest([entry, meta, report]),
            update_hours=hours,
            blocked=bool(meta.get("blocked")),
            nll_4k=report["metrics"]["short"]["nll"],
            nll_16k=report["metrics"]["long"]["nll"],
            bpb_16k=report["metrics"]["long"]["bits_per_byte"],
        ),
        loss,
    )


def review(root, step, *, ticket, expected, short_panel):
    check(
        is_hash(expected)
        and digest(ticket) == expected
        and ticket["version"] == campaign.VERSION
        and ticket["panel"] == layout.PANEL
        and all(is_hash(ticket[k]) for k in ("cases", "source", "release"))
        and is_hash(short_panel)
        and short_panel == ticket["suffixes"] != ticket["cases"],
        "unverified registration",
    )
    check(
        type(step) is int and 128 <= step <= 8834 and (step % 128 == 0 or step == 8834),
        "unregistered update",
    )
    panel = ticket["cases"] if step in campaign.PINS else short_panel
    meta, loss = {}, []
    for arm in ARMS:
        info, values = take(root, step, arm, ticket, short_panel)
        meta[arm] = info
        loss.append(values)
    check(len({v["checkpoint"] for v in meta.values()}) == 4, "duplicate checkpoint")
    return dict(
        split="development",
        seed=42,
        positions=TOKENS[step],
        step=step,
        registration=expected,
        panel=panel,
        documents=COUNT * len(DOMAINS),
        draws=DRAWS,
        metrics=meta,
        effects=describe(loss),
        update_hours=sum(v["update_hours"] for v in meta.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--step", type=int, nargs="+", required=True)
    args = parser.parse_args()
    check(
        is_hash(args.expected) and args.step == sorted(set(args.step)),
        "ordered unique steps and registration required",
    )
    ticket = read(_file(args.root / "locks" / "iterative-v4", args.expected + ".json"))
    check(
        layout.commitment(args.pilot, True) == ticket["cases"],
        "wrong original case pin",
    )
    text = layout.commitment(args.pilot, False)
    outputs = [
        review(args.root, s, ticket=ticket, expected=args.expected, short_panel=text)
        for s in args.step
    ]
    print(json.dumps(outputs, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
