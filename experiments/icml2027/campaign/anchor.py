"""Select the route for a common state and decoding factorial using development runs."""

import argparse
import math
from pathlib import Path

from ops.controller import read, save, require
from ops.report import DOMAINS
from .matrix import ANCHORS, catalog


def measure(arm, record, reference):
    cfg = record["recipe"]
    require(
        record["split"] == "development"
        and record["step"] == 512
        and record["positions"] == 268435456
        and record["status"] == "complete"
        and record["world"] == 8
        and record["seed"] == cfg["seed"] == 42
        and cfg["id"] == f"s{arm}-s42"
        and cfg["model"] == "research"
        and cfg["architecture"] == catalog()[arm],
        "unexpected route arm",
    )
    (p,) = record["profiles"]
    require(
        p["profile"]["measured"] == 100
        and p["profile"]["warmup"] == 20
        and p["profile"]["peak_board_fraction"] < 0.968
        and len(p["replay"]["checks"]) == 8
        and p["cost"]["mass_audit"]["flagged"] == 0,
        "unqualified route",
    )
    doc = record["intervals"][-1]["development"]
    ref = reference["intervals"][-1]["development"]
    require(
        doc["split"] == "development"
        and doc["span"] == 16384
        and doc["retrieve"]
        and doc["decoder"] == "diffusion"
        and all(doc[k] == ref[k] for k in ("tokenizer", "protocol", "panel"))
        and doc["linked"]["bindings"] == ref["linked"]["bindings"]
        and not doc["linked"]["oracle"],
        "unpaired development panels",
    )
    require(
        {k: v for k, v in cfg.items() if k not in ("id", "architecture", "router_weight")}
        == {
            k: v
            for k, v in reference["recipe"].items()
            if k not in ("id", "architecture", "router_weight")
        }
        and cfg["router_weight"] == (0.0 if arm == "17-lexical" else 0.05),
        "changed objective",
    )
    short = {
        f"{d}_{k}": doc["domains"][d]["short"][k] / ref["domains"][d]["short"][k] - 1
        for d in DOMAINS
        for k in ("nll", "masked")
    }
    by_lang = {
        d: {k: doc["domains"][d][k] for k in ("exact", "net", "hit", "region_hit")}
        for d in DOMAINS[:2]
    }
    linked = doc["linked"]["overall"]
    require(linked["queries"] == 512 and linked["tokens"] == 1999, "wrong linked panel")
    nll, linked_loss = doc["causal"], linked["learned"]["causal_nll"]
    require(all(math.isfinite(x) for x in (*short.values(), nll, linked_loss)), "invalid score")
    return dict(
        checkpoint=record["checkpoint"],
        eligible=max(short.values()) <= 0.020000000000001,
        short_relative=short,
        languages=by_lang,
        net_count=sum(v["net"] for v in by_lang.values()),
        linked_causal=linked_loss,
        causal=nll,
        gate_counts=all(v["net"] >= 2 and v["region_hit"] >= 14 for v in by_lang.values()),
        positions_per_second=p["profile"]["training_throughput"],
    )


def choose(rows):
    require(set(rows) == set(ANCHORS), "incomplete routing comparison")
    # The exhaustive scan is a mechanistic reference. A bounded route that
    # preserves short loss is preferred for the repeated-computation tests.
    eligible = [k for k in ANCHORS[1:] if rows[k]["eligible"]]

    def order(k):
        r = rows[k]
        return (-r["net_count"], r["linked_causal"], r["causal"], -r["positions_per_second"], k)

    if eligible:
        return min(eligible, key=order)
    require(rows[ANCHORS[0]]["eligible"], "reference missing")
    return ANCHORS[0]


def compare(arms):
    require(set(arms) == set(ANCHORS), "missing route")
    require(len({r["checkpoint"] for r in arms.values()}) == 3, "duplicate checkpoint")
    rows = {k: measure(k, v, arms[ANCHORS[0]]) for k, v in arms.items()}
    winner = choose(rows)
    return dict(
        split="development",
        step=512,
        anchor=winner,
        rows=rows,
        diagnostic_only=winner == ANCHORS[0],
        authorization="screen only",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = compare({k: read(args.reports / f"s{k}-s42.json") for k in ANCHORS})
    save(args.out, result, exclusive=True)
