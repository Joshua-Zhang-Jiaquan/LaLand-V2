"""Reconstruct every contrast from six public endpoint reports using only the standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import DESIGNS, LABELS, PROTOCOL


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def match(v, target):
    require(number(v) and abs(v - target) <= 1e-9, "aggregate mismatch")


def endpoint(report, slot):
    recipe = report["recipe"]
    arch = recipe["architecture"]
    memory = {"S09": "forget", "S10": "write", "S11": "gated", "S13": "gated"}
    require(
        recipe["id"] == f"s{LABELS[slot]}-s42"
        and recipe["model"] == "research"
        and recipe.get("teacher_sha256") is None
        and arch["memory"] == memory.get(slot, "additive")
        and arch["adjusted"] is (slot not in ("S12", "S13"))
        and arch["retrieval"] == "exhaustive"
        and arch["correction"] == "surviving"
        and arch["copy_dim"] == 64
        and report["status"] == "complete"
        and report["step"] == report["intervals"][-1]["last"] == 512
        and report["seed"] == 42
        and report["positions"] == PROTOCOL["positions"],
        "wrong gate screen",
    )
    dev = report["intervals"][-1]["development"]
    link = dev["linked"]
    overall = link["overall"]
    require(
        report["split"] == dev["split"] == link["split"] == "development"
        and dev["span"] == 16384
        and dev["decoder"] == link["decoder"] == arch["decoder"] == "diffusion"
        and dev["retrieve"] is True
        and link["oracle"] is link["head_off"] is False
        and (overall["queries"], overall["tokens"], overall["required_pages"]) == (512, 1999, 768),
        "wrong development protocol",
    )
    long, short = dev["causal"], dev["metrics"]["short"]["nll"]
    match(long, dev["metrics"]["long"]["nll"])
    answers = overall["learned"]
    net = 0
    for domain in ("english", "chinese"):
        row = dev["domains"][domain]
        require(
            all(type(row[k]) is int and 0 <= row[k] <= 20 for k in ("exact", "removed"))
            and row["net"] == row["exact"] - row["removed"],
            "wrong probe totals",
        )
        net += row["net"]
    return dict(
        long_nll=long,
        short_nll=short,
        context_benefit=short - long,
        linked_nll=answers["causal_nll"],
        exact=answers["exact"],
        probe_net=net / 40,
    )


def verify(packet, reports):
    members, effects = packet["members"], packet["effects"]
    require(
        set(packet) == {"protocol", "members", "effects"}
        and packet["protocol"] == PROTOCOL
        and set(members) == set(LABELS)
        and len({v["checkpoint"] for v in members.values()}) == len(LABELS)
        and set(effects) == set(DESIGNS),
        "different protocol or roster",
    )
    values = {}
    for slot, label in LABELS.items():
        raw = (reports / f"s{label}-s42.json").read_bytes()
        record = json.loads(raw)
        require(
            members[slot]
            == dict(report=hashlib.sha256(raw).hexdigest(), checkpoint=record["checkpoint"]),
            "changed report or checkpoint",
        )
        values[slot] = endpoint(record, slot)
    checked = 0
    for name, ((x, y), (a, b, c, d)) in DESIGNS.items():
        require(set(effects[name]) == set(PROTOCOL["units"]), "wrong metrics")
        for metric, points in effects[name].items():
            v = {k: r[metric] for k, r in values.items()}
            edges = {
                (b, a): v[b] - v[a],
                (d, c): v[d] - v[c],
                (c, a): v[c] - v[a],
                (d, b): v[d] - v[b],
            }
            expected = {f"{i}-{j}": value for (i, j), value in edges.items()}
            expected[x] = (edges[b, a] + edges[d, c]) / 2
            expected[y] = (edges[c, a] + edges[d, b]) / 2
            expected["interaction"] = edges[d, c] - edges[b, a]
            require(set(points) == set(expected), "wrong contrasts")
            for term, target in expected.items():
                point = points[term]
                match(point["estimate"], target)
                lo, hi = point["ci95"]
                require(
                    set(point) == {"estimate", "ci95"} and number(lo) and number(hi) and lo <= hi,
                    "invalid interval",
                )
                checked += 1
    return dict(screens=len(values), point_estimates=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.aggregate.read_bytes()), args.reports)))
