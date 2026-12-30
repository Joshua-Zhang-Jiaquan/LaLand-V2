"""Summarize fixed comparisons within the original seed-42 development monitor."""

import argparse
import json
import math
from pathlib import Path

from evaluate import DOMAINS
from evaluation import development
from iterative.campaign import Recipe, cases, design, endpoint, improves, require
from iterative.review import bill

PAIRS = (
    ("A2", "A1", "read versus projection"),
    ("A4", "A2", "second adaptive read"),
    ("A4", "A3", "query feedback"),
    ("A4", "A0", "new reader versus S30"),
    ("A5", "A4", "four versus two reads"),
    ("A8", "A4", "untied update"),
    ("A7", "A4", "teacher supervision"),
    ("A6", "A7", "latent denoising"),
)


def contrast(a, b):
    development._paired(a, b)
    require(cases(a) == cases(b), "misaligned cases")
    stats = {}
    for domain in DOMAINS:
        rows = [
            (x["long"]["nll"], y["long"]["nll"])
            for x, y in zip(a["rows"], b["rows"], strict=True)
            if x["domain"] == domain
        ]
        require(
            len(rows) == 64 and all(0 < x < math.inf and 0 < y < math.inf for x, y in rows),
            "invalid domain losses",
        )
        x, y = [sum(values) / 64 for values in zip(*rows, strict=True)]
        require(
            all(
                math.isclose(loss, report["domains"][domain]["long"]["nll"], rel_tol=1e-10)
                for loss, report in ((x, a), (y, b))
            ),
            "different aggregate",
        )
        stats[domain] = dict(
            candidate=x,
            control=y,
            lower=sum(i < j for i, j in rows),
            higher=sum(i > j for i, j in rows),
        )
    net = {}
    for domain in DOMAINS[:2]:
        trials = []
        for report in (a, b):
            values = {
                v["id"]: v["exact"] - v["removed"]
                for v in report["trials"]
                if v["domain"] == domain
            }
            require(
                set(values) == set(range(20))
                and sum(values.values()) == report["domains"][domain]["net"],
                "invalid net answers",
            )
            trials.append(values)
        x, y = trials
        net[domain] = dict(
            change=sum(x.values()) - sum(y.values()),
            better=sum(x[k] > y[k] for k in x),
            worse=sum(x[k] < y[k] for k in x),
        )
    require(
        all(
            math.isclose(sum(v[key] for v in stats.values()) / 4, report["causal"], rel_tol=1e-10)
            for key, report in (("candidate", a), ("control", b))
        ),
        "different macro loss",
    )
    return dict(
        relative_loss_gain=1 - a["causal"] / b["causal"],
        net_gain_points=100 * sum(v["change"] for v in net.values()) / 40,
        domain_losses=stats,
        net_answers=net,
    )


REPAIRS = (
    ("A4-slots", "A4", "slot attention"),
    ("A4-span", "A4", "contiguous copy bias"),
    ("A4-split", "A4", "separate memory gates"),
    ("A4-local", "A4", "local mixer"),
)


def compare(private, repairs=False):
    pairs = REPAIRS if repairs else PAIRS
    rows = {}
    costs = {}
    for arm in sorted({x for pair in pairs for x in pair[:2]}):
        base, _, repair = arm.partition("-")
        recipe = Recipe(**design(base, 512, repair or None))
        rows[arm] = endpoint(private / "results" / recipe.id, recipe)
        costs[arm] = bill(recipe, private, rows[arm]["hours"])
    return dict(
        basis="equal_positions",
        positions=268435456,
        seed=42,
        split="development",
        width=16384,
        **({} if repairs else dict(a5_screen=improves(rows["A4"], rows["A2"]))),
        contrasts=[
            dict(
                candidate=a,
                control=b,
                comparison=name,
                scientific_cost_ratio=costs[a] / costs[b],
                **contrast(rows[a], rows[b]),
            )
            for a, b, name in pairs
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--repairs", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(compare(args.private, args.repairs), indent=2, sort_keys=True, allow_nan=False)
    )
