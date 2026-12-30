"""Read paired development measurements from a position or predeclared time crossing."""

import argparse
import json
from pathlib import Path
from data import read
from evaluation.decision import paired
from iterative.review import bill
from training import audit
from cycle_two.campaign import require

COMPARISONS = {
    2: (
        ("F2", "F1"),
        ("H2", "H1"),
        ("H2", "HF"),
        ("H1", "F1"),
        ("H2", "F2"),
        ("HD", "HT"),
        ("F2", "B0"),
    ),
    3: (
        ("F2", "F1"),
        ("H2", "H1"),
        ("H1", "F1"),
        ("H2", "F2"),
        ("H2", "HF"),
        ("F2", "FF"),
        ("H2", "HB"),
        ("F2", "FB"),
    ),
}


def estimate(layout, a, b):
    layout.paired(a, b)

    def compare(field, metric, relative=False):
        first, second = a[field], b[field]
        values = [(metric(x), metric(y)) for x, y in zip(first, second, strict=True)]
        return paired([values], [x["domain"] for x in first], relative=relative)

    return dict(
        full_gain=compare("rows", lambda r: r["long"]["nll"], True),
        short_gain=compare("rows", lambda r: r["short"]["nll"], True),
        net_gain=compare("trials", lambda r: r["exact"] - r["removed"]),
        first_gain=compare("trials", lambda r: r["first"]),
        first_nll_gain=compare("trials", lambda r: r["nll"], True),
    )


def analyze(private, pilot, cycle, arms, steps, hours):
    if cycle == 2:
        from cycle_two import campaign as c
    else:
        from cycle_three import campaign as c
    require(set(arms) <= set(c.ROSTER) and len(set(arms)) == len(arms) >= 2, "invalid arms")
    require(bool(steps) ^ bool(hours), "one matching axis required")
    pin = c.layout.commitment(pilot)
    rows = {}
    costs = {}
    for arm in arms:
        recipe = c.Recipe(**c.design(arm, steps or 512))
        out = private / "results" / recipe.id
        run = audit.metadata(out)
        require(
            run["recipe"] == recipe.fixed() and run["source"] == c.identity("research"),
            "different run",
        )
        step = steps
        if hours:
            require(hours in recipe.pin_hours, "undeclared cost")
            latest = read(out / "latest.json")
            cursor = read(out / f"step-{latest['step']:06d}.json")
            require(
                latest["sha256"] == cursor["sha256"] and cursor["recipe"] == recipe.fixed(),
                "cursor",
            )
            step = cursor["cost_steps"][str(hours)]
            require(step <= latest["step"] and step in cursor["pins"], "uncommitted cost")
        meta = audit.receipt(out, step)
        r = read(out / f"dev-{step}.json")
        require(
            meta["recipe"] == recipe.fixed()
            and all(
                meta[k] == run[k]
                for k in (
                    "source",
                    "config",
                    "seed",
                    "world",
                    "screen",
                    "long_dev",
                    "release_sha256",
                    "inventory",
                )
            )
            and meta["hours"] == r["hours"]
            and r["world"] == 8
            and r["retrieve"] is True
            and c.layout.cases(r) == pin
            and (not hours or r["hours"] >= hours),
            "invalid crossing",
        )
        c.layout.summary(r)
        rows[arm] = r
        costs[arm] = dict(
            step=step,
            positions=meta["tokens"],
            trainer_hours=r["hours"],
            charged_hours=bill(recipe, private, r["hours"]),
            parameters=run["params"],
        )
    pairs = {}
    for a, b in COMPARISONS[cycle]:
        if not {a, b} <= rows.keys():
            continue
        x, y = costs[a], costs[b]
        require(
            max(x["parameters"], y["parameters"]) <= 1.02 * min(x["parameters"], y["parameters"]),
            "size",
        )
        ratio = x["charged_hours"] / y["charged_hours"]
        result = estimate(c.layout, rows[a], rows[b])
        match = max(ratio, 1 / ratio) <= 1.02 and (
            not hours or max(x["trainer_hours"], y["trainer_hours"]) <= hours * 1.02
        )
        pairs[f"{a}-{b}"] = dict(**result, cost_ratio=ratio, within_two_percent=match)
    require(pairs, "no predeclared contrast")
    return dict(
        split="development",
        seed=42,
        cycle=cycle,
        steps=steps,
        trainer_crossing=hours,
        costs=costs,
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("private", "pilot"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cycle", type=int, choices=[2, 3], required=True)
    axis = p.add_mutually_exclusive_group(required=True)
    axis.add_argument("--steps", type=int, choices=[120, 512, 2048])
    axis.add_argument("--hours", type=float, choices=[1.0, 2.0, 6.0])
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    print(
        json.dumps(
            analyze(a.private, a.pilot, a.cycle, a.arms, a.steps, a.hours),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
