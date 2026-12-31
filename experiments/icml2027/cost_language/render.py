"""Rebuild the clock sensitivity tables using only the public aggregates."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = (9600, 10240, 10752)
CLOCKS = {"credited_hours": "Optimizer", "trainer_hours": "Trainer"}


def demand(ok):
    if not ok:
        raise ValueError("inconsistent clock evidence")


def checked(step):
    item = json.loads((HERE / "evidence" / f"step-{step}.json").read_bytes())
    horizon = max(map(int, item["inputs"]))
    demand(
        step + 128 <= horizon <= 10880
        and item["step"] == step
        and item["split"] == "development"
        and item["seed"] == 42
        and item["draws"] == 10000
        and item["targets"] == 65536
        and item["parents"] == 256
        and [item[k] for k in ("trained_width", "scored_width", "crop")]
        == [65536, 16384, 4096]
        and item["positions"] == 4757120000 + (step - 8954) * 1048576
        and item["version"] == "paired-cost-language-v1"
        and sorted(map(int, item["inputs"])) == list(range(9088, horizon + 1, 128))
        and set(item["results"]) == {"F", "H"}
    )
    observed = {}
    for n, (clock, pair) in item["inputs"].items():
        c = (HERE.parent / "efficiency_v4" / f"through-{n}.json").read_bytes()
        p = (
            HERE.parent / "window_gain" / "evidence" / f"ordinary-{n}.json"
        ).read_bytes()
        demand(sha256(c).hexdigest() == clock and sha256(p).hexdigest() == pair)
        observed[int(n)] = json.loads(c)["measured"]
    for family, timing in item["results"].items():
        demand(set(timing) == set(CLOCKS))
        for key, r in timing.items():
            points = {n: x[family + "1"][key] for n, x in observed.items()}
            t = observed[step][family + "2"][key]
            low = [n for n in points if points[n] <= t]
            high = [n for n in points if points[n] >= t]
            demand(
                r["cost"] == t
                and r["baseline_cost"] == points[step]
                and r["bracketed"] == bool(low and high)
                and r["relative_overhead"] == t / points[step] - 1
            )
            if not r["bracketed"]:
                reason = (
                    "before_first"
                    if not low
                    else ("pending" if horizon < 10880 else "stage_exhausted")
                )
                demand(r["reason"] == reason and set(r["effects"]) == {"same"})
                continue
            a, b = max(low), min(high)
            w = 0 if a == b else (t - points[a]) / (points[b] - points[a])
            demand(
                [a, b, points[a], points[b], w]
                == [
                    r[k]
                    for k in (
                        "earlier",
                        "later",
                        "earlier_cost",
                        "later_cost",
                        "later_weight",
                    )
                ]
            )
            effects = r["effects"]
            for k, value in effects["interpolated"].items():
                demand(
                    isclose(
                        value["mean"],
                        effects["before"][k]["mean"] * (1 - w)
                        + effects["after"][k]["mean"] * w,
                        abs_tol=1e-12,
                        rel_tol=0,
                    )
                )
            demand(
                r["positive_estimate"]
                == (effects["interpolated"]["long"]["ci95"][0] > 0)
                and r["positive_both_observed"]
                == all(
                    effects[tag]["long"]["ci95"][0] > 0 for tag in ("before", "after")
                )
            )
    return item


def ci(a):
    lo, hi = a["ci95"]
    return f"{a['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def tables():
    files = list((HERE / "evidence").glob("step-*.json"))
    demand(1 <= len(files) <= len(ORDER))
    items = [checked(step) for step in ORDER[: len(files)]]
    demand(len({(x["ordered"], x["code"]) for x in items}) == 1)
    print("# Matched training costs and observed endpoints\n")
    print(
        "Positive loss differences favor the second read. Costs are cumulative H100 hours for the corrected reader. Overhead compares equal-position clocks. Interactions measure the extra gain at 16K versus 4K. Intervals use 10,000 paired document resamples.\n"
    )
    for item in items:
        n = item["step"]
        print(f"## [Step {n:,}](evidence/step-{n}.json)\n")
        print(f"{item['positions']:,} training positions per reader.\n")
        print(
            "| Pair | Clock | Hours | Overhead | 16K estimated gain | Interaction | Both endpoints positive¹ |"
        )
        print("|---|---|---:|---:|---:|---:|---|")
        ends = []
        for g, results in item["results"].items():
            for k, name in CLOCKS.items():
                r = results[k]
                row = f"| {g}1 − {g}2 | {name} | {r['cost']:.3f} | {r['relative_overhead']:+.2%} |"
                if not r["bracketed"]:
                    print(row, f"{r['reason']} | — | — |")
                    ends.append(
                        f"| {g}1 − {g}2 | {name} | {n:,} | {ci(r['effects']['same']['long'])} | — | — | — |"
                    )
                    continue
                outcome = r["effects"]["interpolated"]
                decision = "Yes" if r["positive_both_observed"] else "No"
                print(
                    row,
                    f"{ci(outcome['long'])} | {ci(outcome['context'])} | {decision} |",
                )
                ends.append(
                    f"| {g}1 − {g}2 | {name} | {r['earlier']:,} | {ci(r['effects']['before']['long'])} | {r['later']:,} | {ci(r['effects']['after']['long'])} | {r['later_weight']:.3f} |"
                )
        print(
            "\n| Pair | Clock | Earlier | 16K observed gain | Later | 16K observed gain | Later weight |"
        )
        print("|---|---|---:|---:|---:|---:|---:|")
        for row in ends:
            print(row)
        print()
    print(
        "¹ Both observed 95% lower bounds must exceed zero. Interpolation assumes that the unobserved control loss changes linearly over that time interval."
    )


if __name__ == "__main__":
    tables()
