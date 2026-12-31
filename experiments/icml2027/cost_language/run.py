"""Replay the ordinary source and paired clocks. Does not open any model payload."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from donor_65.members import sha, read
from efficiency_v4 import measure
from window_gain import ARMS, cases, digest, require, midcheck, progression as original
from . import estimate

HERE = Path(__file__).resolve().parent
CLOCKS = ("credited_hours", "trainer_hours")
TARGETS = (9600, 10240, 10752)


def stored(root, first, last):
    """Verify each published intermediate clock and recompute all the final ledger entries."""
    clock = {}
    pins = {}
    # JSON encodes the integer stage widths as object keys.
    actual = json.loads(
        json.dumps(measure.report(root, last, billed_ratio=1.25), allow_nan=False)
    )
    for step in range(first, last + 1, 128):
        n, positions, total = midcheck.verify(step)
        timing = HERE.parent / "efficiency_v4" / f"through-{step}.json"
        evidence = original.ROOT / "evidence" / f"ordinary-{step}.json"
        obj = original.file(timing)
        require(
            n == step
            and positions == original.positions(step)
            and total > 0
            and (n != last or obj == actual),
            "latest timing no longer matches",
        )
        clock[step] = obj["measured"]
        pins[str(step)] = [sha(timing), sha(evidence)]
    # Recheck each prefix independently against the original cumulative step times.
    for arm in ARMS:
        folder = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
        seconds = []
        with (folder / "training.jsonl").open() as src:
            for step in range(1, last + 1):
                r = json.loads(next(src))
                require(
                    r["step"] == step and 0 < r["seconds"] < float("inf"),
                    "incomplete training clock",
                )
                seconds.append(r["seconds"])
                if step in clock:
                    check = clock[step][arm]
                    require(
                        math.isclose(
                            check["credited_hours"],
                            math.fsum(seconds) / 450,
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                        and r["hours"] == check["trainer_hours"]
                        and original.positions(step)
                        == check["positions"]
                        == r["tokens"],
                        "mismatched optimizer or trainer hours",
                    )
    return clock, pins


def matrix(rows):
    values = np.array(
        [
            [row[k][v] for v in ("nll", "first") for k in ("short", "long")]
            for row in rows
        ],
        dtype=np.float64,
    )
    require(
        values.shape == (256, 4) and np.isfinite(values).all() and values.min() >= 0,
        "wrong observations",
    )
    return values


def coverage(root, step):
    """Extend the observation horizon by cost alone, up to the last ordinary point."""
    last = step + 128
    while True:
        clock, pins = stored(root, 9088, last)
        need_later = any(
            clock[step][family + "2"][key] > clock[last][family + "1"][key]
            for family in ("F", "H")
            for key in CLOCKS
        )
        if not need_later or last == 10880:
            return clock, pins
        n = last + 128
        file = original.ROOT / "evidence" / f"ordinary-{n}.json"
        timing = HERE.parent / "efficiency_v4" / f"through-{n}.json"
        if not (file.is_file() and timing.is_file()):
            return clock, pins
        last = n


def run(root, step):
    require(type(step) is int and step in TARGETS, "unregistered corrected checkpoint")
    clock, pins = coverage(root, step)
    baseline = read(original.ROOT / "evidence/windows-8954.json", original.BASE)
    cache = {}
    ordered = set()

    def sample(arm, at):
        if (arm, at) not in cache:
            link, _, data = original.audit(root, at, arm, baseline)
            evidence = original.file(original.ROOT / "evidence" / f"ordinary-{at}.json")
            require(
                link == evidence["readers"][arm]
                and link["hours"] == clock[at][arm]["trainer_hours"],
                "document panel, clocks or provenance changed",
            )
            ordered.add(cases(data, "rows", 65536))
            require(len(ordered) == 1, "unpaired input order")
            cache[arm, at] = matrix(data)
        return cache[arm, at]

    results = {}
    published = original.file(original.ROOT / "evidence" / f"ordinary-{step}.json")[
        "contrasts"
    ]
    for family in ("F", "H"):
        one, two = family + "1", family + "2"
        results[family] = {}
        for k in CLOCKS:
            times = {n: block[one][k] for n, block in clock.items()}
            effect = estimate(
                times,
                clock[step][two][k],
                step,
                lambda n: sample(one, n),
                sample(two, step),
            )
            if effect["bracketed"]:
                effect["earlier_positions"] = original.positions(effect["earlier"])
                effect["later_positions"] = original.positions(effect["later"])
            for term, tail in (("long", ""), ("context", "_context")):
                value = effect["effects"]["same"][term]
                target = published[two + "_vs_" + one + tail]
                require(
                    math.isclose(value["mean"], target["mean"], abs_tol=1e-12)
                    and np.allclose(value["ci95"], target["ci95"], rtol=0, atol=1e-12),
                    "equal-position estimate or interval disagrees",
                )
            results[family][k] = effect
    return dict(
        version="paired-cost-language-v1",
        split="development",
        seed=42,
        draws=10000,
        trained_width=65536,
        scored_width=16384,
        crop=4096,
        step=step,
        positions=original.positions(step),
        units="aggregate H100 hours",
        parents=256,
        targets=65536,
        ordered=next(iter(ordered)),
        inputs=pins,
        code=digest(
            [
                sha(Path(f))
                for f in (
                    __file__,
                    HERE / "__init__.py",
                    HERE / "DESIGN.md",
                    original.__file__,
                    midcheck.__file__,
                    measure.__file__,
                    digest.__code__.co_filename,
                )
            ]
        ),
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--step", required=True, type=int, choices=TARGETS)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
