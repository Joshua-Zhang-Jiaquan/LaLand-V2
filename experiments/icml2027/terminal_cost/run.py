"""Rebuild each observed cohort before combining saved offsets and elapsed time."""

from pathlib import Path
import argparse
import json

import boundary_snapshot as b
from cost_language.run import matrix
from wide_clock import check_same, history
from wide_language import run as ordinary
from wide_language.table import check
from width_checks import _parse
from window_gain import ARMS, digest, require

from . import clocks

HERE = Path(__file__).resolve().parent
DESIGN = "410c89ec180f7747489dc892b303a9594d7c8876950e21f1651bbcc5dbe47b21"


def load_points(root, grid, bounds):
    require(
        b.file_hash(HERE / "DESIGN.md") == DESIGN
        and len(grid) >= 2
        and tuple(sorted(set(grid))) == tuple(grid)
        and all(type(n) is int for n in grid),
        "invalid checkpoint grid or design",
    )
    file = ordinary.HERE / "pins.json"
    b.signature(file)
    registered = _parse(file.read_bytes())
    points, evidence = {}, {}
    for n in grid[1:]:
        name = f"all-{n}.json"
        path = ordinary.HERE / "evidence" / name
        require(
            name in registered and b.pin(registered[name]),
            "incomplete four-reader evidence",
        )
        pin = registered[name]
        report = ordinary.read(path, pin)
        check(report, n, "all", bounds)
        anchor = ordinary.ANCHORS[n]
        if anchor not in points:
            require(
                anchor == grid[0] and not points and anchor in b.STOPS,
                "different stage anchor",
            )
            points[anchor] = {
                a: ordinary.receipt(root, a, anchor, bounds) for a in ARMS
            }
        saved = report["current"]["observations"]
        require([x["arm"] for x in saved] == list(ARMS), "wrong reader order")
        points[n] = {
            a: ordinary.receipt(
                root, a, n, bounds, row if n in ordinary.SAVES else None
            )
            for a, row in zip(ARMS, saved, strict=True)
        }
        require(
            digest(ordinary.combine(points[n], points[anchor], n)) == digest(report),
            "changed observations or clock-independent effects",
        )
        evidence[name] = pin
    require(tuple(points) == tuple(grid), "incomplete score grid")
    hashes = {
        rec["sha256"] for group in points.values() for rec, _, _ in group.values()
    }
    require(len(hashes) == len(grid) * 4, "duplicate model payload")
    return points, evidence, report["results"]["effects"]


def read_clocks(root, points, bounds):
    result = {n: {} for n in points}
    for a in ARMS:
        observations = {n: row[a] for n, row in points.items()}
        folder = ordinary.folder(root, a)
        ledger = clocks.clock(folder, a, bounds, observations)
        for n, time in ledger.items():
            result[n][a] = time
    return result


def run(root, step):
    import terminal_effect as effect

    require(type(step) is int and step in effect.GRIDS, "completed stages only")
    grid = effect.GRIDS[step]
    require(
        grid[-1] == step
        and b.STOPS[step][1].end == step
        and grid[0] == b.STOPS[step][1].start - 1
        and grid[1] == grid[0] + 120
        and grid[2:-1] == tuple(n for n in ordinary.SAVES if grid[1] < n < step),
        "incomplete stage or changed observation grid",
    )
    bounds = ordinary.verified_boundaries()
    points, evidence, final = load_points(root.absolute(), grid, bounds)
    times = read_clocks(root.absolute(), points, bounds)
    values = {
        n: {a: matrix(row[a][2]["rows"]) for a in ARMS} for n, row in points.items()
    }
    results = effect.comparisons(step, times, values)
    for family in "FH":
        for name in ("credited_hours", "trainer_hours"):
            observed = results[family][name]["effects"]["same"]
            check_same(observed, final, f"{family}2_vs_{family}1")
    return dict(
        version="terminal-cost-v1",
        design=DESIGN,
        step=step,
        primary=step == 11778,
        seed=42,
        split="development",
        eligible_for_selection=False,
        trained_width=b.STOPS[step][1].width,
        windows=[4096, 16384],
        parents=256,
        targets=65536,
        draws=10000,
        ordered=ordinary.CASES,
        units="aggregate H100 hours",
        positions=b.positions(step),
        inputs=evidence,
        first=history.FIRST,
        interruption=history.STOPPED,
        boundaries={
            a: {str(n): digest(bounds[a, n]) for n in sorted(b.STOPS) if n <= step}
            for a in ARMS
        },
        code=digest(
            [
                b.file_hash(Path(p))
                for p in (
                    __file__,
                    clocks.__file__,
                    effect.__file__,
                    effect.comparisons.__code__.co_filename,
                    history.__file__,
                    ordinary.__file__,
                    check.__code__.co_filename,
                    check_same.__code__.co_filename,
                    matrix.__code__.co_filename,
                )
            ]
        ),
        costs={str(k): t for k, t in times.items()},
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--step", required=True, type=int, choices=(11394, 11650, 11778))
    print(
        json.dumps(
            run(**vars(p.parse_args())), allow_nan=False, sort_keys=True, indent=2
        )
    )
