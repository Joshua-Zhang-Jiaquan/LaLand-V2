"""Read-only clock replay. Requires pinned four-reader wide_language aggregates."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path

import cost_language
from cost_language.run import matrix
import wide_language.run as ordinary
from wide_language.table import check
from window_gain import ARMS, digest, require
from width_checks import _parse

from . import GRID, TARGETS, CLOCKS, comparisons, history

b = ordinary.b
HERE = Path(__file__).resolve().parent
DESIGN = "e2fa02d9fc9d00cf3914aa67f33735d611c1617ee2ba5cde17b9e45fd766aefc"


def _available():
    index = ordinary.HERE / "pins.json"
    b.signature(index)
    pins = _parse(index.read_bytes())
    result = {}
    for n in GRID:
        name = f"all-{n}.json"
        path = ordinary.HERE / "evidence" / name
        require(
            (name in pins) == path.is_file() and not path.is_symlink(),
            "incomplete published evidence",
        )
        if name in pins:
            require(b.pin(pins[name]), "bad ordinary evidence pin")
            result[n] = pins[name]
    require(tuple(result) == GRID[: len(result)], "gaps in published 131K cohort")
    return result


def _point(root, n, pin, bounds):
    """Rebuild the entire pinned cohort, including both anchor and current receipts."""
    path = ordinary.HERE / "evidence" / f"all-{n}.json"
    report = ordinary.read(path, pin)
    check(report, n, "all", bounds)
    current = {
        r["arm"]: ordinary.receipt(root, r["arm"], n, bounds, r)
        for r in report["current"]["observations"]
    }
    reference = {a: ordinary.receipt(root, a, 11002, bounds) for a in ARMS}
    require(
        digest(ordinary.combine(current, reference, n)) == digest(report),
        "ordinary cohort or measurements changed",
    )
    return report, current


def _need_later(clock, step):
    return any(
        clock[step][g + "2"][k] > clock[max(clock)][g + "1"][k] for g in "FH" for k in CLOCKS
    )


def replay(root, step, pins, bounds):
    require(
        type(step) is int and step in TARGETS and step in pins and tuple(pins) == GRID[: len(pins)],
        "missing complete 131K ordinary evidence",
    )
    folders = {a: ordinary.folder(root, a) for a in ARMS}
    clocks, values = {}, {}
    hashes = set()
    with ExitStack() as stack:
        streams = {
            a: stack.enter_context(closing(history.prefixes(folders[a], a, bounds))) for a in ARMS
        }
        for n, pin in pins.items():
            report, current = _point(root, n, pin, bounds)
            clocks[n], values[n] = {}, {}
            for arm in ARMS:
                at, row, time = next(streams[arm])
                obs, _, dev = current[arm]
                require(
                    at == obs["step"] == n and obs["sha256"] not in hashes,
                    "repeated or misplaced snapshot",
                )
                hashes.add(obs["sha256"])
                history._endpoint(row, dev["hours"], obs["nll"])
                clocks[n][arm] = time
                values[n][arm] = matrix(dev["rows"])
            if n == step:
                effects = report["results"]["effects"]
            if n >= step and not _need_later(clocks, step):
                break
    for a in ARMS:
        history.stable(folders[a], n, clocks[n][a]["prefix_sha256"])
    return clocks, comparisons(step, clocks, values, effects)


def run(root, step):
    require(
        type(step) is int and step in TARGETS and b.file_hash(HERE / "DESIGN.md") == DESIGN,
        "unknown endpoint or design",
    )
    pins = _available()
    bounds = ordinary.verified_boundaries()
    clocks, results = replay(root.absolute(), step, pins, bounds)
    return dict(
        version="wide-clock-v1",
        split="development",
        step=step,
        positions=b.positions(step),
        seed=42,
        draws=10000,
        trained_width=131072,
        scored_width=16384,
        crop=4096,
        units="aggregate H100 hours",
        parents=256,
        targets=65536,
        ordered=ordinary.CASES,
        design=DESIGN,
        inputs={str(n): pins[n] for n in clocks},
        first=history.FIRST,
        interruption=history.STOPPED,
        boundaries={a: {str(n): digest(bounds[a, n]) for n in history.BOUNDARIES} for a in ARMS},
        code=digest(
            [
                b.file_hash(Path(p))
                for p in (
                    __file__,
                    history.__file__,
                    comparisons.__code__.co_filename,
                    cost_language.__file__,
                    matrix.__code__.co_filename,
                    check.__code__.co_filename,
                    b.__file__,
                    ordinary.verified_boundaries.__code__.co_filename,
                    b.cost.__file__,
                    _parse.__code__.co_filename,
                    digest.__code__.co_filename,
                )
            ]
        ),
        clocks={str(n): v for n, v in clocks.items()},
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=TARGETS, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False))
