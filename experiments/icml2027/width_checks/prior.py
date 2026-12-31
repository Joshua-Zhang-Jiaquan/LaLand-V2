"""Replay the common 65K training-profile components on closed log prefixes."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    INVENTORY,
    LONG_DEV,
    RELEASE,
    SCREEN,
    SOURCE,
    _check,
    _clock,
    _file,
    _parse,
    _point,
    _profile,
    _read,
    _restart,
    _rows,
    _trace,
)

HERE = Path(__file__).resolve().parent
PINS = {
    "window_gain/evidence/windows-8954.json": "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
    "efficiency_v4/through-8954.json": "4b8da36b493c94696bb9fa8dfb7c61279329fca0c6bd84db4804008f9f17c12e",
}
BEFORE = 8833 * 16384 * 32 + 15936 * 16
AFTER = BEFORE + 120 * 65536 * 16


def cut(source, dest):
    """Copy the original closed bytes only. Do not edit any active log."""
    for name in (
        "run",
        "step-008834",
        "step-008835",
        "step-008836",
        "step-008954",
        "restart-8834",
        "execution-65536",
        "replay-65536",
        "cost-profile-65536",
        "profile-65536",
    ):
        path = _file(source, name + ".json")
        (dest / path.name).write_bytes(path.read_bytes())
    for name in ("training", "cost"):
        path = _file(source, name + ".jsonl")
        with path.open("rb") as f, (dest / path.name).open("xb") as out:
            for line in f:
                r = _parse(line)
                _check(line.endswith(b"\n") and r["step"] <= 8954, "missing receipt")
                out.write(line)
                if r["step"] == 8954 and (name == "training" or r["event"] == "exit"):
                    break
            else:
                raise ValueError("incomplete log prefix")


def verify(root, arm, report, old):
    folder = root / "results" / f"iterative-v4-{arm.lower()}-s42"
    _check(folder.resolve(strict=True) == folder, "redirected source")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        cut(folder, dest)
        run = _read(dest, "run")
        _check(
            run["seed"] == 42
            and run["world"] == 8
            and run["source"] == SOURCE
            and run["release_sha256"] == RELEASE
            and run["inventory"] == INVENTORY
            and run["long_dev"] == LONG_DEV
            and run["screen"] == SCREEN,
            "unmatched inventory",
        )
        first = _point(dest, run, 8834, BEFORE)
        end = _point(dest, run, 8954, AFTER)
        _check(
            end["sha256"] == report["checkpoint"] and not end.get("blocked"),
            "different receipt",
        )
        rows = _rows(dest, 8835, 8954, 1, 65536, BEFORE, first)
        restart = _restart(dest, first, rows, 65536)
        profile = _profile(dest, rows, 1, 8835, 65536)
        trace = _trace(dest, rows, run, 1, 8835, 65536, end, profile)
        time = _clock(dest, 8834, 8954, 8835, rows, first, end, 150)
        _check(
            math.isclose(
                profile["training_throughput"],
                old["profile_positions_per_second"],
                rel_tol=1e-12,
            )
            and math.isclose(
                time["credited_update_h100h"], old["credited_hours"], rel_tol=1e-12
            ),
            "profile or time changed",
        )
        return dict(
            restart=restart,
            trace=trace,
            clock=time,
            profile=profile,
            checked_bounds=all(
                p["sample_absolute_bound_sufficient"] and p["scalar_bound_sufficient"]
                for p in (restart, trace)
            ),
        )


def build(root):
    inputs = []
    for k, v in PINS.items():
        raw = (HERE.parent / k).read_bytes()
        _check(sha256(raw).hexdigest() == v, "changed prior")
        inputs.append(_parse(raw))
    a, b = inputs
    return dict(
        step=8954,
        scope="retrospective profile components",
        sources=PINS,
        code={
            k: sha256((HERE / k).read_bytes()).hexdigest()
            for k in ("__init__.py", "prior.py")
        },
        readers={
            arm: verify(
                root, arm, a["readers"][arm], b["measured"][arm]["stages"]["65536"]
            )
            for arm in ("F1", "F2", "H1", "H2")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    print(
        json.dumps(
            build(p.parse_args().root), sort_keys=True, allow_nan=False, indent=2
        )
    )
