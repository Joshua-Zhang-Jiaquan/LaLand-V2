"""Validate the case-free local DDP record using the standard library only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import math
import re

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "distributed.json"
BASE = "4701a88fec2bd4ff6a9822d6f1e889e7942a3f613cdc0891a5c9bafc75a25b0b"
ARMS = ("P1", "P2", "D1", "D2")
MODES = ("native", "cast", "retain", "both")
COUNTS = dict(native=1, cast=2, retain=2, both=2)


def check(test):
    if not test:
        raise ValueError("invalid student DDP record")


def pin(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def source():
    return sha256((ROOT / "distributed.py").read_bytes()).hexdigest()


def inspect(records):
    check(set(records) == set(ARMS))
    pooled = set()
    for a in ARMS:
        v = records[a]
        check(
            v["arm"] == a
            and v["seed"] == 42
            and v["teacher_seed"] == 173
            and v["synthetic"] is True
        )
        check(
            v["backend"] == "gloo"
            and v["world"] == 2
            and v["batch"] == 4
            and v["widths"] == [256, 288]
        )
        check(v["precision"] == "CPU BF16 student, FP32 teacher")
        check(pin(v["initial"]) and pin(v["teacher"]) and v["initial"] != v["teacher"])
        check(
            all(
                v[k] == records["P1"][k]
                for k in ("teacher", "initial", "torch", "precision")
            )
        )
        modes = v["modes"]
        check(set(modes) == set(MODES))
        expected = modes["native"]["updates"]
        check(
            len(expected) == 2 and all(map(pin, expected)) and len(set(expected)) == 2
        )
        for mode in MODES:
            check(modes[mode] == dict(updates=expected, reloads=COUNTS[mode]))
        pooled.update(expected)
        for i, (width, row) in enumerate(
            zip(v["widths"], v["statistics"], strict=True), 1
        ):
            check(
                row["packed"] is None
                and row["answer_count"] == 11
                and row["router"] == 0
            )
            check(
                row["width"] == width
                and row["batch"] == 4
                and row["lr"] == i * 0.0003 / 64
            )
            for k in ("denoise", "answers", "state_loss", "objective", "grad"):
                check(type(row[k]) is float and 0 < row[k] < math.inf)
            check(0 <= row["background"] <= 1)
            target = (
                0.95 * row["denoise"] + 0.05 * row["answers"] + 0.01 * row["state_loss"]
            )
            check(math.isclose(row["objective"], target, rel_tol=1e-12))
            check(i != 2 or row["grad"] > 1)
    check(len(pooled) == 8)
    return dict(
        source=source(),
        parent=BASE,
        students=records,
        consecutive_updates=len(ARMS) * len(MODES) * 2,
        restored_updates=len(ARMS) * sum(COUNTS.values()),
    )


def verify():
    d = json.loads(FILE.read_bytes())
    check(d == inspect(d["students"]))
    return d


def assemble(first, second):
    check(not first.samefile(second))
    records = {}
    for arm in ARMS:
        parts = []
        for d in (first, second):
            raw = (d / f"{arm}.json").read_bytes()
            parts.append(raw[raw.index(b"{") :])
        check(parts[0] == parts[1])
        records[arm] = json.loads(parts[0])
    return inspect(records)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--passes", nargs=2, type=Path)
    args = p.parse_args()
    out = assemble(*args.passes) if args.passes else verify()
    print(json.dumps(out, indent=2, allow_nan=False, sort_keys=True))
