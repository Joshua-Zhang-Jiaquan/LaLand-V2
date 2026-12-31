"""Reconcile two runs of the generated, two-rank state student test."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "stream_state"
PIN = "44bc6b9bf5f6ffc0f2dbe76cc52c677d6ed1d229fd547f31d6e564f382473c98"


def check(ok):
    if not ok:
        raise ValueError("inconsistent CPU training replay")


def encode(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load(src):
    raw = src.read_text()
    header, start, rest = raw.partition("{\n")
    check(
        start == "{\n"
        and all(
            line.startswith("[Gloo]") and "peer" in line
            for line in header.splitlines()
            if line.strip()
        )
    )
    obj = json.loads(start + rest)
    check(encode(obj) == start + rest)
    return obj


def checked(paths):
    check(sha256((REF / "distributed.json").read_bytes()).hexdigest() == PIN)
    expected = run_path(str(REF / "review.py"))["verify"]()["students"]
    if paths:
        first, second = (root.resolve(strict=True) for root in paths)
        check(first != second)
        data = {}
        for arm in expected:
            a, b = first / f"{arm}.json", second / f"{arm}.json"
            check(not a.samefile(b))
            data[arm] = load(a)
            check(data[arm] == load(b))
    else:
        data = load(HERE / "distributed.json")
    check(set(data) == set(expected))
    for arm, reference in expected.items():
        modes = reference["modes"]
        values = dict(
            reference,
            modes={"native": modes["native"], "state_speed": modes["both"]},
            reference_sha256=PIN,
        )
        check(encode(values) == encode(data[arm]))
        check(modes["native"]["updates"] == modes["both"]["updates"])
    return data


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--passes", type=Path, nargs=2)
    print(encode(checked(parser.parse_args().passes)), end="")
