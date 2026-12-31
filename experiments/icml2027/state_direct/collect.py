"""Compare independent distributed reports after validating the two startup lines."""

from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
CORE = run_path(str(HERE.parent / "state_speed/collect.py"))


CASES = ("state_direct", "state_empty", "state_joint")


def checked(paths, *, case=CASES[0]):
    reference = CORE["checked"](None)
    check, encode = CORE["check"], CORE["encode"]
    check(case in CASES)
    folder = HERE.parent / case
    if paths:
        a, b = [p.resolve(strict=True) for p in paths]
        check(a != b)
        first, second = {}, {}
        for arm in reference:
            pair = [base / (arm + ".json") for base in (a, b)]
            check(not pair[0].samefile(pair[1]))
            for file, result in zip(pair, (first, second), strict=True):
                raw = file.read_text()
                log, marker, _ = raw.partition("{\n")
                check(
                    marker
                    and sorted(log.splitlines())
                    == [
                        f"[Gloo] Rank {i} is connected to 1 peer ranks. Expected number of connected peer ranks is : 1"
                        for i in (0, 1)
                    ]
                )
                result[arm] = CORE["load"](file)
        check(encode(first) == encode(second))
        actual = first
    else:
        actual = CORE["load"](folder / "distributed.json")
    for record in reference.values():
        modes = record["modes"]
        modes[case] = modes.pop("state_speed")
    check(encode(reference) == encode(actual))
    return encode(actual)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--passes", nargs=2, type=Path)
    p.add_argument("--case", choices=CASES, default=CASES[0])
    opts = p.parse_args()
    print(checked(opts.passes, case=opts.case), end="")
