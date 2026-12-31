"""Check all CPU rank-pair digests without importing PyTorch."""

import json
from pathlib import Path
import re
from . import check, source, ARMS, MODES

HERE = Path(__file__).resolve().parent


def validate(reports):
    check(set(reports) == set(ARMS), "incomplete four-reader comparison")
    tag = source()
    torch = None
    result = {}
    for arm, row in reports.items():
        check(
            set(row) == {"arm", "backend", "torch", "modes", "source", "world"}
            and row["arm"] == arm
            and row["world"] == 2
            and row["source"] == tag
            and row["backend"] == "gloo",
            "run identity",
        )
        if torch is None:
            torch = row["torch"]
        check(
            type(torch) is str and torch and row["torch"] == torch, "version mismatch"
        )
        modes = row["modes"]
        check(set(modes) == set(MODES), "changed modes")
        check(len({m["start"] for m in modes.values()}) == 1, "initialization differs")
        for mode, v in modes.items():
            check(
                set(v) == {"calls", "start", "updates"}
                and len(v["updates"]) == 2
                and len({v["start"], *v["updates"]}) == 3
                and all(
                    type(h) is str and re.fullmatch("[0-9a-f]{64}", h)
                    for h in (v["start"], *v["updates"])
                ),
                "missing update fingerprints",
            )
            check(
                v["calls"] == [dict(layouts=68, plans=6)] * 2,
                "incomplete rank or changed replay",
            )
        result[arm] = dict(
            modes=len(modes), updates=2 * len(modes), restarts=len(modes)
        )
    return result


def read():
    return {arm: json.loads((HERE / (arm + ".json")).read_bytes()) for arm in ARMS}


if __name__ == "__main__":
    result = validate(read())
    print(json.dumps(result, sort_keys=True, allow_nan=False))
