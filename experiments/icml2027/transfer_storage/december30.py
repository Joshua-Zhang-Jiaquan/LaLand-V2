"""Replay the December 30 two-volume planning update using public records."""

import json
from hashlib import sha256

from . import balance

PINS = (
    "f9f3fe721485b113f63e56d18c77f4f60281bb410626efb88bd66520145abc65",
    "79bc626960ed6e11899db741e7e67d78dfa7c548559dfeed12857f10cca616de",
)


def snapshot():
    old = balance.load()
    results = []
    for label, pin in zip(("a", "b"), PINS, strict=True):
        raw = (balance.HERE / f"december30-{label}.json").read_bytes()
        balance.check(sha256(raw).hexdigest() == pin, "changed observation")
        result = json.loads(raw)
        balance.check(balance.verify(old[-1]) < balance.verify(result), "unexpected date order")
        for key in ("private", "candidate"):
            balance.check(
                result[key]["total_bytes"] == old[-1][key]["total_bytes"],
                "mismatched volume capacity",
            )
        results.append(result)
    current = balance.capacity(*results)
    previous = balance.capacity(*old)
    now = current["free_bytes"]
    before = previous["free_bytes"]
    delta = {name: now[name] - before[name] for name in now}
    for key, case in current["scenarios"].items():
        previous_case = previous["scenarios"][key]
        for role, diff in delta.items():
            field = role + "_margin"
            balance.check(
                case[field] - previous_case[field] == diff, "change in retention scenario"
            )
    return dict(
        times_utc=[r["utc"] for r in results],
        change_since_december29_bytes=delta,
        planning=current,
    )


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False, indent=2, sort_keys=True))
