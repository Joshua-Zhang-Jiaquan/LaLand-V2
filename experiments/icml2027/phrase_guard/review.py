"""Check this release's aggregate arithmetic without importing any ML packages."""

from hashlib import sha256
import json
from pathlib import Path

SOURCE = "dca6fe5e9eb5a3ba63a390db464373871b9034cc832ac0499926f6dff77cba24"
PIN = "562d0fd83503f00eeeb6691b72455f17e6baf79a8c8e058e2a2018da35a6cc24"
HERE = Path(__file__).resolve().parent
ARMS = ("original", "pair", "one", "two", "exact")
CONTEXTS = ("short", "neutral", "crowded")
SUPPLIED = ("direct", "rival", "revision", "stale_first")
ALL = (*SUPPLIED, "indirect", "missing", "missing_rival")


def need(ok):
    if not ok:
        raise ValueError("inconsistent phrase evidence")


def code(data):
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def check_row(r, cases=720, route=None):
    n = r["proposals"]
    need(all(type(x) is int and x >= 0 for x in r.values()))
    need(r["cases"] == cases and n <= cases)
    if route is None:
        need(n == cases)
    else:
        need(r["reply_selected"] <= min(r["reply_seen"], n) <= cases)
        need(r["local_correct"] <= r["reply_selected"] and r["reply_seen"] <= cases)
    limits = dict(probes=11, pair_rows=11, pair_pages=11, rows=1, one_pages=1, two_pages=2)
    if route is not None:
        limits["staged"] = 62
    for key, limit in limits.items():
        peak = r["max_" + key]
        need(peak <= limit and peak <= r[key] <= peak * (cases if key == "staged" else n))
    low, double, triple, high = (r[f"minimum_{i}"] for i in range(1, 5))
    need(low + double + triple + high == n)
    need(n <= r["probes"] and r["pair_pages"] <= r["pair_rows"] <= r["probes"])
    need(r["rows"] == double + triple and r["one_pages"] == double)
    extra = r["two_pages"] - double
    need(0 <= extra <= 2 * triple and extra % 2 == 0)
    need(r["original_accepted"] <= low <= r["one_accepted"] <= low + double)
    need(r["two_accepted"] - r["one_accepted"] <= extra // 2)
    keys = (
        ("accepted",) if route is None else ("accepted", "correct", "stale", "unsupported", "foil")
    )
    previous = dict.fromkeys(keys, 0)
    for arm in ARMS:
        values = {key: r[arm + "_" + key] for key in keys}
        gain = values["accepted"] - previous["accepted"]
        need(values["accepted"] <= n and all(0 <= values[k] - previous[k] <= gain for k in keys))
        if route is not None:
            missing = route in ("missing", "missing_rival")
            need(values["unsupported"] == (values["accepted"] if missing else 0))
            need(values["foil"] <= values["unsupported"])
            need(values["correct"] <= r["local_correct"])
            need(values["stale"] == 0 or route in ("revision", "stale_first"))
            need(sum(values[k] for k in ("correct", "stale", "unsupported")) <= values["accepted"])
        previous = values


def verify(data):
    need(data["source"] == SOURCE == sha256(code(data["identity"])).hexdigest())
    check_row(data["generated"], 132)
    for table in ("route", "known", "changes"):
        need(set(data[table]) == set(CONTEXTS))
    for length in CONTEXTS:
        known = data["known"][length]
        route = data["route"][length]
        need(set(known) == set(SUPPLIED) and set(route) == set(ALL))
        for c, r in known.items():
            check_row(r)
            need(r["exact_accepted"] == (720 if c in ("direct", "rival") else 0))
        for c, r in route.items():
            check_row(r, route=c)
        for name, r, metric in (
            ("supplied_direct", known["direct"], "accepted"),
            ("direct_correct", route["direct"], "correct"),
            ("missing_rival_unsupported", route["missing_rival"], "unsupported"),
        ):
            x = data["changes"][length][name]
            total = r["two_" + metric] - r["one_" + metric]
            need(x["denominator"] == 720 and x["count"] == total)
            # Here every registered contrast is constant across families.
            # Every resample must equal that same point, independent of the RNG.
            expected = total / 720
            need(x["family_changes"] == [total // 16] * 16 and total % 16 == 0)
            need(x["fraction"] == expected and x["ci95"] == [expected, expected])
    return data


def read():
    raw = (HERE / "evidence.json").read_bytes()
    need(sha256(raw).hexdigest() == PIN)
    result = verify(json.loads(raw))
    need(code(result) == raw)
    return result


if __name__ == "__main__":
    doc = read()
    for k, v in doc["changes"]["crowded"].items():
        print(k, v["count"], "of", v["denominator"])
