"""Public arithmetic for the S17 numerical development check. Standard library only."""

from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "607a3bbb71af8098231b54e9357bafd75a79936730a2ff2ae12a0b2984f2b030"
REPORT = "d7d80d1748dc4d11cd94add84683a28c8569dd1d845d39516d7768eca2bf6613"
MODES = ("packed", "native", "protected")
FIELDS = ("mass_relative", "numerator_per_mass", "normalized_value", "state_l2")


def digest(obj):
    return sha256(
        json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def counts(x):
    return all(type(t) is int and t >= 0 for t in x.values())


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def summary(metric, n):
    check(metric["n"] == n and type(metric["n"]) is int, "wrong denominator")
    if n == 0:
        check(metric == {"n": 0}, "empty summary")
        return
    check(
        set(metric) == {"median", "n", "p99", "maximum"}
        and all(number(x) for x in metric.values())
        and metric["median"] <= metric["p99"] <= metric["maximum"],
        "invalid numerical summary",
    )


def verify_bank(bank, expected, empty):
    c = bank["counts"]
    available = expected - empty
    check(
        counts(c)
        and c["queries"] == expected
        and c["empty"] == empty
        and all(n <= available for k, n in c.items() if k not in ("queries", "empty")),
        "empty or counted twice",
    )
    flags = [c[k] for k in ("mass_alarm", "prior_alarm", "selected_alarm")]
    check(
        max(flags) <= c["union"] <= sum(flags)
        and c["nonpositive"] <= c["stage_alarm"] <= c["mass_alarm"]
        and c["nonpositive_miss"] == 0
        and c["miss"] <= c["exceed"] <= available - c["nonpositive"]
        and c["exceed"] - c["miss"] + c["nonpositive"] <= c["union"]
        and c["miss"] <= available - c["union"],
        "inconsistent alarm accounting",
    )
    check(number(bank["peak_abs_value"]) and set(bank["errors"]) == set(FIELDS), "missing metric")
    for name in FIELDS:
        summary(
            bank["errors"][name],
            available - (c["nonpositive"] if name == "normalized_value" else 0),
        )
    z = bank["errors"]["normalized_value"]
    check((z.get("maximum", 0) > 1e-4) == (c["exceed"] > 0), "threshold mismatch")


def verify(data):
    src = data["source"]
    check(
        digest(src) == SOURCE
        and src["split"] == "development"
        and src["device"] == "cpu"
        and src["training"] is False
        and src["exploratory"] is True,
        "scope or source",
    )
    files = {
        k: sha256((HERE / k).read_bytes()).hexdigest()
        for k in ("__init__.py", "worker.py", "measure.py", "capture.py", "reference.py")
    }
    check(
        digest(files) == src["implementation"]
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == src["design"]
        and sha256((HERE.parent / "value_check" / "reader.py").read_bytes()).hexdigest()
        == src["diagnostic"],
        "altered implementation",
    )
    check(data["documents"] == 8 and set(data["results"]) == {"4096", "16384"}, "study inventory")
    totals = {}
    for k, length in data["results"].items():
        routes = length["routes"]
        check(
            counts(routes)
            and routes["suffix_queries"] == 64
            and max(routes.values()) <= 64
            and set(length["banks"]) == set(MODES),
            "routing counts",
        )
        for mode, bank in length["banks"].items():
            verify_bank(
                bank, 8 * int(k) // 32 if mode == "packed" else 64, 16 if mode == "packed" else 0
            )
    for mode in MODES:
        rows = [x["banks"][mode] for x in data["results"].values()]
        totals[mode] = {
            "counts": {k: sum(row["counts"][k] for row in rows) for k in rows[0]["counts"]},
            "maxima": {
                name: max(
                    (
                        row["errors"][name].get("maximum")
                        for row in rows
                        if row["errors"][name]["n"]
                    ),
                    default=None,
                )
                for name in FIELDS
            },
            "peak_abs_value": max(row["peak_abs_value"] for row in rows),
        }
    return totals


def load():
    payload = (HERE / "evidence.json").read_bytes()
    check(sha256(payload).hexdigest() == REPORT, "evidence digest")
    return json.loads(payload)


if __name__ == "__main__":
    print(json.dumps(verify(load()), indent=2, allow_nan=False, sort_keys=True))
