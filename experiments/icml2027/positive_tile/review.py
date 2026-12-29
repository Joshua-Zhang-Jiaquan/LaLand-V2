"""Read public aggregates only. Compare paired timings across the complete, fixed cohort."""

from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PINS = {
    "numerical.json": "05bf38b31d06f24a03f83fbc6b2601cbe44ee9eaa34db0e591f2e3fa198b2c45",
    "timing-a.json": "02522fafb58f605b6b4d2c15431cda00bfb0f05c9f2681f432d2afc91b4692e9",
    "timing-b.json": "2339ea22c9f3e20d1dfdb024fcb63b98d9f1d6214fc03fb52e363282aca36a03",
}
PATTERNS = ("uniform", "recent", "repeated")
MODES = ("native", "online", "batch", "factor")


def check(value, reason):
    if not value:
        raise ValueError(reason)


def read(name):
    raw = (HERE / "evidence" / name).read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "source bytes changed")
    return json.loads(raw)


def numerical(r):
    raw = (HERE.parent / "positive_online/numerical.json").read_bytes()
    check(
        r["source"] == sha256(raw).hexdigest()
        and r["device"] == "cpu"
        and r["single_query"] is True
        and r["hardware_qualified"] is False,
        "stress source",
    )
    prior = json.loads(raw)
    check(sum(len(c["seeds"]) for c in r["cases"]) == 47, "stress sample")
    for a, b in zip(prior["cases"], r["cases"], strict=True):
        check(all(a[key] == b[key] for key in ("case", "policy", "seeds")), "stress membership")
        for k in MODES[2:]:
            z = b[k]
            check(
                z["nonpositive_queries"] == z["nonpositive_features"] == 0
                and z["query_min"] > 0
                and 0 <= z["mass_max_rel"] < 5e-6
                and 0 <= z["kv_grad_l2"] < 5e-6
                and 0 <= z["mixed_max_abs"] < 1e-6,
                "stress tolerance",
            )


def records(report):
    check(
        report["synthetic"] is True
        and report["hardware_qualified"] is False
        and report["clock"] == "CPU process time"
        and report["threads"] == 1
        and report["repeats"] == 8,
        "profiling conditions",
    )
    expected = list(product((64, 256), (8, 64), (False, True), PATTERNS))
    out = {}
    for tag, row in zip(expected, report["cases"], strict=True):
        check(
            tag == tuple(row[k] for k in ("pages", "cut", "gated", "route"))
            and (row["chunk"], row["dim"], row["tile"]) == (16, 64, 32),
            "timing membership",
        )
        c = row["checks"]
        check(set(c) == set(MODES), "missing treatment")
        for m, obs in c.items():
            values = obs["total_samples_ms"]
            check(
                len(values) == 8
                and all(math.isfinite(t) and t > 0 for t in values)
                and median(values) == obs["total_ms"]
                and obs["non_io_saved_storage_bytes"] > 0
                and obs["live_saved_views"] > 0,
                "timing samples",
            )
            if m in MODES[2:]:
                check(
                    0 <= obs["state_l2"] <= 3e-5 and 0 <= obs["gradient_max_l2"] <= 3e-5,
                    "timing parity",
                )
                check(
                    row[m + "_over_online"] == obs["total_ms"] / c["online"]["total_ms"],
                    "online ratio",
                )
        check(
            row["factor_over_native"] == c["factor"]["total_ms"] / c["native"]["total_ms"],
            "native ratio",
        )
        out[tag] = c
    return out


def paired(a, b):
    left, right = records(a), records(b)
    check(a["torch"] == b["torch"], "software changed")
    for tag, c in left.items():
        for mode, result in c.items():
            check(
                all(
                    result[k] == right[tag][mode][k]
                    for k in (
                        "state_l2",
                        "gradient_max_l2",
                        "non_io_saved_storage_bytes",
                        "live_saved_views",
                    )
                ),
                "unstable non-time counters",
            )

    def contrast(treatment, control, tags):
        def ratios(r):
            return [r[k][treatment]["total_ms"] / r[k][control]["total_ms"] for k in tags]

        x, y = ratios(left), ratios(right)
        return dict(
            pass_a=median(x),
            pass_b=median(y),
            cases=len(tags),
            faster_both=sum(max(i, j) < 1 for i, j in zip(x, y, strict=True)),
        )

    return {
        a
        + "_over_"
        + b: {
            "all": contrast(a, b, list(left)),
            **{
                f"{cut}_{kind}": contrast(a, b, [k for k in left if k[1] == cut and k[3] == kind])
                for cut, kind in product((8, 64), PATTERNS)
            },
        }
        for a, b in (
            ("batch", "online"),
            ("factor", "online"),
            ("batch", "native"),
            ("factor", "native"),
            ("factor", "batch"),
        )
    }


def summary():
    numerical(read("numerical.json"))
    return paired(read("timing-a.json"), read("timing-b.json"))


if __name__ == "__main__":
    print(json.dumps(summary(), sort_keys=True, indent=2, allow_nan=False))
