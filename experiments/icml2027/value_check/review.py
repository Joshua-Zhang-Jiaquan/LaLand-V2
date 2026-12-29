"""Recompute CPU diagnostic summaries with no model or tensor library."""

from hashlib import sha256
from itertools import product, permutations
import json
import math
from pathlib import Path
from statistics import median

from mass_replay import review as previous
from mass_replay.cases import STANDARD, grid

HERE = Path(__file__).resolve().parent
DESIGN = "bf4698d8dbf61fa1c422bbfc73a6bf55a53612a3b9bf4584535daa1392fcc13e"
PINS = {
    "stress.json": "b938feed2b841a8c3e8d8e23db52cdad8ae7fe5d049cd12b51e20f72df5b702e",
    "timing-a.json": "22b99de60cc319d4e60200c6ae9c180c8373c4645cf9c1cfa297f7a3a4e786f7",
    "timing-b.json": "7f26b3eac36e692366f234ef7d4f39256163756c933ec224769f73e3e47f9b22",
}
MODES = ("adaptive", "guarded", "batch")
LEVELS = (0, 8, 12, 16, 20, 22, 24, 26, 30)
LAYOUTS = ("removed", "opposed", "retained")
CUTS = ((8,), (2, 6), (4, 4), (2, 2, 2, 2))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    raw = (HERE / "evidence" / name).read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "changed evidence")
    return json.loads(raw)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def signed(rows):
    for tag, item in zip(product(LAYOUTS, LEVELS, (-1, 1), CUTS), rows, strict=True):
        kind, e, sign, cuts = tag
        check(
            (item["kind"], item["exponent"], item["sign"], tuple(item["cuts"])) == tag
            and type(item["sign"]) is int
            and type(item["exponent"]) is int
            and all(type(c) is int for c in item["cuts"])
            and item["target"] == (8 if kind == "retained" else 24)
            and item["denominator"] == 24,
            "invalid signed case or wrong FP64 control",
        )
        flags = item["flags"]
        check(
            len(flags) == 3 and all(type(x) is bool for x in flags) and not flags[0], "alarm field"
        )
        # At the final boundary the 5 older pages have total mass 40 and
        # 16 is removed. Uniform keys and equal values within each page.
        peak = 1 if kind == "retained" else 2**e
        check(flags[2] == (2**-24 * peak * 16 >= 24e-4), "selected decision")
        # These integer fixtures lie far from the threshold for the prior
        # except when large opposite terms cancel. The implementation tests
        # rounded sums. Do not assume precise recovery for an opposed pair.
        if kind == "removed":
            prior = abs((sign * 2**e + 4) * 8)
            check(flags[1] == (2**-24 * prior >= 24e-4), "prior decision")
        else:
            # Even a 1024-unit rounding error at 2**33, repeated five times,
            # cannot approach the 40,265-unit cutoff of this fixture.
            check(not flags[1], "opposed prior decision")
        obs = item["values"]
        check(
            set(obs) == {"mass", "guard", "positive"}
            and all(finite(x) for x in obs.values())
            and obs["guard"] == obs["positive" if any(flags) else "mass"],
            "wrong dispatch",
        )
    by_kind = {}
    for kind in LAYOUTS:
        group = [r for r in rows if r["kind"] == kind]

        def wrong(r, mode):
            return r["values"][mode] != r["target"]

        def count(mode):
            return sum(wrong(r, mode) for r in group)

        by_kind[kind] = dict(
            n=len(group),
            prior=sum(r["flags"][1] for r in group),
            selected=sum(r["flags"][2] for r in group),
            alarms=sum(any(r["flags"]) for r in group),
            prior_only=sum(r["flags"][1] and not r["flags"][2] for r in group),
            selected_only=sum(r["flags"][2] and not r["flags"][1] for r in group),
            misses=sum(not any(r["flags"]) and wrong(r, "mass") for r in group),
            alarms_without_error=sum(any(r["flags"]) and not wrong(r, "mass") for r in group),
            residual_errors_after_repair=sum(
                any(r["flags"]) and wrong(r, "positive") for r in group
            ),
            new_errors=sum(not wrong(r, "mass") and wrong(r, "guard") for r in group),
            absolute_error={
                m: max(abs(r["values"][m] - r["target"]) for r in group)
                for m in ("mass", "guard", "positive")
            },
            errors={m: count(m) for m in ("mass", "guard", "positive")},
            joint_misses=sum(wrong(r, "mass") and wrong(r, "positive") for r in group),
        )
    return by_kind


def stress(data):
    original = previous.read("stress.json")
    original_stats = previous.numerical(original)
    check(
        sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN == data["design"]
        and data["torch"] == original["torch"]
        and data["reference"] == previous.PINS["stress.json"]
        and data["device"] == "cpu"
        and data["generated"] is True
        and data["approved"] is False,
        "stress conditions",
    )
    for a, b in zip(original["cases"], data["cases"], strict=True):
        check(
            all(a[k] == b[k] for k in ("case", "policy", "seeds", "native", "batch")),
            "stress comparison",
        )
        check(
            all(not old or new for old, new in zip(a["alarms"], b["alarms"], strict=True)),
            "lost mass alarms",
        )
    stats = previous.numerical({**original, "cases": data["cases"]})
    return dict(signed=signed(data["examples"]), stress=stats, earlier=original_stats["alarms"])


def validate(data, runtime):
    check(
        data["threads"] == 1
        and type(data["threads"]) is int
        and data["hardware_qualified"] is False
        and data["design"] == DESIGN
        and data["synthetic"] is True
        and data["device"] == "cpu"
        and data["clock"] == "CPU process time"
        and data["torch"] == runtime
        and data["orders"] == [list(r) for r in permutations(MODES)],
        "timing conditions",
    )
    locked = previous.validate(previous.read("timing-a.json"), runtime)
    report = {}
    for tag, row in zip(grid(), data["cases"], strict=True):
        base = locked[tag]
        pages, cut, _, _ = tag
        check(
            tuple(row[k] for k in ("pages", "cut", "gated", "route")) == tag
            and type(row["gated"]) is bool
            and set(row["checks"]) == set(MODES)
            and set(row["work"]) == {"adaptive", "guarded"}
            and row["work"]["adaptive"] == base["work"],
            "changed timing panel",
        )
        guard = row["work"]["guarded"]
        alarms = guard["repairs"]
        check(
            set(guard) == set(base["work"])
            and all(type(x) is int and x >= 0 for x in guard.values())
            and all(guard[k] == base["work"][k] for k in ("calls", "cuts", "empty"))
            and base["work"]["repairs"] <= alarms == guard["queries"] <= pages // 2 - guard["empty"]
            and base["work"]["repair_cuts"]
            <= guard["repair_cuts"]
            == guard["tiles"]
            <= min(alarms, pages // cut)
            and guard["max_catchup_pages"] <= guard["summary_input_pages"] <= pages
            and not guard["summary_input_pages"] % cut
            and not guard["max_catchup_pages"] % cut
            and base["work"]["summary_input_pages"] <= guard["summary_input_pages"],
            "changed workload",
        )
        stats, times = {}, {}
        for mode, obs in row["checks"].items():
            meta = {k: v for k, v in obs.items() if k != "ms"}
            check(
                set(meta) == set(base["checks"]["adaptive"])
                and all(finite(meta[k]) and meta[k] >= 0 for k in ("state_l2", "gradient_max_l2"))
                and all(
                    type(meta[k]) is int and meta[k] > 0
                    for k in ("non_io_saved_storage_bytes", "live_saved_views")
                ),
                "invalid checks",
            )
            if mode != "guarded":
                check(meta == base["checks"][mode], "changed historical control")
            elif alarms == base["work"]["repairs"]:
                check(
                    guard == base["work"] and meta == base["checks"]["adaptive"],
                    "unexplained change",
                )
            samples = obs["ms"]
            check(
                len(samples) == 6
                and all(
                    len(s) == 3
                    and all(finite(x) and x > 0 for x in s)
                    and math.isclose(s[0] + s[1], s[2], rel_tol=1e-12)
                    for s in samples
                ),
                "malformed update",
            )
            stats[mode] = meta
            times[mode] = tuple(median(x) for x in zip(*samples, strict=True))
        report[tag] = dict(stats=stats, work=row["work"], times=times)
    return report


def compare(a, b, runtime):
    runs = [validate(x, runtime) for x in (a, b)]
    check(
        all(
            runs[0][k]["times"] != runs[1][k]["times"]
            and all(runs[0][k][s] == runs[1][k][s] for s in ("work", "stats"))
            for k in runs[0]
        ),
        "duplicate timings or unmatched runs",
    )
    summary = {}
    for group in ("ordinary", "delayed", "frequent"):
        tags = [
            k for k in runs[0] if (k[-1] in STANDARD if group == "ordinary" else k[-1] == group)
        ]

        def ratio(mode, i, j):
            t = runs[i][j]["times"]
            return tuple(x / y for x, y in zip(t["guarded"], t[mode], strict=True))

        def ratios(mode):
            return [
                list(map(median, zip(*(ratio(mode, i, j) for j in tags), strict=True)))
                for i in range(2)
            ]

        def wins(mode):
            return sum(all(ratio(mode, i, k)[-1] < 1 for i in range(2)) for k in tags)

        stats = [runs[0][k]["stats"]["guarded"] for k in tags]
        summary[group] = dict(
            cases=len(tags),
            calls=sum(k[0] // 2 for k in tags),
            repairs={m: sum(runs[0][k]["work"][m]["repairs"] for k in tags) for m in MODES[:2]},
            ratios={m: ratios(m) for m in ("adaptive", "batch")},
            wins={m: wins(m) for m in ("adaptive", "batch")},
            max_state=max(x["state_l2"] for x in stats),
            max_grad=max(x["gradient_max_l2"] for x in stats),
            outside_tolerance=sum(max(x["state_l2"], x["gradient_max_l2"]) >= 2e-4 for x in stats),
        )
    return summary


def main():
    packet = read("stress.json")
    times = compare(read("timing-a.json"), read("timing-b.json"), packet["torch"])
    print(
        json.dumps({**stress(packet), "timing": times}, allow_nan=False, sort_keys=True, indent=2)
    )


if __name__ == "__main__":
    main()
