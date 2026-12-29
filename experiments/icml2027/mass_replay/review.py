"""Recalculate the released comparisons with the standard library. Does not import PyTorch."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from positive_tile import review as prior
from .cases import CONTRAST, MODES, ORDERS, STANDARD, grid

HERE = Path(__file__).resolve().parent
PINS = {
    "stress.json": "29b75d271bc07a5751aef678f0be06101069a8380e1834484ea08a57aec7a13e",
    "timing-a.json": "4c5cff36fe2317cbc30a628d6fd2101ae6cba81357bfabad8df24cf259192fb4",
    "timing-b.json": "513341c2cc90d6fc6c2eecd6429f4c422d3fb32bb5e4cea4a10db6a60604f449",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    raw = (HERE / "evidence" / name).read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "different evidence bytes")
    return json.loads(raw)


def numerical(packet):
    old = prior.read("numerical.json")
    prior.numerical(old)
    raw = (HERE.parent / "positive_online/numerical.json").read_bytes()
    check(
        sha256(raw).hexdigest() == packet["source"] == old["source"]
        and packet["hardware_qualified"] is False
        and packet["device"] == "cpu"
        and packet["torch"] == old["torch"]
        and packet["threshold"] == 1 / 16,
        "numerical source",
    )
    repairs = 0
    for row, base, tile in zip(
        packet["cases"], json.loads(raw)["cases"], old["cases"], strict=True
    ):
        check(
            all(row[k] == base[k] == tile[k] for k in ("case", "policy", "seeds"))
            and row["native"] == base["native"]
            and row["batch"] == tile["batch"],
            "changed stress panel",
        )
        # All repetitions in each published stress cell selected the same path.
        flags = row["alarms"]
        check(
            len(flags) == len(base["seeds"])
            and all(type(x) is bool for x in flags)
            and len(set(flags)) == 1,
            "incomplete or mixed stress cell",
        )
        repairs += sum(flags)
        expect = row["batch"] if flags[0] else row["native"]
        check(
            row["adaptive"] == expect
            and expect["nonpositive_features"] == 0
            and expect["nonpositive_queries"] == 0,
            "unexplained aggregate",
        )
    check(
        packet["counterexample"]
        == dict(exact=24, alarm=False, mass=24.0, adaptive=0.0, batch=24.0),
        "missing value failure",
    )

    def summarize(mode):
        rows = [z[mode] for z in packet["cases"]]
        result = {
            k: max(r[k] for r in rows)
            for k in ("mass_max_rel", "state_l2", "kv_grad_l2", "mixed_max_abs", "mixed_grad_l2")
        }
        result["nonpositive_queries"] = sum(r["nonpositive_queries"] for r in rows)
        return result

    return dict(
        alarms=repairs,
        cases=sum(len(z["seeds"]) for z in packet["cases"]),
        **{k: summarize(k) for k in MODES},
    )


def nonnegative(v):
    return type(v) in (float, int) and math.isfinite(v) and v >= 0


def validate(data, runtime):
    check(
        data["threads"] == 1
        and data["device"] == "cpu"
        and data["clock"] == "CPU process time"
        and data["torch"] == runtime
        and data["synthetic"] is True
        and data["hardware_qualified"] is False
        and data["orders"] == [list(r) for r in ORDERS],
        "timing conditions",
    )
    results = {}
    for tag, row in zip(grid(), data["cases"], strict=True):
        pages, cut, gated, route = tag
        check(
            tag == tuple(row[k] for k in ("pages", "cut", "gated", "route"))
            and type(row["gated"]) is bool
            and set(row["checks"]) == set(MODES),
            "timing case order",
        )
        work = row["work"]
        hits = work["repairs"]
        built = work["summary_input_pages"]
        mx = work["max_catchup_pages"]
        times = work["repair_cuts"]
        check(
            all(type(x) is int and x >= 0 for x in work.values())
            and work["calls"] == pages // 2
            and work["cuts"] == pages // cut
            and work["empty"] == (1 if route in CONTRAST else 2)
            and hits == work["queries"] <= pages // 2 - work["empty"]
            and times == work["tiles"] <= min(hits, pages // cut)
            and mx <= built <= pages
            and not mx % cut
            and not built % cut
            and (
                (0 < times and times * cut <= built <= times * mx) if hits else not (built or times)
            ),
            "inconsistent replay work",
        )
        if route in CONTRAST:
            expected = (
                (1, 1, pages, pages)
                if route == "delayed"
                else (pages // 2 - 2, pages // cut, pages, cut)
            )
            check((hits, times, built, mx) == expected, "missing contrast trigger")
        totals = {}
        for name, obs in row["checks"].items():
            samples = obs["ms"]
            check(
                len(samples) == len(ORDERS)
                and all(
                    len(t) == 3
                    and all(nonnegative(v) and v > 0 for v in t)
                    and math.isclose(t[0] + t[1], t[2], rel_tol=1e-12)
                    for t in samples
                ),
                "incomplete update",
            )
            for metric in ("state_l2", "gradient_max_l2"):
                err = obs[metric]
                check(
                    nonnegative(err)
                    and (err < 2e-4 or (route in CONTRAST and name == "native"))
                    and (name != "batch" or err == 0),
                    "operator error",
                )
            check(
                all(
                    type(obs[k]) is int and obs[k] > 0
                    for k in ("live_saved_views", "non_io_saved_storage_bytes")
                ),
                "storage accounting",
            )
            totals[name] = median(t[-1] for t in samples)
        results[tag] = dict(
            times=totals,
            work=work,
            checks={
                name: {k: v for k, v in obs.items() if k != "ms"}
                for name, obs in row["checks"].items()
            },
        )
    return results


def compare(a, b, runtime):
    first, second = (validate(p, runtime) for p in (a, b))
    check(a != b, "duplicate timing")
    check(
        all(first[k][s] == second[k][s] for k in first for s in ("work", "checks")),
        "timing replay changed",
    )

    def group(rows):
        def ratio(r, mode):
            return r["times"]["adaptive"] / r["times"][mode]

        data = [[r[key] for key in rows] for r in (first, second)]
        group_a = data[0]
        d = {
            k: sum(z["work"][k] for z in group_a)
            for k in ("repairs", "calls", "empty", "summary_input_pages")
        }
        d.update(
            cases=len(rows),
            pages=sum(k[0] for k in rows),
            max_catchup_pages=max(r["work"]["max_catchup_pages"] for r in group_a),
        )
        for name in ("native", "batch"):
            d["over_" + name] = [median(ratio(r, name) for r in sample) for sample in data]
            d["faster_in_both_than_" + name] = sum(
                all(ratio(z, name) < 1 for z in pair) for pair in zip(*data, strict=True)
            )
        d["max_saved_bytes"] = {
            name: max(r["checks"][name]["non_io_saved_storage_bytes"] for r in group_a)
            for name in MODES
        }
        d["max_adaptive_error"] = {
            metric: max(r["checks"]["adaptive"][metric] for r in group_a)
            for metric in ("state_l2", "gradient_max_l2")
        }
        d["extra_storage_range"] = [
            f(
                row["checks"]["adaptive"]["non_io_saved_storage_bytes"]
                - row["checks"]["native"]["non_io_saved_storage_bytes"]
                for row in group_a
            )
            for f in (min, max)
        ]
        return d

    ordinary = [tag for tag in first if tag[-1] in STANDARD]
    return dict(
        standard=group(ordinary),
        **{f"cut_{n}": group([k for k in ordinary if k[1] == n]) for n in (8, 64)},
        **{name: group([k for k in first if k[-1] == name]) for name in CONTRAST},
    )


def review():
    stress = read("stress.json")
    return dict(
        numerics=numerical(stress),
        timing=compare(read("timing-a.json"), read("timing-b.json"), stress["torch"]),
    )


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True, allow_nan=False, indent=2))
