"""Validate public activity comparisons and print Markdown for width_activity/TABLES.md."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

from . import (
    BASE,
    CARDS,
    GAP,
    HERE,
    OLD,
    PRIOR,
    STAGES,
    WIDER,
    audit,
    check,
    public,
    snapshot,
    width_checks,
)

ROLES = snapshot.cost.ROLES
ENERGY = "estimated_board_mj_per_position"
GAP_PP = "endpoint_minus_periodic_pp"


def same(x, y):
    check(
        width_checks._number(x) and math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-11),
        "inconsistent activity summary",
    )


def _verify(row, arm, stage, receipt):
    p, clock, c = row["profile"], row["clock"], row["coverage"]
    first, last = stage.start, stage.start + 119
    # The original data.save writes indented, sorted JSON without a trailing newline.
    profile = json.dumps(p, indent=2, sort_keys=True, allow_nan=False).encode()
    check(
        row["arm"] == arm == receipt["arm"]
        and row["width"] == stage.width == p["width"] == receipt["width"]
        and row["start"] == first == receipt["previous"] + 1
        and row["stop"] == last == receipt["step"] == p["last"]
        and row["checkpoint"] == receipt["checkpoint"]
        and row["boundary_digest"] == snapshot.digest(receipt)
        and sha256(profile).hexdigest() == receipt["sidecars"]["profile"]
        and snapshot.pin(row["sensor_digest"])
        and p["stage"] == STAGES.index(stage)
        and p["first"] == first + 20
        and p["warmup"] == 20
        and p["measured"] == p["gpu_busy_samples"] == clock["profile_updates"] == 100
        and clock["excluded_eval"] == 1
        and p["training_throughput"] > 0,
        "unmatched profile",
    )
    same(clock["profile_end_busy_pct"], 100 * p["mean_gpu_busy"])
    n, regular = c["observed"], c["regular"]
    count = row["accepted"]["snapshots"]
    lo, med, hi = row["samples_per_update"]
    check(
        all(type(x) is int for x in (n, regular, count, lo, hi))
        and c["eligible"] == n + c["missing"] == 99
        and 0 < n <= 99
        and 0 <= regular <= n
        and c["gap_limit_s"] == GAP
        and (row["regular_only"] is None) == (regular == 0)
        and (lo == 0) == (n < 99)
        and 0 <= lo <= med <= hi
        and n * max(lo, 1) <= count <= n * hi
        and count <= row["monitor"]["snapshots"]
        and count <= receipt["periodic"]["snapshots"],
        "inconsistent sample counts",
    )
    monitor = row["monitor"]
    skew, crossing = monitor["skewed_snapshots"], monitor["crossing_snapshots"]
    check(
        max(skew, crossing) <= monitor["snapshots"] - count <= skew + crossing,
        "inconsistent sensor exclusions",
    )
    same(c["sampled_updates_fraction"], n / 99)
    z, gap = row["equal_update"], row[GAP_PP]
    same(z[GAP_PP], z["endpoint_busy_pct"] - z["periodic_busy_pct"])
    same(gap["mean"], z[GAP_PP])
    if n == 99:
        same(z["endpoint_busy_pct"], clock["selected_end_busy_pct"])
    draws = gap["valid_draws"]
    check(
        gap["updates"] == n
        and 0 < draws <= audit.DRAWS
        and ("ci95" in gap) == (n >= 5 and draws >= 0.95 * audit.DRAWS),
        "unsupported gap",
    )
    if "ci95" in gap:
        low, high = gap["ci95"]
        check(-100 <= low <= high <= 100, "invalid gap interval")
    cards = row["per_card"]
    check(
        len(cards) == CARDS
        and all(
            0 <= v["busy_pct"] <= 100
            and 0 < v["mean_watts"] < 2000
            and 0 < v["mean_used_gib"] <= v["peak_used_gib"] <= v["capacity_gib"]
            for v in cards
        ),
        "invalid card measurements",
    )
    for key, field in (
        ("periodic_busy_pct", "busy_pct"),
        ("mean_card_watts", "mean_watts"),
        ("mean_card_used_gib", "mean_used_gib"),
    ):
        same(z[key], fmean(v[field] for v in cards))
    check(
        max(v["peak_used_gib"] for v in cards) <= receipt["periodic"]["peak_used_gib"],
        "peak outside boundary monitor",
    )
    same(
        z["mean_card_used_pct"], 100 * fmean(v["mean_used_gib"] / v["capacity_gib"] for v in cards)
    )
    # Power and duration covary across updates. The aggregates bound the energy
    # estimate but cannot recover it from the product of the two marginal means.
    check(
        0 <= z["endpoint_busy_pct"] <= 100
        and 0 <= z["mean_card_range_pp"] <= 100
        and 0 <= z["mean_time_skew_ms"] <= audit.SKEW * 1000
        and 0 < z[ENERGY] < CARDS * 2000 * 1000 * 100 / (n * p["training_throughput"]),
        "invalid monitoring summary",
    )


def report():
    """Allow independent arrivals. Each reported profile must have a verified receipt."""
    records = public.report()
    previous = snapshot.read(HERE.parent / "width_checks/profile-8954.json", PRIOR)["readers"]
    prior = snapshot.read(HERE.parent / "activity_phase/summary.json", OLD)["stages"]["65536"][
        "arms"
    ]
    implementation = snapshot.digest(
        [
            snapshot.file_hash(Path(p))
            for p in (
                Path(__file__).with_name("__init__.py"),
                audit.__file__,
                width_checks.__file__,
            )
        ]
    )
    root = HERE / "evidence"
    names = {f"{a}-{w}.json": (w, a) for w in WIDER for a in ROLES}
    check(
        not root.is_symlink() and all(p.name in names for p in root.glob("*.json")),
        "unrecognized evidence",
    )
    results = {}
    for name, (width, arm) in names.items():
        path = root / name
        check(not path.is_symlink(), "redirected evidence")
        if not path.exists():
            continue
        d = width_checks._parse(path.read_bytes())
        check(
            d["version"] == "post-warmup-activity-v1"
            and d["arm"] == arm
            and d["seed"] == 42
            and d["cards"] == CARDS
            and d["implementation"] == implementation,
            "wrong comparison identity",
        )
        base, current = d["baseline"], d["wider"]
        for stage, row in ((BASE, base), (WIDER[width], current)):
            key = arm, stage.start + 119
            check(key in records, "missing boundary receipt")
            _verify(row, arm, stage, records[key])
        check(
            base["profile"] == previous[arm]["profile"]
            and all(
                base[k] == prior[arm][k]
                for k in ("clock", "monitor", "accepted", "samples_per_update", GAP_PP)
            ),
            "changed 65K reference",
        )
        same(base["equal_update"]["periodic_busy_pct"], prior[arm]["equal_update_periodic_pct"])
        same(base["equal_update"]["endpoint_busy_pct"], prior[arm]["matched_endpoint_pct"])
        check(
            base == results.setdefault((BASE.width, arm), (base, name))[0],
            "inconsistent reader baseline",
        )
        same(
            d["positions_per_second_ratio"],
            current["profile"]["training_throughput"] / base["profile"]["training_throughput"],
        )
        delta = {k: current["equal_update"][k] - v for k, v in base["equal_update"].items()}
        check(width_checks._same(d["wider_minus_baseline"], delta), "changed comparison")
        results[width, arm] = (current, name)
    return results


def table(items):
    out = ["# Training activity after warmup", ""]
    missing = []
    for w in WIDER:
        absent = [a for a in ROLES if (w, a) not in items]
        if absent:
            missing.append(f"{w:,} ({', '.join(absent)})")
    if missing:
        out.extend(
            [
                "Activity records are pending for " + ", ".join(missing) + ". "
                "Missing entries carry no assessment of progress or eligibility.",
                "",
            ]
        )
    if not items:
        return "\n".join(out)
    busy = [
        "## Paired activity on eight H100s",
        "",
        "Each reader’s 65,536 baseline appears once. Reader links open the paired records "
        "and step links open boundary receipts. After 20 warmups we omit the evaluation update "
        "from telemetry. Each observed update has equal weight. A sample contains all eight cards "
        "within 100 ms in the same update.",
        "",
        "Gap is endpoint minus periodic busy. Its 95% interval uses 4,000 circular bootstrap "
        "draws of paired updates in blocks of ten. Gaps and changes are in percentage points. "
        "Each change subtracts that reader’s 65,536 baseline.",
        "",
        "| Reader | Width | Step | Updates | Samples | Endpoint | Periodic | Gap [95%] | Δ periodic | Δ gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    costs = [
        "",
        "## Throughput and sampled board use",
        "",
        "Eight-card training rates use the 100 measured update durations. The rate ratio uses the same reader "
        "at 65,536. Memory use and power are per-card means. Brackets give the largest sampled "
        "memory use on any card. Regular counts "
        "observed updates with no sampling gap over three seconds, including the update edges.",
        "",
        "| Reader | Width | Positions/s | Rate ratio | GiB/card [peak] | W/card | Est. mJ/position | Regular | Mean capacity used |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (width, arm), (row, name) in sorted(items.items()):
        base = items[BASE.width, arm][0]
        step = row["stop"]
        x = row["equal_update"]
        reader = f"[{arm}](evidence/{name})"
        link = f"[{step:,}](../boundary_snapshot/evidence/{arm}-{step}.json)"
        change = x[GAP_PP] - base["equal_update"][GAP_PP]
        gap = f"{x[GAP_PP]:+.2f}"
        if "ci95" in row[GAP_PP]:
            lo, hi = row[GAP_PP]["ci95"]
            gap += f" [{lo:+.2f}, {hi:+.2f}]"
        else:
            gap += " [unavailable]"
        periodic_change = x["periodic_busy_pct"] - base["equal_update"]["periodic_busy_pct"]
        delta = "— | —" if width == BASE.width else f"{periodic_change:+.2f} | {change:+.2f}"
        n = row["coverage"]["observed"]
        busy.append(
            f"| {reader} | {width:,} | {link} | {n}/99 | {row['accepted']['snapshots']:,} | "
            f"{x['endpoint_busy_pct']:.2f}% | {x['periodic_busy_pct']:.2f}% | {gap} | {delta} |"
        )
        rate = row["profile"]["training_throughput"]
        ratio = rate / base["profile"]["training_throughput"]
        peak = max(v["peak_used_gib"] for v in row["per_card"])
        costs.append(
            f"| {arm} | {width:,} | {rate:,.0f} | {ratio:.3f}× | {x['mean_card_used_gib']:.2f} "
            f"[{peak:.2f}] | {x['mean_card_watts']:.1f} | {x[ENERGY]:.2f} | {row['coverage']['regular']}/{n} | {x['mean_card_used_pct']:.2f}% |"
        )
    return "\n".join(
        out
        + busy
        + costs
        + [
            "",
            "For each observed update we multiply the sum of the eight boards’ mean sampled "
            "power by update duration and divide by physical positions. Polling can miss "
            "brief changes. Host and facility energy "
            "are excluded. These single-seed comparisons span different training stages. GPU busy "
            "alone cannot identify useful throughput or establish a speedup from context length. "
            "See the [sampling protocol](README.md).",
            "",
        ]
    )


if __name__ == "__main__":
    print(table(report()), end="")
