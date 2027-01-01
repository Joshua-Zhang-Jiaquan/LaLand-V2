"""Produce a case-free report from the two separately authenticated summaries."""
from argparse import ArgumentParser
from pathlib import Path

from . import (PAIR, REQUIRED, SECTIONS, UPDATES, WORK, load, require,
               validate_arithmetic, validate_timing)


def _busy(m):
    q = m["mean_busy_fraction"]
    return "unavailable" if q is None else f"{100*q:.1f}%"


def report(arithmetic, timing=None):
    validate_arithmetic(arithmetic)
    lines = [
        "# D2 at 131,072 positions on eight H100s", "",
        "[Six arithmetic updates](../generated_device/README.md) · "
        "[Timing rule](../sustained_protocol/README.md) · "
        "[Budget assumptions](../state_admission/README.md)", "",
        "These diagnostics use generated tokens, seed 42, a fresh two-step DDIM student "
        "and a fresh frozen teacher. No training run resumes their weights. "
        "They earn zero optimizer hours and supply no language quality score.", "",
        "## Arithmetic and restart", "",
        "| Comparison | Pass | Exact | Largest tensor error | Largest tensor error / limit | "
        "Largest scalar error / limit |",
        "|---|---|---|---:|---:|---:|",
    ]
    a = arithmetic
    for key, name in PAIR.items():
        z = a["comparisons"][key]
        lines.append(f"| {name} | {_answer(z['passed'])} | {_answer(z['exact'])} | "
                     f"{z['tensors']['max_abs']:.6g} | {z['tensors']['max_fraction']:.6g} | "
                     f"{z['scalars']['max_fraction']:.6g} |")
    lines += ["", "Tensor limits use 1e−5 plus 0.002 times the absolute reference. "
              "Scalar comparisons use the larger of 1e−5 and 0.002 times the larger magnitude. "
              "The largest error and the largest fraction can concern different elements.", "",
              "| Update | Objective | Peak allocated GiB | Peak reserved GiB | "
              "Estimated peak board use |",
              "|---|---:|---:|---:|---:|"]
    for key in UPDATES:
        row = a["updates"][key]
        p = row["peaks"]
        lines.append(f"| {key} | {row['metrics']['objective']:.7f} | "
                     f"{p['allocated_peak_bytes']/2**30:.2f} | "
                     f"{p['reserved_peak_bytes']/2**30:.2f} | {100*p['peak_board_fraction']:.2f}% |")
    lines += ["", "n uses the native implementation. c reuses projections and drops "
              "redundant recomputation. r repeats update 2 after a save and restore. "
              "These readings include gradient snapshots. Their runtimes cannot measure speedup.", ""]
    if not a["passed"]:
        require(timing is None)
        return "\n".join(lines + ["**Arithmetic failed.** Keep the timing study on hold."])
    if timing is None:
        return "\n".join(lines + ["**Arithmetic passed.** No verified sustained rate is included."])
    t = timing
    validate_timing(t)
    if not t["usable_for_feasibility"]:
        return "\n".join(lines + ["**Timing unusable.** The first-two-update or memory check failed."])
    u = t["rates"]
    lines += [
        "## Sustained candidate rate", "",
        "Both saved reference updates matched exactly in the reported metrics and post-clip state. "
        "The measurement covers updates 21–120. Each update includes 16 rows and "
        "2,097,152 physical positions. The rate includes the teacher. Reported intervals use "
        "ten consecutive blocks of ten updates and enumerate all block-count outcomes. "
        "They characterize one allocation.", "",
        "| Clock | Positions/s [95% interval] | Mean s/update | First 40 | Last 40 | "
        "H100-hours in window |", "|---|---:|---:|---:|---:|---:|",
    ]
    for k, label in (("synchronized", "Synchronized"), ("wall", "Wall")):
        c = u[k]
        l, h = c["ci95"]
        lines.append(f"| {label} | {c['positions_per_second']:,.0f} [{l:,.0f}, {h:,.0f}] | "
                     f"{c['seconds']/100:.3f} | {c['first_40_positions_per_second']:,.0f} | "
                     f"{c['last_40_positions_per_second']:,.0f} | {c['h100_hours']:.4f} |")
    y = u["synchronized"]
    lo, hi = y["ci95"]
    limit = WORK / REQUIRED
    observed = y["seconds"]/100
    decision = ("The full interval is below the requirement. Prioritize reducing update time."
                if hi < REQUIRED else "The full interval is above the requirement. "
                "Check wall throughput and measure the other widths."
                if lo > REQUIRED else "The interval overlaps the requirement. Feasibility is unresolved.")
    lines += [
        "", "First and last columns count physical positions/s over the first and final 40 measured "
        "updates. Wall includes validation of events between optimizer calls. These clocks overlap. "
        "Neither replaces the scheduler bill.", "",
        f"Each synchronized second processed {100*1_572_864/y['seconds']:,.0f} ordinary targets and "
        f"{100*256/y['seconds']:,.2f} answer targets on average. Total launcher time was "
        f"{t['launcher_seconds']:.1f} s.", "",
        f"The pre-measurement estimate requires **{REQUIRED:,} positions/s** at 131K for four "
        f"students sharing the remaining finalist budget. This corresponds to at most "
        f"{limit:.3f} s/update. **{decision}** "
        f"The point estimate would need a reduction of {100*max(0.,1-limit/observed):.2f}% "
        "in update time to reach that rate. Recalculate budget and duration before any admission. "
        "The two-width estimate of 169,454 positions/s also depends on the unmeasured 262K rate.", "",
        "| Span | Peak allocated GiB | Peak reserved GiB | Maximum reserved | Estimated peak board | "
        "Mean end board | Sampled busy |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, name in (("memory", "All 120"), ("measured_memory", "Measured 100")):
        m = t[tag]
        lines.append(f"| {name} | {m['allocated_peak_bytes']/2**30:.2f} | "
                     f"{m['reserved_peak_bytes']/2**30:.2f} | {100*m['max_reserved_fraction']:.2f}% | "
                     f"{100*m['peak_board_fraction']:.2f}% | {100*m['mean_end_board_fraction']:.2f}% | "
                     f"{_busy(m)} |")
    phases = t["warmup_sections"]
    lines += ["", "Busy samples reflect recent device activity at observation time. "
              "External transient memory spikes can escape the peak estimate.", "",
              "## Where warmup time went", "",
              "Updates 9–16 cover one row-assignment rotation. Times sum both rows where "
              "applicable. Shares use complete rank durations. The final two columns estimate "
              "the reduction in summed slowest-rank time if this section alone took half the "
              "time or vanished, recomputing the slowest rank for each update.", "",
              "| Section | Mean rank ms | All ranks | Slowest ranks | Half cost | Zero cost |",
              "|---|---:|---:|---:|---:|---:|"]
    for tag, name in SECTIONS.items():
        observed = phases["all"]["phases"][tag]
        slow = phases["slowest"]["phases"][tag]
        v = phases["sensitivity"]["scenarios"][tag]
        lines.append(f"| {name} | {observed['mean_ms']:.2f} | {100*observed['rank_share']:.2f}% | "
                     f"{100*slow['rank_share']:.2f}% | {100*v['half']['saved_fraction']:.2f}% | "
                     f"{100*v['zero']['saved_fraction']:.2f}% |")
    lines += ["", f"Section events cover {100*phases['all']['coverage']:.2f}% of aggregate "
              "warmup rank time. Holding the remaining durations fixed ignores changes in overlap "
              "and synchronization. The figures cannot be added and do not predict achieved speedup. "
              "There is no sustained native timing control or real-data rate in this comparison."]
    return "\n".join(lines)


def _answer(value):
    return "yes" if value else "no"


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--arithmetic", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--timing", type=Path)
    p.add_argument("--timing-sha256")
    p.add_argument("--identity", type=Path)
    p.add_argument("--identity-sha256")
    args = p.parse_args()
    require(bool(args.timing) == bool(args.timing_sha256))
    require(bool(args.identity) == bool(args.identity_sha256))
    arithmetic = load(args.arithmetic, args.sha256)
    result = report(arithmetic, load(args.timing, args.timing_sha256) if args.timing else None)
    if args.identity:
        from hashlib import sha256
        import json
        from .identity import table

        raw = args.identity.read_bytes()
        require(sha256(raw).hexdigest() == args.identity_sha256)
        result += "\n\n" + table(json.loads(raw), arithmetic)
    print(result)
