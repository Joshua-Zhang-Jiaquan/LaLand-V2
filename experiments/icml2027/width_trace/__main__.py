"""Render only authenticated public records for width_trace/TABLES.md."""

from . import NAMES, report

MODES = {"omit_last_per_group": "Skip last", "full_outer": "Full", "bypass_outer": "Bypass"}


def table(items, work):
    out = ["# Matrix work and restart checks at longer widths", ""]
    if not items:
        return "\n".join(out + ["No allocation summaries have been published.", ""])
    out.extend(
        [
            f"The [review inventory](pins.json) contains {len(items)} of {len(NAMES)} possible "
            "reader and stop combinations. Missing records carry no decision. "
            "A completed profile alone gives no development approval.",
            "",
            "## Logical matrix work",
            "",
            "We compare the traced second update with the same reader’s "
            "[65,536 reference](../width_checks/profile-8954.json) at step 8,836. "
            "The expected multiplier uses the recorded linked target count and omits the final "
            "segment of each group during outer replay. A compatible total does not establish operator order, "
            "hardware efficiency or elapsed time.",
            "",
            "| Reader | Width | Step | Linked targets | Compatible replay | Expected ×/update | Observed ×/update | Observed ×/position |",
            "|---|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for (step, arm), r in sorted(work.items()):
        n = next(
            stop
            for stop, a in sorted(items)
            if a == arm and items[stop, a]["trace"]["sample_step"] == step
        )
        width = items[n, arm]["width"]
        out.append(
            f"| [{arm}](evidence/{arm}-{n}.json) | {width:,} | {step:,} | {r['answers']:,} | "
            f"{MODES[r['scenario']]} | {r['expected']:.5f} | {r['observed']:.5f} | {r['per_position']:.5f} |"
        )
    out.extend(
        [
            "",
            "## Replay diagnostics",
            "",
            "Exact counts cover 11,523 sampled values and six scalar checks per rank and update. Each allocation "
            "restarts on two updates across eight ranks. Each width has one eight-rank trace per reader. "
            "Stage ends reuse that trace. The maximum differences and alarm cover both checks. "
            "A difference above 0.00001 raises an alarm even when the relative bound suffices.",
            "",
            "| Reader | Stop | Restart exact /16 | Trace exact /8 | Max sample Δ | Max scalar Δ | Alarm | Sufficient bounds |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    costs = [
        "",
        "## Allocation clocks",
        "",
        "Times are H100-hours. Trainer time runs from one clean exit to the next and equals "
        "synchronized optimizer time plus other work. The trace is part of other work and appears "
        "only at the profile stop. Stop links open the boundary receipts. The trainer’s gate "
        "status requires separate review. Rates cover synchronized training updates. Scheduler billing and eligibility for a training budget "
        "require independent accounting.",
        "",
        "| Reader | Stop | Status | Updates | Positions/s | Optimizer | Other | Trace within other | Trainer |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (n, arm), d in sorted(items.items()):
        r, t = d["restart"], d["trace"]
        c, a = d["clock"], d["allocation"]
        maximum = max(r["max_abs_sample"], t["max_abs_sample"])
        scalar = max(max(p["max_abs_scalar"].values()) for p in (r, t))
        enough = all(
            p["scalar_bound_sufficient"] and p["sample_absolute_bound_sufficient"] for p in (r, t)
        )
        out.append(
            f"| [{arm}](evidence/{arm}-{n}.json) | {n:,} | {r['exact_rank_updates']} | "
            f"{t['exact_rank_updates']} | {maximum:.3g} | {scalar:.3g} | "
            f"{'Yes' if d['drift_alarm'] else 'No'} | {'Yes' if enough else 'Inconclusive'} |"
        )
        status = (
            "Profile"
            if d["kind"] == "profile"
            else ("Reported pass" if d["status"] == "complete" else "Held")
        )
        costs.append(
            f"| {arm} | [{n:,}](../boundary_snapshot/evidence/{arm}-{n}.json) | "
            f"{status} | {a['updates']} | {a['training_throughput']:,.0f} | "
            f"{c['credited_update_h100h']:.4f} | {c['other_trainer_h100h']:.4f} | "
            f"{c['instrumented_h100h']:.4f} | {c['trainer_h100h']:.4f} |"
        )
    return "\n".join(out + costs + [""])


if __name__ == "__main__":
    print(table(*report()), end="")
