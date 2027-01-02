"""Render complete generated D2 runs and withhold unmatched differences."""

from diagnostic_summary import PAIR, SECTIONS
from graph_effect import HISTORY
from graph_effect.table import _rate, _yes
from stable_device.entry import pin, require

from . import reference, validate
from .project import matched, verify


def _numerical(s, proof):
    lines = [
        "# Teacher capture and decoder refresh on eight H100s", "",
        "[Registration](../combined_device/DESIGN.md) · [Earlier graph trial](../graph_device/TABLES.md)",
        "",
        "D2 uses generated rows of 131,072 positions, seed 42, a fresh student and a frozen "
        "teacher. Control n uses decoder graph replay. Candidate c adds teacher continuation "
        "capture and a BF16 weight refresh per row. Each r repeats step two after restart.", "",
        "| Comparison | Within limits | Exact scalars | Exact tensors | Max scalar error | "
        "Max tensor error |", "|---|---|---|---|---:|---:|",
    ]
    for k in PAIR:
        p = s["comparisons"][k]
        a, b = p["scalars"], p["tensors"]
        lines.append(f"| {k.replace('_vs_', ' vs ')} | {_yes(p['passed'])} | {_yes(a['exact'])} | "
                     f"{_yes(b['exact'])} | {a['max_abs']:.6g} | {b['max_abs']:.6g} |")
    if proof is not None:
        lines += ["", f"Initialization, recipe, steps and software match — {_yes(proof['starts'])}. "
                  f"Precision policy matches — {_yes(proof['precision'])}. "
                  f"Device configuration matches — {_yes(proof['allocation'])}.",
                  "", "| Update | Earlier graph | Objective | Full record exact | Reserved GiB |",
                  "|---|---|---:|---|---:|"]
        for k, old in HISTORY.items():
            row = s["updates"][k]
            lines.append(f"| {k} | {old} | {row['metrics']['objective']:.8f} | "
                         f"{_yes(proof['updates'][k])} | {row['peaks']['reserved_peak_bytes']/2**30:.2f} |")
        lines += ["", "Full records cover inputs, losses, eight local gradients, synchronized "
                  "gradients before and after clipping, weights, buffers and AdamW state. "
                  "The numerical run checks each teacher target against native extraction."]
    if not s["exact"]:
        why = "within tolerance but inexact" if s["passed"] else "outside tolerance"
        lines += ["", f"**Arithmetic was {why}.** The exactness requirement failed."]
    elif proof is None:
        lines += ["", "Historical agreement is unverified without the full-report projection."]
    elif not matched(proof, s):
        lines += ["", "**Historical agreement failed.**"]
    else:
        lines += ["", "All five internal comparisons and six historical records were exact."]
    return lines


def _timing(a, b, proof, delta):
    lines = ["", "## Sustained measurement", "",
             "After 20 warmups, 100 updates each process 2,097,152 positions. The synchronized "
             "clock takes the slowest rank per update. Wall time includes gaps between updates. "
             "Both include teacher extraction. Duplicate target audits are disabled.", ""]
    if proof is not None:
        t = proof["timing"]
        states = ", ".join(f"{i} {_yes(t['states'][i])}" for i in ("1", "2", "120"))
        lines += [f"Setup matches — {_yes(t['setup'])}. Exact inputs {t['inputs']}/120 and "
                  f"metrics {t['metrics']}/120. Post-clip states agree at updates {states}.", ""]
    lines += [f"Candidate prefix agrees — {_yes(b['matches_arithmetic'])}. "
              f"Memory caps passed — {_yes(b['cap_passed'])}.", ""]
    if delta is None:
        lines += ["**No matched speedup estimate.** Arithmetic, trajectory or memory evidence "
                  "is missing or failed a check.", ""]
    lines += ["| Clock | Path | Positions/s [95%] | s/update | First 40 positions/s | Last 40 positions/s |",
              "|---|---|---:|---:|---:|---:|"]
    for k, label in (("synchronized", "Synchronized"), ("wall", "Wall")):
        for name, s in (("Graph", a), ("Combined", b)):
            r = s["rates"][k]
            lines.append(f"| {label} | {name} | {_rate(r)} | {r['seconds']/100:.4f} | "
                         f"{r['first_40_positions_per_second']:,.1f} | "
                         f"{r['last_40_positions_per_second']:,.1f} |")
    lines += ["", "Intervals resample ten consecutive ten-update blocks within each run. "
              "Separate allocations can differ in clocks, temperature and host load. "
              "The intervals omit between-allocation variation."]
    if delta is not None:
        lines += ["", "| Clock | Change in positions/s | Rate change | Rate ratio | s saved/update |",
                  "|---|---:|---:|---:|---:|"]
        for k in ("synchronized", "wall"):
            r = delta["positions_per_second"][k]
            lines.append(f"| {k.title()} | {r['delta']:+,.1f} | {r['ratio']-1:+.2%} | "
                         f"{r['ratio']:.4f}× | {r['saved_seconds_per_update']:+.4f} |")
        gap = delta["positions_per_second"]["synchronized"]["combined"] - 169454
        lines += ["", f"The synchronized point estimate differs by {gap:+,.1f} positions/s "
                  "from the optimistic 169,454 positions/s common billing reference. "
                  "This comparison leaves the 262K rate and other students unmeasured."]
    lines += ["", "| Path | Window | Peak allocated GiB | Peak reserved GiB | Board estimate GiB | Board use |",
              "|---|---|---:|---:|---:|---:|"]
    for name, s in (("Graph", a), ("Combined", b)):
        for key, label in (("memory", "All 120"), ("measured_memory", "Measured 100")):
            v = s[key]
            lines.append(f"| {name} | {label} | {v['allocated_peak_bytes']/2**30:.2f} | "
                         f"{v['reserved_peak_bytes']/2**30:.2f} | "
                         f"{v['peak_board_estimate_bytes']/2**30:.2f} | {v['peak_board_fraction']:.2%} |")
    lines += ["", "Board use is estimated. Peak resets can omit transient setup allocations."]
    return lines


def _sections(a, b, delta):
    lines = ["", "## Warmup event times", "",
             "Updates 9–16 give 64 rank-updates and eight slowest-rank observations. "
             "Times are means in ms per rank-update. Savings subtract combined time from graph time. "
             "The slowest rank can change between runs.", "",
             "| Section | Graph | Combined | Saved | Slowest graph | Slowest combined | Saved |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, name in SECTIONS.items():
        row = [name]
        for group in ("all", "slowest"):
            for s in (a, b):
                ms = s["warmup_sections"][group]["phases"][key]["mean_ms"]
                row.append(f"{ms:.3f}")
            row.append(f"{delta['warmup_saved_ms'][group][key]:+.3f}")
        lines.append("| " + " | ".join(row) + " |")
    return lines + ["", "These default-stream events can include waits and overlap with work "
                    "on other streams. Warmup savings cannot be added to the sustained rate "
                    "or assigned independently to either change."]


def _render(graph, combined, proof=None):
    timed = "timing" in combined
    require(set(graph) == set(combined) == ({"arithmetic", "timing"} if timed else {"arithmetic"}),
            "wrong observation roster")
    receipts = []
    for trial in (graph, combined):
        for v in trial.values():
            require(set(v) == {"summary", "receipt"} and pin(v["receipt"]), "wrong envelope")
            receipts.append(v["receipt"])
    require(len(set(receipts)) == len(receipts), "repeated receipt")
    a, b = (s["arithmetic"]["summary"] for s in (graph, combined))
    g, c = (s["timing"]["summary"] if timed else None for s in (graph, combined))
    delta = None
    if proof is None:
        validate(a, g)
        validate(b, c)
    else:
        delta = verify(proof, a, b, g, c)
    lines = _numerical(b, proof)
    if timed:
        lines += _timing(g, c, proof, delta)
        if delta is not None:
            lines += _sections(g, c, delta)
    else:
        lines += ["", "No sustained combined timing was supplied."]
    return lines + ["", "Generated trials earn zero training credit and establish neither "
                    "language quality nor readiness for a 10B run."]


def report(combined, proof=None):
    return "\n".join(_render(reference("timing" in combined), combined, proof))
