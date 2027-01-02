"""Markdown report for a generated D2 clock comparison. No automatic admission."""
from diagnostic_summary import PAIR, SECTIONS
from graph_effect import HISTORY, SNAPSHOTS
from graph_effect.table import _rate, _yes
from stable_device.entry import pin, require

from . import reference, validate
from .project import _verify, matched


def _arithmetic(a, proof):
    rows = [
        "# D2 clock and seed reuse on eight H100s", "",
        "[Registration](../clock_device/DESIGN.md) · [Combined reference](../combined_device/DESIGN.md)",
        "",
        "Each update uses 16 generated 131,072-position rows, seed 42 and a fresh frozen teacher. "
        "Both arms capture teacher continuation and refresh decoder weights per row. "
        "The control n uses the combined path. Candidate c reuses the clock inputs and seed "
        "within each serial row. Each r restores update one and repeats update two.", "",
        "The schedule gives 384 host-value constructions per rank and update for the control. "
        "The candidate checks four clock-input constructions and two seed constructions. "
        "Both retain the learned projections, Gaussian draws and gradient paths.", "",
        "| Comparison | Passed | Exact scalars | Exact tensors | Max scalar error | Max tensor error |",
        "|---|---|---|---|---:|---:|",
    ]
    for key in PAIR:
        pair = a["comparisons"][key]
        x, y = pair["scalars"], pair["tensors"]
        rows.append(f"| {key.replace('_vs_', ' vs ')} | {_yes(pair['passed'])} | {_yes(x['exact'])} | "
                    f"{_yes(y['exact'])} | {x['max_abs']:.6g} | {y['max_abs']:.6g} |")
    if proof is not None:
        rows += ["", f"Frozen teacher matches — {_yes(proof['teacher'])}. "
                 f"Initialization, recipe, steps and software match — {_yes(proof['starts'])}. "
                 f"Precision matches — {_yes(proof['precision'])}. "
                 f"Allocation matches — {_yes(proof['allocation'])}.", "",
                 "| Update | Prior combined | Objective | Inputs and targets | Full record | Reserved GiB |",
                 "|---|---|---:|---|---|---:|"]
        for key, old in HISTORY.items():
            u = a["updates"][key]
            rows.append(f"| {key} | {old} | {u['metrics']['objective']:.8f} | "
                        f"{_yes(proof['inputs'][key])} | {_yes(proof['updates'][key])} | "
                        f"{u['peaks']['reserved_peak_bytes']/2**30:.2f} |")
        rows += ["", "The numerical worker checks teacher targets against independent extraction. "
                 "Full records include both serial rows, eight local gradient inventories, synchronized "
                 "gradients before and after clipping, weights, buffers and AdamW state."]
    if not a["exact"]:
        reason = "inexact within tolerance" if a["passed"] else "outside tolerance"
        rows += ["", f"**Stop before timing.** Arithmetic was {reason}."]
    elif proof is None or not matched(proof, a):
        rows += ["", "**Stop before timing.** Historical agreement is missing or failed."]
    else:
        rows += ["", "All five internal comparisons and six historical updates match exactly. "
                 "Separate release, receipt and allocation checks still govern timing."]
    return rows


def _timing(a, b, proof, delta):
    rows = ["", "## Sustained updates", "",
            "After 20 warmups each clock covers 100 updates of 2,097,152 positions. "
            "The synchronized clock uses the slowest rank per update. Wall time includes gaps. "
            "Both include teacher extraction with duplicate auditing disabled.", ""]
    if proof is not None:
        t = proof["timing"]
        states = ", ".join(f"{k} {_yes(t['states'][k])}" for k in SNAPSHOTS)
        rows += [f"Setup matches — {_yes(t['setup'])}. Exact inputs {t['inputs']}/120 and "
                 f"metrics {t['metrics']}/120. State matches at updates {states}.", ""]
    rows += [f"Candidate prefix agrees — {_yes(b['matches_arithmetic'])}. "
             f"Memory within limits — {_yes(b['cap_passed'])}.", ""]
    if delta is None:
        rows += ["**No matched speed or cost estimate.** The evidence is incomplete or a control failed.", ""]
    rows += ["| Clock | Path | Positions/s [95%] | s/update | First 40 positions/s | Last 40 positions/s |",
             "|---|---|---:|---:|---:|---:|"]
    paths = (("Combined", a), ("Clock reuse", b))
    for name in ("synchronized", "wall"):
        for label, s in paths:
            r = s["rates"][name]
            rows.append(f"| {name.title()} | {label} | {_rate(r)} | {r['seconds']/100:.4f} | "
                        f"{r['first_40_positions_per_second']:,.1f} | {r['last_40_positions_per_second']:,.1f} |")
    rows += ["", "Intervals resample ten consecutive ten-update blocks within each trial. "
             "They omit variation between allocations, including host load and device clocks.", "",
             "| Path | Window | Allocated GiB | Reserved GiB | Board estimate GiB | Board use |",
             "|---|---|---:|---:|---:|---:|"]
    for label, s in paths:
        for kind, window in (("memory", "All 120"), ("measured_memory", "Measured 100")):
            m = s[kind]
            rows.append(f"| {label} | {window} | {m['allocated_peak_bytes']/2**30:.2f} | "
                        f"{m['reserved_peak_bytes']/2**30:.2f} | {m['peak_board_estimate_bytes']/2**30:.2f} "
                        f"| {m['peak_board_fraction']:.2%} |")
    rows += ["", "Peak resets can omit temporary setup allocations."]
    if delta is None:
        return rows
    rows += ["", "## Matched changes", "",
             "| Clock | Change in positions/s | Rate change | Rate ratio | s saved/update | H100-s saved/update |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, r in delta["positions_per_second"].items():
        rows.append(f"| {name.title()} | {r['delta']:+,.1f} | {r['ratio']-1:+.2%} | "
                    f"{r['ratio']:.4f}× | {r['saved_seconds_per_update']:+.4f} | "
                    f"{r['saved_h100_seconds_per_update']:+.4f} |")
    rows += ["", "Rate change uses candidate minus combined. Saved time uses combined minus candidate. "
             "H100-seconds multiply the measured difference by eight. Billing requires scheduler receipts.",
             "", "## Warmup sections", "",
             "Updates 9–16 cover 64 rank-updates and eight slowest-rank observations. "
             "Means and differences use milliseconds per rank-update.", "",
             "| Section | Combined | Clock reuse | Saved | Slowest combined | Slowest reuse | Saved |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, title in SECTIONS.items():
        values = [title]
        for group in ("all", "slowest"):
            for s in (a, b):
                values.append(f"{s['warmup_sections'][group]['phases'][key]['mean_ms']:.3f}")
            values.append(f"{delta['warmup_saved_ms'][group][key]:+.3f}")
        rows.append("| " + " | ".join(values) + " |")
    return rows + ["", "Default-stream intervals can include waits and overlap work on other streams. "
                   "The slowest rank can change. These intervals cannot identify individual copy stalls."]


def report(clock, proof=None):
    timed = "timing" in clock
    prior = reference(timed)
    require(clock.keys() == prior.keys(), "different observation sets")
    receipts = []
    for group in (clock, prior):
        for row in group.values():
            require(row.keys() == {"receipt", "summary"} and pin(row["receipt"]), "wrong envelope")
            receipts.append(row["receipt"])
    require(len(set(receipts)) == len(receipts), "duplicate receipt")
    a, b = (d["arithmetic"]["summary"] for d in (prior, clock))
    x, y = (d["timing"]["summary"] if timed else None for d in (prior, clock))
    delta = None
    if proof is None:
        validate(b, y)
    else:
        delta = _verify(proof, a, b, x, y)
    rows = _arithmetic(b, proof)
    if timed:
        rows += _timing(x, y, proof, delta)
    else:
        rows += ["", "No sustained clock-reuse timing was supplied."]
    rows += ["", "These synthetic diagnostics earn zero training credit. They cannot establish "
             "faster training at 262K, language quality, or eligibility for a production run."]
    return "\n".join(rows)
