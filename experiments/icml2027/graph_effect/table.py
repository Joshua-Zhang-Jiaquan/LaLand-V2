"""Render the two releases without conflating their different n/c labels."""

from diagnostic_summary import PAIR, REQUIRED
from stable_device.entry import canonical, require
from . import HISTORY, arithmetic, timing, reference
from .project import verify


def _yes(ok):
    return "yes" if ok else "no"


def _rate(rate):
    lo, hi = rate["ci95"]
    return f"{rate['positions_per_second']:,.1f} [{lo:,.1f}, {hi:,.1f}]"


def _clocks(base, trial, matched):
    lines = [
        "## Measured rates", "",
        "The fresh teacher is included. After 20 warmups, each clock covers 100 updates "
        "of 2,097,152 positions. Synchronized time uses the maximum across eight ranks. "
        "Wall time also includes work between updates.", "",
        "| Clock | Control positions/s [95%] | Replay positions/s [95%] | Control s/update | "
        "Replay s/update | Replay minus control s/update | Rate ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in (("synchronized", "Synchronized"), ("wall", "Wall")):
        a, b = base["rates"][k], trial["rates"][k]
        x, y = a["seconds"] / 100, b["seconds"] / 100
        delta = f"{y-x:+.4f} | {x/y:.4f}×" if matched else "— | —"
        lines.append(f"| {name} | {_rate(a)} | {_rate(b)} | {x:.4f} | {y:.4f} | {delta} |")
    lines += ["", "Within-run intervals resample ten consecutive ten-update blocks. "
              "These separate allocations may differ in host load, temperature and clocks. "
              "The ratio is descriptive and has no between-allocation uncertainty estimate.", ""]
    if matched:
        a = base["rates"]["synchronized"]["positions_per_second"]
        b = trial["rates"]["synchronized"]["positions_per_second"]
        lines.append(f"Replay changed synchronized throughput by **{100*(b/a-1):+.2f}%**. "
                     f"The replay point estimate is {b-REQUIRED:+,.1f} positions/s relative to the "
                     f"{REQUIRED:,} zero-overhead four-student reference at 131K. The 169,454 "
                     "uniform-rate reference also depends on the unmeasured 262K width.")
    else:
        lines.append("Cross-run agreement failed. The two absolute rates cannot establish "
                     "a speedup for equivalent work.")
    lines += ["", "| Path | Window | Allocated GiB | Reserved GiB | Board estimate GiB | Board use |",
              "|---|---|---:|---:|---:|---:|"]
    for name, s in (("Control", base), ("Replay", trial)):
        for k, span in (("memory", "All 120"), ("measured_memory", "Measured 100")):
            m = s[k]
            lines.append(f"| {name} | {span} | {m['allocated_peak_bytes']/2**30:.2f} | "
                         f"{m['reserved_peak_bytes']/2**30:.2f} | "
                         f"{m['peak_board_estimate_bytes']/2**30:.2f} | {m['peak_board_fraction']:.2%} |")
    return lines + ["", "Update peaks can miss transient setup allocations. Board use is estimated."]


def _render(base, graph, proof=None):
    """Inputs are mappings of study names to replay envelopes. Baseline pins live in reference()."""
    timed = "timing" in graph
    require(set(base) == set(graph) == ({"arithmetic", "timing"} if timed else {"arithmetic"}),
            "unexpected study roster")
    require(len({e["receipt"] for x in (base, graph) for e in x.values()}) == 2 * len(base),
            "a receipt was reused")
    a, b = (x["arithmetic"]["summary"] for x in (base, graph))
    arithmetic(b)
    t = s = None
    if timed:
        s, t = (x["timing"]["summary"] for x in (base, graph))
        timing(t)
    if proof is not None:
        verify(proof, a, b, s, t)
    lines = [
        "# D2 decoder replay at 131,072 positions on eight H100s", "",
        "[Registration](../graph_device/DESIGN.md) · [Control](../stable_device/TABLES.md)", "",
        "Generated inputs use seed 42, a fresh student and a fresh frozen teacher. Here n is "
        "the earlier state_device candidate and c adds decoder replay. Each r restores the "
        "first update and repeats the second. Arithmetic runs include gradient snapshots.", "",
        "| Check | Within limits | Exact tensors | Exact scalars | Max tensor error | "
        "Tensor error / limit | Scalar error / limit |", "|---|---|---|---|---:|---:|---:|",
    ]
    for k in PAIR:
        p = b["comparisons"][k]
        x, y = p["tensors"], p["scalars"]
        lines.append(f"| {k.replace('_vs_', ' vs ')} | {_yes(p['passed'])} | {_yes(x['exact'])} | "
                     f"{_yes(y['exact'])} | {x['max_abs']:.6g} | {x['max_fraction']:.6g} | "
                     f"{y['max_fraction']:.6g} |")
    lines += ["", "| Update | Objective | Historical metrics exact | Full update exact | "
              "Reserved GiB | Board estimate |", "|---|---:|---|---|---:|---:|"]
    metrics = []
    for k, old in HISTORY.items():
        m = b["updates"][k]["metrics"]
        metrics.append(canonical(m) == canonical(a["updates"][old]["metrics"]))
        full = _yes(proof["updates"][k]) if proof else "unverified"
        peaks = b["updates"][k]["peaks"]
        lines.append(f"| {k} | {m['objective']:.8f} | {_yes(metrics[-1])} | {full} | "
                     f"{peaks['reserved_peak_bytes']/2**30:.2f} | {peaks['peak_board_fraction']:.2%} |")
    lines += ["", "Historical comparisons use c1, c2 and cr of the earlier release. "
              "Full records include all eight local gradients and synchronized inventories "
              "before and after clipping, weights, moments and input commitments.", ""]
    if proof:
        lines += [f"Initialization, steps, recipe and software match — {_yes(proof['starts'])}.", ""]
    else:
        lines += ["Public summaries alone cannot check historical full records or optimizer state.", ""]
    lines += ["Generated measurements earn zero training credit. They establish no language "
              "quality gain, 10B readiness or speed at another width.", ""]
    if not (b["passed"] and b["exact"]):
        status = "inexact within tolerance" if b["passed"] else "outside tolerance"
        return lines + [f"**Arithmetic was {status}.** The exactness requirement failed. "
                        "No replay speedup is admissible."]
    if not all(metrics) or (proof and not (proof["starts"] and all(proof["updates"].values()))):
        return lines + ["**Historical agreement failed.** Keep sustained timing on hold."]
    if not timed:
        return lines + ["All five internal checks were exact. No verified replay timing was supplied."]
    lines += [f"Timing prefix match — {_yes(t['matches_arithmetic'])}. "
              f"Memory limits passed — {_yes(t['cap_passed'])}.", ""]
    trajectory = proof and proof["timing"]
    matched = True
    if trajectory:
        q = trajectory
        states = ", ".join(f"{k} {_yes(q['states'][k])}" for k in ("1", "2", "120"))
        lines += [f"Timing setup match — {_yes(q['setup'])}. Exact input commitments "
                  f"{q['inputs']}/120 and metric records {q['metrics']}/120. "
                  f"State agreement at updates {states}.", ""]
        matched = q["setup"] and q["metrics"] == 120 and all(q["states"].values())
    else:
        lines += ["Cross-run agreement of all 120 metric records and the final optimizer state "
                  "is unverified. Any rate comparison is conditional on trajectory agreement.", ""]
    if not t["usable_for_feasibility"]:
        return lines + ["**Timing unusable.** A prefix or memory check failed."]
    return lines + _clocks(s, t, matched)


def report(graph, proof=None):
    return "\n".join(_render(reference("timing" in graph), graph, proof))
