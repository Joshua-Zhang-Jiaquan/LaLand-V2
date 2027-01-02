"""Validate a pinned public aggregate and display only grouped results."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from calibrated_latency import stats as cuts
from calibrated_latency.table import check_setup as original_setup
from . import PATHS, TIMES, check, header, parent, pin, read, wire
from . import stats


def check_setup(setups):
    original_setup(setups)
    check(wire(setups[0]["layout"]) == wire(parent()["setups"][0]["layout"]),
          "changed prepared F2 layout")


def check_binding(source):
    h, old = header(), parent()
    check(wire(source) == wire(dict(h, runtime=old["runtime"])),
          "changed code, endpoint, panel or runtime")


def validate(z):
    extra = {"summary", "receipt", "setups", "max_error"}
    check(extra <= z.keys() and pin(z["receipt"]), "missing complete receipt")
    check_binding({k: v for k, v in z.items() if k not in extra})
    err = z["max_error"]
    check(type(err) is float and isfinite(err) and 0 <= err <= 1e-10,
          "calibration mismatch")
    check_setup(z["setups"])
    current = stats.validate(z["summary"])["paths"]
    prior = parent()["summary"]["paths"]
    for family in stats.FAMILIES:
        for k in ("index_bytes", "hits", "mean_nll"):
            check(current[family+"q2"][k] == prior[family][k], "intact aggregate changed")
    return z


def _interval(v, key="ci95"):
    a, b = v[key]
    return f"[{a:.6f}, {b:.6f}]"


def render(data):
    z = validate(data)
    summary = z["summary"]
    lines = [
        "# Serial CPU cost of the second internal query", "",
        "[Protocol](DESIGN.md) · [Reproduction](README.md)", "",
        "Frozen F2 at step 11,778, 16 familiar development documents, 33 supplied IDs each. "
        "Untimed controls checked every raw neural emission byte. "
        "The two predictive blocks used two projections in q1 and four in q2 per request. "
        "Prefill and the clean commit used zero. "
        f"The maximum decimal calibration error was {z['max_error']:.3g} nats.", "",
        "## Preparation", "",
        "| Before request group | CPU ms | Wall ms | Source bytes | Added replica bytes |",
        "|---:|---:|---:|---:|---:|"]
    for prep in z["setups"]:
        layout = prep["layout"]
        lines.append(f"| {prep['at']+1} | {prep['cpu']/1e6:.3f} | {prep['wall']/1e6:.3f} | "
                     f"{layout['source_storage_bytes']:,} | {layout['additional_storage_bytes']:,} |")
    lines += [
        "", "## Cumulative time", "",
        "Median milliseconds including reader entry. Closed includes release. "
        "Setup is separate. Wall clocks include machine contention.", "",
        "| Clock | Path | Prefill | First | Eight | 32 | 33 | Closed |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for clock in TIMES:
        for p in PATHS:
            row = summary["paths"][p][clock]
            cells = " | ".join(f"{row[cut]/1e6:.3f}" for cut in cuts.PHASES)
            lines.append(f"| {clock.upper()} | {p} | {cells} |")
    lines += [
        "", "## Paired q2/q1 time ratios", "",
        "Above one favors q1. Wins are strict within-document q1 wins. C16 CPU eight and "
        "closed use 97.5% intervals. Each criterion requires a lower bound above one "
        "and at least 12 wins. Other intervals are pointwise 95% descriptions. "
        "Opening cuts subtract prefill from first and 32 from 33.", "",
        "| Clock | Path | Cut | Median | Interval | Wins | CPU criterion |",
        "|---|---|---|---:|---:|---:|---|"]
    for clock in TIMES:
        for family in stats.FAMILIES:
            rows = dict(summary["ratios"][clock][family+"q2/"+family+"q1"])
            rows.update(summary["paired"][family][clock])
            for cut in (*cuts.PHASES, *stats.OPEN):
                row = rows[cut]
                level = "ci975" if "ci975" in row else "ci95"
                status = "—"
                if level == "ci975":
                    status = "met" if summary["decision"][cut] else "unmet"
                band = _interval(row, level) if level in row else "—"
                wins = f"{row['faster']}/16" if "faster" in row else "—"
                lines.append(f"| {clock.upper()} | {family} | {cut} | {row['median']:.6f} | "
                             f"{band} | {wins} | {status} |")
    lines += ["", "## Supplied-token predictions", "",
              "| Path | Index bytes | Nats per token | Hits | Accuracy |",
              "|---|---:|---:|---:|---:|"]
    for path in PATHS:
        v = summary["paths"][path]
        lines.append(f"| {path} | {v['index_bytes']:,} | {v['mean_nll']:.6f} | "
                     f"{v['hits']}/528 | {v['accuracy']:.2%} |")
    for family in stats.FAMILIES:
        d = summary["paired"][family]["delta_nll"]
        lines += ["", f"{family} mean q1 minus q2 loss was {d['mean']:+.6f} nats per token "
                  f"with a descriptive 95% interval of {_interval(d)}."]
    lines += ["", "Intervals use 10,000 paired resamples stratified by domain on one host. "
              "This short CPU panel does not establish equivalence, free generation quality, "
              "longer-history behavior or GPU cost."]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("result", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    result = read(args.result, args.sha256)
    check(wire(result) == args.result.read_bytes(), "noncanonical public result")
    print(render(result), end="")
