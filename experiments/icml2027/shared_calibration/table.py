"""Authenticate the aggregate and render the five comparisons using the standard library."""

from argparse import ArgumentParser
import json
from math import log
from pathlib import Path

from backoff_shared import TOL, check_file
from backoff_shared.table import (BYTES, SIGNS, cell, ci, difference, exact, keys,
                                  number, row, unique, values)

from . import AUDITS, PAIRS, PARTS, READERS, decision, header, parent, require


def reconcile(data, old):
    h = header(old)
    keys(data, (*h, "readers", "decision", "radius", "gap"))
    exact({k:data[k] for k in h}, h)
    readers = data["readers"]
    keys(readers, READERS)
    radius = number(data["radius"])
    require(radius >= 0, "negative simultaneous radius")
    for k, x in readers.items():
        keys(x, ("levels", "contributions", "audit", *PAIRS))
        levels, parts, audit = x["levels"], x["contributions"], x["audit"]
        keys(levels, ("calibrated", *PAIRS.values()))
        for name, v in levels.items():
            cell(v, level=True)
            if name in ("base", "adaptive"):
                exact(v, old["readers"][k]["levels"][name])
        for p, name in PAIRS.items():
            cell(x[p], primary=p=="gain")
            difference(x[p], levels[name], levels["calibrated"])
        gain = x["gain"]
        exact(gain["band95"], [gain["mean"]-radius, gain["mean"]+radius])
        keys(parts, PARTS)
        for part in parts.values():
            cell(part)
        for p, name in (("gain","adaptive"), ("native_gain","native")):
            for g,a,b in zip(values(x[p]), values(parts[name+"_supported"]),
                             values(parts[name+"_unsupported"]), strict=True):
                require(abs(g-a-b) <= TOL, "inconsistent vote decomposition")
        require(max(values(parts["native_unsupported"])) <= TOL, "native gain without a vote")
        keys(audit, AUDITS)
        for name, bound in zip(AUDITS, (0., log(4), log(4), log(16), log(16)), strict=True):
            require(0 <= number(audit[name]) <= bound+TOL, "failed likelihood audit")
        excess = audit["pair_excess"]
        require(max(audit[p] for p in ("exact_excess","short_excess","native_excess"))
                <= excess+TOL, "inconsistent regret")
        # Native and constant each select an available fraction for each gate.
        for p in ("native_gain","constant_gain"):
            for n,g in zip(BYTES, values(x[p])[1:], strict=True):
                require(g >= -4*excess/(n*log(2))-TOL, "domain regret exceeded")
    exact(data["decision"], decision(readers))
    cell(data["gap"])
    difference(data["gap"], *(readers[k]["levels"]["calibrated"] for k in ("F2","Qwen")))
    return data


def verify(path, pin):
    return reconcile(json.loads(check_file(Path(path),pin), object_pairs_hook=unique), parent())


def render(data):
    d = data["decision"]
    result = "met" if d["all_positive"] else "unmet"
    def metric(v):
        return f"{v['mean']:+.6f} {ci(v['ci95'])}"
    def label(k):
        return data["reference"] if k == "Qwen" else k
    lines = [
        "# Cache calibration on the shared development texts", "",
        "[Design](DESIGN.md) · [Replay](README.md) · [Earlier comparison](../backoff_shared/TABLES.md)", "",
        f"The criterion for lower loss on all five readers was **{result}**. "
        "The 16 texts are familiar development sources. The four students trained for 10B "
        "positions at seed 42. Each reader uses its own native predictions on the same "
        "3,840-token prefix and 256 accepted targets per text.", "",
        "All rates are bits per UTF-8 target byte, averaged equally over four domain ratios. "
        "Lower loss is better. Positive gain favors calibration over original adaptive backoff.", "",
        row("Reader","Adaptive","Calibrated","Gain","Paired 95%","Simultaneous 95%","Texts + / − / =","Calibrated loss"),
        "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k in READERS:
        x = data["readers"][k]
        g, l = x["gain"], x["levels"]
        verdict = "lower" if k in d["positive"] else "higher" if k in d["negative"] else "unresolved"
        lines.append(row(label(k), f"{l['adaptive']['mean']:.6f}", f"{l['calibrated']['mean']:.6f}",
                         f"{g['mean']:+.6f}", ci(g["ci95"]), ci(g["band95"]),
                         "/".join(str(g[s]) for s in SIGNS), verdict))
    lines += ["", "Each of 10,000 paired draws resamples four texts per domain and recomputes "
              "the byte totals. The common 95% radius uses the largest absolute centered error "
              f"across the five gains and equals {data['radius']:.6g}.", "",
              "## Descriptive comparisons", "",
              "Vote and other split the adaptive gain using the observed answer. "
              f"A direct vote covered {data['supported']:,} of 4,096 targets. Both contributions "
              "use the full byte denominator. Gains without a vote mean a smaller penalty. "
              "Constant uses the same successor distribution with fixed copy fractions. "
              "Intervals below are pointwise.", "",
              row("Reader","Vote","Other","Native","Constant","Native − calibrated","Constant − calibrated"),
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k in READERS:
        x = data["readers"][k]
        lines.append(row(label(k), *(f"{x['contributions'][part]['mean']:+.6f}" for part in PARTS[2:]),
                         *(f"{x['levels'][name]['mean']:.6f}" for name in ("base","constant")),
                         metric(x["native_gain"]), metric(x["constant_gain"])))
    lines += ["", f"Calibrated F2 minus calibrated Qwen3.5-4B is {metric(data['gap'])}. "
              "Positive favors Qwen. The study cannot isolate how training shaped the scores, "
              "identify which component of the original policy mattered, or measure distant "
              "context, generation quality or speed.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path",type=Path)
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(render(verify(args.path,args.sha256)), end="")
