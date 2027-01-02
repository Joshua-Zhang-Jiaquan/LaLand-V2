"""Render only aggregate scores and counts using the standard library."""
from .check import MODES, PRIMARY, TERMS, verify


def _num(v):
    return f"{v:+.9g}"


def _name(key):
    return key.replace("_minus_", " − ")


def _cell(row):
    values = [str(row["targets"]), f"{row['fraction']:.2%}", str(row["direct"]),
              str(row["target_votes"])]
    for key in PRIMARY:
        values += [_num(row["conditional"][key]) if row["conditional"] else "—",
                   _num(row["contribution"][key])]
    return " | ".join(values)


def report(result):
    """Verified Markdown with a trailing newline. No case-level output."""
    s = verify(result)
    band = s["simultaneous"]
    worst = s["bounds"]["max_prefix_excess"]
    lines = [
        "# Does the distant opening help the frozen F2 reader?", "",
        "[Source and pairing rules](../tail_scope/DESIGN.md) · [Inference](../distant_effect/README.md)", "",
        "Step 11,778, seed 42. Each of 20 same-tag reciprocal pairs contributes two recipients "
        "and 512 targets. All 10,240 targets count equally. At least 266,241 positions separate "
        "the nearest opening token from each target. The 3,840-token neural crop stays fixed.", "",
        "**All three lower bounds are positive.**" if band["passed"] else
        "**The three comparisons do not jointly clear zero.**", "",
        "## Negative log likelihood", "",
        "Lower is better. Values are nats per target. The Chinese column represents one pair.", "",
        "| Channel | All 20 pairs | Math, 19 pairs | Chinese, 1 pair |",
        "|---|---:|---:|---:|",
    ]
    for name in MODES:
        values = [r["means"][name] for r in (s, s["domains"]["math"], s["domains"]["zh"])]
        lines.append(f"| {name} | " + " | ".join(f"{n:.8f}" for n in values) + " |")
    lines += [
        "", "Recent uses the common history. Full and exchanged pool the two sources. "
        "Remote and swapped isolate votes from the intact and donor openings respectively, "
        "with adaptive trust over recent. Fixed uses the intact opening with a fixed prior.", "",
        "## Paired differences", "",
        "A positive difference favors the method on the right. The first three rows use one "
        "simultaneous 95% band. The other rows are descriptive.", "",
        "| NLL difference | Mean | Simultaneous band | Math | Chinese | Positive / tied / negative | Median | Removed | Trimmed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in TERMS:
        r = s["effects"][k]
        ci = "[" + ", ".join(map(_num, r["band95"])) + "]" if r["band95"] else "—"
        math, zh = (s["domains"][d]["differences"][k] for d in ("math", "zh"))
        lines.append(f"| {_name(k)} | {_num(r['mean'])} | {ci} | {_num(math)} | {_num(zh)} | "
                     f"{r['positive']} / {r['tied']} / {r['negative']} | {_num(r['median'])} | "
                     f"{r['excluded']} | {_num(r['trimmed'])} |")
    lines += [
        "", "PCG64 seed 42 generates 10,000 unstratified bootstrap samples of 20 whole pairs. "
        f"The 95th percentile of the largest absolute centered error is {band['radius']:.9g}. "
        "Ties use 1e−12 nats. Each trimmed mean excludes up to three of its most favorable pairs. "
        "Trimming does not change the decision.", "",
        "## Intact opening coverage", "",
        "Each contrast shows its mean on the indicated targets and its contribution to the "
        "all-target mean. Contributions add within a partition. The support rows overlap. "
        "A miss has an active lookup with no target vote. No direct support also includes inactive lookups.",
        "", "| Intact selection | Targets | Share | Direct | Target votes | Recent − remote | Contribution | "
        "Swapped − remote | Contribution | Full − remote | Contribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in range(5):
        lines.append(f"| Length {k} | {_cell(s['coverage']['by_length'][str(k)])} |")
    for key, name in (("active", "Active"), ("direct", "Direct"), ("missed", "Missed"),
                      ("no_direct", "No direct support")):
        lines.append(f"| {name} | {_cell(s['coverage']['support'][key])} |")
    lines += [
        "", f"The largest cumulative excess over recent from each recipient’s reset was "
        f"{worst['remote']:.9g} nats for remote and {worst['swapped']:.9g} for swapped. "
        "Both obey the log(2) cap within 2e−10 nats. This bound applies to prefixes only.", "",
        "These training-source endings can share content with assigned openings. Math accounts "
        "for 19 pairs. The result cannot establish an independent test score, broader language "
        "coverage or a longer learned neural window. It changes no admission decision.",
    ]
    return "\n".join(lines) + "\n"
