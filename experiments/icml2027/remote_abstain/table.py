"""Check a witnessed aggregate and render its public report without any model dependency."""

from argparse import ArgumentParser
from pathlib import Path

from remote_value.table import _effect, _level, _match, _support
from short_report_262 import count, keys, near, number, require, values
from short_report_262.__main__ import fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, pin, read

from . import (
    ACTIONS,
    CELLS,
    CHECKS,
    CONTROLS,
    GATES,
    LENGTHS,
    LEVELS,
    TOTAL,
    TOL,
    decisions,
    header,
    parent,
)


def _sum(*levels):
    return [sum(x) for x in zip(*(values(k) for k in levels), strict=True)]


def _counts(item, old):
    keys(
        item,
        (
            "active",
            "eligible",
            "votes",
            "per_target",
            "per_eligible",
            "on_target",
            "by_length",
            "cells",
        ),
    )
    a = count(item["active"], TOTAL)
    e = count(item["eligible"], a)
    v = count(item["votes"], 12 * e)
    require(
        (a, e, v) == (old["active"], old["eligible"], old["selected_remote"]), "parent counts drift"
    )
    mass = _level(item["per_target"], 0.0)
    hit = _level(item["on_target"], 0.0)
    require(
        all(x <= m + TOL and m <= 15 / 16 + TOL for x, m in zip(hit, mass, strict=True)),
        "implausible remote mass",
    )
    if e:
        x = number(item["per_eligible"], 0.0)
        require(0 < x <= 15 / 16 + TOL and near(x * e / TOTAL, mass[0]), "wrong conditional mass")
    else:
        require(item["per_eligible"] is None and not any(mass), "charge without eligible votes")
    return e


def _mass(gate, item, old, effect, intact_mean, alt_mean):
    n = _counts(item, old)
    by_length = item["by_length"]
    keys(by_length, LENGTHS)
    for k, x in by_length.items():
        amounts = _level(x, 0.0)
        if (gate == "short" and k == "exact") or (gate == "exact" and k != "exact"):
            require(not any(amounts), "mass on an inactive channel")
    _match(_sum(*by_length.values()), values(item["per_target"]))

    cells = item["cells"]
    keys(cells, CELLS)
    total = 0
    for k, c in cells.items():
        keys(c, ("count", "contribution", "benefit", "cost", "better", "worse"))
        size = count(c["count"], n)
        total += size
        m, en, zh = _level(c["contribution"])
        better = count(c["better"], size)
        worse = count(c["worse"], size)
        require(better + worse <= size, "abstention sign counts")
        benefit = number(c["benefit"], 0.0)
        cost = number(c["cost"])
        require(
            cost <= 0.0
            and near(m, benefit + cost)
            and benefit <= alt_mean + TOL
            and -cost <= intact_mean + TOL,
            "impossible benefit or cost",
        )
        require(
            (not better or benefit > 0.0)
            and (not worse or cost < 0.0)
            and (better or benefit <= 1e-12)
            and (worse or -cost <= 1e-12),
            "signed tradeoff",
        )
        if k in ("local_only", "neither"):
            require(benefit <= TOL and max(en, zh) <= TOL, "gain on a remote miss")
        if not size:
            require(not any((m, en, zh, benefit, cost)), "contribution without an event")
    require(total == n, "wrong hit/miss coverage")
    target_hits = cells["overlap"]["count"] + cells["remote_only"]["count"]
    require(
        (item["on_target"]["mean"] > 0.0) == bool(target_hits)
        and item["on_target"]["mean"] <= target_hits * 15 / 16 / TOTAL + TOL,
        "wrong remote support mass",
    )
    _match(_sum(*(c["contribution"] for c in cells.values())), values(effect))
    support = effect["support"]
    require(
        support["intact_only"]["count"] == cells["remote_only"]["count"]
        and support["control_only"]["count"] == 0,
        "abstention created support",
    )
    for k, subset in (
        ("shared", ("overlap", "local_only")),
        ("neither", ("neither",)),
        ("intact_only", ("remote_only",)),
    ):
        require(
            support[k]["count"] >= sum(cells[j]["count"] for j in subset),
            "support smaller than eligible subset",
        )
        _match(
            values(support[k]["contribution"]), _sum(*(cells[j]["contribution"] for j in subset))
        )


def _additivity(data, n_intact):
    views = data["activity"]
    a, b, ab = [views[k] for k in GATES]
    for k in ("per_target", "on_target"):
        _match(values(ab[k]), _sum(a[k], b[k]))
    for k in LENGTHS:
        _match(values(ab["by_length"][k]), _sum(a["by_length"][k], b["by_length"][k]))
    for name in CELLS:
        x, y, z = [views[k]["cells"][name] for k in GATES]
        for k in ("count", "better", "worse"):
            require(z[k] == x[k] + y[k], "overlapping eligible gates")
        for k in ("benefit", "cost"):
            require(near(z[k], x[k] + y[k]), "inconsistent signed decomposition")
        _match(values(z["contribution"]), _sum(x["contribution"], y["contribution"]))
    for action in ACTIONS:
        x, y, z = [data["contrasts"][k + "_" + action] for k in GATES]
        _match(values(z), _sum(x, y))
        for k in x["support"]:
            first, second, combined = [entry["support"][k] for entry in (x, y, z)]
            baseline = {"shared": n_intact, "neither": TOTAL - n_intact}.get(k, 0)
            require(
                combined["count"] == first["count"] + second["count"] - baseline, "gate overlap"
            )
            _match(
                values(combined["contribution"]),
                _sum(first["contribution"], second["contribution"]),
            )


def _sensitivity(data, previous):
    changed = data["sensitivity"]
    keys(changed, ("count", "original", "rotate", "abstain"))
    parent_weight = previous["confounds"]["weight"]
    n = count(changed["count"], data["activity"]["short"]["eligible"])
    require(n == parent_weight["count"], "changed short reweighting sites")
    for k in ("original", "rotate", "abstain"):
        if not n:
            require(not any(_level(changed[k])), "effect without a reweighting event")
        else:
            _level(changed[k])
    _match(values(changed["original"]), values(parent_weight["contribution"]))
    for action in ACTIONS:
        for x, lower, upper in zip(
            values(changed[action]),
            values(data["levels"]["intact"]),
            values(data["levels"]["short_" + action]),
            strict=True,
        ):
            require(-lower - TOL <= x <= upper + TOL, "impossible reweighting contribution")
    for gate in ("short", "both"):
        aligned = data["contrasts"][gate + "_rotate"]
        original = previous["contrasts"][gate]
        _match(_sum(aligned, changed["original"]), _sum(original, changed["rotate"]))
    exact_now = data["contrasts"]["exact_rotate"]
    original = previous["contrasts"]["exact"]
    for k in ("mean", "scale", "median", "trimmed"):
        require(near(exact_now[k], original[k]), "exact rotation statistic changed")
    for k in ("excluded", "better", "worse", "tied"):
        require(exact_now[k] == original[k], "exact rotation signs changed")
    _match(exact_now["ci95"], original["ci95"])
    _match(values(exact_now), values(original))
    require(digest(exact_now["support"]) == digest(original["support"]), "exact support changed")


def reconcile(data, previous):
    h = header(previous)
    keys(
        data,
        (*h, "levels", "contrasts", "critical", "decision", "activity", "sensitivity", "audit"),
    )
    exact(data, h)
    levels, effects = data["levels"], data["contrasts"]
    keys(levels, LEVELS)
    keys(effects, CONTROLS)
    keys(data["activity"], GATES)
    for level in levels.values():
        _level(level, 0.0)
    _match(values(levels["intact"]), values(previous["levels"]["intact"]))
    prior_support = previous["contrasts"]["exact"]["support"]
    n_intact = prior_support["shared"]["count"] + prior_support["intact_only"]["count"]
    critical = number(data["critical"], 0.0)
    require(any(item["scale"] for item in effects.values()) or not critical, "empty family")
    for gate in GATES:
        for action in ACTIONS:
            name = gate + "_" + action
            effect = effects[name]
            _effect(effect, critical, levels[name], levels["intact"])
            _support(effect, n_intact, rotated=action == "rotate")
            if action == "rotate":
                expected = previous["contrasts"][gate]["support"]
                for k, c in effect["support"].items():
                    require(c["count"] == expected[k]["count"], "rotation support drift")
        name = gate + "_abstain"
        _mass(
            gate,
            data["activity"][gate],
            previous["activity"][gate]["counts"],
            effects[name],
            levels["intact"]["mean"],
            levels[name]["mean"],
        )
    _additivity(data, n_intact)
    _sensitivity(data, previous)
    audit = data["audit"]
    keys(audit, (*CHECKS, "interaction"))
    keys(audit["interaction"], ACTIONS)
    require(
        all(number(audit[k], 0.0) <= TOL for k in CHECKS)
        and all(number(v, 0.0) == 0.0 for v in audit["interaction"].values()),
        "failed numerical audit",
    )
    require(digest(data["decision"]) == digest(decisions(effects)), "incorrect decision")
    return data


def verify(path, expected):
    require(pin(expected), "independent SHA-256 required")
    data = read(Path(path), expected)
    digest(data)
    return reconcile(data, parent())


def report(data, expected):
    decision = data["decision"]
    status = "passed" if decision["short_utility"] else "did not pass"
    lines = [
        "# Immediate value of distant occurrences at fixed vote shares",
        "",
        "The predeclared short-gate utility check **" + status + "**. It requires the intact "
        "score to beat both returning the distant shares to F2 and rotating the words at "
        "those shares, with positive lower bounds in the six-comparison family.",
        "",
        "At each position the 4K decoder, original lookup, calibration weights and local "
        "occurrences stay fixed. The opening comprises 258,048 positions of the packed "
        "524,288-position history. Every changed successor is at least 265,985 positions "
        "earlier than the first scored token. Only intact observations advance the state.",
        "",
        "## All 10,240 targets",
        "",
        "Path | Nats per target | English | Chinese",
        "---|---:|---:|---:",
    ]
    for k in LEVELS:
        lines.append(row(k, *(f"{x:.9f}" for x in values(data["levels"][k]))))
    lines += [
        "",
        "Positive gain favors the intact forecast over the indicated control. Short is "
        "primary. Exact and Both are secondary. All positions count, including inactive gates "
        "and unchanged forecasts.",
        "",
        "Control | Gain | English | Chinese | Joint 95% band | Direction",
        "---|---:|---:|---:|---:|---",
    ]
    for k in CONTROLS:
        x = data["contrasts"][k]
        lines.append(row(k, *map(fmt, values(x)), bounds(x["band95"]), decision[k]))
    lines += [
        "",
        "Control | Positive / negative / tied pairs | Median | Removed | Remaining mean | Pointwise 95%",
        "---|---:|---:|---:|---:|---:",
    ]
    for k in CONTROLS:
        x = data["contrasts"][k]
        lines.append(
            row(
                k,
                " / ".join(str(x[j]) for j in ("better", "worse", "tied")),
                fmt(x["median"]),
                x["excluded"],
                fmt(x["trimmed"]),
                bounds(x["ci95"]),
            )
        )
    lines += [
        "",
        "All six comparisons use the same 10,000 draws over whole reciprocal pairs, "
        "ten per language. Simultaneous bands use a fixed bootstrap SD per effect and the "
        f"common critical value {data['critical']:.7g}. Constants remain unresolved. Removing up "
        "to three positive pairs and using pointwise intervals are descriptive checks.",
        "",
        "## Where probability mass goes",
        "",
        "Gate | Active | Eligible | Remote votes | Mass per target | Per eligible | On accepted word",
        "---|---:|---:|---:|---:|---:|---:",
    ]
    for k in GATES:
        x = data["activity"][k]
        rate = x["per_eligible"]
        lines.append(
            row(
                k,
                x["active"],
                x["eligible"],
                x["votes"],
                f"{x['per_target']['mean']:.9g}",
                "—" if rate is None else f"{rate:.9g}",
                f"{x['on_target']['mean']:.9g}",
            )
        )
    mass = data["activity"]["both"]
    lines += ["", "Mean mass per target | Overall | English | Chinese", "---|---:|---:|---:"]
    for name in LENGTHS:
        lines.append(row(name, *(f"{v:.9g}" for v in values(mass["by_length"][name]))))
    lines += [
        "",
        "An eligible prediction has at least one selected remote vote. Mass includes the "
        "calibrated copy fraction. Lengths one, two and three are short lists. Exact counts "
        "the longest four-ID query matches with extensions through sixteen IDs. Duplicate "
        "occurrences retain separate shares.",
        "",
        "## Tradeoff when returning mass to the native reader",
        "",
        "Gate | Accepted ID support | Sites | Intact better / worse | Benefit | Cost | Net",
        "---|---|---:|---:|---:|---:|---:",
    ]
    for gate in GATES:
        for name in CELLS:
            x = data["activity"][gate]["cells"][name]
            lines.append(
                row(
                    gate,
                    name,
                    x["count"],
                    f"{x['better']} / {x['worse']}",
                    fmt(x["benefit"]),
                    fmt(x["cost"]),
                    fmt(x["contribution"]["mean"]),
                )
            )
    lines += [
        "",
        "These groups partition eligible predictions by support from the original "
        "remote and local votes. Overlap means both support the accepted word. Benefit and "
        "cost sum the positive and negative parts of abstention loss minus intact loss, each "
        "divided by all 10,240 targets. On a remote miss abstention can only help or tie.",
        "",
        "## Sparse support before and after each intervention",
        "",
        "Control | Shared | Intact only | Control only | Neither",
        "---|---:|---:|---:|---:",
    ]
    for name in CONTROLS:
        cells = data["contrasts"][name]["support"]
        lines.append(
            row(
                name,
                *(
                    f"{cells[k]['count']} ({fmt(cells[k]['contribution']['mean'])})"
                    for k in ("shared", "intact_only", "control_only", "neither")
                ),
            )
        )
    x = data["sensitivity"]
    lines += [
        "",
        "Each cell gives the number of targets and their contribution to the "
        "unconditional mean. Neural probability alone does not confer sparse support.",
        "",
        f"The earlier rotation changed short interpolation weights at {x['count']} targets. "
        f"Their contributions were {fmt(x['original']['mean'])} nats under the previous rotation, "
        f"{fmt(x['rotate']['mean'])} at fixed shares and {fmt(x['abstain']['mean'])} under "
        "abstention. This partition is descriptive.",
        "",
        "## Replay checks",
        "",
        "Maximum absolute discrepancy | Value",
        "---|---:",
    ]
    for key in CHECKS:
        lines.append(row(key, f"{data['audit'][key]:.6g}"))
    for action in ACTIONS:
        lines.append(
            row(action + " gate interaction", f"{data['audit']['interaction'][action]:.6g}")
        )
    lines += [
        "",
        "The original diagnostic informed this follow-up. These are immediate controlled "
        "effects in one seed on repeatedly examined packed development histories. The prior recent "
        "comparison remains separate. No conclusion about deployment, learned neural memory, "
        "compact semantic keys, long-document reasoning, generalization or speed follows.",
        "",
        "[Protocol](DESIGN.md) · [Original value intervention](../remote_value/DESIGN.md)",
        "",
        f"Aggregate SHA-256 `{expected}`",
    ]
    return "\n".join(lines)


def render(path, expected):
    return report(verify(path, expected), expected)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(args.path, args.sha256))
