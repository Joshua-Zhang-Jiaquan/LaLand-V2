"""Verify a separately witnessed case-free result and render deterministic Markdown."""

from argparse import ArgumentParser
from pathlib import Path

from copy_path.table import _signs
from short_report_262 import GROUPS, count, interval, keys, near, number, require, values
from short_report_262.__main__ import fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, pin, read

from . import (
    CELLS,
    CONFOUNDS,
    CONTROLS,
    GATES,
    LEVELS,
    PERTURBATIONS,
    TOL,
    TOTAL,
    WORK,
    decisions,
    header,
    parent,
)


def _level(level, floor=-1e40):
    keys(level, ("mean", "by_domain"))
    keys(level["by_domain"], GROUPS)
    a, b, c = (number(x, floor) for x in values(level))
    require(near(a, (b + c) / 2), "incorrect language weighting")
    return a, b, c


def _match(a, b):
    require(all(near(x, y) for x, y in zip(a, b, strict=True)), "different estimates")


def _minimum_radius(effect):
    """A lower bound from the marginal quantiles. See LIMIT.md for the order statistics."""
    if effect["excluded"] != 3 or effect["scale"] == 0:
        return 0.
    mu = effect["mean"]
    lo, hi = effect["ci95"]
    maximum = (20 * mu - 17 * effect["trimmed"]) / 2
    # Each resample averages two language means. Their sum cannot exceed
    # the sum of the three largest pair effects, all strictly positive.
    require(maximum > -TOL and hi <= maximum + TOL, "invalid paired draw bound")
    at_9749 = (hi - .025 * maximum) / .975
    return max(0., min(mu - lo, at_9749 - mu))


def _check_radius(effect, critical):
    require(critical * effect["scale"] + TOL >= _minimum_radius(effect),
            "interval too narrow for marginal quantiles")


def _effect(effect, critical, left, right):
    keys(
        effect,
        (
            "mean",
            "by_domain",
            "scale",
            "ci95",
            "band95",
            "better",
            "worse",
            "tied",
            "excluded",
            "median",
            "trimmed",
            "support",
        ),
    )
    mu, *_ = _level({k: effect[k] for k in ("mean", "by_domain")})
    _match(values(effect), [x - y for x, y in zip(values(left), values(right), strict=True)])
    scale = number(effect["scale"], 0.0)
    require(scale == 0 or scale > 1e-15, "invalid bootstrap scale")
    require(
        interval(effect["band95"]) == [mu - scale * critical, mu + scale * critical],
        "simultaneous interval disagrees",
    )
    interval(effect["ci95"])
    if not scale:
        _match(effect["ci95"], [mu, mu])
    _signs(effect, left, right)
    _check_radius(effect, critical)


def _support(effect, n_intact, *, rotated):
    cells = effect["support"]
    keys(cells, CELLS)
    for item in cells.values():
        keys(item, ("count", "contribution"))
        sizes = _level(item["contribution"])
        if not count(item["count"], TOTAL):
            require(not any(sizes), "contribution from empty cell")
    common, lost, added, neither = [cells[k]["count"] for k in CELLS]
    require(
        common + lost == n_intact and common + lost + added + neither == TOTAL,
        "incorrect support counts",
    )
    for j, value in enumerate(values(effect)):
        a, b, c, d = [values(cells[k]["contribution"])[j] for k in CELLS]
        require(near(a + b + c + d, value), "support split disagrees")
        if rotated:
            require(b >= -TOL and c <= TOL and d == 0.0, "same-state support signs")
    return common + added


def _activity(view, effect, capacity):
    keys(view, ("counts", "conditional"))
    c = view["counts"]
    keys(c, WORK)
    keys(view["conditional"], ("eligible", "changed"))
    a, v, s, r, d, w, m, e, h, changed_loss = (count(c[k], capacity * TOTAL) for k in WORK)
    require(
        a <= TOTAL
        and a <= s <= v <= capacity * a
        and d <= r <= v
        and m <= w <= s
        and m <= d
        and e <= w <= capacity * e
        and w <= r
        and r - w <= v - s
        and d - m <= r - w
        and h <= m
        and changed_loss <= h <= e <= a,
        "impossible gate counts",
    )
    require(
        c["affected"]
        >= sum(effect["support"][k]["count"] for k in ("intact_only", "control_only")),
        "too many support transitions",
    )
    for name in ("eligible", "changed"):
        n, value = c[name], view["conditional"][name]
        if n:
            require(near(number(value) * n / TOTAL, effect["mean"]), "wrong conditional estimate")
        else:
            require(
                value is None and not any(values(effect)), "nonempty effect without intervention"
            )
    if not changed_loss:
        require(not any(values(effect)) and effect["tied"] == 20, "effects with no changed losses")
    return c


def _recent(effect, old):
    # The family changes, but draws and the marginal Recent comparison stay fixed.
    for k in ("better", "worse", "tied", "excluded"):
        require(effect[k] == old[k], "changed recent pair counts")
    for k in ("mean", "scale", "median", "trimmed"):
        require(near(effect[k], old[k]), "changed recent statistic")
    _match(effect["ci95"], old["ci95"])
    cells = effect["support"]
    for key, names in (
        ("supported", ("shared", "intact_only")),
        ("unsupported", ("control_only", "neither")),
    ):
        a, b = (values(cells[k]["contribution"]) for k in names)
        _match([x + y for x, y in zip(a, b, strict=True)], values(old["contributions"][key]))


def _checks(data, prior, n_intact):
    effects, views = data["contrasts"], data["activity"]
    keys(views, PERTURBATIONS)
    a, b, ab = [
        _activity(views[k], effects[k], size)
        for k, size in zip(PERTURBATIONS, (4, 12, 12), strict=True)
    ]
    # Combined includes the exact gate, so only the short gate must keep every vote.
    c = prior["views"]["intact"]["counts"]
    require(
        a["active"] == c["exact"]
        and b["active"] == c["short"]
        and a["votes"] == c["exact_votes"]
        and a["selected"] == c["ties_kept"]
        and b["votes"] == b["selected"] == c["short_votes"]
        and ab["remote"] == c["opening_votes"]
        and count(data["no_gate"], TOTAL) + ab["active"] == TOTAL,
        "activity disagrees with parent",
    )
    require(all(ab[k] == a[k] + b[k] for k in WORK), "gates overlap")
    for k in CELLS:
        x, y, z = [effects[name]["support"][k] for name in PERTURBATIONS]
        baseline = {"shared": n_intact, "neither": TOTAL - n_intact}.get(k, 0)
        require(z["count"] == x["count"] + y["count"] - baseline, "interaction in support")
        _match(
            values(z["contribution"]),
            [
                p + q
                for p, q in zip(values(x["contribution"]), values(y["contribution"]), strict=True)
            ],
        )
    keys(data["confounds"], CONFOUNDS)
    limit = b["eligible"]
    for k in CONFOUNDS:
        item = data["confounds"][k]
        keys(item, ("count", "contribution"))
        limit = count(item["count"], min(limit, b["changed_selected"]))
        amount = _level(item["contribution"])
        if not limit:
            require(not any(amount), "contribution without a distinct-count change")
        if limit == b["eligible"]:
            _match(amount, values(effects["short"]))
        for x, lower, upper in zip(
            amount, values(data["levels"]["intact"]), values(data["levels"]["short"]), strict=True
        ):
            require(-lower - TOL <= x <= upper + TOL, "invalid sensitivity bound")

    audit = data["audit"]
    keys(audit, ("error", "max_interaction", "interaction"))
    require(
        number(audit["error"], 0.0) <= TOL
        and number(audit["max_interaction"], 0.0) == 0.0
        and not any(_level(audit["interaction"])),
        "failed gate or arithmetic audit",
    )
    for x, y, z in zip(*(values(effects[k]) for k in PERTURBATIONS), strict=True):
        require(near(x + y, z), "nonadditive value effects")


def reconcile(data, prior):
    expected = header(prior)
    keys(
        data,
        (
            *expected,
            "levels",
            "contrasts",
            "critical",
            "decision",
            "activity",
            "confounds",
            "no_gate",
            "audit",
        ),
    )
    exact(data, expected)
    levels, effects = data["levels"], data["contrasts"]
    keys(levels, LEVELS)
    keys(effects, CONTROLS)
    for name in LEVELS:
        checked = _level(levels[name], 0.0)
        if name in ("intact", "recent"):
            _match(checked, values(prior["levels"][name]))
    support = {}
    for name in ("intact", "recent"):
        c = prior["views"][name]["counts"]
        support[name] = c["exact_supported"] + c["short_supported"]
    critical = number(data["critical"], 0.0)
    for k in CONTROLS:
        item = effects[k]
        _effect(item, critical, levels[k], levels["intact"])
        n = _support(item, support["intact"], rotated=k != "recent")
        if k == "recent":
            require(n == support[k], "incorrect recent support")
            _recent(item, prior["contrasts"][k])
    require(any(e["scale"] for e in effects.values()) or critical == 0.0, "empty family")
    require(digest(data["decision"]) == digest(decisions(effects)), "decision drift")
    _checks(data, prior, support["intact"])
    return data


def verify(path, expected):
    require(pin(expected), "independent SHA-256 required")
    data = read(Path(path), expected)
    digest(data)
    return reconcile(data, parent())


def _conditional(value):
    return "—" if value is None else fmt(value)


def report(d, expected):
    """Render checked case-free summaries. Use render for external files."""
    lines = [
        "# What does a remote successor contribute at the current prediction?",
        "",
        "The fixed 4K F2 decoder and learned pointer scored 256 targets on each of 40 packed "
        "development histories at step 11,778. Before voting, the intervention rotates values "
        "from the first 258,048 positions by half that opening. Both ends of every substitution "
        "are at least 265,985 positions from the first target. Lookup and intact prior weights "
        "stay fixed. Only the unaltered observation updates those weights.",
        "",
        "Path | Nats per target | English | Chinese",
        "---|---:|---:|---:",
    ]
    for k in LEVELS:
        lines.append(row(k, *(f"{v:.9f}" for v in values(d["levels"][k]))))
    decision = d["decision"]
    status = "passed" if decision["joint"] else "did not pass"
    lines += [
        "",
        "## Unconditional paired effects",
        "",
        "Positive gain means lower loss for intact. Exact and short rotate the values on one "
        "gate each. Both rotates either gate on the current step. Recent is the parent's "
        "independently updated 266,240-position control. The joint test against both rotation "
        f"and recent retrieval **{status}**.",
        "",
        "Control | Gain | English | Chinese | Joint 95% band | Direction | Supported / unsupported",
        "---|---:|---:|---:|---:|---|---:",
    ]
    for k in CONTROLS:
        entry = d["contrasts"][k]
        a, b, c, u = [entry["support"][cell]["contribution"]["mean"] for cell in CELLS]
        lines.append(
            row(
                k,
                *map(fmt, values(entry)),
                bounds(entry["band95"]),
                decision[k],
                f"{fmt(a+b)} / {fmt(c+u)}",
            )
        )
    lines += [
        "",
        "Control | Pairs + / − / tie | Median | Removed | Remaining mean | Pointwise 95%",
        "---|---:|---:|---:|---:|---:",
    ]
    for k in CONTROLS:
        entry = d["contrasts"][k]
        signs = " / ".join(str(entry[x]) for x in ("better", "worse", "tied"))
        lines.append(
            row(
                k,
                signs,
                fmt(entry["median"]),
                entry["excluded"],
                fmt(entry["trimmed"]),
                bounds(entry["ci95"]),
            )
        )
    lines += [
        "",
        "All 10,240 targets count, including unchanged forecasts. The simultaneous bands "
        "use the largest absolute centered bootstrap error scaled by each fixed bootstrap SD "
        f"across four effects. The common critical value was {d['critical']:.7g}. The 10,000 "
        "draws resample whole reciprocal pairs within language using PCG64 seed 42. Constant "
        "effects remain unresolved. Removing up to three largest positive pairs, medians and "
        "pointwise intervals are descriptive.",
        "",
        "## Activity and support",
        "",
        "Gate | Active | Votes / selected | Remote / changed | Selected remote / changed "
        "| Eligible sites | Changed distributions | Changed losses | Conditional eligible / changed",
        "---|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    for k in PERTURBATIONS:
        item = d["activity"][k]
        c, means = item["counts"], item["conditional"]
        lines.append(
            row(
                k,
                c["active"],
                f"{c['votes']} / {c['selected']}",
                f"{c['remote']} / {c['changed_remote']}",
                f"{c['selected_remote']} / {c['changed_selected']}",
                c["eligible"],
                c["changed"],
                c["affected"],
                " / ".join(_conditional(means[n]) for n in ("eligible", "changed")),
            )
        )
    lines += [
        "",
        f"Neither gate was active at {d['no_gate']} targets. Exact selects all longest ties. "
        "Short keeps all occupied lists with multiplicity. Eligible sites have at least one "
        "selected remote vote. Conditional gains on eligible sites or changed distributions "
        "are descriptive. A dash denotes an empty set.",
        "",
        "Control | Shared | Intact only | Control only | Neither",
        "---|---:|---:|---:|---:",
    ]
    for k in CONTROLS:
        split = d["contrasts"][k]["support"]
        lines.append(
            row(
                k,
                *(f"{split[m]['count']} ({fmt(split[m]['contribution']['mean'])})" for m in CELLS),
            )
        )
    lines += [
        "",
        "Each cell reports target count and signed contribution to the all-target gain. "
        "Support means the accepted ID received a selected sparse vote. Only the recent control "
        "can change loss on a target unsupported in both forecasts.",
        "",
        "Short-list sensitivity | Targets | All-target contribution",
        "---|---:|---:",
    ]
    for k, label in zip(
        CONFOUNDS, ("Distinct count changed", "Interpolation weight changed"), strict=True
    ):
        item = d["confounds"][k]
        lines.append(row(label, item["count"], fmt(item["contribution"]["mean"])))
    lines += [
        "",
        "Only noninitial occupied short lists use a distinct-count-dependent interpolation "
        "weight. These two sensitivity groups overlap. The short intervention can change "
        "these weights as well as the voted words.",
        "",
        f"The maximum absolute gate interaction was {d['audit']['max_interaction']:.6g}. "
        f"The maximum numerical audit discrepancy was {d['audit']['error']:.6g}. "
        "The two gates are mutually exclusive, so exact plus short equals both at every step.",
        "",
        "This exploratory comparison reuses packed sources and one training seed. Disrupting "
        "values can add misleading votes. It cannot establish learned neural recall, semantic "
        "archive quality, independent transfer, long-document reasoning or serving speed.",
        "",
        "[Protocol](DESIGN.md) · [Calibrated parent](../archive_calibration/TABLES.md)",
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
