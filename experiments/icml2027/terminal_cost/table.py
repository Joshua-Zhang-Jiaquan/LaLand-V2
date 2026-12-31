"""Check externally pinned terminal receipts against the public training and NLL records.

The pins must come from a separate review of both reconstructions. Public means do
not identify cross-step paired draws or the underlying per-update log hashes.
"""

from collections.abc import Mapping
from hashlib import sha256
from math import isfinite
from pathlib import Path

import terminal_effect as effect
from wide_language.table import eq
from window_gain import ARMS, STRATA, digest, require

from . import run
from .run import b, history, ordinary

NAMES = {f"step-{n}.json": n for n in effect.GRIDS}
LABELS = {"credited_hours": "Optimizer", "trainer_hours": "Trainer"}


def _keys(obj, names):
    require(type(obj) is dict and set(obj) == set(names), "missing or unexpected fields")


def _read(path, pin):
    before = b.signature(path)
    raw = path.read_bytes()
    require(
        b.pin(pin) and sha256(raw).hexdigest() == pin and b.signature(path) == before,
        "changed receipt",
    )
    return run._parse(raw)


def _public(last):
    for path, pin in (
        (run.HERE / "DESIGN.md", run.DESIGN),
        (history.BASE / "efficiency_v4/through-8834.json", history.FIRST),
        (history.BASE / "restart_audit/stopped.json", history.STOPPED),
    ):
        b.verify_payload(path, pin)
    bounds = ordinary.verified_boundaries()
    path = ordinary.HERE / "pins.json"
    b.signature(path)
    pins = run._parse(path.read_bytes())
    rows, entries, hashes = {}, {}, set()
    for step, grid in effect.GRIDS.items():
        stage = b.STOPS[step][1]
        require(
            grid[0] == stage.start - 1
            and grid[1] == stage.start + 119
            and grid[2:-1] == tuple(n for n in ordinary.SAVES if grid[1] < n < step)
            and grid[-1] == step == stage.end,
            "wrong stage grid",
        )
        for n in grid[1:]:
            name = f"all-{n}.json"
            r = _read(ordinary.HERE / "evidence" / name, pins[name])
            run.check(r, n, "all", bounds)
            anchor = ordinary.ANCHORS[n]
            for label, i, suffix in (("anchor", anchor, "_anchor"), ("current", n, "")):
                record = r[label]
                if i in entries:
                    require(entries[i] == digest(record), "changed checkpoint at shared step")
                    continue
                require(label == "current" or (not entries and i == grid[0]), "missing anchor")
                entries[i] = digest(record)
                rows[i] = (r["results"]["effects"], suffix)
                for obs in record["observations"]:
                    require(obs["sha256"] not in hashes, "reused model payload")
                    hashes.add(obs["sha256"])
        if step == last:
            return bounds, pins, rows


def _identity(step, bounds, pins):
    sources = (
        run.__file__,
        run.clocks.__file__,
        effect.__file__,
        effect.comparisons.__code__.co_filename,
        history.__file__,
        ordinary.__file__,
        run.check.__code__.co_filename,
        run.check_same.__code__.co_filename,
        run.matrix.__code__.co_filename,
    )
    return dict(
        version="terminal-cost-v1",
        design=run.DESIGN,
        step=step,
        primary=step == 11778,
        seed=42,
        split="development",
        eligible_for_selection=False,
        trained_width=b.STOPS[step][1].width,
        windows=[4096, 16384],
        parents=256,
        targets=65536,
        draws=10000,
        ordered=ordinary.CASES,
        units="aggregate H100 hours",
        positions=b.positions(step),
        inputs={f"all-{n}.json": pins[f"all-{n}.json"] for n in effect.GRIDS[step][1:]},
        first=history.FIRST,
        interruption=history.STOPPED,
        boundaries={a: {str(n): digest(bounds[a, n]) for n in b.STOPS if n <= step} for a in ARMS},
        code=digest([b.file_hash(Path(p)) for p in sources]),
    )


def _costs(costs, grid, bounds, prefixes):
    _keys(costs, map(str, grid))
    last = {a: dict.fromkeys(effect.CLOCKS, 0) for a in ARMS}
    for n in grid:
        step = costs[str(n)]
        _keys(step, ARMS)
        for a, row in step.items():
            _keys(row, (*effect.CLOCKS, "prefix_sha256"))
            pin = row["prefix_sha256"]
            require(b.pin(pin) and prefixes.setdefault(pin, (n, a)) == (n, a), "reused prefix")
            require(
                all(
                    type(row[k]) in (int, float) and isfinite(row[k]) and row[k] > last[a][k]
                    for k in effect.CLOCKS
                )
                and row["trainer_hours"] >= row["credited_hours"],
                "invalid cumulative clocks",
            )
            if n in b.STOPS:
                ref = bounds[a, n]
                history._match(row["credited_hours"], ref["cumulative_optimizer_gpu_hours"])
                require(
                    row["trainer_hours"] == ref["cumulative_trainer_gpu_hours"], "trainer mismatch"
                )
        last = step


def _span(times, budget):
    if min(times.values()) > budget:
        return None
    i = max(n for n, t in times.items() if t <= budget)
    j = min(n for n, t in times.items() if t >= budget)
    w = 0.0 if i == j else (budget - times[i]) / (times[j] - times[i])
    require(i == j or 0 < w < 1, "unresolved weight")
    return dict(
        earlier=i,
        later=j,
        earlier_positions=b.positions(i),
        later_positions=b.positions(j),
        earlier_cost=times[i],
        later_cost=times[j],
        exact=i == j,
        later_weight=w,
    )


def _cells(cells, arms, endpoints, rows):
    _keys(cells, (*effect.FIELDS, "relative"))
    for name, cell in cells.items():
        extra = {}
        if name == "relative":
            x, lo = cell["mean"], cell["ci95"][0]
            extra = dict(
                positive_estimate=x > 0,
                positive_lower=lo > 0,
                target=effect.TARGET,
                estimate_at_target=x >= effect.TARGET,
                lower_above_target=lo > effect.TARGET,
            )
            require(digest({k: cell[k] for k in extra}) == digest(extra), "wrong target comparison")
        _keys(cell, ("mean", "ci95", "by_domain", *extra))
        by, band = cell["by_domain"], cell["ci95"]
        _keys(by, STRATA)
        require(
            type(band) is list
            and len(band) == 2
            and all(type(t) is float and isfinite(t) for t in [cell["mean"], *band, *by.values()])
            and band[0] <= band[1],
            "invalid paired estimate",
        )
        if name == "relative":
            require(band[1] <= 1 + 2e-12, "impossible relative gain")
        else:
            eq(cell["mean"], sum(by.values()) / 4)
        if name in ("one_long", "two_long"):
            require(band[0] >= 0 and (band[0] > 0 or name == "two_long"), "invalid NLL interval")
    for label, a in zip(("one_long", "two_long"), arms, strict=True):
        i, j, _ = endpoints[a]
        if i == j:
            data, suffix = rows[i]
            for x, y in zip(
                cells[label]["ci95"], data["all"][a + suffix + "_16K"]["ci95"], strict=True
            ):
                eq(x, y)
    for domain in (None, *STRATA):

        def value(x):
            return x["mean"] if domain is None else x["by_domain"][domain]

        def nll(a, zone, width):
            i, j, w = endpoints[a]

            def read(n):
                data, suffix = rows[n]
                return value(data[zone][a + suffix + width])

            return (1 - w) * read(i) + w * read(j)

        v = {k: value(x) for k, x in cells.items()}
        require(v["one_long"] > 0 and v["two_long"] >= 0, "undefined relative gain")
        require(v["relative"] == v["long"] / v["one_long"], "inconsistent loss ratio")
        for zone, prefix in (("all", ""), ("first", "first_")):
            for key, width in (("long", "_16K"), ("short", "_4K")):
                one, two = (nll(a, zone, width) for a in arms)
                eq(v[prefix + key], one - two)
                if zone == "all" and key == "long":
                    eq(v["one_long"], one)
                    eq(v["two_long"], two)
            eq(v[prefix + "context"], v[prefix + "long"] - v[prefix + "short"])


def _pair(item, grid, family, clock, costs, rows, seen):
    arms = family + "1", family + "2"
    start, end = grid[0], grid[-1]
    times = {a: {n: float(costs[str(n)][a][clock]) for n in grid} for a in arms}
    one, two = (times[a][end] for a in arms)
    budget = min(one, two)
    spans = {a: _span(t, budget) for a, t in times.items()}
    modes = {"same": dict.fromkeys(arms, (end, end, 0.0))}
    available = None not in spans.values()
    if available:
        for mode, tag in (("before", "earlier"), ("after", "later")):
            modes[mode] = {a: (s[tag], s[tag], 0.0) for a, s in spans.items()}
        modes["interpolated"] = {
            a: (s["earlier"], s["later"], s["later_weight"]) for a, s in spans.items()
        }
    effects = item["effects"]
    _keys(effects, modes)
    for key, points in modes.items():
        cells = effects[key]
        _cells(cells, arms, points, rows)
        # The same observed comparison must be identical across clocks and roles.
        token = tuple(points.values())
        fingerprint = digest(cells)
        require(seen.setdefault(token, fingerprint) == fingerprint, "changed repeated estimate")
    run.check_same(effects["same"], rows[end][0], f"{family}2_vs_{family}1")
    first = disagree = None
    if available:
        first = any(not s["exact"] and s["earlier"] == start for s in spans.values())

        def sign(mode):
            x = effects[mode]["relative"]["mean"]
            return (x > 0) - (x < 0)

        disagree = sign("before") != sign("after")
    expected = dict(
        step=end,
        positions=b.positions(end),
        budget=budget,
        baseline_cost=one,
        cost=two,
        start=start,
        start_positions=b.positions(start),
        start_costs={a: times[a][start] for a in arms},
        overhead_hours=two - one,
        relative_overhead=two / one - 1,
        brackets=spans,
        bracketed=available,
        reason=None if available else "before_first",
        first_interval=first,
        observed_signs_disagree=disagree,
        caution=not available or first or disagree,
    )
    require(
        digest({k: v for k, v in item.items() if k != "effects"}) == digest(expected),
        "changed budget, bracket or warning",
    )


def report(pins, directory):
    """Return records by integer step. Pass reviewed step-N.json SHA-256 pins and a
    directory containing exactly those JSON files for a nonempty prefix of stages.
    """
    require(isinstance(pins, Mapping), "expected a file pin mapping")
    folder = Path(directory).absolute()
    require(folder.is_dir() and folder.resolve() == folder, "redirected evidence directory")
    names = tuple(NAMES)[: len(pins)]
    require(
        names and set(pins) == set(names) == {p.name for p in folder.glob("*.json")},
        "expected a complete chronological prefix",
    )
    try:
        records = {NAMES[k]: _read(folder / k, pins[k]) for k in names}
        bounds, archive, rows = _public(max(records))
        prefixes, previous = {}, None
        for step, r in records.items():
            meta = {k: v for k, v in r.items() if k not in ("costs", "results")}
            require(digest(meta) == digest(_identity(step, bounds, archive)), "changed identity")
            grid, costs = effect.GRIDS[step], r["costs"]
            _costs(costs, grid, bounds, prefixes)
            if previous is not None:
                require(digest(costs[str(grid[0])]) == previous, "changed shared cost prefix")
            previous = digest(costs[str(step)])
            _keys(r["results"], "FH")
            for family, pair in r["results"].items():
                _keys(pair, effect.CLOCKS)
                seen = {}
                for clock, item in pair.items():
                    _pair(item, grid, family, clock, costs, rows, seen)
        return records
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        raise ValueError("invalid or incomplete terminal evidence") from exc


def _bracket(item, arm):
    span = item["brackets"][arm]
    if span is None:
        return (
            f'{item["start"]:,} · {item["start_positions"]:,} · '
            f'{item["start_costs"][arm]:.6f} h (start above budget)'
        )

    def mark(k):
        return f'{span[k]:,} · {span[k+"_positions"]:,} · {span[k+"_cost"]:.6f} h'

    if span["exact"]:
        return mark("earlier") + " (exact)"
    return f'{mark("earlier")} → {mark("later")} (w {span["later_weight"]:.6f})'


def _notice(item):
    if not item["bracketed"]:
        return "Unavailable before first observation"
    flags = []
    if item["first_interval"]:
        flags.append("First interval")
    if item["observed_signs_disagree"]:
        flags.append("Observed signs differ")
    return ", ".join(flags) or "—"


def _effect(pair, label, cells):
    def band(key, fmt="+.6f"):
        x = cells[key]
        lo, hi = x["ci95"]
        return f'{x["mean"]:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]'

    def comparison(point, lower):
        return " / ".join("yes" if cells["relative"][k] else "no" for k in (point, lower))

    return (
        f'| {pair} | {label} | {band("relative","+.4%")} | '
        f'{comparison("positive_estimate","positive_lower")} | '
        f'{comparison("estimate_at_target","lower_above_target")} | '
        f'{band("long")} | {band("short")} | {band("context")} |'
    )


def render(pins, directory):
    """Render Markdown from the same pinned endpoint set checked by report."""
    records = report(pins, directory)
    lines = [
        "# Ordinary language at a common training cost",
        "",
        "Only F2 versus F1 at step 11,778 on the retained optimizer clock is primary. "
        "H2 versus H1 is secondary. The trainer clock tests sensitivity to overhead and "
        "may include work lost at interruptions. Both clocks count cumulative H100 hours "
        "across eight cards. Billing and inference costs are outside this analysis.",
        "",
        "The common budget is the lower endpoint cost. Each bracket lists the update, "
        "training positions and hours. The later observation has weight w. Interpolation "
        "is linear in per-document losses. We never extrapolate. First-interval estimates "
        "and conflicting bracket signs warrant extra caution.",
        "",
        "Positive gains favor two reads. The relative gain divides the 16K NLL reduction "
        "by the one-read mean. The zero column checks whether the point and lower bound "
        "each exceed zero. The target column checks whether the point reaches 0.5% and "
        "the lower bound exceeds 0.5%. "
        "Both columns use unrounded values. Other gains are nats per token.",
        "",
    ]
    for n, record in records.items():
        label = "Final stage" if record["primary"] else "Interim"
        lines.extend(
            [
                f'## {label} at step {n:,} after training at width {record["trained_width"]:,}',
                "",
                f'Both endpoints cover {record["positions"]:,} positions. Overhead compares '
                "the two-read endpoint with the one-read endpoint.",
                "",
                "| Pair | Clock | One read (h) | Two reads (h) | Overhead | Budget (h) | "
                "One-read bracket | Two-read bracket | Caution |",
                "|---|---|---:|---:|---:|---:|---|---|---|",
            ]
        )
        effects = []
        for family in "FH":
            one, two = family + "1", family + "2"
            pair = f"{two} vs {one}"
            obj = record["results"][family]
            effects.append(
                _effect(pair, "Same positions", obj["credited_hours"]["effects"]["same"])
            )
            for clock, title in LABELS.items():
                item = obj[clock]
                lines.append(
                    f'| {pair} | {title} | {item["baseline_cost"]:.6f} | {item["cost"]:.6f} | '
                    f'{item["overhead_hours"]:+.6f} h ({item["relative_overhead"]:+.3%}) | '
                    f'{item["budget"]:.6f} | {_bracket(item, one)} | {_bracket(item, two)} | '
                    f"{_notice(item)} |"
                )
                if item["bracketed"]:
                    exact = all(s["exact"] for s in item["brackets"].values())
                    modes = (
                        (("interpolated", "exact"),)
                        if exact
                        else (
                            ("before", "earlier"),
                            ("after", "later"),
                            ("interpolated", "estimated"),
                        )
                    )
                    for key, mode in modes:
                        effects.append(_effect(pair, f"{title} {mode}", item["effects"][key]))
        lines.extend(
            [
                "",
                "| Pair | Comparison | Relative gain | Zero (point / lower) | "
                "Target (point / lower) | 16K | 4K | 16K minus 4K |",
                "|---|---|---|---|---|---|---|---|",
                *effects,
                "",
            ]
        )
    lines.extend(
        [
            "Earlier and later rows are observed comparisons with one reader held at the endpoint. "
            "An exact row covers both when their steps coincide. "
            "The paired 95% intervals use 10,000 draws of 64 parents each from English, "
            "Chinese, mathematics and QA. Each parent contributes 256 scored tokens. "
            "Intervals at training seed 42 cover sampling uncertainty "
            "only. Timing, interpolation, training variability, model selection and dependence "
            "across stages remain unaccounted for. Ordinary 4K and 16K development scores cannot "
            "establish longer retrieval, confirmation or eligibility.",
            "",
        ]
    )
    return "\n".join(lines)
