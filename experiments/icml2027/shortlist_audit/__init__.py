"""Public arithmetic only. This package cannot issue a shortlist or an approval."""

from pathlib import Path
import math
from statistics import median

from clock_fit import _rule, plan, reports
from crossing_review.observation import require

from . import records

PUBLIC = Path(__file__).resolve().parents[3] / "results/icml2027"


def order(items):
    """Reproduce nomination.register.order from the equal-position development endpoints."""
    paths, picks = {}, {}
    for x in items.values():
        require(
            type(x["rounds"]) is int
            and x["rounds"] in (1, 2, 4)
            and type(x["qualified"]) is bool
            and type(x["net_count"]) is int
            and -40 <= x["net_count"] <= 40
            and all(reports.positive(x[k]) for k in ("nll", "linked_nll", "rate")),
            "Invalid ranking inputs",
        )
    for role in ("loop", "single"):
        candidates = []
        for name, row in items.items():
            if row["qualified"] and (row["rounds"] > 1) == (role == "loop"):
                candidates.append(
                    (row["nll"], -row["net_count"], row["linked_nll"], -row["rate"], name)
                )
        candidates.sort()
        paths[role] = [x[-1] for x in candidates]
        chosen = paths[role][:1]
        if len(candidates) > 1:
            chosen.append(min((net, loss, *tie) for loss, net, *tie in candidates[1:])[-1])
        picks[role] = chosen
    return paths, picks


def _panel(path, pin):
    rows = reports.anchors(path, pin)
    panel, _ = reports.load(path, pin)
    require(
        set(panel)
        == {
            "rows",
            "median_wall_seconds",
            "scope",
            "estimates_unit",
            "matched_cost",
            "selection_ready",
        }
        and all(
            set(r)
            == {
                "checkpoint",
                "costs_sha256",
                "decoder",
                "estimates",
                "exit_hours",
                "name",
                "report",
                "teacher_hours",
                "training_sha256",
            }
            and r["decoder"] in ("ar", "diffusion")
            and type(r["teacher_hours"]) in (float, int)
            for r in rows.values()
        ),
        "Unexpected clock schema",
    )
    for key in ("checkpoint", "report", "training_sha256", "costs_sha256"):
        require(len({r[key] for r in rows.values()}) == len(rows), "Reused clock evidence")
    groups = {}
    for decoder in ("ar", "diffusion"):
        group = [r["estimates"] for r in rows.values() if r["decoder"] == decoder]
        if group:
            groups[decoder] = dict(
                count=len(group),
                **{
                    part: median(r[part] * reports.SECONDS for r in group) for part in reports.PARTS
                },
            )
    require(
        records.encode(groups) == records.encode(panel["median_wall_seconds"]),
        "Inconsistent clock medians",
    )
    return rows


def _timing(items, data, picks, missing, panel_sha, fit, fit_sha):
    selected = sorted(picks["loop"] + picks["single"])
    both = bool(picks["loop"] and picks["single"])
    expected_fit = None
    if both and all(data[k]["components"] is not None for k in selected):
        subset = {k: data[k] for k in selected}
        expected_fit = dict(
            **plan.estimate(subset),
            reports=subset,
            anchors_sha256=panel_sha,
            teacher_clock_sha256=(
                reports.TEACHER if any(x["teacher_hours"] for x in subset.values()) else None
            ),
        )
    require((fit is None) == (fit_sha is None), "Both fit path and independent digest required")
    if fit is not None:
        require(
            reports.digest(fit_sha) and expected_fit is not None,
            "Fit lacks measured component rows",
        )
        saved, _ = reports.load(fit, fit_sha)
        require(
            records.encode(saved) == records.encode(expected_fit),
            "Published fit does not reproduce",
        )
    # A fit of a rehearsal subset can be checked without proposing any T for the full register.
    if set(items) != set(records.NAMES) or missing:
        return dict(status="pending", projection=None)
    if not both:
        return dict(status="missing_qualified_role", projection=None)
    require(expected_fit is not None, "Missing measured predictions")
    if not expected_fit["search"]["overlap"]:
        return dict(status="no_common_window", projection=None)
    rates = {
        name: dict(
            start=items[name]["exit_hours"] + items[name]["prep"],
            preparation=items[name]["prep"],
            **data[name]["components"],
        )
        for name in selected
    }
    proposal = _rule.target(rates)
    require(
        rates == expected_fit["nominal_rates"]
        and all(
            proposal[k] == expected_fit[k] for k in ("target_hours", "upper_hours", "tolerance")
        ),
        "Clock target mismatch",
    )
    for name, x in proposal["projections"].items():
        natural = expected_fit["scenarios"]["nominal"]["arms"][name]
        require(
            x["step"] == natural["grid"]["step"]
            and x["cost"] == natural["grid"]["total_hours"]
            and x["estimated_endpoint"] == natural["endpoint"],
            "Different projected publication",
        )
    return dict(status="projected_window", projection=proposal)


def audit(clocks, sha256, *, fit=None, fit_sha256=None, public=PUBLIC):
    """Recompute the case-free summary with no fallback for missing timing evidence."""
    table = _panel(clocks, sha256)
    historical = records.historical(public)
    items, data = records.components(public / "screens", table)
    checkpoints = [
        x["checkpoint"] for group in (items, historical["reports"]) for x in group.values()
    ]
    require(len(checkpoints) == len(set(checkpoints)), "Reused checkpoint")
    paths, picks = order(items)
    for name, anchor in table.items():
        row = items[name]
        require(row["decoder"] == anchor["decoder"], "Timing decoder mismatch")
        row["clock"] = {k: anchor[k] for k in ("estimates", "training_sha256", "costs_sha256")}
    waiting = [name for name in records.NAMES if name not in items]
    missing = sorted(items.keys() - table.keys())
    timing = _timing(items, data, picks, missing, sha256, fit, fit_sha256)
    return dict(
        protocol="public-shortlist-audit-v1",
        split="development",
        seed=42,
        step=512,
        positions=268435456,
        matched_cost=False,
        selection_ready=False,
        scheduler_authenticated=False,
        status=(
            "incomplete_rehearsal"
            if waiting
            else "pending_clocks" if missing else "complete_inventory"
        ),
        objectives=historical,
        components=items,
        reviewed_components=len(items),
        qualified=sum(x["qualified"] for x in items.values()),
        missing_reports=waiting,
        missing_clocks=missing,
        language_order=paths,
        development_picks=picks,
        component_scheduled_hours=math.fsum(x["scheduled_hours"] for x in items.values()),
        historical_scheduled_hours=math.fsum(
            x["scheduled_hours"] for x in historical["reports"].values()
        ),
        clocks_sha256=sha256,
        clock_fit_sha256=fit_sha256,
        teacher_clock_sha256=reports.TEACHER,
        timing=timing,
    )


def verify(summary, path, expected):
    """Require canonical bytes as well as an independently supplied public file digest."""
    require(reports.digest(expected), "Invalid summary digest")
    _, pin = reports.load(path, expected)
    require(
        records.sha(records.encode(summary) + b"\n") == pin, "Public summary does not reproduce"
    )
