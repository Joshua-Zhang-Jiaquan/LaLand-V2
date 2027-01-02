"""Replay the sealed combined pair and validate clock controls before accepting a rate."""

from hashlib import sha256

from combined_device import bundle as combined
from generated_device import bundle as original
from graph_device.bundle import previous
from stable_device import checks
from sustained_protocol import bundle as timed

from . import entry
from .entry import RID, TIMED, bind, canonical, require


def passing(summary):
    combined.passing(summary)
    require(summary["comparisons"].keys() == {
        "nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2",
    }, "wrong numerical pairs")


def ready(summary, report, reference):
    """All six candidate and reference updates must match the prior candidate."""
    passing(summary)
    combined.ready(summary, report, reference)
    require(canonical(report["allocation"]) == canonical(reference["allocation"])
            and canonical(report["stability"]["settings"])
            == canonical(reference["stability"]["settings"]), "different allocation or precision")


def matched(summary, report, reference):
    """Compare two independently authenticated timing trajectories without comparing clocks."""
    require(summary["usable_for_feasibility"] is True and summary["cap_passed"] is True
            and summary["matches_arithmetic"] is True and summary["synthetic"] is True
            and summary["approved"] is False and summary["credit_hours"] == 0,
            "ineligible timing evidence")
    for key in ("initial", "settings", "torch", "stability", "allocation"):
        require(canonical(report[key]) == canonical(reference[key]), "changed timing " + key)
    a, b = report["updates"], reference["updates"]
    require(type(a) is type(b) is list and len(a) == len(b) == 120, "incomplete history")
    for i, (row, old) in enumerate(zip(a, b, strict=True), 1):
        require(row["count"] == i and row["step"] == 10882 + i
                and all(canonical(row[k]) == canonical(old[k])
                        for k in ("count", "step", "data", "metrics", "state"))
                and (type(row["state"]) is dict if i in (1, 2, 120) else row["state"] is None),
                "different timing inputs, metrics or state")


def _report(folder, name, expected):
    value, digest = original._blob(previous(folder, name) / "report.json")
    require(digest == expected, "changed prerequisite report")
    return value


def _elapsed(folder, ticket, milliseconds):
    """Both original JSON clocks are already authenticated by receipt replay."""
    entered, _ = original._blob(folder / "entered.json")
    finished, _ = original._blob(folder / "exit.json")
    start, end = entered["started_ns"], finished["ended_ns"]
    require(entered["manifest"] == finished["manifest"] == ticket
            and type(start) is type(end) is int and 0 < start < end
            and start == finished["entered_ns"] and finished["status"] == 0
            and end - start <= milliseconds * 1000000, "launcher outside billed time")


def basis(folder, review, meta, *, rate=False):
    """Return the authenticated prior combined timing or same-release clock witness."""
    entry.check_review(review, rate)
    trial = sha256(canonical(entry.spec(rate)) + b"\n").hexdigest()
    require(meta["spec"] == review["trial"] == trial, "wrong clock specification")
    prior = review["prior"]
    before, ticket = original._blob(folder / "manifest.json")
    earlier, review_pin = original._blob(folder / "review.json")
    report, report_pin = original._blob(folder / "report.json")
    require(ticket == prior["ticket"] and review_pin == before["review"]
            and report_pin == prior["report"] and meta["release"] == review["release"]
            and earlier["closed"] == review["closed"] and entry.pin(meta["commit"]),
            "different prerequisite, release or readers")
    if not rate:
        require((before["commit"], before["release"]) == entry.PREVIOUS
                and meta["commit"] != before["commit"] and meta["release"] != before["release"],
                "wrong combined release")
        # This also authenticates combined arithmetic on the same release and
        # recursively verifies the graph pair through the earlier unit decision.
        arithmetic = previous(folder, entry.combined.RID)
        summary, receipt = combined.replay_timing(folder, arithmetic, ticket, prior["receipt"])
        _elapsed(folder, ticket, entry.COMBINED_RATE_MS)
        _elapsed(arithmetic, earlier["prior"]["ticket"], entry.COMBINED_MS)
        witness = _report(folder, entry.combined.RID, entry.PRIOR_STRICT)
        graph = _report(folder, entry.graph.RID, entry.combined.PRIOR_STRICT)
        graph_rate = _report(folder, entry.graph.TIMED, entry.combined.component.PRIOR["report"])
        ready(witness, witness, graph)
        matched(summary, report, graph_rate)
    else:
        require(before["commit"] == meta["commit"] and before["release"] == meta["release"],
                "clock arithmetic and timing releases differ")
        summary, receipt = replay(folder, ticket, prior["receipt"])
        ready(summary, report, _report(folder, entry.combined.RID, entry.PRIOR_STRICT))
    require(receipt == prior["receipt"], "wrong prerequisite receipt")
    return report


def replay(folder, ticket, expected=None):
    """Retain valid failure reports. Only basis(..., rate=True) admits the timer."""
    check = bind(original.replay, RID=RID, spec=entry.spec, check_review=entry.check_review,
                 validate=checks.validate)
    summary, receipt = check(folder, ticket, expected)
    meta, manifest = original._blob(folder / "manifest.json")
    review, pin = original._blob(folder / "review.json")
    require(manifest == ticket and pin == meta["review"], "manifest or review changed")
    basis(previous(folder, entry.combined.TIMED), review, meta)
    return summary, receipt


def replay_timing(folder, arithmetic, ticket, expected=None):
    """Replay all events and compare the complete rate report against combined timing."""
    require(arithmetic == previous(folder, RID), "wrong numerical attempt folder")

    def validate(report, proof):
        summary = checks.validate_timing(report, proof)
        matched(summary, report, _report(folder, entry.combined.TIMED, entry.PRIOR_TIMING))
        return summary

    check = bind(timed.replay, RID=TIMED, spec=lambda: entry.spec(True),
                 check_review=lambda x: entry.check_review(x, True),
                 validate=validate, basis=lambda f, r, m: basis(f, r, m, rate=True))
    return check(folder, arithmetic, ticket, expected)
