"""Offline accounting for two generated clock diagnostics. No scheduling authority."""

import gc
from hashlib import sha256 as checksum
from pathlib import Path

from clock_device import entry
import combined_account as previous
import diagnostic_account as bills
from diagnostic_account import pin, require
import graph_account
import graph_effect
import reuse_account
import stable_account

ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / "combined_device"
# Combined commit, release, arithmetic report, timing ticket, clock design and CPU witness.
FIXED = "4839d9bf321459e411c3a7e4603a4bba0ed61f9c71f0d1c42d6da35498908bf1"


def _terms():
    """Bind the two prospective specs to the reviewed predecessor and its paid times."""
    entry.configured()
    reviewed = [*entry.PREVIOUS, entry.PRIOR_STRICT, entry.UNIT["ticket"], entry.DESIGN, entry.MIRROR]
    require(checksum(entry.canonical(reviewed)).hexdigest() == FIXED, "different reviewed basis")
    bills.read(ROOT / "clock_device/DESIGN.md", entry.DESIGN)
    bills.read(ROOT / "clock_updates/cpu.json", entry.MIRROR)
    require(bills.STUDIES == (("numerical", 30), ("throughput", 120)), "changed duration")
    pins = {}
    for i, (name, _) in enumerate(bills.STUDIES):
        expected = dict(
            entry.combined.spec(bool(i)),
            id=("clock-d2-131k-s42", "clock-rate-d2-131k-s42")[i],
            protocol=entry.DESIGN, adapter="clock_updates", control="reuse_session",
            component=entry.UNIT["receipt"], prior_ms=[entry.COMBINED_MS, entry.COMBINED_RATE_MS],
            clock_mirror=entry.MIRROR,
            clock_per_rank=dict(forward=128, replay=128, gaussians=128, clock_builds=4, seed_builds=2),
        )
        raw = entry.canonical(entry.spec(bool(i)))
        require(raw == entry.canonical(expected), "changed clock specification")
        pins[name] = checksum(raw + b"\n").hexdigest()
    return pins


def _protocol():
    # A missing release must block this public projection, including cost-only runs.
    try:
        from clock_effect import BASE, project, reference
    except ImportError as error:
        raise ValueError("missing reviewed clock_effect verifier") from error

    return BASE, reference, project


def _add(used, *pins):
    for value in pins:
        require(pin(value) and value not in used, "invalid or repeated evidence identity")
        used.add(value)


def _opening(prior, digest):
    specs = _terms()
    anchors, reference, project = _protocol()
    require(
        set(anchors) == {"arithmetic", "timing", "matches"}
        and all(map(pin, anchors.values())) and len(set(anchors.values())) == 3,
        "unfilled or invalid prior export commitments",
    )
    folder = {k: previous._bounded(COMBINED / (k + ".json")) for k in anchors}
    prior = previous._bounded(prior)
    paid = previous.paid_base(
        prior, sha256=digest, arithmetic=folder["arithmetic"], arithmetic_sha256=anchors["arithmetic"],
        timing=folder["timing"], timing_sha256=anchors["timing"],
    )
    # Release recursive bootstrap histograms between independent clock checks.
    gc.collect()
    refs = reference(True)
    gc.collect()
    proof = graph_effect.read(folder["matches"], anchors["matches"])
    first, second = stable_account._load(prior, digest)["entries"]
    require(
        all(checksum(entry.canonical(refs[k]) + b"\n").hexdigest() == anchors[k]
            for k in ("arithmetic", "timing"))
        and refs["timing"]["receipt"] == entry.UNIT["receipt"]
        and second["closed_sha256"] == entry.UNIT["closure"]
        and proof["reports"]["combined"] == entry.PRIOR_STRICT
        and proof["reports"]["combined_timing"] == entry.PRIOR_TIMING
        and proof["effect"] is not None
        and (first["billed_ms"], second["billed_ms"]) == (entry.COMBINED_MS, entry.COMBINED_RATE_MS)
        and paid["diagnostic_chain_ms"] == 54_448_000 + 8 * (entry.COMBINED_MS + entry.COMBINED_RATE_MS)
        and paid["open_qr7_cards"] == 32 and paid["campaign"]["qr7_hold"] == 5_510_400_000
        and paid["credit_ms"] == 0,
        "combined arithmetic, timing, closure or cost does not match the reviewed prerequisite",
    )
    used = set(paid["used_sha256"])
    _add(used, paid["stage_sha256"], *entry.PREVIOUS, entry.PRIOR_STRICT, entry.PRIOR_TIMING,
         entry.UNIT["ticket"], entry.DESIGN, entry.MIRROR, anchors["matches"], *specs.values())
    paid["used_sha256"] = sorted(used)
    return paid, refs, dict(anchors), specs, project


def opening(path, *, sha256):
    """Verify all nine closed predecessors, their combined history and the QR7 hold."""
    return _opening(path, sha256)[0]


def _settle(path, sha256, prior, prior_sha256, arithmetic=None, arithmetic_sha256=None,
            timing=None, timing_sha256=None, matches=None, matches_sha256=None):
    files = ((arithmetic, arithmetic_sha256), (timing, timing_sha256), (matches, matches_sha256))
    for p, h in files:
        require((p is None) == (h is None), "supply each export and its own SHA-256")
        if p is not None:
            previous._bounded(p)
    require(matches is None or arithmetic is not None, "agreement without arithmetic")
    require(timing is None or matches is not None, "timing without trajectory agreement")
    path = previous._bounded(path)
    old, refs, anchors, specs, project = _opening(prior, prior_sha256)
    used = set(old["used_sha256"])

    def predecessor():
        pools = dict(stage_sha256=old["stage_sha256"], qr7_cards=old["open_qr7_cards"])
        for k, v in (("diagnose", old["phases"]["diagnose"]), ("campaign", old["campaign"])):
            pools[k] = dict(v, paid=v["original_paid"])
        return pools, old["cutoff_ms"], refs["arithmetic"], used

    # Preserve the original chronological, clock, booking, duplicate and comparison checks.
    replay = entry.bind(graph_account.account, _opening=predecessor, UNIT=prior_sha256,
                        COMPONENTS=anchors["matches"])
    report = replay(path, sha256=sha256, arithmetic=arithmetic, arithmetic_sha256=arithmetic_sha256)
    rows = report["entries"]
    invoices = stable_account._load(path, sha256)["entries"]
    _add(used, *(row["closed_sha256"] for row in invoices), sha256,
         *(h for _, h in files if h is not None))
    require(timing is None or len(rows) == 2, "timing without second invoice")
    a = t = delta = None
    matched = None
    if arithmetic is not None:
        a = previous._envelope(arithmetic, arithmetic_sha256, 0, rows[0], used)
    if timing is not None:
        t = previous._envelope(timing, timing_sha256, 1, rows[1], used)
        gc.collect()
    if matches is not None:
        proof = graph_effect.read(matches, matches_sha256)
        delta = project.verify(proof, refs["arithmetic"]["summary"], a,
                               refs["timing"]["summary"] if t else None, t)
        gc.collect()
        require(proof["reports"]["combined"] == entry.PRIOR_STRICT, "wrong combined arithmetic")
        _add(used, proof["reports"]["clock"])
        if t:
            require(proof["reports"]["combined_timing"] == entry.PRIOR_TIMING, "wrong prior timer")
            _add(used, proof["reports"]["clock_timing"])
        matched = project.matched(proof, a)
    arithmetic_ok = (
        rows[0]["success_in_limit"] and report["passed_checks"] == report["exact_checks"] == 5
        and report["prior_observations_match"] is True and matched is True
    )
    require(len(rows) == 1 or arithmetic_ok, "timing bill lacks a matched numerical prerequisite")
    timing_ok = (t is not None and rows[1]["success_in_limit"] and delta is not None
                 and t["usable_for_feasibility"] is True)
    for scope, before in (("campaign", old["campaign"]), ("diagnose", old["phases"]["diagnose"])):
        current = report[scope]
        require(current["paid"] == before["original_paid"] + report["charge_ms"]
                and current["room"] == before["room"] - report["charge_ms"]
                and current["qr7_hold"] == before["qr7_hold"], "inconsistent balance")
    require(report["credit_ms"] == old["credit_ms"] == 0
            and report["charge_ms"] == 8 * sum(x["billed_ms"] for x in invoices)
            and report["campaign"]["qr7_hold"] == old["campaign"]["qr7_hold"],
            "incorrect charge, credit or QR7 hold")
    report.update(
        prior_charge_ms=old["diagnostic_chain_ms"],
        diagnostic_chain_ms=old["diagnostic_chain_ms"] + report["charge_ms"],
        priority=4, credit_hours=0, public_arithmetic_ok=arithmetic_ok, public_timing_ok=timing_ok,
        arithmetic_agreement=matched, timing_agreement=None if t is None else delta is not None,
        timing=None if t is None else {k: t[k] for k in (
            "launcher_seconds", "max_worker_seconds", "cap_passed",
            "matches_arithmetic", "usable_for_feasibility")},
        timing_sha256=timing_sha256, matches_sha256=matches_sha256,
        prior_arithmetic_sha256=anchors["arithmetic"], prior_timing_sha256=anchors["timing"],
        prior_matches_sha256=report.pop("components_sha256"),
        design_sha256=entry.DESIGN, prior_commit=entry.PREVIOUS[0], prior_release=entry.PREVIOUS[1],
        specs=specs, release_verified=False, authorized=False, bookings=None,
    )
    if timing_ok:
        from .forecast import bookings
        report["bookings"] = bookings(refs["timing"]["summary"], t)
    return report, invoices[-1]["end_ms"], used


def account(path, *, sha256, prior, prior_sha256, **exports):
    """Return an anonymous cost projection. Pending work is outside this closed snapshot."""
    return _settle(path, sha256, prior, prior_sha256, **exports)[0]


def paid_base(path, *, sha256, prior, prior_sha256, **exports):
    """Carry completed, matched costs forward once. Does not establish release authority."""
    report, cutoff, used = _settle(path, sha256, prior, prior_sha256, **exports)
    require(report["public_timing_ok"], "complete successful matched pair required")
    return reuse_account._base(report, cutoff, used, report["diagnostic_chain_ms"])
