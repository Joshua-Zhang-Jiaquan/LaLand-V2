"""Bind public arithmetic to a verified profile and replay its selected polls privately."""

from hashlib import sha256
from pathlib import Path

import width_activity as w
from width_activity import report as published
from width_activity import snapshot, width_checks
from efficiency_v4.cost import CARDS, ROLES, check
from . import _unpack, decompose, moments


def _source(arm, width, expected):
    check(
        type(arm) is str and arm in ROLES and type(width) is int and width in w.WIDER,
        "invalid profile",
    )
    path = w.HERE / "evidence" / f"{arm}-{width}.json"
    stamp = snapshot.signature(path)
    raw = path.read_bytes()
    pin = sha256(raw).hexdigest()
    check(expected is None or expected == pin, "activity digest mismatch")
    row, name = published.report()[width, arm]
    check(
        path.name == name and stamp == snapshot.signature(path)
        and snapshot.file_hash(path) == pin
        and width_checks._same(row, width_checks._parse(raw)["wider"]),
        "changed public activity comparison",
    )
    c = row["coverage"]
    check(
        c["observed"] == c["eligible"] == 99 and c["missing"] == 0
        and row["samples_per_update"][0] > 0,
        "require all eligible updates",
    )
    return row, pin


def _render(row, pin, exact):
    check(set(exact) == {"busy", "power", "all_below_50", "low_polls"}, "changed statistics")
    busy = decompose(exact["busy"], [x["busy_pct"] for x in row["per_card"]], 100)
    power = decompose(exact["power"], [x["mean_watts"] for x in row["per_card"]], 2000)
    equal = row["equal_update"]
    published.same(busy["mean"], equal["periodic_busy_pct"])
    published.same(power["mean"], equal["mean_card_watts"])
    spread = equal["mean_card_range_pp"]
    within = busy["variance"]["persistent_card"] + busy["variance"]["residual"]
    check(
        spread**2 / (2 * CARDS) - 1e-9 <= within <= 25 * spread + 1e-9,
        "impossible within-poll scatter",
    )
    polls = row["accepted"]["snapshots"]
    k = exact["low_polls"]
    p = _unpack(exact["all_below_50"])
    lo, _, hi = row["samples_per_update"]
    # Each poll contributes between 1/(99*hi) and 1/(99*lo) to its event.
    check(
        type(k) is int and 0 <= k <= polls and 0 <= p <= 1
        and 99 * lo * p <= k <= 99 * hi * p
        and 99 * lo * (1 - p) <= polls - k <= 99 * hi * (1 - p)
        and (1 - p) * 50 / CARDS <= _unpack(exact["busy"]["mean"]) <= 100 - 50 * p,
        "impossible joint low-activity share",
    )
    return dict(
        version="card-activity-v1", arm=row["arm"], width=row["width"],
        source_sha256=pin, sensor_digest=row["sensor_digest"],
        cards=CARDS, updates=99, accepted_polls=polls,
        mean_skew_ms=equal["mean_time_skew_ms"], skew_limit_ms=1000 * w.audit.SKEW,
        mean_within_poll_range_pp=spread,
        all_cards_below_50_fraction=float(p),
        busy_pct=busy, power_w=power, exact=exact,
    )


def extract(root, arm, width, *, expected=None):
    """Use the authenticated wider profile only. No model payload enters this path."""
    row, pin = _source(arm, width, expected)
    stage = w.WIDER[width]
    receipt = w.public.report()[arm, row["stop"]]
    check(snapshot.digest(receipt) == row["boundary_digest"], "different boundary")
    rid = snapshot.ident(arm, row["stop"], receipt["checkpoint"])
    out, ledger = (Path(root) / d / rid for d in ("results", "ledger"))
    check(all(p.resolve(strict=True) == p for p in (out, ledger)), "redirected input")
    profile, intervals, spans, clock, durations = w._records(out, arm, stage, receipt)
    samples, cards, monitor, sensor = w._observe(ledger, spans, intervals, receipt)
    check(
        len(samples) == len(spans) == 99 and all(samples)
        and sum(map(len, samples)) == row["accepted"]["snapshots"]
        and sensor == row["sensor_digest"],
        "incomplete or changed accepted samples",
    )
    paired = w.audit.paired(spans, samples)
    replay = dict(
        profile=profile, clock=clock, monitor=monitor,
        accepted=paired["accepted"], samples_per_update=paired["samples_per_update"],
        endpoint_minus_periodic_pp=paired["endpoint_minus_periodic_pp"],
        **w._summarize(spans, samples, cards, durations, width * stage.batch),
    )
    check(all(width_checks._same(v, row[k]) for k, v in replay.items()), "profile replay mismatch")
    groups = [
        [[(b, watts) for b, _, _, watts in cards[s.first]] for s in group]
        for group in samples
    ]
    return _render(row, pin, moments(groups))


def verify(summary, *, expected=None):
    """Validate provenance and aggregate consistency without the monitor stream."""
    row, pin = _source(summary["arm"], summary["width"], expected)
    result = _render(row, pin, summary["exact"])
    check(width_checks._same(summary, result), "changed summary")
    return result
