"""Offline, case-free telemetry for two matched cycle-four hardware profiles."""

import csv
from hashlib import sha256
from itertools import islice
import math
from pathlib import Path
from statistics import fmean

from activity_phase import audit
import boundary_snapshot as snapshot
from boundary_snapshot import report as public
from efficiency_v4.cost import CARDS, STAGES, check
import width_checks

BASE = STAGES[1]
WIDER = {s.width: s for s in STAGES[2:]}
GAP = 3.0  # One and a half nominal monitor periods, for sensitivity only.
OLD = "1de115c4b9fef62a31708d7be3dbcb6fce54ef499513bbed763a4de3e445bfed"
PRIOR = "22b99f5ac46d72fb6fcb709fda56c47292c663e2a465e7fc64c3da5a88fdd2d2"
HERE = Path(__file__).resolve().parent


def _records(out, arm, stage, receipt):
    first, stop = stage.start, stage.start + 119
    rid = snapshot.ident(arm, stop, receipt["checkpoint"])
    check(
        (receipt["arm"], receipt["step"], receipt["width"], receipt["previous"])
        == (arm, stop, stage.width, first - 1),
        "wrong reader or profile",
    )
    for step, key in ((first - 1, "previous"), (stop, "current")):
        raw = out / f"step-{step:06d}.json"
        meta = snapshot.read(raw, receipt["sidecars"][key])
        snapshot.link(meta, step, arm, rid)
        expected = receipt["checkpoint" if step == stop else "previous_checkpoint"]
        check(meta["sha256"] == expected and not meta.get("blocked"), "checkpoint mismatch")

    h = sha256()
    rows = {}
    for buf, row in islice(snapshot.stream(out / "training.jsonl"), first - 1, stop):
        h.update(buf)
        rows[row["step"]] = row
    check(
        list(rows) == list(range(first, stop + 1)) and h.hexdigest() == receipt["updates_sha256"],
        "training history mismatch",
    )
    check(
        snapshot.stats(list(rows.values()), first - 1, stop) == receipt["interval"]
        and rows[stop]["hours"] == meta["hours"]
        and [i for i, row in rows.items() if "dev" in row] == [stop]
        and rows[stop]["dev_metric"] == "causal"
        and rows[stop]["dev"] == receipt["development_nll"],
        "changed update range",
    )
    check(
        snapshot.file_hash(out / f"profile-{stage.width}.json") == receipt["sidecars"]["profile"],
        "profile digest mismatch",
    )
    profile = width_checks._profile(out, rows, STAGES.index(stage), first, stage.width)
    check(profile["gpu_busy_samples"] == 100, "missing endpoint readings")

    # A restored run can reuse step numbers. Only the credited hour identifies its event.
    events = {}
    for _, e in snapshot.stream(out / "cost.jsonl"):
        i = e["step"]
        if e["event"] == "update" and i in rows and abs(e["hours"] - rows[i]["hours"]) < 1e-5:
            check(i not in events and 0 < e["epoch"] < math.inf, "ambiguous update event")
            events[i] = e
    check(
        list(events) == list(rows) and len({e["attempt"] for e in events.values()}) == 1,
        "missing, reordered or restarted updates",
    )
    intervals = snapshot.aligned(list(rows.values()), enumerate(events.values()))
    check(
        len(intervals) == receipt["sensor_intervals"]
        and snapshot.digest(intervals) == receipt["sensor_windows"],
        "sensor window mismatch",
    )
    spans, clock = audit.windows(stage, rows, events, profile)
    check([(s.start, s.end) for s in spans] == intervals[20:], "mismatched post-warmup windows")
    return profile, intervals, spans, clock, [rows[i]["seconds"] for i in range(first + 20, stop)]


def _groups(path, first, last, cards, seal):
    """Retain memory columns alongside the stream passed to activity_phase.align."""
    previous = -math.inf
    previous_end = None
    delayed = False
    prior_cards = [-math.inf] * CARDS
    with path.open(newline="") as f:
        reader = csv.reader(f, skipinitialspace=True, strict=True)
        while group := list(islice(reader, CARDS)):
            t = audit._time(group[0][0])
            check(t > previous, "duplicate or reversed monitor time")
            previous = t
            # A long eight-card read is unusable as a synchronized observation.
            # Its chronological neighbours must still disambiguate the stream.
            if delayed:
                check(t > previous_end, "overlapping delayed monitor sample")
                delayed = False
            if t > last:
                break
            if t < first - 2 and audit._time(group[-1][0]) < first:
                previous_end = audit._time(group[-1][0])
                continue
            check(
                all(len(r) == 6 for r in group)
                and [int(r[1]) for r in group] == list(range(CARDS)),
                "partial or unordered cards",
            )
            stamps = [audit._time(r[0]) for r in group]
            delayed = stamps[-1] - t > 2
            check(
                stamps == sorted(stamps)
                and t not in cards
                and (not delayed or (previous_end is not None and t > previous_end)),
                "ambiguous snapshot times",
            )
            previous_end = stamps[-1]
            check(
                all(x > y for x, y in zip(stamps, prior_cards, strict=True)),
                "repeated card timestamp",
            )
            prior_cards = stamps
            values = [tuple(map(float, r[2:])) for r in group]
            check(
                all(
                    0 <= b <= 100 and 0 < u <= m < math.inf and 0 < w < 2000
                    for b, u, m, w in values
                ),
                "bad card readings",
            )
            cards[t] = values
            seal.update(snapshot.digest(group).encode())
            yield [(stamp, (b, w)) for stamp, (b, _, _, w) in zip(stamps, values, strict=True)]

        check(not delayed, "unbracketed delayed monitor sample")


def _observe(ledger, spans, intervals, receipt):
    """Pin the whole opening interval before measuring its strict aligned subset."""
    paths = sorted(ledger.glob("???/gpu.csv"))
    check(paths and all(p.resolve(strict=True) == p for p in paths), "untrusted sensor path")
    stamps = [snapshot.signature(p) for p in paths]
    check(snapshot.measure._gpu(ledger, intervals) == receipt["periodic"], "periodic pin mismatch")
    cards, seal = {}, sha256()
    streams = (_groups(p, spans[0].start, spans[-1].end, cards, seal) for p in paths)
    samples, monitor = audit.align(spans, streams)
    check(
        paths == sorted(ledger.glob("???/gpu.csv"))
        and stamps == [snapshot.signature(p) for p in paths],
        "sensor inputs changed",
    )
    return samples, cards, monitor, seal.hexdigest()


def _summarize(spans, samples, cards, durations, size):
    """Each observed update has one vote even when the number of snapshots varies."""
    updates = []
    by_card = [[] for _ in range(CARDS)]
    gaps = []
    for span, snaps, duration in zip(spans, samples, durations, strict=True):
        times = [span.start, *((s.first + s.last) / 2 for s in snaps), span.end]
        gaps.append(max(b - a for a, b in zip(times, times[1:])))
        if not snaps:
            continue
        panel = [cards[s.first] for s in snaps]
        for history, observations in zip(by_card, zip(*panel, strict=True), strict=True):
            busy, used, total, watts = zip(*observations, strict=True)
            check(min(total) == max(total), "board capacity changed")
            history.append(
                (fmean(busy), fmean(used) / 1024, max(used) / 1024, total[0] / 1024, fmean(watts))
            )
        power = fmean(s.watts for s in snaps)
        periodic = fmean(s.busy for s in snaps)
        updates.append(
            dict(
                endpoint_busy_pct=span.busy,
                periodic_busy_pct=periodic,
                endpoint_minus_periodic_pp=span.busy - periodic,
                mean_time_skew_ms=1000 * fmean(s.last - s.first for s in snaps),
                mean_card_range_pp=fmean(s.spread for s in snaps),
                mean_card_used_gib=fmean(history[-1][1] for history in by_card),
                mean_card_used_pct=100
                * fmean(history[-1][1] / history[-1][3] for history in by_card),
                mean_card_watts=power,
                estimated_board_mj_per_position=1000 * CARDS * power * duration / size,
                max_gap_s=gaps[-1],
            )
        )
    per_card = []
    for history in by_card:
        busy, used, peak, capacity, power = zip(*history, strict=True)
        check(min(capacity) == max(capacity), "board capacity changed")
        per_card.append(
            dict(
                busy_pct=fmean(busy),
                mean_used_gib=fmean(used),
                peak_used_gib=max(peak),
                capacity_gib=capacity[0],
                mean_watts=fmean(power),
            )
        )

    def average(rows):
        if not rows:
            return None
        return {k: fmean(r[k] for r in rows) for k in rows[0] if k != "max_gap_s"}

    regular = [r for r in updates if r["max_gap_s"] <= GAP]
    return dict(
        equal_update=average(updates),
        per_card=per_card,
        coverage=dict(
            eligible=len(spans),
            observed=len(updates),
            missing=len(spans) - len(updates),
            regular=len(regular),
            gap_limit_s=GAP,
            max_gap_s=max(gaps),
            sampled_updates_fraction=len(updates) / len(spans),
        ),
        regular_only=average(regular),
    )


def _one(root, arm, stage, receipt):
    rid = snapshot.ident(arm, stage.start + 119, receipt["checkpoint"])
    out, ledger = (root / d / rid for d in ("results", "ledger"))
    check(
        out.resolve(strict=True) == out and ledger.resolve(strict=True) == ledger, "redirected root"
    )
    profile, intervals, spans, clock, durations = _records(out, arm, stage, receipt)
    samples, cards, monitor, sensor_digest = _observe(ledger, spans, intervals, receipt)
    paired = audit.paired(spans, samples)
    if stage == BASE:
        previous = snapshot.read(HERE.parent / "width_checks/profile-8954.json", PRIOR)
        check(previous["readers"][arm]["profile"] == profile, "prior profile mismatch")
        earlier = snapshot.read(HERE.parent / "activity_phase/summary.json", OLD)
        expected = earlier["stages"]["65536"]["arms"][arm]
        check(expected == dict(clock=clock, monitor=monitor, **paired), "baseline replay mismatch")
    stats = _summarize(spans, samples, cards, durations, stage.width * stage.batch)
    check(
        stats["coverage"]["observed"] == paired["updates_sampled"]
        and stats["equal_update"]["endpoint_minus_periodic_pp"]
        == paired["endpoint_minus_periodic_pp"]["mean"],
        "inconsistent update weights",
    )
    return dict(
        arm=arm,
        start=stage.start,
        stop=stage.start + 119,
        width=stage.width,
        checkpoint=receipt["checkpoint"],
        boundary_digest=snapshot.digest(receipt),
        sensor_digest=sensor_digest,
        profile=profile,
        clock=clock,
        monitor=monitor,
        accepted=paired["accepted"],
        samples_per_update=paired["samples_per_update"],
        endpoint_minus_periodic_pp=paired["endpoint_minus_periodic_pp"],
        **stats,
    )


def compare(root, arm, width, *, boundary=None, expected=None):
    """Use public receipts or a separately pinned receipt awaiting publication."""
    check(arm in snapshot.cost.ROLES and type(width) is int and width in WIDER, "invalid profile")
    check((boundary is None) == (expected is None), "provide both boundary and digest")
    stage = WIDER[width]
    key = (arm, stage.start + 119)
    records = public.report()
    current = records.get(key)
    if boundary is not None:
        check(snapshot.pin(expected), "missing boundary pin")
        supplied = snapshot.read(boundary, expected)
        public.verify(supplied, records.get((arm, stage.start - 1)))
        check(current is None or current == supplied, "conflicting public receipt")
        current = supplied
    check(current is not None, "no verified profile receipt")
    a = _one(root, arm, BASE, records[arm, 8954])
    b = _one(root, arm, stage, current)
    delta = {k: b["equal_update"][k] - v for k, v in a["equal_update"].items()}
    return dict(
        version="post-warmup-activity-v1",
        arm=arm,
        seed=42,
        cards=CARDS,
        implementation=snapshot.digest(
            [snapshot.file_hash(Path(p)) for p in (__file__, audit.__file__, width_checks.__file__)]
        ),
        baseline=a,
        wider=b,
        wider_minus_baseline=delta,
        positions_per_second_ratio=b["profile"]["training_throughput"]
        / a["profile"]["training_throughput"],
    )
