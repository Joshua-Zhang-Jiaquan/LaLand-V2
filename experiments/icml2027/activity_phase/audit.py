"""Compare update-end and periodic telemetry on two pinned training profiles."""

import argparse
from bisect import bisect_left
import csv
from datetime import datetime, timezone
from itertools import islice
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean, median
from typing import NamedTuple

from efficiency_v4.cost import CARDS, ROLES, STAGES, check
from efficiency_v4.measure import _gpu

DRAWS, BLOCK, SEED = 4000, 10, 42
SKEW, TAIL = 0.100, 0.250


class Window(NamedTuple):
    start: float
    end: float
    busy: float


class Snap(NamedTuple):
    first: float
    last: float
    busy: float
    watts: float
    spread: float


def _records(out):
    """Read the 100 measured updates and their immediate predecessor per width."""
    keys = {s.start + j for s in STAGES[:2] for j in range(19, 120)}
    rows, events = {}, {}
    with (out / "training.jsonl").open() as stream:
        for i, line in enumerate(islice(stream, max(keys)), 1):
            if i in keys:
                r = json.loads(line)
                check(r["step"] == i, "inconsistent credited row")
                rows[i] = r
    check(rows.keys() == keys, "missing training rows")
    last = max(keys)
    with (out / "cost.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            i = e["step"]
            if e["event"] == "update" and i in keys and abs(e["hours"] - rows[i]["hours"]) < 1e-5:
                check(i not in events, "ambiguous credited event")
                events[i] = e
                if i == last:
                    break
    check(events.keys() == keys, "incomplete credited clocks")
    return rows, events, json.loads((out / "profile-65536.json").read_text())


def windows(stage, rows, events, profile=None):
    """Match efficiency_v4 window endpoints and omit every evaluation-bearing row."""
    first = stage.start + 20
    sample = range(first, first + 100)
    gap, drift, spans = [], [], []
    check(len({events[i]["attempt"] for i in range(first - 1, first + 100)}) == 1,
          "clock discontinuity between attempts")
    report_busy = fmean(rows[i]["mean_gpu_busy"] for i in sample)
    throughput = stage.width * stage.batch * 100 / math.fsum(rows[i]["seconds"] for i in sample)
    if profile is not None:
        check(
            (profile["first"], profile["last"], profile["width"], profile["warmup"],
             profile["measured"], profile["gpu_busy_samples"])
            == (first, first + 99, stage.width, 20, 100, 100)
            and math.isclose(throughput, profile["training_throughput"])
            and math.isclose(report_busy, profile["mean_gpu_busy"])
            and math.isclose(fmean(rows[i]["mean_board_fraction"] for i in sample),
                             profile["mean_board_fraction"])
            and max(rows[i]["board_gib"] for i in sample) == profile["peak_board_gib"],
            "profile mismatch",
        )
    for i in sample:
        row = rows[i]
        check(
            (row["width"], row["batch"]) == (stage.width, stage.batch)
            and 0 <= row["mean_gpu_busy"] <= 1 and 0 < row["seconds"] < math.inf
            and math.isclose(row["seconds"] * row["throughput"], stage.width * stage.batch,
                             rel_tol=1e-6),
            "invalid credited measurements",
        )
        if "dev" in row:
            continue
        now, prev = events[i], events[i - 1]
        end = now["epoch"]
        start = end - row["seconds"]
        gap.append(start - prev["epoch"])
        drift.append(abs(end - prev["epoch"] - (now["hours"] - prev["hours"]) * 3600 / CARDS))
        spans.append(Window(start, end, 100 * row["mean_gpu_busy"]))
    check(spans and min(gap) >= 0 and max(drift) < 0.010
          and all(p.end < q.start for p, q in zip(spans, spans[1:])),
          "overlapping intervals or inconsistent clocks")
    return spans, dict(
        profile_updates=100, excluded_eval=100 - len(spans), profile_end_busy_pct=100 * report_busy,
        selected_end_busy_pct=fmean(w.busy for w in spans),
        median_seconds=median(w.end - w.start for w in spans),
        inter_update_gap_ms=[1000 * v for v in (min(gap), median(gap), max(gap))],
        max_epoch_vs_charge_delta_ms=1000 * max(drift),
    )


def _time(stamp):
    t = datetime.fromisoformat(stamp.replace("/", "-"))
    check(t.tzinfo is None, "unexpected sensor time zone")
    return t.replace(tzinfo=timezone.utc).timestamp()


def _groups(path, begin, end):
    with path.open(newline="") as stream:
        records = csv.reader(stream, skipinitialspace=True)
        prev = -math.inf
        while batch := list(islice(records, CARDS)):
            first = _time(batch[0][0])
            check(first > prev, "nonmonotonic GPU samples")
            prev = first
            if first > end:
                break
            if first < begin - 2:
                continue
            check([int(r[1]) for r in batch] == list(range(CARDS)), "partial or unordered snapshot")
            times = [_time(r[0]) for r in batch]
            check(times == sorted(times) and times[-1] - first <= 2, "sensor clock discontinuity")
            values = [(float(r[2]), float(r[5])) for r in batch]
            check(all(0 <= b <= 100 and 0 < p < 2000 for b, p in values), "invalid sensor")
            yield list(zip(times, values))


def align(spans, streams):
    """Keep a legacy view, an individual card view and a strict all-card view."""
    ends = [w.end for w in spans]

    def locate(t):
        k = bisect_left(ends, t)
        return k if k < len(ends) and spans[k].start <= t else None

    legacy, points, times = [], [], []
    accepted = [[] for _ in spans]
    over, crossing, moved, sources = 0, 0, 0, 0
    for stream in streams:
        found = False
        for group in stream:
            indices = [locate(t) for t, _ in group]
            for i, (_, (busy, _)) in zip(indices, group, strict=True):
                if i is not None:
                    found = True
                    points.append(busy)
                moved += int(i != indices[0])
            i = indices[0]
            if i is None:
                continue
            first, last = group[0][0], group[-1][0]
            busy, watts = zip(*(values for _, values in group))
            snap = Snap(first, last, fmean(busy), fmean(watts), max(busy) - min(busy))
            legacy.append(snap)
            times.append(first)
            over += int(last - first > SKEW)
            crossing += int(indices[-1] != i)
            if last - first <= SKEW and indices[-1] == i:
                accepted[i].append(snap)
        sources += int(found)
    check(sources == 1 and len(legacy) > 1, "missing or overlapping monitoring streams")
    intervals = [b - a for a, b in zip(times, times[1:])]
    check(min(intervals) > 0 and any(accepted), "ambiguous sensor timeline")
    return accepted, dict(
        snapshots=len(legacy), legacy_busy_pct=fmean(r.busy for r in legacy),
        legacy_watts=fmean(r.watts for r in legacy),
        median_spacing_s=median(intervals), max_spacing_s=max(intervals),
        max_board_skew_ms=1000 * max(r.last - r.first for r in legacy),
        skewed_snapshots=over, crossing_snapshots=crossing, reassigned_card_points=moved,
        card_timestamp_busy_pct=fmean(points), card_points=len(points),
    )


def _paired(series):
    """Circular moving-block bootstrap, retaining unsampled updates as missing."""
    observed = [x for x in series if x is not None]
    if not observed:
        return dict(updates=0)
    n = len(series)
    rng = Random(SEED)

    def options(k):
        spans = []
        for j in range(n):
            window = (series[(j + t) % n] for t in range(k))
            values = [v for v in window if v is not None]
            spans.append((math.fsum(values), len(values)))
        return spans

    blocks = [options(BLOCK)] * (n // BLOCK)
    if n % BLOCK:
        blocks.append(options(n % BLOCK))
    samples = []
    for _ in range(DRAWS):
        x, count = 0, 0
        for block in blocks:
            a, b = block[rng.randrange(n)]
            x += a
            count += b
        if count:
            samples.append(x / count)
    result = dict(updates=len(observed), mean=fmean(observed), valid_draws=len(samples))
    if len(observed) >= 5 and len(samples) >= DRAWS * 0.95:
        samples.sort()
        result["ci95"] = [samples[math.ceil(p * len(samples)) - 1] for p in (0.025, 0.975)]
    return result


def _describe(samples):
    if not samples:
        return dict(snapshots=0)
    return dict(
        snapshots=len(samples),
        busy_pct=fmean(x.busy for x in samples),
        watts=fmean(x.watts for x in samples),
        mean_card_range_pp=fmean(x.spread for x in samples),
    )


def paired(spans, samples):
    """Average readings within each update before subtracting matched summaries."""
    matched, late, end_gap, watts_gap = [], [], [], []
    tails = []
    for span, row in zip(spans, samples, strict=True):
        matched.append(span.busy - fmean(x.busy for x in row) if row else None)
        tail = [s for s in row if s.first >= span.end - TAIL]
        rest = [s for s in row if s.last < span.end - TAIL]
        tails.extend(tail)
        ok = bool(tail and rest)
        late.append(fmean(x.busy for x in tail) - fmean(x.busy for x in rest) if ok else None)
        watts_gap.append(fmean(x.watts for x in tail) - fmean(x.watts for x in rest) if ok else None)
        end_gap.append(span.busy - fmean(x.busy for x in tail) if tail else None)
    counts = [len(r) for r in samples]
    flat = [x for row in samples for x in row]
    supported = [(w.busy, fmean(x.busy for x in r))
                 for w, r in zip(spans, samples, strict=True) if r]
    return dict(
        accepted=_describe(flat), updates_sampled=len(supported), eligible_updates=len(spans),
        samples_per_update=[min(counts), median(counts), max(counts)],
        matched_endpoint_pct=fmean(x for x, _ in supported),
        equal_update_periodic_pct=fmean(x for _, x in supported),
        endpoint_minus_periodic_pp=_paired(matched), last_quarter_second=_describe(tails),
        endpoint_minus_tail_pp=_paired(end_gap), tail_minus_rest_pp=_paired(late),
        tail_minus_rest_watts=_paired(watts_gap),
    )


def report(root):
    results = {}
    inputs = {}
    for role in ROLES:
        key = "iterative-v4-" + role.lower() + "-s42"
        inputs[role] = (_records(root / "results" / key), root / "ledger" / key)
    for stage in STAGES[:2]:
        arms = {}
        deciles, lags = [[] for _ in range(10)], [[], [], []]
        for role in ROLES:
            (rows, events, profile), ledger = inputs[role]
            spans, clock = windows(stage, rows, events, profile if stage.width == 65536 else None)
            groups = (_groups(p, spans[0].start, spans[-1].end)
                      for p in sorted(ledger.glob("???/gpu.csv")))
            samples, sensor = align(spans, groups)
            reference = _gpu(ledger, [(w.start, w.end) for w in spans])
            check(sensor["snapshots"] == reference["snapshots"]
                  and math.isclose(sensor["legacy_busy_pct"], 100 * reference["mean_busy"])
                  and math.isclose(sensor["legacy_watts"], reference["mean_watts"]),
                  "unmatched earlier measurement")
            arms[role] = dict(clock=clock, monitor=sensor, **paired(spans, samples))
            for window, row in zip(spans, samples, strict=True):
                for s in row:
                    elapsed = (s.first + s.last) / 2 - window.start
                    i = min(9, int(10 * elapsed / (window.end - window.start)))
                    deciles[i].append(s)
                    for j, (lower, upper) in enumerate(((0, TAIL), (TAIL, 0.5), (0.5, 1.0))):
                        if window.end - upper <= s.first and s.last <= window.end - lower:
                            lags[j].append(s)
                            break
        results[str(stage.width)] = dict(arms=arms, pooled_deciles=list(map(_describe, deciles)),
                                         pooled_lag_bins=list(map(_describe, lags)))
    return dict(
        scope="training_telemetry", seed=SEED, bootstrap_draws=DRAWS, block_updates=BLOCK,
        max_skew_s=SKEW, tail_s=TAIL, stages=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = report(args.root)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError):
        parser.exit(2, "Training telemetry failed validation.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
