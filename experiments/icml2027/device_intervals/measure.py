"""Read only per-update clocks and synchronized per-device samples. Standard library."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median

ARMS = {"qr7-" + k: 524288 for k in ("f1", "f2", "h1", "h2")}
ARMS.update({"relay9-" + k: 393216 for k in ("plain", "confidence", "follow", "credit")})
CUTS = (1798859400, 1798860900, 1798861200)
SPAN = 300


def require(ok, why):
    if not ok:
        raise ValueError(why)


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def devices(samples, start, end):
    require(set(samples) == set(range(8)), "incomplete GPU identities")
    out = []
    for rank in range(8):
        rows = samples[rank]
        require(len(rows) >= 2, "insufficient samples")
        times = [start, *(x[0] for x in rows), end]
        gaps = [b-a for a, b in zip(times, times[1:])]
        require(min(gaps) >= 0 and min(gaps[1:-1]) > 0 and times[-2] < end, "wrong device order")
        require(all(0 <= busy <= 100 and 0 <= used <= total and total > 0
                    and isfinite(total) for _, busy, used, total in rows), "invalid measurement")
        out.append(dict(rank=rank, samples=len(rows), max_gap=max(gaps),
                        busy=fmean(x[1] for x in rows),
                        occupied=fmean(100. * x[2] / x[3] for x in rows),
                        peak_gib=max(x[2] / 1024. for x in rows)))
    complete = all(x["max_gap"] <= 10. for x in out)
    summary = dict(rows=out, complete=complete, worst_busy=min(x["busy"] for x in out),
                   worst_occupied=min(x["occupied"] for x in out))
    for t in (80, 90):
        failures = [x["rank"] for x in out if min(x["occupied"], x["busy"]) <= t]
        summary[f"meets_{t}"] = complete and not failures
        summary[f"failed_{t}"] = failures
    return summary


def clocks(records, positions):
    require(len(records) >= 2 and positions in ARMS.values(), "unavailable timings")
    steps = [x["step"] for x in records]
    require(steps == list(range(steps[0], steps[-1]+1)), "missing update")
    require(all(0 < r["seconds"] < SPAN and isfinite(r["start"]) and
                0 <= r["allocated_gib"] <= r["reserved_gib"] <= 90. for r in records),
            "invalid update timing or memory")
    elapsed = records[-1]["start"] + records[-1]["seconds"] - records[0]["start"]
    active = sum(x["seconds"] for x in records)
    gaps = {"decision": [], "print": [], "other": []}
    cadence = 32 if positions == 524288 else 16
    for a, b in zip(records, records[1:]):
        delay = b["start"] - (a["start"] + a["seconds"])
        require(delay >= -1e-6, "overlapping clocks")
        kind = "decision" if a["step"] % 256 == 0 else "print" if a["step"] % cadence == 0 else "other"
        gaps[kind].append(delay)
    require(abs(sum(map(sum, gaps.values())) - (elapsed-active)) < .001, "inconsistent intervals")
    groups = {k: dict(count=len(v), seconds=sum(v), above_one_second=sum(x > 1. for x in v),
                      longest=max(v, default=None), median=median(v) if v else None)
              for k, v in gaps.items()}
    total = len(records) * positions
    return dict(first=steps[0], last=steps[-1], count=len(steps), positions=total,
                elapsed=elapsed, seconds_between=elapsed-active, elapsed_rate=total/elapsed,
                update_rate=total/active, intervals=groups,
                allocated_gib=fmean(x["allocated_gib"] for x in records),
                reserved_gib=fmean(x["reserved_gib"] for x in records))


def measurements(folder, count, cuts):
    require(sorted(set(cuts)) == list(cuts) and all(b - a >= SPAN for a, b in zip(cuts, cuts[1:])),
            "duplicate or overlapping window")
    sampled = {t: defaultdict(list) for t in cuts}
    updates = {t: [] for t in cuts}
    digests = {t: sha256() for t in cuts}
    date = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y/%m/%d %H:%M:%S").encode()
    lower, upper = date(cuts[0]-SPAN), date(cuts[-1])
    with (folder / "gpu.csv").open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            if not lower <= raw[:19] < upper:
                continue
            fields = raw.decode().split(",")
            require(len(fields) == 6, "bad sample")
            when = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
            stamp = when.timestamp()
            for cut in cuts:
                if cut-SPAN <= stamp < cut:
                    digests[cut].update(raw)
                    sampled[cut][int(fields[1])].append((stamp, *map(float, fields[2:5])))
    with (folder / "metrics.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            if not raw.startswith(b'{"kind": "update"'):
                continue
            row = json.loads(raw)
            require(row["kind"] == "update", "non-update in clock stream")
            if row["start"] >= cuts[-1]:
                break
            for cut in cuts:
                if cut-SPAN <= row["start"] and row["start"] + row["seconds"] <= cut:
                    updates[cut].append(row)
                    digests[cut].update(raw)
    return {cut: dict(device=devices(sampled[cut], cut-SPAN, cut), clocks=clocks(updates[cut], count),
                      signature=digests[cut].hexdigest()) for cut in cuts}


def evaluate(qr7, relay9, cuts=CUTS):
    runs = {}
    for arm, positions in ARMS.items():
        folder = (qr7 if arm.startswith("qr7-") else relay9) / arm
        runs[arm] = measurements(folder, positions, cuts)
    return [dict(start=iso(c-SPAN), end=iso(c), jobs={arm: runs[arm][c] for arm in ARMS})
            for c in cuts]


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("qr7", type=Path)
    p.add_argument("relay9", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.qr7, a.relay9), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
