"""Capture two minutes of physical GPU samples during packed training, after warmup."""

import csv
import json
import statistics
import sys
import time
from pathlib import Path


def collect(lines):
    devices = {i: [] for i in range(8)}
    for row in csv.reader(lines):
        if len(row) != 6:
            continue
        stamp, index, busy, used, total, power = row
        devices[int(index)].append((float(busy), 100 * float(used) / float(total), float(power)))
    if min(map(len, devices.values())) < 60:
        return None
    result = []
    for i, records in devices.items():
        busy, mem, power = map(statistics.mean, zip(*records[:60]))
        result.append(dict(gpu=i, busy_pct=busy, memory_pct=mem, power_w=power))
    return dict(
        per_device=result,
        busy_pct=statistics.mean(r["busy_pct"] for r in result),
        memory_pct=statistics.mean(r["memory_pct"] for r in result),
        all_above_90=all(min(r["busy_pct"], r["memory_pct"]) > 90 for r in result),
    )


def measure(run, output, first_step=816):
    log = run / "B" / "training.jsonl"
    trace = run / "gpu.csv"

    def updates():
        return [json.loads(line) for line in log.read_text().split("\n")[:-1]]

    while True:
        current = updates()[-1]
        if current["step"] >= first_step + 10 and trace.exists():
            break
        time.sleep(10)
    assert current.get("packed"), "worker fell back to serial path"
    start = current["step"]
    offset = trace.stat().st_size
    for _ in range(60):
        time.sleep(4)
        with trace.open() as f:
            f.seek(offset)
            report = collect(f.read().split("\n")[:-1])
        if report:
            rows = [x for x in updates() if x["step"] > start]
            if not rows:
                raise ValueError("no completed updates during sample")
            assert all(x.get("packed") == current["packed"] for x in rows)
            rate = statistics.median(r["throughput"] for r in rows)
            report.update(
                first=rows[0]["step"],
                last=rows[-1]["step"],
                policy=current["packed"],
                median_positions_per_second=rate,
                relative_to_716_815=rate / 78270.42936751097,
            )
            text = json.dumps(report, indent=2, allow_nan=False)
            output.write_text(text + "\n")
            print(text, flush=True)
            return
    raise TimeoutError("incomplete GPU telemetry")


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
