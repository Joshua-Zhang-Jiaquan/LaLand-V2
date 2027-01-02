"""Read completed, matched development checkpoints from the original Relay9 screen."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

NAMES = ("plain", "confidence", "follow", "credit")
LABELS = ("native", "initial", "final", "assigned", "available", "native_top", "initial_top", "final_top")
PARENT = "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5"
MANIFEST = "3f9235ece35f1de17ac37a958bbc63456587c5fe0c852966d607fed5c36bc3ea"
PANEL = "cde8749feb36bb80dddebb76df78f1f7c10eebf7be2788bdc1b89d3853a5d766"
TARGETS = "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772"
FREQUENT = "1d3508d1e62d0539a18bab71f27600186d9d0bdce0fd0b91c7d3da27ba62ec6a"
TOKENS = 393216


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(source):
    check(source.resolve(strict=True) == source and source.is_file(), "wrong source path")
    return sha256(source.read_bytes()).hexdigest()


def release(source):
    manifest = source / "manifest.sha256"
    check(_digest(manifest) == MANIFEST, "wrong release manifest")
    entries = {}
    for line in manifest.read_text().splitlines():
        pin, name = line.split("  ")
        file = source / name
        check(file.resolve().is_relative_to(source) and name not in entries
              and _digest(file) == pin, "changed release file")
        entries[name] = pin
    check("development.npz" in entries and len(entries) == 22, "incomplete release")
    for name in NAMES:
        cfg = json.loads((source / ("config-" + name + ".json")).read_bytes())
        check(cfg["pin"] == PARENT and cfg["seed"] == 42 and cfg["name"] == cfg["kind"] == name
              and not cfg["profile"], "changed screen settings")
    with np.load(source / "development.npz", allow_pickle=False) as data:
        docs, frequent = data["development"], data["frequent"]
        check(docs.shape == (64, 16384) and docs.dtype == np.dtype("<u4") and
              sha256(docs.tobytes()).hexdigest() == PANEL and
              sha256(docs[:, -256:].tobytes()).hexdigest() == TARGETS, "different document panel")
        check(frequent.shape == (768,) and frequent.dtype == np.dtype("<i4") and
              sha256(frequent.tobytes()).hexdigest() == FREQUENT, "different frequent words")


def _measurement(row):
    values = np.asarray(row["documents"], dtype=np.float64)
    check(tuple(row["labels"]) == LABELS and values.shape == (64, len(LABELS))
          and np.isfinite(values).all() and values.min() >= 0 and values[:, 3:].max() <= 1
          and np.array_equal(values[:, 4:] * 256, np.rint(values[:, 4:] * 256))
          and 0 <= row["nll_gap"] < .02 and 0 <= row["norm_gap"] < .002,
          "invalid law or target counts")
    check(set(row["metrics"]) == set(LABELS) and np.allclose(
        [row["metrics"][k] for k in LABELS], values.mean(0), rtol=1e-12, atol=1e-11),
        "unreconciled development means")
    if row["step"] == 0:
        check(abs(values[:, 0].mean() - 3.47984) < .02, "changed parent loss")
    return values


def _update(row):
    check(0 < row["seconds"] and isfinite(row["seconds"]) and isfinite(row["start"])
          and 0 <= row["grad"] and isfinite(row["grad"])
          and len(row["losses"]) == 4 and all(map(isfinite, row["losses"]))
          and isclose(row["seconds"] * row["tps"], TOKENS, rel_tol=1e-10)
          and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < .99
          and 0 <= row["mean_gpu_busy"] <= 1, "invalid training update")


def _read(stream, name, cut):
    check(name in NAMES and type(cut) is int and 256 <= cut <= 38400 and cut % 256 == 0,
          "expected a completed regular screen update")
    retry = -1
    progress = 0
    updates, measurements, decisions = {}, {}, {}
    expected = {0, 16, 64, *range(256, cut + 1, 256)}
    for line in stream:
        if not line.endswith(b"\n"):
            break
        row = json.loads(line)
        i, kind = row["step"], row["kind"]
        check(type(i) is int and i >= 0, "invalid step")
        if kind == "start":
            check(row["who"] == name and row["parent"] == PARENT and row["release"] == MANIFEST
                  and (row["read_params"], row["total"], row["batch"], row["tokens"])
                  == (46338, 200739621, 24, TOKENS) and "H100" in row["gpu"]
                  and row["retry"] > retry and i <= progress, "wrong start or resume")
            retry, progress = row["retry"], i
            for series in updates, measurements, decisions:
                for stale in tuple(series):
                    if stale > i:
                        del series[stale]
            continue
        check(retry >= 0, "missing start")
        if kind == "update":
            check(i == progress + 1, "nonconsecutive updates")
            progress = i
        else:
            check(kind in ("development", "initial", "decision", "end") and i == progress,
                  "unexpected log record")
        if i > cut:
            continue
        if kind == "update":
            _update(row)
            updates[i] = row
        elif kind == "development":
            check(i in expected and i not in measurements, "unexpected repeat development")
            measurements[i] = (_measurement(row), row["nll_gap"], row["norm_gap"])
        elif kind == "initial":
            check(i == 0 and isclose(row["nll"], measurements[i][0][:, 2].mean(),
                                    abs_tol=1e-10), "wrong starting score")
        elif kind == "decision":
            check(i > 0 and row["reader"] == name and row["parent"] == PARENT
                  and row["seed"] == 42 and row["release"] == MANIFEST and i not in decisions
                  and i in measurements and row["best_step"] in measurements
                  and isclose(row["best"], measurements[row["best_step"]][0][:, 2].mean(),
                              abs_tol=1e-10), "unbound checkpoint decision")
            decisions[i] = row
    check(len(updates) == cut and set(measurements) == expected and
          set(decisions) == expected - {0}, "incomplete shared horizon")
    return updates, measurements


def telemetry(stream, start, end):
    """Sample the training interval. Preserve missing telemetry instead of imputing zeros."""
    by_rank = defaultdict(list)
    for line in stream:
        if not line.endswith(b"\n"):
            break
        fields = [f.strip() for f in line.decode().split(",")]
        check(len(fields) == 6, "incomplete telemetry row")
        t = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        ts = t.timestamp()
        if not start <= ts <= end:
            continue
        rank = int(fields[1])
        busy, used, capacity = map(float, fields[2:5])
        check(0 <= rank < 8 and 0 <= busy <= 100 and 0 <= used <= capacity and capacity > 0,
              "invalid board reading")
        by_rank[rank].append((ts, busy, used/1024, 100*used/capacity))
    if len(by_rank) < 8:
        return {"complete": False, "ranks": len(by_rank)}
    means = np.array([[fmean(r[k] for r in rows) for k in (1, 2, 3)] for rows in by_rank.values()])
    intervals = []
    for rows in by_rank.values():
        stamps = [start, *[r[0] for r in rows], end]
        intervals.extend(b - a for a, b in zip(stamps, stamps[1:]))
    check(min(intervals) >= 0, "times out of order")
    return dict(complete=max(intervals) <= 10, ranks=8, samples=sum(map(len, by_rank.values())),
                max_gap_seconds=max(intervals), busy_percent=float(means[:, 0].mean()),
                used_gib=float(means[:, 1].mean()), occupancy_percent=float(means[:, 2].mean()),
                min_busy_percent=float(means[:, 0].min()), min_occupancy_percent=float(means[:, 2].min()))


def load(folder, cut):
    """Return private panel arrays and aggregate costs for the four aligned experiments."""
    folder = Path(folder).resolve(strict=True)
    release(folder / "src")
    panels, work = {}, {}
    for name in NAMES:
        run = folder / ("relay9-" + name)
        with (run / "metrics.jsonl").open("rb") as f:
            updates, measures = _read(f, name, cut)
        panels[name] = {k: obj[0] for k, obj in sorted(measures.items())}
        reference = panels[NAMES[0]][0]
        check(np.allclose(reference[:, 0], panels[name][0][:, 0], atol=1e-8, rtol=0)
              and np.array_equal(reference[:, 5], panels[name][0][:, 5]),
              "different initial parent on matched rows")
        window = [updates[i] for i in range(cut - 127, cut + 1)]
        begin = window[0]["start"]
        end = window[-1]["start"] + window[-1]["seconds"]
        check(end > begin, "invalid update clock")
        with (run / "gpu.csv").open("rb") as f:
            samples = telemetry(f, begin, end)
        work[name] = dict(
            start_step=cut-127, end_step=cut, count=128,
            positions_per_second=128*TOKENS/sum(x["seconds"] for x in window),
            elapsed_positions_per_second=128*TOKENS/(end-begin),
            max_nll_error=max(x[1] for x in measures.values()),
            max_normalization_error=max(x[2] for x in measures.values()),
            telemetry=samples,
        )
    return panels, dict(manifest=MANIFEST, checkpoint=PARENT, panel=PANEL, targets=TARGETS,
                        step=cut, positions_per_reader=cut*TOKENS, costs=work)
