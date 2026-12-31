"""Byte and clock evidence for long-stage checkpoints. No deserialization or dispatch."""

import hashlib
from itertools import islice
import math
from pathlib import Path

from efficiency_v4 import cost, measure
from restart_audit import check, file_hash, read, stream, digest

HERE = Path(__file__).resolve().parent
SOURCE = "2cf85a50c0eb0eb5c6977cd177d3eef297823326a5e128c2a089e736453c4b3f"
RELEASE = "a83bfd5fa60e089a9cf93d0e2c6e603ce17e65c9bc1799eefdde99615ed420cd"
INVENTORY = "bf70033b4fef221b14537149dc092c686fe650ccf1ccb6ab592c8001d003486e"
PROTOCOL = "9aa08e17f07081b04984dce374382b230d99a5adb48a90490a51144bd9cb1789"
STOPS = {
    n: (stage, part)
    for stage, part in enumerate(cost.STAGES)
    if stage > 0
    for n in (part.start + 119, part.end)
}


def pin(x):
    return type(x) is str and len(x) == 64 and set(x) <= set("0123456789abcdef")


def signature(p):
    check(p.is_file() and not p.is_symlink(), "missing or redirected file")
    row = p.stat()
    return (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)


def verify_payload(path, expected):
    check(pin(expected), "bad checkpoint pin")
    start = signature(path)
    check(
        start[2] > 0 and file_hash(path) == expected and signature(path) == start,
        "binary changed or corrupt",
    )
    return start[2]


def ident(arm, step, expected):
    check(
        type(arm) is str
        and arm in cost.ROLES
        and type(step) is int
        and step in STOPS
        and pin(expected),
        "unregistered snapshot",
    )
    return "iterative-v4-" + arm.lower() + "-s42"


def positions(n):
    return sum(s.positions(n) for s in cost.STAGES)


def link(meta, step, arm, rid):
    r = meta["recipe"]
    check(
        r["arm"] == arm
        and r["cycle"] == 4
        and r["seed"] == meta["seed"] == 42
        and r["id"] == rid
        and r["architecture"]["rounds"] == int(arm[1])
        and r["architecture"]["hierarchy"] is arm.startswith("H")
        and meta["world"] == 8
        and meta["source"] == SOURCE
        and meta["release_sha256"] == RELEASE
        and meta["inventory"] == INVENTORY
        and type(meta["step"]) is int
        and meta["step"] == step
        and step in meta["pins"]
        and meta["tokens"] == positions(step)
        and pin(meta["sha256"])
        and 0 < meta["hours"] < math.inf,
        "wrong checkpoint or recipe",
    )


def validate_sidecars(arm, step, expected, before, after, dev, profile, replay):
    rid = ident(arm, step, expected)
    k, s = STOPS[step]
    prev = s.start - 1 if step != s.end else s.start + 119
    link(before, prev, arm, rid)
    link(after, step, arm, rid)
    check(
        not before.get("blocked")
        and after["recipe"] == before["recipe"]
        and after["sha256"] == expected
        and before["sha256"] != expected
        and after["hours"] > before["hours"],
        "bad predecessor",
    )
    check(
        dev["split"] == "development"
        and dev["span"] == s.width
        and dev["world"] == 8
        and dev["retrieve"] is True
        and dev["decoder"] == "ar"
        and dev["hours"] == after["hours"]
        and math.isfinite(dev["causal"])
        and dev["causal"] == dev["metrics"]["long"]["nll"]
        and dev["causal"] >= 0,
        "wrong development report",
    )
    check(
        profile["stage"] == k
        and profile["width"] == s.width
        and profile["first"] == s.start + 20
        and profile["last"] == s.start + 119
        and profile["warmup"] == 20
        and profile["measured"] == 100
        and after["replays"][str(k)] == replay,
        "profile linkage",
    )
    if step == s.end:
        check(
            type(dev.get("promotion")) is bool
            and (
                not after.get("blocked")
                if dev["promotion"]
                else after.get("blocked") == step
            ),
            "inconsistent gate",
        )
    else:
        check(
            dev.get("promotion") is None and not after.get("blocked"),
            "unexpected profile decision",
        )
    return prev


def stats(rows, start, stop):
    idx, stage = STOPS[stop]
    check(
        len(rows) == stop - start > 0 and all(math.isfinite(a["hours"]) for a in rows),
        "partial segment",
    )
    for n, row in enumerate(rows, start + 1):
        check(
            (row["step"], row["tokens"], row["width"], row["stage"], row["batch"])
            == (n, positions(n), stage.width, idx, 16)
            and 0 < row["seconds"] < math.inf
            and math.isclose(
                row["seconds"] * row["throughput"], stage.width * 16, rel_tol=1e-6
            )
            and (row["mean_gpu_busy"] is None or 0 <= row["mean_gpu_busy"] <= 1)
            and 0 < row["board_gib"] < math.inf
            and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < 0.99
            and math.isfinite(row["grad"])
            and math.isfinite(row["objective"])
            and (n == start + 1 or row["hours"] > rows[n - start - 2]["hours"]),
            "inconsistent update",
        )
    elapsed = math.fsum(r["seconds"] for r in rows)
    count = positions(stop) - positions(start)

    def mean(field):
        if any(r[field] is None for r in rows):
            return None
        return math.fsum(r[field] * r["seconds"] for r in rows) / elapsed

    return dict(
        updates=len(rows),
        positions=count,
        seconds=elapsed,
        optimizer_gpu_hours=elapsed * 8 / 3600,
        positions_per_second=count / elapsed,
        endpoint_busy=mean("mean_gpu_busy"),
        mean_board_fraction=mean("mean_board_fraction"),
        mean_max_rank_board_gib=mean("board_gib"),
        peak_board_gib=max(r["board_gib"] for r in rows),
        peak_fraction=max(r["peak_board_fraction"] for r in rows),
    )


def aligned(rows, events):
    wanted = {v["step"]: v["hours"] for v in rows}
    epochs = {}
    for _, record in events:
        n = record.get("step")
        if (
            record["event"] == "update"
            and n in wanted
            and abs(record["hours"] - wanted[n]) < 1e-5
        ):
            check(
                n not in epochs and 0 < record["epoch"] < math.inf, "bad update clock"
            )
            epochs[n] = record["epoch"]
            if n == rows[-1]["step"]:
                break
    check(set(epochs) == set(wanted), "missing update clock")
    intervals = []
    for r in rows:
        if "dev" in r:
            continue
        end = epochs[r["step"]]
        start = end - r["seconds"]
        check(
            start > 0 and (not intervals or start >= intervals[-1][1] - 1e-3),
            "overlapping clocks",
        )
        intervals.append((start, end))
    check(len(intervals) > 0, "missing sensor intervals")
    return intervals


def pair(path):
    key = file_hash(path)
    return key, read(path, key)


def inspect(root, arm, step, expected):
    rid = ident(arm, step, expected)
    k, s = STOPS[step]
    prev = s.start - 1 if step != s.end else s.start + 119
    folder = root / "results" / rid
    check(folder.resolve(strict=True) == folder, "redirected result")
    check(file_hash(HERE / "DESIGN.md") == PROTOCOL, "wrong protocol")
    names = dict(
        previous=f"step-{prev:06d}.json",
        current=f"step-{step:06d}.json",
        development=f"dev-{step}.json",
        profile=f"profile-{s.width}.json",
        replay=f"replay-{s.width}.json",
    )
    extra = folder / f"gate-131072-{step}.json"
    if extra.exists():
        check(step in (10882, 11650), "unexpected extra report")
        names["extra"] = extra.name
    else:
        check(not extra.is_symlink(), "dangling extra report")
    keys, values = zip(*(pair(folder / n) for n in names.values()), strict=True)
    seals = dict(zip(names, keys, strict=True))
    before, after, dev, profile, replay = values[:5]
    check(
        prev
        == validate_sidecars(arm, step, expected, before, after, dev, profile, replay),
        "wrong interval",
    )
    if "extra" in names:
        report = values[-1]
        check(
            report["span"] == 131072
            and report["split"] == "development"
            and report["retrieve"] is True,
            "invalid extra report",
        )
    elif step in (10882, 11650):
        check(dev["promotion"] is False, "missing extra probe")
    binary = folder / f"step-{step:06d}.pt"
    size = verify_payload(binary, expected)
    h = hashlib.sha256()
    rows = []
    total = []
    for n, (buf, row) in enumerate(islice(stream(folder / "training.jsonl"), step), 1):
        total.append(row["seconds"])
        if n == prev:
            check(row["hours"] == before["hours"], "predecessor time changed")
        if n > prev:
            h.update(buf)
            rows.append(row)
    trial = stats(rows, prev, step)
    check(
        rows[-1]["hours"] == after["hours"] and rows[-1]["dev"] == dev["causal"],
        "changed endpoint",
    )
    events = stream(folder / "cost.jsonl")
    intervals = aligned(rows, events)
    sensor = measure._gpu(root / "ledger" / rid, intervals)
    measured = measure.read_role(root, arm, step)
    check(
        measured["source"] == SOURCE
        and measured["release"] == RELEASE
        and measured["positions"] == after["tokens"]
        and math.isclose(
            measured["credited_hours"], math.fsum(total) * 8 / 3600, rel_tol=1e-12
        ),
        "wrong optimizer clock",
    )
    check(
        all(file_hash(folder / names[k]) == v for k, v in seals.items()),
        "sidecar changed during read",
    )
    return dict(
        version="cycle-four-checkpoint-v1",
        arm=arm,
        seed=42,
        step=step,
        previous=prev,
        width=s.width,
        positions=after["tokens"],
        checkpoint=expected,
        previous_checkpoint=before["sha256"],
        bytes=size,
        sidecars=seals,
        updates_sha256=h.hexdigest(),
        sensor_windows=digest(intervals),
        interval=trial,
        sensor_intervals=len(intervals),
        periodic=sensor,
        development_nll=dev["causal"],
        reported_gate=dev.get("promotion"),
        cumulative_trainer_gpu_hours=measured["trainer_hours"],
        cumulative_optimizer_gpu_hours=measured["credited_hours"],
        protocol=PROTOCOL,
        implementation=digest(
            [file_hash(Path(p)) for p in (__file__, measure.__file__, cost.__file__)]
        ),
    )
