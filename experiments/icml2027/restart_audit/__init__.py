"""Low-memory checks of the frozen step-9728 interruption evidence."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ARMS = ("F1", "F2", "H1", "H2")
STEP = 9728
TOKENS = 5568717824
BATCH = 1048576
OBSERVED = "c2c80f830f92cc783a1b83ce7d65d1d259d463e1113617298da38dc7d17d019d"
CLOCK = "897ec28879a500bba1871dcf76812884ebe544d95d3166fdc9eb271a75a7b93e"
HERE = Path(__file__).resolve().parent


def check(value, error):
    if not value:
        raise ValueError(error)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path):
    check(path.is_file() and not path.is_symlink(), "untrusted file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, pin=None):
    check(path.is_file() and not path.is_symlink(), "untrusted file")
    raw = path.read_bytes()
    if pin is not None:
        check(hashlib.sha256(raw).hexdigest() == pin, "wrong archive")
    return json.loads(raw)


def stream(path):
    check(path.is_file() and not path.is_symlink(), "untrusted log")
    with path.open("rb") as f:
        for line in f:
            check(line.endswith(b"\n"), "truncated record")
            yield line, json.loads(line)


def job(j, arm):
    name = "laland-v2-ic27-iterative-v4-" + arm.lower() + "-s42-004"
    ms = int(j["running_time_ms"])
    limit = int(j["max_running_time_ms"])
    t = j["timeline"]
    check(
        j["name"] == name
        and j["status"] == "job_stopped"
        and j["gpu_count"] == 8
        and j["priority_name"] == "4"
        and int(t["created"])
        == int(j["created_at"])
        <= int(t["run"])
        < int(t["finished"])
        == int(j["finished_at"])
        and int(t["finished"]) - int(t["run"]) == ms
        and 0 < ms < limit,
        "inconsistent allocation",
    )
    return dict(
        status=j["status"],
        cards=8,
        end_utc=datetime.fromtimestamp(
            int(t["finished"]) / 1000, timezone.utc
        ).isoformat(),
        runtime_s=ms / 1000,
        configured_limit_s=limit / 1000,
        runtime_card_h=ms / 450000,
    )


def validate_update(step, r):
    check(
        r["step"] == step
        and r["stage"] == 1
        and r["width"] == 65536
        and r["batch"] == 16
        and r["tokens"] == TOKENS + (step - STEP) * BATCH
        and 0 < r["seconds"] < math.inf
        and 0 < r["hours"] < math.inf
        and math.isclose(r["seconds"] * r["throughput"], BATCH, rel_tol=1e-6)
        and all(math.isfinite(r[k]) for k in ("objective", "grad", "lr")),
        "unmatched update or nonfinite scalar",
    )


def history(folder):
    prefix = hashlib.sha256()
    seconds = []
    rows = {}
    previous = 0
    for i, (line, r) in enumerate(stream(folder / "training.jsonl"), 1):
        check(i == r["step"] and r["hours"] > previous, "unexpected training step")
        previous = r["hours"]
        if i <= STEP:
            prefix.update(line)
            seconds.append(r["seconds"])
        if i >= STEP:
            validate_update(i, r)
            rows[i] = r
    check(
        len(seconds) == STEP and 1 < len(rows) <= 128,
        "missing or excessive discarded suffix",
    )
    return prefix.hexdigest(), math.fsum(seconds) / 450, rows


def linked(rows, events):
    """Require a saved checkpoint then only unsaved updates within this attempt."""
    check(
        [e["event"] for e in events]
        == ["update", "checkpoint"] + ["update"] * (len(rows) - 1)
        and [e["step"] for e in events] == [STEP] + list(rows)
        and len({e["attempt"] for e in events}) == 1
        and all(
            a["hours"] < b["hours"] and a["epoch"] < b["epoch"]
            for a, b in zip(events, events[1:])
        ),
        "wrong attempt, checkpoint or event order",
    )
    for e in events:
        if e["event"] == "update":
            check(
                abs(e["hours"] - rows[e["step"]]["hours"]) < 1e-5,
                "time linkage failure",
            )
    effective = math.fsum(r["seconds"] for k, r in rows.items() if k > STEP) / 450
    elapsed = events[-1]["hours"] - events[1]["hours"]
    check(
        0 < effective <= elapsed
        and math.isclose(
            elapsed, (events[-1]["epoch"] - events[1]["epoch"]) / 450, abs_tol=1e-4
        ),
        "inconsistent attempt clock",
    )
    return dict(
        last_logged_step=max(rows),
        unsaved_updates=len(rows) - 1,
        unsaved_positions=(len(rows) - 1) * BATCH,
        unsaved_optimizer_h=effective,
        elapsed_after_save_h=elapsed,
    )


def arm_result(arm, folder, observed, clock):
    check(folder.is_dir() and not folder.is_symlink(), "untrusted directory")
    latest = read(folder / "latest.json")
    meta = read(folder / "step-009728.json")
    dev = read(folder / "dev-9728.json")
    scheduler = read(folder / "scheduler.json")
    j = job(scheduler, arm)
    prefix, retained, rows = history(folder)
    events = [e for _, e in stream(folder / "cost.jsonl") if e["step"] >= STEP]
    part = linked(rows, events)
    replay = read(folder / "replay-65536.json")
    check(
        latest == dict(file="step-009728.pt", step=STEP, sha256=meta["sha256"])
        and meta["step"] == STEP
        and meta["tokens"] == TOKENS
        and not meta.get("blocked")
        and meta["recipe"]["arm"] == arm
        and meta["recipe"]["cycle"] == 4
        and meta["seed"] == 42
        and meta["world"] == 8
        and observed["checkpoint"] == meta["sha256"]
        and digest([rows[STEP], meta, dev]) == observed["evidence"]
        and rows[STEP]["hours"]
        == meta["hours"]
        == observed["hours"]
        == clock["trainer_hours"]
        and rows[STEP]["dev"] == dev["causal"]
        and dev["split"] == "development"
        and clock["positions"] == TOKENS
        and math.isclose(retained, clock["credited_hours"], abs_tol=1e-10, rel_tol=0)
        and replay["execution_sha256"] == file_hash(folder / "execution-65536.json"),
        "saved evidence changed",
    )
    archive = digest(
        {
            n: file_hash(folder / n)
            for n in (
                "scheduler.json",
                "latest.json",
                "step-009728.json",
                "dev-9728.json",
                "training.jsonl",
                "cost.jsonl",
                "gpu.csv",
                "replay-65536.json",
                "execution-65536.json",
            )
        }
    )
    return (
        dict(
            checkpoint=meta["sha256"],
            archive=archive,
            prefix=prefix,
            retained_optimizer_h=retained,
            recorded_trainer_h=meta["hours"],
            **j,
            **part,
        ),
        scheduler,
    )


def summary(private):
    observed = read(HERE.parent / "window_gain/evidence/ordinary-9728.json", OBSERVED)
    clock = read(HERE.parent / "efficiency_v4/through-9728.json", CLOCK)
    reader = {}
    jobs = []
    for k in ARMS:
        folder = private / ("iterative-v4-" + k.lower() + "-s42")
        reader[k], j = arm_result(
            k, folder, observed["readers"][k], clock["measured"][k]
        )
        jobs.append(j)
    check(
        len({j["job_id"] for j in jobs}) == 4
        and len({j["project_id"] for j in jobs}) == 1
        and len({j["finished_at"] for j in jobs}) == 1
        and len({r["checkpoint"] for r in reader.values()}) == 4,
        "unmatched terminal snapshot",
    )
    totals = {
        k: sum(r[k] for r in reader.values())
        for k in (
            "retained_optimizer_h",
            "recorded_trainer_h",
            "runtime_card_h",
            "unsaved_updates",
            "unsaved_positions",
            "unsaved_optimizer_h",
            "elapsed_after_save_h",
        )
    }
    return dict(
        version="four-reader-interruption-v1",
        seed=42,
        step=STEP,
        positions_per_reader=TOKENS,
        ordinary=OBSERVED,
        clock=CLOCK,
        reader=reader,
        totals=totals,
        implementation=digest(
            [file_hash(Path(__file__)), file_hash(HERE / "DESIGN.md")]
        ),
    )
