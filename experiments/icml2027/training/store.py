"""Checkpoint and replay accounting. The latest pointer is published last."""

import json
import os
import time
import uuid

import torch
from data import check, read, save, sha

from .config import ENDS, STEPS


def append(path, entry):
    with path.open("a") as f:
        f.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")


def mark(out, status):
    tmp = out / ".status.part"
    tmp.write_text(status + "\n")
    tmp.replace(out / "status")
    print(status, flush=True)


def publish(path, model, opt, meta):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), meta=meta), f)
        f.flush()
        os.fsync(f.fileno())
    digest = sha(temp)
    temp.replace(path)
    check(sha(path) == digest, "checkpoint publication failed")
    save(path.with_suffix(".json"), dict(sha256=digest, **meta))
    save(path.parent / "latest.json", dict(file=path.name, step=meta["step"], sha256=digest))


def restore(path, model, opt, expected, digest):
    record = read(path.with_suffix(".json"))
    check(sha(path) == record.pop("sha256") == digest, "checkpoint mismatch")
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(
        d["meta"] == record and all(record.get(k) == v for k, v in expected.items()),
        "wrong lineage",
    )
    check(1 <= record["step"] <= len(STEPS), "bad step")
    check(
        record["tokens"] == sum(n * b for _, n, b in STEPS[: record["step"]]), "wrong data cursor"
    )
    model.load_state_dict(d["model"], strict=True)
    opt.load_state_dict(d["optimizer"])
    return record


def reconcile(out, step):
    """Keep the failed attempt's work private and avoid publishing duplicate rows."""
    log = out / "training.jsonl"
    if not log.exists():
        check(step == 0, "checkpoint without training history")
        return
    lines = log.read_bytes().splitlines(keepends=True)
    check(len(lines) >= step, "truncated training history")
    for i, line in enumerate(lines[:step], 1):
        check(json.loads(line)["step"] == i, "history order")
    if len(lines) > step:
        (out / f"replayed-{uuid.uuid4().hex}.jsonl").write_bytes(b"".join(lines[step:]))
        tmp = log.with_suffix(".part")
        tmp.write_bytes(b"".join(lines[:step]))
        tmp.replace(log)


def prune(out, state):
    """Pin best, screen, stage ends, previous recovery, and matched-cost checkpoints."""
    keep = {128, *ENDS, *state["pins"], state["step"]}
    keep.update(item[1] for item in state["best"].values())
    if (out / "pins.json").exists():
        requested = read(out / "pins.json")
        check(
            isinstance(requested, list) and all(type(i) is int and i >= 1 for i in requested),
            "invalid pins",
        )
        keep.update(requested)
    paths = sorted(out.glob("step-??????.pt"))
    for path in paths[:-2]:
        if int(path.stem[5:]) not in keep:
            path.unlink()


class Charge:
    """Wall clock on the trainer. Scheduler billed duration also includes node provisioning."""

    def __init__(self, out, world):
        self.world = world
        self.out = out
        self.start = time.monotonic()
        self.attempt = uuid.uuid4().hex
        self.previous = 0.0
        path = out / "cost.jsonl"
        if path.exists():
            self.previous = max(
                (json.loads(l)["hours"] for l in path.read_text().splitlines()), default=0.0
            )

    def hours(self):
        return self.previous + self.world * (time.monotonic() - self.start) / 3600

    def record(self, step, event):
        append(
            self.out / "cost.jsonl",
            dict(
                step=step, event=event, hours=self.hours(), attempt=self.attempt, epoch=time.time()
            ),
        )
