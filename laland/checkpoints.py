"""Run-scoped retention, exact checkpoint lineage and context promotion."""

import json
import math
import re
from pathlib import Path
from statistics import mean

import torch

from .data import checksum


def save_snapshot(directory, payload, stage_end, keep):
    """Rotate this run's periodic files only, after atomic publication of a newer file."""
    if keep < 1:
        raise ValueError("keep must be positive")
    run = payload["run_id"]
    name = f"step-{payload['step']:05}.pt"
    path = directory / name
    registry = directory / "checkpoints.json"
    index = (
        json.loads(registry.read_text())
        if registry.exists()
        else dict(run_id=run, periodic=[], milestones=[])
    )
    if index["run_id"] != run:
        raise ValueError("Output directory belongs to another run")
    if path.exists():
        raise FileExistsError(f"Snapshot already exists: {path}. Use a new directory to branch.")
    temp = path.with_suffix(".part")
    torch.save(payload, temp)
    temp.replace(path)
    index["milestones" if stage_end else "periodic"].append(name)
    stale = index["periodic"][:-keep]
    index["periodic"] = index["periodic"][-keep:]
    tmp = registry.with_suffix(".part")
    tmp.write_text(json.dumps(index, indent=2))
    tmp.replace(registry)
    for old in stale:
        if re.fullmatch(r"step-\d{5}\.pt", old) and old not in index["milestones"]:
            (directory / old).unlink(missing_ok=True)
    return path


def check_identity(path):
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return dict(
        run_id=obj["run_id"],
        size=obj["config"]["size"],
        variant=obj["variant"],
        step=obj["step"],
        manifest=obj["manifest"],
        sha256=checksum(Path(path)),
        reference_sha256=obj["reference_sha256"],
    )


def protocol(length):
    return dict(
        version=1, steps=4, seed=20261221, limit=100, trials=20, keys=1, length=length, split="val"
    )


def gate(report, expected, length):
    """Recompute decision from individual paired observations for the precise resumed run."""
    try:
        ref = report["reference"]
        cfg = protocol(length)
        if (
            length not in (131072, 524288)
            or report["identity"] != expected
            or expected["step"] != {131072: 45000, 524288: 45500}[length]
            or not expected["run_id"]
            or expected["size"] not in ("1b", "pilot")
            or any(
                not re.fullmatch("[0-9a-f]{64}", expected[k])
                for k in ("sha256", "reference_sha256")
            )
            or any(ref[k] != expected[k] for k in ("run_id", "manifest", "variant", "size"))
            or ref["step"] != 42000
            or ref["sha256"] != expected["reference_sha256"]
            or report["protocol"] != cfg
            or report["fixture"]
        ):
            return False
        long = report["retrieval"]
        rows = long["trials"]
        if len(rows) != cfg["trials"] or long["length"] != length or long["keys"] != 1:
            return False
        if {(r["source"], r["depth"]) for r in rows} != {
            (s, (d + 0.5) / 10) for d in range(10) for s in ("en_cc", "zh_cc")
        }:
            return False
        if any(
            not (r["finite"] and r["eligible"])
            or r["supports"] != 1
            or any(r[k] not in (0, 1) for k in ("hits", "full", "removed"))
            for r in rows
        ):
            return False
        return (
            mean(r["hits"] for r in rows) >= 0.70
            and mean(r["full"] - r["removed"] for r in rows) >= 0.10
            and all(
                0 < report["nll"][k] <= 1.02 * report["reference_nll"][k] < math.inf
                for k in ("en_cc", "zh_cc")
            )
            and (length < 524288 or report["million_dry_run"] is True)
        )
    except (KeyError, TypeError, ValueError):
        return False
