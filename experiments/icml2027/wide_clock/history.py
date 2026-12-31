"""Check only retained prefixes of training.jsonl. A cost event can have multiple attempts."""

from hashlib import sha256
from itertools import islice
import math
from pathlib import Path

import boundary_snapshot as b
from width_checks import _parse, _number
from window_gain import require

from . import GRID

BASE = Path(__file__).resolve().parents[1]
FIRST = "eda974ad99f6e50692eaa31d244c564c1f44b56a8aa0afce8beca3b15fa01cd8"
STOPPED = "b4e107b156852cb788ef273f7a4d52b7e50e304defb62e9feffb0a6cd0842d72"
BOUNDARIES = (8954, 10882, 11002)


def _update(n, line, prior):
    require(line.endswith(b"\n"), "missing or incomplete retained update")
    row = _parse(line)
    stage = 0 if n <= 8834 else (1 if n <= 10882 else 2)
    part = b.cost.STAGES[stage]
    w, batch = (15936, 16) if n == 8834 else (part.width, part.batch)
    shape = [row[k] for k in ("step", "stage", "width", "batch", "tokens")]
    require(
        all(type(x) is int for x in shape)
        and shape == [n, stage, w, batch, b.positions(n)]
        and all(_number(row[k]) for k in ("seconds", "hours", "throughput", "objective", "grad"))
        and row["seconds"] > 0
        and row["hours"] > prior
        and math.isclose(row["seconds"] * row["throughput"], w * batch, rel_tol=1e-6),
        "wrong retained update",
    )
    return row


def _boundary(out, arm, manifest):
    """Reopen immutable sidecars, including the previous save. No model loads."""
    n = manifest["step"]
    at = manifest["previous"]
    width = manifest["width"]
    pins = manifest["sidecars"]
    paths = {
        "previous": f"step-{at:06d}.json",
        "current": f"step-{n:06d}.json",
        "development": f"dev-{n}.json",
        "profile": f"profile-{width}.json",
        "replay": f"replay-{width}.json",
    }
    if "extra" in pins:
        require(b.file_hash(out / f"gate-131072-{n}.json") == pins["extra"], "changed probe")
    before, current, dev, profile, replay = [
        b.read(out / name, pins[k]) for k, name in paths.items()
    ]
    require(
        b.validate_sidecars(arm, n, manifest["checkpoint"], before, current, dev, profile, replay)
        == at
        and manifest["arm"] == arm
        and manifest["previous_checkpoint"] == before["sha256"]
        and manifest["development_nll"] == dev["causal"]
        and manifest["cumulative_trainer_gpu_hours"] == current["hours"]
        and dev.get("promotion") is manifest["reported_gate"],
        "changed boundary",
    )
    return before["hours"]


def _endpoint(row, hours, nll):
    require(
        row["hours"] == hours and row["dev"] == nll and row["dev_metric"] == "causal",
        "wrong endpoint clock or loss",
    )


def _match(actual, expected):
    require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), "changed optimizer hours")


def prefixes(out, arm, bounds):
    """Yield ordinary points in order. Prefix and interval hashes cover the original bytes."""
    first = b.read(BASE / "efficiency_v4/through-8834.json", FIRST)["measured"][arm]
    stop = b.read(BASE / "restart_audit/stopped.json", STOPPED)["reader"][arm]
    require(
        out.resolve(strict=True) == out
        and arm in b.cost.ROLES
        and out.name == f"iterative-v4-{arm.lower()}-s42",
        "redirected reader",
    )
    path = out / "training.jsonl"
    b.signature(path)
    prefix, interval = sha256(), sha256()
    seconds = []
    prior = 0
    previous = {}
    with path.open("rb") as f:
        for n in range(1, GRID[-1] + 1):
            line = f.readline()
            row = _update(n, line, prior)
            prior = row["hours"]
            seconds.append(row["seconds"])
            prefix.update(line)
            if n > 8834:
                interval.update(line)
            if n not in (8834, 9728, *BOUNDARIES, *GRID):
                continue
            credit = math.fsum(seconds) / 450
            require(0 < credit <= prior, "inconsistent trainer clock")
            if n == 8834:
                require(
                    first["positions"] == row["tokens"]
                    and first["trainer_hours"] == prior
                    and first["source"] == b.SOURCE
                    and first["release"] == b.RELEASE,
                    "changed 16K endpoint",
                )
                _match(credit, first["credited_hours"])
            elif n == 9728:
                require(
                    prefix.hexdigest() == stop["prefix"] and prior == stop["recorded_trainer_h"],
                    "changed interrupted prefix",
                )
                _match(credit, stop["retained_optimizer_h"])
                # Keep the interval open. The next boundary hashes the successful
                # continuation together with its pre-interruption prefix.
            elif n in BOUNDARIES:
                rec = bounds[arm, n]
                at = rec["previous"]
                require(
                    rec["step"] == n
                    and _boundary(out, arm, rec) == previous[at]
                    and rec["updates_sha256"] == interval.hexdigest(),
                    "changed stage segment",
                )
                _endpoint(row, rec["cumulative_trainer_gpu_hours"], rec["development_nll"])
                _match(credit, rec["cumulative_optimizer_gpu_hours"])
                _match(math.fsum(seconds[at:]), rec["interval"]["seconds"])
                interval = sha256()
            else:
                yield n, row, dict(
                    credited_hours=credit, trainer_hours=prior, prefix_sha256=prefix.hexdigest()
                )
            previous[n] = prior


def stable(out, through, expected):
    """Ignore later appended updates, including an unrelated unfinished line."""
    path = out / "training.jsonl"
    b.signature(path)
    h = sha256()
    with path.open("rb") as f:
        for line in islice(f, through):
            h.update(line)
    require(h.hexdigest() == expected, "training prefix changed during replay")
