"""Private development records and independent, aggregate-only reconstruction."""

import hashlib
import json
import math
import os
import re

from data import check
from evaluation import score_checkpoint as frozen
from evaluation.long_context import digest, is_hash
from . import estimates, score


def encode(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def read(path, pin):
    check(path.is_file() and not path.is_symlink() and is_hash(pin), "missing artifact or digest")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "private file mismatch")
    value = json.loads(raw)
    check(raw == encode(value), "noncanonical artifact")
    return value


def save(path, value):
    raw = encode(value)
    pin = hashlib.sha256(raw).hexdigest()
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    check(encode(read(path, pin)) == raw, "failed output readback")
    return pin


def receipt(meta, ident):
    cfg = meta["recipe"]
    check(
        cfg["model"] in ("research", "controls")
        and meta.get("split", "development") == "development"
        and ident["sha256"] == meta["sha256"]
        and ident["arm"] == cfg["id"]
        and ident["model"] == cfg["model"]
        and ident["seed"] == meta["seed"] == cfg["seed"]
        and ident["step"] == meta["step"]
        and ident["positions"] == meta["tokens"]
        and ident["source"] == meta["source"]
        and meta["world"] == 8
        and ident["evaluator"] == frozen.source_id()
        and meta["inventory"] == frozen.INVENTORY
        and is_hash(meta["release_sha256"]),
        "checkpoint differs from its training receipt",
    )
    return dict(
        **ident,
        config=digest(meta["config"]),
        release=meta["release_sha256"],
        sidecar=digest(meta),
        recipe=digest(cfg),
    )


def _check_identity(ident, parts):
    spec = parts[0]["model"]
    check(
        set(ident)
        == {
            "sha256",
            "arm",
            "model",
            "source",
            "step",
            "positions",
            "seed",
            "parameters",
            "copy_dim",
            "evaluator",
            "config",
            "release",
            "sidecar",
            "recipe",
        }
        and set(spec)
        == {"config", "family", "decoder", "refinement", "tied", "rounds", "location", "copy_dim"}
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", ident["arm"])
        and ident["model"] == ("research" if spec["family"] is None else "controls")
        and ident["config"] == spec["config"]
        and ident["copy_dim"] == spec["copy_dim"]
        and all(
            is_hash(ident[k])
            for k in ("sha256", "source", "config", "release", "sidecar", "recipe")
        )
        and type(ident["parameters"]) is int
        and ident["parameters"] > 0
        and type(ident["seed"]) is int
        and ident["seed"] >= 0
        and type(ident["step"]) is int
        and 128 <= ident["step"] <= 11778
        and ident["positions"]
        == sum(width * batch for _, width, batch in tuple(frozen.schedule())[: ident["step"]])
        and len(parts) == 8
        and all(p["checkpoint"] == ident["sha256"] for p in parts)
        and ident["evaluator"] == frozen.source_id(),
        "identity changed during replay",
    )


def _filename(index):
    return f"private-{index:03d}.json"


def rebuild(records, seconds):
    check(
        records
        and type(seconds) in (int, float)
        and math.isfinite(seconds)
        and seconds > 0
        and len({r["checkpoint"]["sha256"] for r in records}) == len(records),
        "incomplete or repeated measurements",
    )
    entries = []
    for r in records:
        check(
            set(r) == {"checkpoint", "parts", "hardware"}
            and set(r["hardware"]) == {"device", "precision", "torch", "cuda", "world"}
            and r["hardware"] == records[0]["hardware"]
            and "H100" in r["hardware"]["device"]
            and r["hardware"]["precision"] == "bf16"
            and r["hardware"]["world"] == 8
            and bool(r["hardware"]["torch"])
            and bool(r["hardware"]["cuda"]),
            "inconsistent hardware",
        )
        _check_identity(r["checkpoint"], r["parts"])
        report = estimates.aggregate(r["parts"])
        check(len(records) == 1 or not report["extrapolate"], "R=8 requires one checkpoint")
        entries.append(dict(identity=r["checkpoint"], results=report))
    comparisons = [estimates.compare(r["parts"], records[0]["parts"]) for r in records[1:]]
    return dict(
        version=score.VERSION,
        split="development",
        hardware=records[0]["hardware"],
        observed_seconds=seconds,
        observed_h100_hours=8 * seconds / 3600,
        entries=entries,
        versus_first=comparisons,
        diagnostic_only=True,
    )


def verify(out, receipt_sha):
    complete = read(out / "complete.json", receipt_sha)
    files = complete["files"]
    n = complete["count"]
    check(
        complete == dict(version=score.VERSION, split="development", files=files, count=n)
        and type(n) is int
        and 0 < n == len(files) - 1
        and set(files) == {"aggregate.json", *(_filename(i) for i in range(n))}
        and {f.name for f in out.iterdir()} == set(files) | {"complete.json"},
        "unexpected output inventory",
    )
    summary = read(out / "aggregate.json", files["aggregate.json"])
    records = [read(out / _filename(i), files[_filename(i)]) for i in range(n)]
    rebuilt = rebuild(records, summary["observed_seconds"])
    check(encode(summary) == encode(rebuilt), "aggregate replay mismatch")
    return rebuilt


def finish(out, records, files, seconds):
    report = rebuild(records, seconds)
    files = dict(files)
    files["aggregate.json"] = save(out / "aggregate.json", report)
    pin = save(
        out / "complete.json",
        dict(version=score.VERSION, split="development", count=len(records), files=files),
    )
    verify(out, pin)
    return pin
