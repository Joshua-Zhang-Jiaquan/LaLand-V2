"""Produce separate private receipts and review them before freezing an external comparison."""

import hashlib
import math
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import qwen4b
import torch
from iterative import comparison as c
from reference_audit import snapshot

from . import LIMITS, SMOKE, TIERS, compare, parity, selected, synthetic
from .runtime import Truncated, load_verified

MODELS = (c.MODEL, qwen4b.PRIMARY)
VERSION = "synthetic-qwen-logits-v1"


def loader():
    """Commit the implementation and kernel environment independently of context tier."""
    packages = {}
    for key in (
        "torch",
        "transformers",
        "flash-attn",
        "causal-conv1d",
        "flash-linear-attention",
        "safetensors",
        "triton",
    ):
        try:
            packages[key] = version(key)
        except PackageNotFoundError:
            packages[key] = None
    return dict(
        version=VERSION,
        files={p.name: snapshot.checksum(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        packages=packages,
        cuda=torch.version.cuda,
        dtype="bf16",
        backend="flash_attention_2",
        limits=LIMITS,
    )


def _identity(model):
    c.check(model in MODELS, "unreviewed model")
    if model == c.MODEL:
        files = {name: dict(sha256=sha) for name, (_, sha) in c.META.items()}
        revision, tokenizer, shards = c.REVISION, snapshot.REFERENCE, c.SHARDS
    else:
        spec = qwen4b.manifest(model)
        files, revision, tokenizer, shards = (
            spec["metadata"],
            spec["revision"],
            snapshot.NEX,
            spec["shards"],
        )
    return dict(
        model=model,
        revision=revision,
        tokenizer=tokenizer,
        checkpoint=snapshot.projected({**files, **shards}),
    )


def _stream(ids):
    return hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()


def run(folder, model, cap, positions):
    """One local CUDA instance per invocation. No prompts, paths, or logits in the record."""
    ids = synthetic(cap, positions)
    c.check(model in MODELS, "unreviewed model")
    row = dict(
        version=VERSION,
        cap=cap,
        positions=positions,
        model=model,
        loader=loader(),
        stream=_stream(ids),
    )
    start = perf_counter()
    phase = "runtime"
    try:
        c.check(os.environ.get("HF_HUB_OFFLINE") == "1", "offline mode required")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            row.update(status="unsupported", phase=phase)
            return row
        torch.cuda.reset_peak_memory_stats()
        row["device"] = torch.cuda.get_device_name()
        phase = "snapshot"
        verify = c.verify_snapshot if model == c.MODEL else qwen4b.verify_snapshot
        row["verified"] = verify(folder)
        c.check(row["verified"] == _identity(model), "unregistered snapshot")
        phase = "load"
        net, head, settings = load_verified(folder, model, cap, positions)
        row["runtime"] = settings
        for phase, tokens in (("smoke", ids[:SMOKE]), ("endpoint", ids)):
            row[phase] = compare(net, head, tokens, settings["assigned"])
            if not parity(row[phase]):
                row.update(status="mismatch", phase=phase)
                return row
        torch.cuda.synchronize()
        row.update(
            status="complete" if positions == cap else "partial",
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        row.update(status="oom", phase=phase, error=type(exc).__name__)
    except Truncated as exc:
        row.update(status="truncated", phase=phase, error=type(exc).__name__)
    except Exception as exc:
        # Exception messages may expose private paths. A failed attempt never releases a lock.
        row.update(status="failed", phase=phase, error=type(exc).__name__)
    finally:
        row["seconds"] = perf_counter() - start
    return row


def validation(records, *, expected, model, registered_loader):
    """Build the validation section only after independent review of both full receipts."""
    caps = {str(n) for n in TIERS}
    identity = _identity(model)
    c.check(
        set(records) == set(expected) == caps
        and c.fingerprint(registered_loader)
        and len(set(expected.values())) == 2,
        "require two separate receipts",
    )
    result = {}
    for cap in TIERS:
        key = str(cap)
        row = records[key]
        c.check(
            c.digest(row) == expected[key]
            and row["version"] == VERSION
            and row["status"] == "complete"
            and row["model"] == model
            and row["verified"] == identity
            and type(row["cap"]) is type(row["positions"]) is int
            and row["cap"] == row["positions"] == cap
            and row["stream"] == _stream(synthetic(cap, cap)),
            "missing verified full-length result",
        )
        c.check(
            c.digest(row["loader"]) == registered_loader
            and row["loader"]["limits"] == LIMITS
            and row["loader"]["backend"] == "flash_attention_2"
            and row["loader"]["packages"]["transformers"] == "5.3.0"
            and row["loader"]["dtype"] == "bf16"
            and type(row["device"]) is str
            and row["device"]
            and type(row["peak_bytes"]) is int
            and row["peak_bytes"] > 0
            and type(row["seconds"]) in (float, int)
            and math.isfinite(row["seconds"])
            and row["seconds"] > 0,
            "runtime mismatch",
        )
        settings = row["runtime"]
        assigned = snapshot.ASSIGNED if model == c.MODEL else snapshot.CANDIDATE
        c.check(
            c.digest(settings["rope"]) == c.digest(c.rope(cap))
            and all(
                type(settings[k]) is int
                for k in ("positions", "vocabulary", "assigned", "kv_bytes")
            )
            and settings["positions"] == cap
            and settings["vocabulary"] == 248320
            and settings["assigned"] == assigned
            and type(settings["scale"]) in (float, int)
            and math.isclose(settings["scale"], 1 if cap == c.NATIVE else 1 + 0.1 * math.log(2))
            and 0 < settings["kv_bytes"] <= row["peak_bytes"],
            "wrong effective settings",
        )
        for phase, n in (("smoke", SMOKE), ("endpoint", cap)):
            r = row[phase]
            c.check(
                type(r["positions"]) is type(r["finite_logits_per_pass"]) is int
                and r["positions"] == n
                and c.digest(r["sampled"]) == c.digest(list(selected(n)))
                and r["finite_logits_per_pass"] == n * settings["vocabulary"]
                and parity(r),
                "failed or incomplete numerical check",
            )
        result[key] = dict(
            rope=c.rope(cap),
            positions=cap,
            finite=True,
            cache_parity=True,
            checkpoint=identity["checkpoint"],
            loader=registered_loader,
            receipt=expected[key],
        )
    return result
