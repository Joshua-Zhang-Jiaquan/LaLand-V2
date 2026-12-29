"""Independent CPU reconstruction from four sets of eight private rank records."""

import hashlib
import math
import os
import re

import numpy as np
from context_dev import archive
from data import check, sha
from evaluation.long_context import digest, is_hash
from . import estimates, protocol as p
from .capture import SHAPE, TRACE


def _stem(i, rank):
    return f"private-{i:02d}-{rank:02d}"


def save_rank(out, i, rank, metadata, trace):
    check(trace.shape == SHAPE and trace.dtype == TRACE, "unexpected trace layout")
    path = out / (_stem(i, rank) + ".bin")
    raw = trace.tobytes(order="C")
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    checksum = hashlib.sha256(raw).hexdigest()
    check(sha(path) == checksum, "trace readback failed")
    return archive.save(path.with_suffix(".json"), dict(metadata, trace=checksum))


def hardware(hw):
    check(
        set(hw) == {"device", "precision", "torch", "cuda", "nccl", "total", "allocator", "compute"}
        and type(hw["device"]) is str
        and "H100" in hw["device"]
        and len(hw["device"]) < 96
        and hw["precision"] == "bf16"
        and hw["compute"] == [9, 0]
        and type(hw["total"]) is int
        and hw["total"] > p.CAP
        and hw["allocator"] == "native"
        and all(
            type(hw[k]) is str and re.fullmatch(r"[0-9A-Za-z., +()_-]{1,80}", hw[k])
            for k in ("torch", "cuda", "nccl")
        ),
        "unexpected device or allocator",
    )


def _part(path, checksum, i, rank, pin, source):
    check(path.is_file() and not path.is_symlink(), "missing rank record")
    meta = archive.read(path, checksum)
    check(
        set(meta)
        == {
            "source",
            "version",
            "panel",
            "tokenizer",
            "identity",
            "sidecar",
            "rank",
            "world",
            "hardware",
            "documents",
            "accuracy",
            "timings",
            "trace",
        }
        and meta["version"] == p.VERSION
        and meta["source"] == source
        and meta["panel"] == p.PANEL
        and meta["tokenizer"] == p.TOKENIZER
        and type(meta["rank"]) is int
        and meta["rank"] == rank
        and meta["world"] == p.WORLD
        and digest(meta["identity"]) == digest(p.identity(i, pin))
        and is_hash(meta["sidecar"])
        and len(meta["timings"]) == 2,
        "worker registration mismatch",
    )
    hardware(meta["hardware"])
    docs = meta["documents"]
    check(
        len(docs) == p.BATCHES * p.BATCH
        and all(
            set(d) == {"slot", "source", "short", "suffix"}
            and type(d["slot"]) is int
            and d["slot"] == slot
            and all(is_hash(d[k]) for k in ("source", "short", "suffix"))
            for slot, d in zip(p.slots(rank), docs, strict=True)
        ),
        "invalid document commitments",
    )
    binpath = path.with_suffix(".bin")
    check(
        binpath.is_file()
        and not binpath.is_symlink()
        and binpath.stat().st_size == math.prod(SHAPE) * TRACE.itemsize,
        "invalid token trace",
    )
    raw = binpath.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == meta["trace"], "changed token trace")
    return meta, np.frombuffer(raw, dtype=TRACE).reshape(SHAPE)


def names():
    return [_stem(i, r) for i in range(len(p.ARMS)) for r in range(p.WORLD)]


def rebuild(out, packet, hashes):
    p.pins(hashes)
    source = p.source_id()
    seconds = packet["seconds"]
    records = packet["records"]
    check(
        set(packet)
        == {"version", "split", "source", "checkpoints", "records", "seconds", "aggregate"}
        and packet["version"] == p.VERSION
        and packet["split"] == "development"
        and packet["source"] == source
        and packet["checkpoints"] == list(hashes)
        and set(records) == set(names())
        and all(is_hash(x) for x in records.values())
        and type(seconds) in (float, int)
        and math.isfinite(seconds)
        and seconds > 0,
        "invalid run receipt",
    )
    studies = []
    documents = None
    hw = None
    for i, pin in enumerate(hashes):
        parts = []
        current = []
        arm_side = None
        for rank in range(p.WORLD):
            name = _stem(i, rank)
            meta, trace = _part(out / (name + ".json"), records[name], i, rank, pin, source)
            if hw is None:
                hw = meta["hardware"]
            if arm_side is None:
                arm_side = meta["sidecar"]
            check(
                hw == meta["hardware"] and arm_side == meta["sidecar"],
                "inconsistent hardware or sidecar",
            )
            current.extend(meta["documents"])
            parts.append((meta, trace))
        check(
            len(current) == 256
            and {d["slot"] for d in current} == set(range(256))
            and (documents is None or current == documents),
            "unmatched development panel",
        )
        documents = current
        studies.append(estimates.summarize(i, parts))
        del parts
    measured = sum(
        t["slowest_rank_total_seconds"]
        for study in studies
        for length in study["lengths"]
        for t in length["timing"]
    )
    check(measured <= seconds, "timing exceeds observed interval")
    return dict(
        version=p.VERSION,
        split="development",
        diagnostic_only=True,
        checkpoint_roster=digest(list(hashes)),
        world=p.WORLD,
        hardware=hw,
        source=source,
        trainer=p.TRAINER,
        release=p.RELEASE,
        native=p.NATIVE,
        packed=p.PACKED,
        panel=p.PANEL,
        tokenizer=p.TOKENIZER,
        step=p.STEP,
        positions=p.POSITIONS,
        seed=p.SEED,
        suffix=p.SUFFIX,
        documents=len(documents),
        distinct_16k_inputs=len({d["source"] for d in documents}),
        methods=list(p.METHODS),
        allocator_cap_bytes=p.CAP,
        warmups=p.WARMUPS,
        repeats_per_domain=p.REPEATS,
        timing_documents_per_length=4 * p.WORLD * p.BATCH,
        worker_seconds=seconds,
        worker_h100_hours=seconds * p.WORLD / 3600,
        studies=studies,
    )


def verify(out, receipt_sha, hashes):
    check(out.is_dir() and not out.is_symlink(), "missing private output")
    expected = {
        "complete.json",
        "aggregate.json",
        *(name + ext for name in names() for ext in (".bin", ".json")),
    }
    check({v.name for v in out.iterdir()} == expected, "unexpected profile files")
    packet = archive.read(out / "complete.json", receipt_sha)
    saved = archive.read(out / "aggregate.json", packet["aggregate"])
    report = rebuild(out, packet, hashes)
    check(archive.encode(saved) == archive.encode(report), "changed profile aggregate")
    return report


def finish(out, hashes, records, seconds, source):
    packet = dict(
        version=p.VERSION,
        split="development",
        source=source,
        checkpoints=list(hashes),
        records=records,
        seconds=seconds,
        aggregate=None,
    )
    report = rebuild(out, packet, hashes)
    packet["aggregate"] = archive.save(out / "aggregate.json", report)
    checksum = archive.save(out / "complete.json", packet)
    verify(out, checksum, hashes)
    return checksum
