"""Bind production checks to the actual prepared corpus and schedule."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from .config import recipe
from .curation import POLICY_VERSION
from .data import MIX, REVISION, Corpus, checksum, digest
from .model import VARIANTS
from .packing import TASKS, next_task
from .prepare import BPE_BYTES, check_inspection
from .probe import live_target, require_probe
from .probe import validate_probe as validate_probe
from .schedule import allocate

MIN_LINKED_PERCENT = 90


def check_data(manifest):
    if manifest["fixture"] or manifest.get("revision") != REVISION or manifest["vocab"] != 65536:
        raise ValueError("Expected the pinned Nex-N3 production corpus and vocabulary")
    if manifest.get("curation_version") != POLICY_VERSION or manifest.get("exclusion_count", 0) < 1:
        raise ValueError(
            "Rebuild with the current family rules and a nonempty evaluation exclusion list"
        )
    if not manifest.get("exclusion_digest") or manifest["exclusion_digest"] == digest("[]"):
        raise ValueError("Missing exclusion digest")
    check_inspection(manifest.get("inspection") or {})
    for src, weight in MIX.items():
        if manifest["tokenizer_bytes_by_source"].get(src, 0) < BPE_BYTES * weight // 100:
            raise ValueError(f"Incomplete stratified BPE sample for {src}")
        if (
            not manifest["profile"]
            .get(src + ".train", {})
            .get("tokenizer_probe", {})
            .get("roundtrip")
        ):
            raise ValueError(f"Tokenizer validation missing for {src}")


def identity(corpus, cap):
    root = Path(__file__).parent
    files = (
        "audit.py",
        "prepare.py",
        "data.py",
        "curation.py",
        "dependencies.py",
        "packing.py",
        "schedule.py",
        "recipe.json",
    )
    return dict(
        manifest=checksum(corpus.root / "manifest.json"),
        cap=cap,
        packing_version=digest("".join(checksum(root / file) for file in files)),
    )


def fallback_caps(cap):
    """D can fall back to 64K. E can replace 1M windows with 128K."""
    if cap not in (65536, 131072, 524288, 1048576):
        raise ValueError("Unrecognized packing cap")
    if cap == 1048576:
        return (65536, 131072, 524288)
    return (65536,) if cap > 65536 else ()


def validate_packing(report, expected):
    validate_schedule(report, expected)
    for cap in fallback_caps(expected["cap"]):
        fallback = report.get("fallbacks", {}).get(str(cap))
        if not fallback:
            raise ValueError(f"Missing packing proof for fallback cap {cap}")
        validate_schedule(fallback, dict(expected, cap=cap))


def requested_positions(cap):
    """Reconstruct demand without reading any training records."""
    demand = Counter()
    for row in allocate(recipe(), cap):
        for _ in range(row["linked_streams"]):
            length = row["context"]
            demand[next_task(demand, length)] += length
    return demand


def check_linked_coverage(cap, demand, shortfalls):
    """A substitution permanently spends part of that task's full-schedule allowance."""
    failures = []
    for task, requested in demand.items():
        minimum = (requested * MIN_LINKED_PERCENT + 99) // 100
        attainable = requested - shortfalls.get(task, 0)
        if attainable < minimum:
            failures.append(
                f"{task} can cover at most {attainable}/{requested} positions (need {minimum})"
            )
    if failures:
        raise ValueError(
            f"Linked coverage below {MIN_LINKED_PERCENT}% at cap {cap}. " + ". ".join(failures)
        )


def validate_schedule(report, expected):
    if report.get("complete") is not True or report.get("identity") != expected:
        raise ValueError("Full packing report does not match this corpus, cap or sampler")
    c = recipe()
    for stage in c["training"]["schedule"]:
        actual = report["inputs"][stage["id"]]
        if set(actual) - set(MIX) or sum(actual.values()) != stage["input_tokens"]:
            raise ValueError("Packing report has inconsistent stage totals")
        for src, n in stage["quota_tokens"].items():
            if abs(n - actual.get(src, 0)) > n // 1000:
                raise ValueError(f"Packing report violates {stage['id']} quota for {src}")
    demand = requested_positions(expected["cap"])
    linked = report["linked"]
    if sum(linked.values()) != sum(demand.values()):
        raise ValueError("Incomplete linked packing")
    missing = [k for k in TASKS if not linked.get(k)]
    if missing:
        raise ValueError(f"No examples for linked tasks {missing} at cap {expected['cap']}")
    # A partial shortage can transfer to span. All other transfers are invalid.
    if set(linked) != set(TASKS) or any(
        type(n) is not int or n <= 0 or (k != "span" and n > demand[k]) for k, n in linked.items()
    ):
        raise ValueError("Invalid linked task allocations")
    shortfalls = demand - Counter(linked)
    if report.get("linked_shortfalls") != dict(shortfalls):
        raise ValueError("Unreconciled linked task shortfalls")
    check_linked_coverage(expected["cap"], demand, shortfalls)


def require_packing(corpus, cap, path=None):
    check_data(corpus.manifest)
    if path is None:
        path = corpus.root / f"packing-{cap}.json"
        if not path.is_file():
            path = corpus.root / "packing-1048576.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run laland.audit --pack-all first.")
    report = json.loads(path.read_text())
    primary = report["identity"]["cap"]
    if cap != primary and cap not in fallback_caps(primary):
        raise ValueError(f"No packing evidence for cap {cap} in {path}")
    validate_packing(report, identity(corpus, primary))


def agree(**fields):
    """All workers see the same differences and fail before any model collective."""
    if not dist.is_initialized():
        return
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, fields)
    leader = gathered[0]
    differences = []
    for rank, other in enumerate(gathered[1:], 1):
        keys = leader.keys() ^ other.keys()
        keys.update(k for k in leader.keys() & other.keys() if leader[k] != other[k])
        if keys:
            differences.append(f"rank {rank} differs from rank 0 in {', '.join(sorted(keys))}")
    if differences:
        raise ValueError("Distributed launch mismatch. " + ". ".join(differences))


def check_launch(args, mode, manifest, *, bf16=True):
    """Compare effective settings, including the bytes of each rank's resume file."""
    if not dist.is_initialized():
        return
    resume = getattr(args, "resume", None)
    try:
        resume_sha256 = checksum(resume) if resume is not None else None
    except OSError:
        # Finish the collective on every worker even for a missing local mount.
        resume_sha256 = "unreadable"
    agree(
        phase=mode,
        manifest=manifest,
        size=args.size,
        variant=args.variant,
        cap=args.cap,
        until=getattr(args, "until", None),
        resume_sha256=resume_sha256,
        bf16=bf16,
        data_parallel_only=getattr(args, "data_parallel_only", False),
        output=str(getattr(args, "out", None)),
    )
    if resume_sha256 == "unreadable":
        raise ValueError("Cannot read the resume checkpoint on the training workers")


def check_target(directory, manifest, size, variant, target):
    agree(
        manifest=manifest,
        size=size,
        variant=variant,
        probe=str(directory),
        target=digest(json.dumps(target, sort_keys=True)),
    )
    # Read the large checkpoint once. No rank may proceed before verification.
    error = [None]
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            require_probe(directory, manifest, size, variant, target)
        except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
            error[0] = str(exc)
    if dist.is_initialized():
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise ValueError(f"Probe verification failed. {error[0]}")


def main():
    from .train import preflight

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--hardware-only",
        action="store_true",
        help="exercise BF16 and worker communication without data or training",
    )
    cli.add_argument("--data", type=Path)
    cli.add_argument("--probe", type=Path, help="hardware probe output directory")
    cli.add_argument("--packing-report", type=Path)
    cli.add_argument("--cap", type=int, choices=[65536, 131072, 524288, 1048576], default=1048576)
    cli.add_argument("--size", choices=["pilot", "1b"], default="1b")
    cli.add_argument("--variant", choices=VARIANTS, default="full")
    cli.add_argument("--data-parallel-only", action="store_true")
    args = cli.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not args.hardware_only:
        if not args.data or not args.probe:
            cli.error("The release check requires --data and --probe")
        corpus = Corpus(args.data, verify=int(os.environ.get("LOCAL_RANK", "0")) == 0)
        preflight(dict(recipe(args.size), sanity=False), corpus, args.data, args.cap)
        require_packing(corpus, args.cap, args.packing_report)
    if not torch.cuda.is_available():
        raise ValueError("Run hardware checks on the intended CUDA devices")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        fingerprint = None if args.hardware_only else checksum(args.data / "manifest.json")
        check_launch(args, "hardware" if args.hardware_only else "check", fingerprint)
        target = live_target(device, args.data_parallel_only)
        if args.hardware_only:
            x = torch.ones((128, 128), device=device, dtype=torch.bfloat16)
            product = x @ x
            if world > 1:
                dist.all_reduce(product)
            if not torch.all(product == 128 * world):
                raise ValueError("BF16 device or collective check failed")
            if rank == 0:
                print(json.dumps(dict(hardware_only=True, target=target), indent=2))
            return
        check_target(
            args.probe,
            fingerprint,
            args.size,
            args.variant,
            target,
        )
        if rank == 0:
            print(
                "Verified data, packing and hardware probe for",
                args.size,
                args.variant,
                world,
                "workers",
            )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
