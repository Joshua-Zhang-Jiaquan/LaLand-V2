"""Bind production checks to the actual prepared corpus and schedule."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .config import recipe
from .curation import POLICY_VERSION
from .data import MIX, REVISION, Corpus, checksum, digest
from .model import VARIANTS
from .prepare import BPE_BYTES, check_inspection
from .probe import live_target, require_probe
from .probe import validate_probe as validate_probe
from .schedule import allocate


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
    target = sum(r["context"] * r["linked_streams"] for r in allocate(c, expected["cap"]))
    if sum(report["linked"].values()) != target:
        raise ValueError("Incomplete linked packing")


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


def check_target(directory, manifest, size, variant, target):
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
        corpus = Corpus(args.data, verify=rank == 0)
        preflight(dict(recipe(args.size), sanity=False), corpus, args.data, args.cap)
        require_packing(corpus, args.cap, args.packing_report)
    if not torch.cuda.is_available():
        raise ValueError("Run hardware checks on the intended CUDA devices")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    try:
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
            checksum(args.data / "manifest.json"),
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
