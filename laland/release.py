"""Bind production checks to the actual prepared corpus and schedule."""

import argparse
import json
import math
from pathlib import Path

from .config import recipe
from .curation import POLICY_VERSION
from .data import MIX, REVISION, Corpus, checksum, digest
from .prepare import BPE_BYTES, check_inspection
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


def validate_packing(report, expected):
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
    path = path or corpus.root / f"packing-{cap}.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run laland.audit --pack-all for this cap first.")
    validate_packing(json.loads(path.read_text()), identity(corpus, cap))


def validate_probe(rows, manifest, workers, size, variant):
    if len(rows) < 4 or [r["step"] for r in rows[:4]] != [1, 2, 3, 4]:
        raise ValueError("Run a fresh hardware probe including a restart")
    rows = rows[:4]
    if len({r["run_id"] for r in rows}) != 1 or rows[1].get("resumed_from") != 1:
        raise ValueError("Probe must restart from the foundation checkpoint")
    for r in rows:
        if not (
            r["device"] == "cuda"
            and r["bf16"]
            and r["world"] == workers
            and r["manifest"] == manifest
            and r["size"] == size
            and r["variant"] == variant
            and r["segment"] == 16384
            and r["peak_bytes"]
            and r["peak_bytes"] > 0
        ):
            raise ValueError(
                "Probe must use CUDA BF16 on the intended world size, corpus and model"
            )
        if (
            not r["loss"]
            or not all(
                math.isfinite(v) for v in (*r["loss"].values(), r["grad_norm"], r["seconds"])
            )
            or r["grad_norm"] <= 0
            or r["cholesky_failures"]
            or r["positions_per_second"] <= 0
        ):
            raise ValueError("Inactive or unstable hardware probe")
    linked = rows[-1]
    if linked["context"] != 65536 or not linked["linked_streams"]:
        raise ValueError("Missing representative linked update")
    if variant not in ("baseline", "no_history") and not (
        linked["replayed_pages"] and linked["counts"].get("router") and linked["replay_positions"]
    ):
        raise ValueError("Hardware probe did not exercise remote writer replay")


def main():
    from .train import preflight

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--probe", required=True, type=Path, help="hardware probe output directory")
    cli.add_argument("--packing-report", type=Path)
    cli.add_argument("--workers", type=int, required=True)
    cli.add_argument("--cap", type=int, choices=[65536, 131072, 524288, 1048576], default=1048576)
    cli.add_argument("--size", choices=["pilot", "1b"], default="1b")
    cli.add_argument("--variant", default="full")
    args = cli.parse_args()
    corpus = Corpus(args.data, verify=True)
    preflight(dict(recipe(args.size), sanity=False), corpus, args.data, args.cap)
    require_packing(corpus, args.cap, args.packing_report)
    rows = [json.loads(r) for r in (args.probe / "train.jsonl").read_text().splitlines()]
    validate_probe(
        rows, checksum(args.data / "manifest.json"), args.workers, args.size, args.variant
    )
    print(
        "Verified data, packing and hardware probe for",
        args.size,
        args.variant,
        args.workers,
        "workers",
    )


if __name__ == "__main__":
    main()
