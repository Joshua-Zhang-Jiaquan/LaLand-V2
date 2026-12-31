"""Aggregate only complete, matched, independently reconstructed F2 archives."""

import argparse
import json
from pathlib import Path

import torch

import scope_stats
from scope_stats import check
from source_131_verify import VARIABLE

from . import capture as c


def count_work(witness, changed):
    """Separate logical work of the intervention from the actual control forwards."""
    require = c.require
    n = witness["histories"]
    audits = witness["mutations"]
    require(
        n == changed.size // 8 == 144
        and audits == 8
        and witness["dense_positions"] == 32 * audits
        and witness["decoder_calls"] == n
        and witness["vocabulary_tiles"] == 4 * n
        and witness["projected"] == n * 256
        and witness["native_terms"] == 2 * n * 256,
        "work counters",
    )
    # Each eight-block history takes the alternate gather if any block differs.
    # One reference and one mutation are extra for each audit. Each audit uses
    # four reference tiles, one dense tile, four mutated tiles and two distributions.
    changed_histories = changed.any(-1)
    return dict(
        main=dict(
            histories=n,
            denoise=n,
            tiles=4 * n,
            vocabulary_rows=256 * n,
            changed_histories=int(changed_histories.sum()),
            changed_blocks=int(changed.sum()),
            alternate_blocks_computed=8 * int(changed_histories.sum()),
            blocks=n * 8,
        ),
        controls=dict(
            primary_rebuilds=n,
            audits=audits,
            distinct_pair_audits=int(changed_histories[list(c.AUDITS)].sum()),
            extra_denoise=2 * audits,
            extra_tiles=11 * audits,
            extra_vocabulary_rows=11 * 64 * audits,
        ),
        total=dict(
            denoise=n + 2 * audits,
            tiles=4 * n + 11 * audits,
            vocabulary_rows=n * 256 + 11 * 64 * audits,
        ),
    )


def same_inputs(before, after):
    h, g = [x["binding"] for x in (before, after)]
    x, y = h["native"], g["native"]
    c.require(
        (x["step"], y["step"]) == c.prior.STEPS
        and set(x) == set(y)
        and all(x[k] == y[k] for k in set(x) - VARIABLE)
        and x["checkpoint"] != y["checkpoint"]
        and x["profile"] != y["profile"]
        and x["gate_chains"]["F2"] == y["gate_chains"]["F2"][:-1]
        and all(
            h[k] == g[k] for k in ("design", "implementation", "version", "ordered")
        )
        and h["source"] != g["source"]
        and h["source_receipt"] != g["source_receipt"]
        and before["receipt"] != after["receipt"],
        "unmatched comparison",
    )


def compute(verified):
    c.require(len(verified) in (1, 2), "expected early or both")
    records, samples = zip(*verified, strict=True)
    stages = c.prior.STEPS[: len(records)]
    c.require(
        tuple(r["binding"]["native"]["step"] for r in records) == stages,
        "incorrect step order",
    )
    previous = None
    if len(samples) == 2:
        same_inputs(*records)
        previous = samples[0]
    results = scope_stats.summarize(*samples[-1], previous=previous)
    receipts = []
    for sample, record, label in zip(
        samples, records, ("previous", "current")[-len(samples) :], strict=True
    ):
        independent = check.verify(*sample, {**results, "current": results[label]})
        receipts.append(
            dict(archive=record, work=count_work(record, sample[2]), check=independent)
        )
    return dict(
        version="scope-mix-results-v1",
        primary_step=11394,
        split="training",
        analysis={
            name: c.sha(Path(p))
            for name, p in (
                ("report", __file__),
                ("stats", scope_stats.__file__),
                ("check", check.__file__),
            )
        },
        steps=stages,
        endpoints=receipts,
        results=results,
    )


def run(root, pilot, private, source, expected, source_receipt, receipt):
    args = (private, source, expected, source_receipt, receipt)
    c.require(
        len(private) in (1, 2) and all(len(a) == len(private) for a in args),
        "input count",
    )
    verified = []
    for step, (folder, old, pin, source_pin, witness) in zip(
        c.prior.STEPS[: len(private)], zip(*args, strict=True), strict=True
    ):
        verified.append(
            c.recover(root, pilot, step, old, pin, source_pin, folder, witness, True)
        )
    return compute(verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot"):
        p.add_argument("--" + k, required=True, type=Path)
    for k in ("private", "source", "expected", "source-receipt", "receipt"):
        p.add_argument(
            "--" + k,
            required=True,
            nargs="+",
            type=Path if k in ("private", "source") else str,
        )
    torch.set_num_threads(1)
    result = run(**vars(p.parse_args()))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
