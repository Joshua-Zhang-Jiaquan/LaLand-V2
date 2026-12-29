"""Matched context, generation and language differences across the architecture factorial."""

import argparse
from pathlib import Path

from analysis_dev import trajectory
from campaign.anchor import compare as choose
from campaign.matrix import ANCHORS, catalog
from ops.controller import read, save

from .panel import align
from .effects import FULL, DRAWS, design, check, contrasts, resample


def estimate(measurements, terms):
    output = {}
    natural = {}
    for label, (values, weights, seed) in measurements.items():
        pair = resample(values, weights, seed=seed)
        if label in ("short_nll", "long_nll"):
            natural[label] = pair
        output[label] = contrasts(terms, *pair)
    # Both context lengths use exactly the same documents and draws.
    delta = [a - b for a, b in zip(natural["short_nll"], natural["long_nll"], strict=True)]
    output["context_benefit"] = contrasts(terms, *delta)
    return output


def validate_cell(bits, arch):
    flat, ar, loop = bits
    check(
        arch["hierarchy"] is (not bool(flat))
        and arch["decoder"] == ("ar" if ar else "diffusion")
        and arch["retrieval"] == "lexical"
        and arch["memory"] == "additive"
        and arch["correction"] == "surviving"
        and arch["copy_dim"] == 64,
        "wrong factorial cell",
    )
    check(
        arch.get("refinement", "none") == ("deterministic" if loop else "none")
        and arch.get("rounds", 0) == (2 if loop else 0)
        and arch.get("location", "local") == "local"
        and arch.get("tied", True) is True,
        "wrong loop",
    )


def build(private, full):
    reports = private / "screen/reports"
    selection = choose({k: read(reports / f"s{k}-s42.json") for k in ANCHORS})
    anchor = selection["anchor"]
    check(
        anchor == "17-lexical" and selection == read(private / "screen/anchor.json"),
        "unverified anchor",
    )
    cells, terms = design(full)
    entries = {int(k[:2]): (k, v) for k, v in catalog(anchor).items()}
    members = []
    hist = {}
    stream = None
    for slot, bits in cells.items():
        entry = entries[slot]
        validate_cell(bits if full else (0, *bits), entry[1])
        rows, identity, tick = trajectory.collect(private, reports, entry)
        comparable = [identity[k] for k in ("data", "screen")]
        if stream is None:
            stream = comparable
        check(not tick["teacher"] and comparable == stream, "different stream or unpriced teacher")
        members.append(
            dict(
                slot=slot,
                bits=list(bits),
                report=identity["report"],
                checkpoint=identity["checkpoint"],
                first_clock=dict(step=tick["step"], hours=tick["hours"]),
                endpoint_hours=rows[512]["hours"],
            )
        )
        hist[slot] = {**rows, "alarm": rows[tick["step"]]}
    stats = {}
    for step in (*trajectory.COMMON, "alarm"):
        values = align([hist[n][step] for n in cells], answers=step in (512, "alarm"))
        stats[str(step)] = estimate(values, terms)
    return dict(
        version="screen-factorial-v1",
        split="development",
        exploratory=True,
        seed=42,
        axes=list(FULL if full else FULL[1:]),
        members=members,
        coefficients=terms,
        units=dict(
            nll="nats per token",
            exact="fraction",
            probe_net="fraction",
            context_benefit="short minus long NLL",
        ),
        resamples=DRAWS,
        steps=stats,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--design", choices=("hierarchy", "full"), required=True)
    args = cli.parse_args()
    save(args.out, build(args.private, args.design == "full"), exclusive=True)
