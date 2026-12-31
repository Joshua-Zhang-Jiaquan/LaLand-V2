"""Restore training-only statistics and check D before fitting the second shift."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from copy_state import __main__ as original, development as stored, check
from donor_65.members import read, sha
from window_gain import digest

from . import eligibility, fit, measure

HERE = Path(__file__).parent


def binding():
    code = digest(
        [
            eligibility.fingerprint(),
            *[sha(HERE / p) for p in ("__init__.py", "training.py", "DESIGN.md")],
            sha(Path(stored.__file__)),
            sha(Path(stored.fractions.__code__.co_filename)),
        ]
    )
    return dict(
        version="cue-feedback-v1",
        split="training",
        step=2048,
        seed=42,
        arm="F2",
        first_fit=stored.REPORT,
        dense_reference=stored.VERIFY,
        implementation=code,
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )


def compare(stats, data):
    for part in ("all", "first", "later"):
        for key, ref in (("long_A", "A"), ("long_D", "D")):
            for label, width in (("long", "16K"), ("short", "4K")):
                name = key.replace("long", label)
                a = stats["effects"][part][name]["mean"]
                b = data["results"]["effects"][width][part][ref]["mean"]
                check(abs(a - b) < 1e-12, "replay changed baseline")


def gate(result):
    section = result["effects"]["all"]
    return bool(
        section["D_minus_W"]["ci95"][0] > 0 and section["A_minus_W"]["mean"] > 0
    )


def run(pilot, private):
    base = read(original.DIR / "evidence/training-2048.json", stored.REPORT)
    coefficients = stored.fixed()
    samples, commitment = original.training.sample(pilot)
    check(commitment == original.DATA, "training rows changed")
    rows, chain = original.saved(
        private, base["receipt"], True, original.registration()
    )
    first, long, short = original.group(rows)
    check(
        original.analyze(first, long, short) == base["results"],
        "first-stage replay failed",
    )
    fitting, transfer = [eligibility.classify(docs) for docs in samples]
    params = fit(first, fitting, coefficients)
    results = measure(long, short, transfer, coefficients, params, ("early",))
    compare(results, base)
    return dict(
        binding=binding(),
        receipt=chain.hexdigest(),
        inputs=commitment,
        choices=digest([flag.tolist() for flag in (fitting, transfer)]),
        fitting=dict(
            documents=len(fitting),
            remote=int(fitting[..., 0].sum()),
            weak=int(fitting[..., 1].sum()),
        ),
        adjustments=params,
        results=results,
        eligible_development=gate(results),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("pilot", "private"):
        cli.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
