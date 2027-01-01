"""Compare the registered prediction rule against the previously authenticated F2 histories."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import guard_stats
from guard_replay import run as prior
import interval_reference
from restart_audit import check, digest, read, file_hash
from . import scoring, stats

HERE = Path(__file__).resolve().parent
DESIGN = "9f997b8c2e87f0eff67365969c3e16b1e5c6e11e383a8f18cf6aabfa84a196e6"
GUARD = "006e9dfda36f00e354eedc3be1cd564df543845b1c6417790155aa995e2852cd"


def code():
    files = [HERE / name for name in ("__init__.py", "run.py", "scoring.py", "stats.py")]
    files += [Path(x.__file__) for x in (interval_reference, guard_stats, prior)]
    files += [
        HERE.parent / name
        for name in (
            "dual_history/__init__.py",
            "dual_history/run.py",
            "history_guard/__init__.py",
            "suffix_cache/engine.py",
            "suffix_cache/index.py",
            "reader_transfer_131/effects.py",
        )
    ]
    return {str(f.resolve().relative_to(HERE.parent)): file_hash(f) for f in files}


def replay(**args):
    original = read(prior.HERE / "evidence/step-11394.json", GUARD)
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN and len(args["archive"]) == 2,
        "wrong treatment or steps",
    )
    source = code()
    captures = []
    panels = []
    maximum = {}

    def observe(seq, bases):
        rows, labels = prior.prior.dual.stream(seq, bases)
        data, errors = scoring.capture(seq, bases, rows, prior.c.EXCHANGE)
        captures.append(data)
        for k, value in errors.items():
            maximum[k] = max(maximum.get(k, 0), value)
        return rows, labels

    # Only the separate scan for the last guarded comparison is observed. The archived
    # control scores, naive postings checks and original code remain unchanged.
    observer = SimpleNamespace(stream=observe, calculate=prior.prior.dual.calculate)
    stream = SimpleNamespace(**dict(vars(prior.prior), dual=observer))
    independent = prior.c.bind(prior.recover, prior=stream)

    def verify(*x, **kw):
        before, arrays = independent(*x, **kw)
        panels.append(arrays)
        return before, arrays

    evidence = prior.c.bind(prior.run, recover=verify)(**args)
    check(
        digest(original) == digest(evidence)
        and len(panels) == 1
        and len(captures) == 36 * 2 * 2
        and original["eligible_for_selection"] is False
        and original["seed"] == 42
        and original["arm"] == "F2"
        and [r["step"] for r in original["results"]] == [10882, 11394],
        "earlier report could not be reconstructed",
    )
    findings = []
    for i, old in enumerate(zip(*panels[0], strict=True)):
        # Pairs interleave original A, exchanged A, original B, exchanged B.
        new = {
            k: np.stack([row[k][i] for row in captures], axis=0)
            .reshape(36, 2, 2, 2, 256)
            .swapaxes(2, 3)
            for k in scoring.FIELDS
        }
        findings.append(stats.once(new, old))
    check(
        len(findings) == 2 and code() == source and file_hash(HERE / "DESIGN.md") == DESIGN,
        "source drift",
    )
    result = stats.compare(*findings)
    for record, label in zip(original["results"], ("earlier", "primary"), strict=True):
        for group, prior_values in record["comparisons"]["scores"].items():
            actual = result[group][label]["guarded.gain"]
            ref = prior_values["over_buffer"]
            check(
                abs(ref["mean"] - actual["mean"]) < 1e-12
                and np.allclose(ref["ci95"], actual["ci95"], rtol=0, atol=1e-12),
                "wrong paired resampling or previous controls",
            )
    return dict(
        version="interval-copy-v1",
        design=DESIGN,
        reference=GUARD,
        source=source,
        earlier=10882,
        primary=11394,
        seed=42,
        arm="F2",
        split="scheduled_training",
        eligible_for_selection=False,
        targets=18432,
        pairs=36,
        recipients=72,
        domains=dict(en=3, math=33),
        draws=10000,
        ordered=original["ordered_postings"],
        max_error=maximum,
        results=result,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        cli.add_argument(
            "--" + name, type=Path if name == "archive" else str, required=True, nargs=2
        )
    for name in ("cache", "expected", "parent"):
        cli.add_argument("--" + name, required=True)
    print(json.dumps(replay(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False))
