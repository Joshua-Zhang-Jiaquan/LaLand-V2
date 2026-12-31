"""Reconstruct the complete F2 arm only, leaving the two-reader decision pending."""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from donor_65.members import require, sha, LANGUAGES
from window_gain import fractions, summary

from . import data, OUTCOMES, OPTIONS


def summarize(items, original):
    score, changes = data(items)
    ref = np.asarray(original)
    require(
        ref.shape == (40, 5) and ref.dtype.kind in "iu" and np.isin(ref, (0, 1)).all(),
        "missing native reference decisions",
    )
    mismatch = dict(zip(OUTCOMES, (ref != score[:, 0]).sum(0).tolist(), strict=True))
    rng = np.random.default_rng(42)
    coefficients = np.column_stack([fractions(20, rng) for _ in LANGUAGES]) / 2
    counts, edits = {}, {}
    for idx, name in enumerate(OPTIONS):
        counts[name] = dict(zip(OUTCOMES, score[:, idx].sum(0).tolist(), strict=True))
        edits[name] = dict(
            zip(OUTCOMES[:4], changes[:, idx].sum(0).tolist(), strict=True)
        )
    pairs = {}
    for i, j in ((1, 0), (2, 0), (3, 0), (4, 0), (3, 1), (3, 2), (2, 4)):
        difference = score[:, i] - score[:, j]
        boot = coefficients @ difference
        row = {}
        for col, key in enumerate(OUTCOMES):
            d = difference[:, col]
            row[key] = dict(
                **summary(d.reshape(2, 20), boot[:, col], LANGUAGES),
                increased=int((d > 0).sum()),
                decreased=int((d < 0).sum()),
                tied=int((d == 0).sum()),
            )
        pairs[OPTIONS[i] + "_minus_" + OPTIONS[j]] = row
    return dict(counts=counts, changes=edits, paired=pairs, native_mismatches=mismatch)


def verify(root, pilot, private, receipt):
    from . import run

    info, _, references = run.verify_panel(root, pilot)
    require(private.is_dir() and not private.is_symlink(), "invalid archive")
    chain = hashlib.sha256()
    # Bind only the fixed F2 prefix. This command never reads a partial H2 panel.
    header, *records = [
        run.parent.custody.consume(chain, private / name) for name in run.FILES[:41]
    ]
    require(
        header == info and chain.hexdigest() == receipt, "wrong inputs or scoring order"
    )
    report = summarize(records, references["F2"])
    return dict(
        binding=header,
        receipt=receipt,
        implementation=sha(Path(__file__)),
        split="development",
        scope="F2-only interim",
        decision=None,
        reader="F2",
        seed=42,
        rows=40,
        draws=10000,
        conditions=4,
        statistics=report,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--receipt", required=True)
    result = verify(**vars(cli.parse_args()))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
