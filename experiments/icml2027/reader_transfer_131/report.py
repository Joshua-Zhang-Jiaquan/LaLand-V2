"""Verify six non-F2 captures and both original F2 archives before comparing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from donor_65.members import read, sha
from window_gain import digest
from . import capture, effects

KEYS = [(arm, step) for step in (10882, 11394) for arm in capture.ROLES]


def check_anchor(step, scores):
    """Check every sign, domain and slot slice against the earlier F2 study."""
    original = read(
        capture.base.HERE / f"evidence/step-{step}.json", capture.ANCHOR[step][0]
    )
    a = original["results"]["effects"]
    signed = {}
    for mode in ("live", "off"):
        for k, v in (
            ("short", "short"),
            ("intact", "full"),
            ("exchange", "donated"),
            ("identity", "identity"),
            ("length", "length"),
        ):
            signed[(mode + "_" + v,)] = scores[mode, "F2", "native", k]
            signed[(mode + "_feedback_" + v,)] = scores[mode, "flat", "inference", k]
    summary = effects.summarize(signed)
    for region, row in summary.items():
        for name, terms in row.items():
            ref = a[region][name]
            for item in ("mean", "ci95"):
                effects.check(
                    np.allclose(ref[item], terms[item], atol=1e-12, rtol=0),
                    "F2 contrast drift",
                )
            for lang in ("en", "math"):
                effects.check(
                    abs(ref["by_domain"][lang] - terms["by_domain"][lang]) <= 1e-12,
                    "F2 domain drift",
                )


def join(root, pilot, reference, records, witness):
    effects.check(
        len(reference) == 2
        and len(records) == len(witness) == 6
        and len(set(witness)) == 6,
        "incomplete record list",
    )
    headers = {}
    effects_by_step = []
    for i, step in enumerate(capture.STEPS):
        anchor, pairs = capture.anchor_pairs(reference[i], step)
        row = {"F2": np.stack([v for _, v in pairs])}
        pages = digest([h for h, v in pairs])
        heads = {
            "F2": dict(
                arm="F2",
                step=step,
                checkpoint=anchor["checkpoint"],
                source=capture.ANCHOR[step][0],
                receipt=capture.ANCHOR[step][1],
            )
        }
        for j, arm in enumerate(capture.ROLES):
            address = 3 * i + j
            directory, summary = records[address]
            meta = read(summary, witness[address])
            b = meta["binding"]
            effects.check(
                (b["arm"], b["step"]) == (arm, step)
                and meta["ordered"] == pages
                and b["select"] is False,
                "wrong capture",
            )
            public, raw = capture.recover(
                root,
                pilot,
                reference[i],
                directory,
                arm,
                step,
                b["boundary"],
                b["chain"],
                meta["receipt"],
                replay=True,
            )
            effects.check(public == meta, "result is not a complete replay")
            row[arm] = raw
            heads[arm] = dict(
                arm=arm,
                step=step,
                checkpoint=b["checkpoint"],
                receipt=meta["receipt"],
                evidence=witness[address],
                boundary=b["boundary"],
                chain=b["chain"],
            )
        effects.check(
            len({h["checkpoint"] for h in heads.values()}) == 4, "duplicate reader"
        )
        headers[str(step)] = dict(ordered=pages, arms=heads)
        table = effects.readout(row)
        check_anchor(step, table)
        effects_by_step.append(table)
    effects.check(
        headers["10882"]["ordered"] == headers["11394"]["ordered"], "addresses changed"
    )
    return dict(
        version="reader-transfer-131-summary-v1",
        design=capture.DESIGN,
        implementation=digest(
            [sha(Path(file)) for file in (__file__, effects.__file__, capture.__file__)]
        ),
        anchors=headers,
        split="training",
        seed=42,
        domains=dict(en=3, math=33),
        pairs=36,
        targets=18432,
        paired_draws=10000,
        precision="CPU BF16",
        numpy=str(np.__version__),
        **effects.paired(*effects_by_step),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--reference", nargs=2, type=Path, required=True)
    p.add_argument(
        "--record", nargs=2, action="append", dest="records", type=Path, required=True
    )
    p.add_argument("--witness", nargs=6, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            join(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
