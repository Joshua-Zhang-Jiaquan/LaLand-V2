"""Independently replay calibration and compare a literal full distribution."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from confirmation_training.binding import bind
from copy_state import dense, literal, check, Record
from copy_late import fit
from donor_65.members import read, sha
from window_gain import digest
from . import protocol, combine, normalize, select, LIMIT


def one(model, x, pack, fits, j):
    _, _, bank, h, terms = pack
    readout = bank[5]
    mask = torch.zeros(1, 8, 32, dtype=torch.bool)
    mask[0, j] = True
    logits = model.logits(h[mask])
    target = x[0, -256:].view(8, 32)[j]
    full = combine(model.copy_head, logits, h, readout, mask)
    deployed = -select(normalize(full.float()), target)
    del full
    costs, probes, mass = literal.literal_block(
        logits,
        terms.pointer[0, j],
        readout.ids[0, j].expand(32, -1),
        torch.stack([terms.log_keep[0, j], terms.log_copy[0, j]], dim=-1),
        target,
        fits,
        evidence=(32 if j == 0 else 0),
    )
    error = float(
        (torch.tensor(costs["A"], dtype=torch.float64) - deployed).abs().max()
    )
    check(error <= LIMIT, "literal stable-score disagreement")
    return costs, probes, mass, error


verify = torch.inference_mode()(bind(dense.verify.__wrapped__, one=one))


def eligible(report):
    check(
        report["binding"] == protocol.registration()
        and report["eligible_audit"] is True,
        "fit failed or source changed",
    )
    for k in ("all", "remainder", "prefix", "stopped"):
        ok = report["numerical"][k]
        check(
            ok["eligible"] is True
            and all(ok["maximum"][j] <= LIMIT for j in protocol.ERRORS[:3]),
            "failed scoring controls",
        )
    examples = report["results"]["effects"]["16K"]["all"]
    check(
        all(examples[k]["ci95"][0] > 0 for k in ("C_minus_D", "A_minus_D")), "no gain"
    )


def run(root, pilot, private, failed_private, report, expected):
    saved = read(report, expected)
    actual, records = protocol.collect(
        root, pilot, failed_private, private, receipt=saved["receipt"], replay=True
    )
    check(actual == saved, "training replay mismatch")
    eligible(saved)
    original = protocol.original
    docs, pin = original.training.sample(pilot)
    check(pin == original.DATA, "different training set")
    model = fit.reader(root)
    proof = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i in (0, 256, 384):
            part, j, width = original.CASES[i]
            check(j == 0, "wrong literal sample")
            x = torch.from_numpy(docs[part][j : j + 1, -width:].astype(np.int64))
            res = verify(model, x, Record(*records[i][0]), saved["results"]["fits"])
            maximum = res.pop("deployed_max_absolute_nats")
            check(
                maximum <= LIMIT and res["max_normalization_error"] < 1e-10,
                "invalid literal replay",
            )
            proof.append(
                dict(
                    res,
                    cohort=("screen", "early")[part],
                    stable_max_absolute_nats=maximum,
                )
            )
    return dict(
        split="training",
        aggregate=expected,
        receipt=saved["receipt"],
        audit=proof,
        source=digest(
            [
                sha(Path(p))
                for p in (
                    __file__,
                    dense.__file__,
                    literal.__file__,
                    protocol.HERE / "DESIGN.md",
                )
            ]
        ),
        threshold=LIMIT,
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for argument in ("pilot", "root", "private", "failed-private", "report"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, allow_nan=False, indent=2
        )
    )
