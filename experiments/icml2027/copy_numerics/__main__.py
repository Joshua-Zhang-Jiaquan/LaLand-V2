"""Reproduce the first stopped late calibration row and two adjacent controls."""

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from copy_late import fit
from copy_state import check, extract
from donor_65.members import sha
from window_gain import digest

from . import stages, decomposition, report, THRESHOLD

RECEIPT = "f02affaf55813710519f6fed4948cf50124893b483887f88738e30faf49984c5"
STOP = 103
HERE = Path(__file__).parent


@torch.inference_mode()
def inspect(model, tokens):
    labels = tokens[:, -256:].reshape(1, 8, 32)
    _, selected, bank, hidden = extract.prepare(model, tokens, 256)
    read = bank[5]
    check((selected >= 0).all() and read.valid.all(), "not two valid historical pages")
    flat = torch.arange(256).reshape(labels.shape)
    batches = []
    for cut in range(0, 256, 32):
        mask = (flat >= cut) & (flat < cut + 32)
        logits = model.logits(hidden[mask])
        combined = model.copy_head.combine(logits, hidden, read, mask)
        batches.append(stages(logits, combined.float(), labels[mask]))
        del logits, combined
    columns = {
        k: torch.cat([r[k] for r in batches]).reshape_as(labels) for k in batches[0]
    }
    return decomposition(model.copy_head, hidden, read, labels, columns)


def run(root, pilot, private):
    header = fit.registration()
    docs, commitment = fit.baseline.training.sample(pilot)
    check(fit.baseline.DATA == commitment, "changed training sample")
    cache, chain = fit.baseline.saved(private, RECEIPT, False, header)
    check(len(cache) == STOP and chain.hexdigest() == RECEIPT, "different stop")
    model = fit.reader(root)
    errors = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i in (0, STOP - 1, STOP):
            tokens = torch.from_numpy(docs[0][i : i + 1].astype(np.int64))
            try:
                record, peak = extract.extract(model, tokens)
            except ValueError as exc:
                if i != STOP or str(exc) != "deployed head differs from decomposition":
                    raise
            else:
                check(
                    i != STOP
                    and np.array_equal(record, cache[i][0])
                    and peak == cache[i][1],
                    "prefix changed",
                )
            values = inspect(model, tokens)
            observed = report(values)["deployed"]["maximum"]
            if i != STOP:
                check(observed == cache[i][1], "diagnostic control mismatch")
            else:
                check(observed > THRESHOLD, "failure disappeared")
            errors.append(values)
    controls = {k: torch.cat([v[k] for v in errors[:-1]]) for k in errors[0]}
    return dict(
        checkpoint=header["checkpoint"],
        adapter=header["adapter"],
        implementation=digest(
            [sha(HERE / f) for f in ("__init__.py", "__main__.py", "DESIGN.md")]
        ),
        step=8834,
        arm="F2",
        split="training",
        seed=42,
        verified_prefix=len(cache),
        receipt=RECEIPT,
        original_threshold=THRESHOLD,
        original_failed=True,
        eligible_development=False,
        torch=str(torch.__version__),
        tiles=32,
        control_targets=512,
        stopped_targets=256,
        controls=report(controls),
        stopped=report(errors[-1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("pilot", "root", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
