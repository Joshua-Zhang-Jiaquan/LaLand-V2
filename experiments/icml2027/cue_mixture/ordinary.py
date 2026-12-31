"""Evaluate conditional pointer commitment on the same 60,416 natural targets."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_postings.unigram import reader as adaptive
from confirmation_training.binding import bind
from cycle_four import layout
from data import check, sha
from distant_sums.reader import load
from evaluation.long_context import digest
from relay_alignment import natural as hard
from remote_cues.__main__ import verified

from . import natural, heads, commitment, losses

PINS = {
    "F1": "f901eeeaf7f3bf560b3700b5f3d70b10604a152b80ae5b7ead7c16e72b737001",
    "F2": "229b40f1095b149e9173eff8c8011cd2ef6b7126f05d860f6342af1bd43e3a28",
}
PAIRS = (
    ("posterior", "actual"),
    ("commitment", "actual"),
    ("commitment", "posterior"),
    ("commitment", "literal"),
    ("commitment", "fixed_commitment"),
    ("literal", "actual"),
    ("fixed_commitment", "actual"),
)
NAMES = tuple(x + "_minus_" + y for x, y in PAIRS)
report = bind(natural.report, CONTRASTS=NAMES)


def costs(m, packed, y, decision):
    rot, plan, bank = packed
    h, _, mass = m.denoise(y, y.new_ones(y.shape[:2]), rot, plan, bank)
    check(torch.isfinite(mass).all(), "nonfinite memory mass")
    flat = h.flatten(0, 2)
    ce = torch.cat(
        [
            F.cross_entropy(m.logits(v), t, reduction="none")
            for v, t in zip(flat.split(64), y.flatten().split(64), strict=True)
        ]
    ).view_as(y)
    read = bank[5]
    active, a, b = heads.channels(m, h, read, y)
    check(torch.equal(decision, active), "changed eligibility")
    ids, valid = read.ids.unsqueeze(2), read.valid.unsqueeze(2)
    base = -heads.target(a, ids, valid, y, -ce)
    hard_cost = -heads.target(b, ids, valid, y, -ce)
    scores = dict(actual=base, posterior=losses(torch.stack((base, hard_cost), -1)))
    residual = []
    max_regret = []
    for key in commitment.MODES:
        term = a if key == "literal" else b
        v, total = commitment.cost(
            base, term, ids, valid, y, fixed=key == "fixed_commitment"
        )
        scores[key] = v
        if total is not None:
            residual.append(float((v.sum(-1) - total)[active].abs().max()))
            max_regret.append(float((v.double() - base.double()).sum(-1)[active].max()))
    check(
        max(residual) <= 1.0e-4 and max(max_regret) <= math.log(2) + 1.0e-4,
        "violated the per-block bound",
    )
    effects = torch.stack([scores[x] - scores[z] for x, z in PAIRS], -1).double()
    effects = effects.masked_fill(~active[..., None, None], 0.0)
    check(torch.isfinite(effects).all(), "invalid log likelihood")
    return effects, residual, max_regret


@torch.inference_mode()
def measure(root, pilot, arm, expected):
    here = Path(__file__).parent
    source = here / "evidence" / (arm.lower() + "-language.json")
    check(sha(source) == PINS[arm], "unverified control measurements")
    ref = json.loads(source.read_text())
    path, binding, docs, _ = verified(root, pilot, 2048, arm, expected)
    check(
        binding == ref["binding"] and ref["implementation"] == natural.code(),
        "unmatched models or code",
    )
    active = hard.decisions(docs)
    m, identity = load(path, expected, 16384)
    check(identity == binding["identity"], "wrong checkpoint")
    variant = adaptive.view(m)
    matrix = np.zeros((len(docs), 3, len(PAIRS)))
    count = 0
    info = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (pair, gate, cue) in active.items():
            x = layout.dev._tensor(m, docs[i][None, :])
            state = m.commit(x[:, :-256])
            y = x[:, -256:].view(1, 8, 32)
            rot = m.rotation(y, 16128)
            plan, bank, chosen, _, _ = variant.prepare(y, rot, False, False, state)
            ok, actual = natural.reader.propose(bank)
            check(
                torch.equal(pair, chosen)
                and torch.equal(ok, gate)
                and torch.equal(cue, actual),
                "different prefix decisions",
            )
            z, residual, regret = costs(m, (rot, plan, bank), y, gate)
            matrix[i, 0] = z.mean((0, 1, 2)).tolist()
            matrix[i, 1] = z[:, :, 0, :].mean((0, 1)).tolist()
            matrix[i, 2] = z[:, :, 1:, :].mean((0, 1, 2)).tolist()
            count += int(gate.sum())
            info.append([digest(z.tolist()), max(residual), max(regret)])
    check(
        len(active) == ref["active_documents"] == count == ref["active_blocks"] == 12
        and np.allclose(
            matrix[:, 0],
            (matrix[:, 1] + 31 * matrix[:, 2]) / 32,
            rtol=1.0e-10,
            atol=1.0e-10,
        ),
        "incomplete text",
    )
    results = {
        k: report(matrix[:, j].reshape(4, 59, -1), count)
        for j, k in enumerate(("full", "first", "rest"))
    }
    check(
        results["full"]["posterior_minus_actual"]
        == ref["contrasts"]["posterior_minus_actual"],
        "soft posterior changed",
    )
    return dict(
        binding=binding,
        split="development",
        control=PINS[arm],
        implementation=digest(
            [
                natural.code(),
                sha(__file__),
                sha(commitment.__file__),
                sha(here / "COMMITMENT.md"),
            ]
        ),
        receipt=digest(info),
        documents=len(docs),
        active_blocks=count,
        targets=60416,
        first_targets=1888,
        draws=natural.DRAWS,
        bound=count * math.log(2) / 60416,
        maximum_block_residual=max(i[1] for i in info),
        maximum_regret=max(i[2] for i in info),
        effects=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=sorted(PINS), required=True)
    parser.add_argument("--expected", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
