"""Order decisions consume a clean prefix and have no access to the answer."""

import numpy as np
import torch

from cued_gate import coverage
from donor_65.members import require
from evaluation import linked
from revision_order import candidates
from window_gain import digest


def priority(prefix, pair):
    """Compare the vectorized order against literal unique matches in each page."""
    clean = prefix.reshape(-1, 16)
    t = torch.tensor(pair, dtype=torch.long).view(1, 1, 2)
    valid, high, low = candidates(clean[-1:].view(1, 1, 16), t, clean[t])
    near = prefix[-4:].tolist()

    def exact(p):
        page = clean[p].tolist()
        return sum(page[k : k + 4] == near for k in range(12))

    eligible = all(exact(p) == 1 for p in pair)
    later = tuple(sorted(pair, reverse=True)) if eligible else pair
    earlier = tuple(sorted(pair)) if eligible else pair
    require(
        eligible == bool(valid.item())
        and tuple(high.flatten().tolist()) == later
        and tuple(low.flatten().tolist()) == earlier,
        "different order rules",
    )
    return later, earlier


def choose(prefix):
    require(
        prefix.device.type == "cpu"
        and prefix.dtype == torch.long
        and prefix.ndim == 1
        and len(prefix) >= 4096
        and len(prefix) % 32 == 0
        and ((prefix >= 0) & (prefix < 248070)).all(),
        "invalid clean history",
    )
    pages = prefix.int().view(1, -1, 16)
    cuts = torch.tensor([pages.size(1)])
    details = {}
    native, cue = coverage.decide(pages, cuts, details)
    raw, cued, local, bits, changed = coverage._reference(prefix.numpy())
    require(
        tuple(native.flatten().tolist()) == raw
        and tuple(cue.flatten().tolist()) == cued
        and tuple(details["local_pair"].flatten().tolist()) == local
        and bool(details["redirected"].item()) == bool(changed)
        and bool(details["remote_match"].item()) == bool(bits)
        and all(
            len(set(pair)) == 2 and all(0 <= p < pages.size(1) - 1 for p in pair)
            for pair in (raw, cued, local)
        ),
        "incorrect causal address",
    )
    newer, older = priority(prefix, raw)
    after, _ = priority(prefix, cued)
    return raw, cued, newer, after, older


def generate(model, bundle):
    ids = torch.full((1, 1, 32), model.cfg.mask_id, dtype=torch.long)
    for j in range(4):
        hidden, _, mass = model.denoise(ids, ids.new_ones((1, 1)), *bundle)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, :, j] = True
        prediction = model.score_slots(hidden, bundle[2], mask)
        require(
            torch.isfinite(prediction).all() and torch.isfinite(mass).all(),
            "nonfinite answer",
        )
        ids[mask] = prediction.argmax(-1)
    return tuple(ids.flatten()[:4].tolist())


@torch.inference_mode()
def answer(model, alternate, prefix, seed, verify):
    paths = choose(prefix)
    context = model.commit(prefix[None])
    answers = {}
    for pair in paths:
        if pair in answers:
            continue
        if pair == paths[0]:
            bundle, info = linked._read(model, context, seed, "learned")
        else:
            bundle, info = linked._read(model, context, seed, "order", list(pair))
        require(tuple(info["pages"]) == pair, "forced pair did not reach the reader")
        answers[pair] = generate(model, bundle)
    if verify:
        actual, info = linked._read(alternate, context, seed, "learned")
        require(
            tuple(info["pages"]) == paths[1]
            and generate(alternate, actual) == answers[paths[1]],
            "forced cue differs from live cue",
        )
    return paths, [answers[p] for p in paths]


def grade(index, x, targets, model, cued):
    require(
        x.shape == (4, 65504) and targets.shape == (4, 4) and 0 <= index < 40,
        "invalid probes",
    )
    paths = []
    predictions = []
    for row in x:
        prefix = torch.from_numpy(row.astype(np.int64))
        choices, preds = answer(model, cued, prefix, 9000 + index, index % 20 == 0)
        paths.append(choices)
        predictions.append(preds)
    truth = [tuple(row.tolist()) for row in targets]
    require(
        truth[0] == truth[1] and len(set(truth)) == 3, "invalid counterfactual targets"
    )
    outcomes = []
    changes = []
    for j in range(5):
        exact = [
            int(pred[j] == gold) for pred, gold in zip(predictions, truth, strict=True)
        ]
        outcomes.append(exact + [int(predictions[2][j] == truth[0])])
        changes.append([int(pair[j] != pair[0]) for pair in paths])
    return dict(index=index, outcomes=outcomes, edits=changes, routing=digest(paths))
