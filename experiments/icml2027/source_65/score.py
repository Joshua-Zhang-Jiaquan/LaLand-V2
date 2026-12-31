"""Read the same suffix at each width with weights and exposed prefix held fixed."""

import numpy as np
import torch
from confirmation_training.binding import bind
from cued_gate.development import classify
from donor_65.members import require, REMOTE, SHORT, CROP, TARGET
from donor_65.score import read
from member_tail.score import scalar_choice

check_choice = bind(scalar_choice, WIDTH=CROP)


def individual(model, x):
    return read(model, x, model.commit(x[:, :-TARGET]))


def history(model, cued, complete, tail, common, local, verify):
    x = torch.cat((complete, tail), dim=1)
    prefix = model.commit(tail[:, :-TARGET], state=common)
    native, loss, _ = read(model, x, prefix)
    _, near, _ = read(model, x, prefix, local)
    pair, gated, _ = read(cued, x, prefix)
    group, extended = classify(x, native)
    redirect = (group == 2) & ~extended
    require(
        torch.equal(pair, torch.where(redirect[..., None], local, native))
        and torch.equal(pair, check_choice(x, native, local)),
        "invalid lexical transfer",
    )
    mask = redirect.flatten().repeat_interleave(32)
    require(
        torch.equal(gated, torch.where(mask[None], near, loss)),
        "changed blockwise decode",
    )
    if verify:
        independent = model.commit(x[:, :-TARGET])
        again = read(model, x, independent)
        require(
            torch.equal(native, again[0]) and torch.equal(loss, again[1]),
            "prefix reuse drift",
        )
    return [loss, near, gated], redirect.flatten(), [native, local, pair]


@torch.inference_mode()
def pair(model, cued, docs, *, verify=False):
    require(
        len(docs) == 2
        and all(len(x) == CROP * 4 for x in docs)
        and not model.training
        and not cued.training
        and model.cfg.alignment
        and model.cfg.decoder == "ar"
        and model.cfg.correction == "surviving"
        and model.cfg.retrieval == "lexical",
        "unaligned scorer",
    )
    inputs = [
        torch.from_numpy(np.frombuffer(x, dtype="<u4").astype(np.int64))[None]
        for x in docs
    ]
    near = [individual(model, x[:, -SHORT:]) for x in inputs]
    middle = [individual(model, x[:, -16384:]) for x in inputs]
    results = [[None, None], [None, None]]
    for i in range(2):
        origin = inputs[i][:, :REMOTE]
        common = model.commit(origin)
        for j in (i, 1 - i):
            results[j][i ^ j] = history(
                model,
                cued,
                origin,
                inputs[j][:, -SHORT:],
                common,
                near[j][0] + REMOTE // 16,
                verify and i == j == 0,
            )
        del common
    values = torch.stack(
        [
            torch.stack(
                [near[i][1], middle[i][1], *results[i][0][0], *results[i][1][0]]
            )
            for i in range(2)
        ]
    )
    flags = torch.stack([torch.stack([entry[1] for entry in row]) for row in results])
    require(
        values.shape == (2, 8, 2, 256)
        and values.dtype == torch.float32
        and torch.isfinite(values).all()
        and (values >= 0).all()
        and flags.shape == (2, 2, 8),
        "bad losses",
    )
    routes = torch.stack(
        [
            torch.stack(
                [
                    address.reshape(8, 2)
                    for address in (
                        near[i][0],
                        middle[i][0],
                        *results[i][0][2],
                        *results[i][1][2],
                    )
                ]
            )
            for i in range(2)
        ]
    )
    require(
        routes.shape == (2, 8, 8, 2) and routes.dtype in (torch.int32, torch.int64),
        "wrong address shape",
    )
    return values.numpy(), flags.numpy(), routes.tolist()
