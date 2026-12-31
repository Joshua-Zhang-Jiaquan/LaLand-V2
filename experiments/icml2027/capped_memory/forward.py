"""Match deployed prediction arithmetic and test prefix causality."""

import torch
from remote_cues.intervention import prepare, losses
from donor_65.members import require
from copy_state.dense import addresses
from . import reader

RULES = ("baseline", "capped", "recent")


def predict(net, x, view):
    _, pages, bank, h = view
    addresses(x, pages, bank[5])
    y = x[:, -256:].reshape(1, 8, 32)
    cost = losses(net, h, bank, y, torch.ones((1, 8), dtype=torch.bool))
    return cost.reshape(256, 2).T.contiguous()


def verify_fixed(original, changed, *, identity):
    require(torch.equal(original[1], changed[1]), "ordered retrieval changed")
    first, second = original[2], changed[2]
    require(
        len(first) == len(second) == 6
        and all(
            torch.equal(a, b) for a, b in zip(first[1:5], second[1:5], strict=True)
        ),
        "invalid exact read",
    )
    # The residual pointer bias depends on the changed second query.
    require(
        type(first[5]) == type(second[5]) and first[5]._fields == second[5]._fields,
        "changed pointer interface",
    )
    for field in first[5]._fields:
        if field != "bias" or identity:
            require(
                torch.equal(getattr(first[5], field), getattr(second[5], field)),
                "unexpected pointer change " + field,
            )
    if identity:
        require(
            torch.equal(original[3], changed[3]) and torch.equal(first[0], second[0]),
            "identity check failed",
        )


def mutation(trial, x, prefix, reference, rule):
    # Perturb all clean tokens at and beyond one slot. Full next-token
    # distribution at the first changed slot must still agree.
    cut = 3 * 32 + 11
    altered = x.clone()
    altered[:, cut - 256 :] = (altered[:, cut - 256 :] + 1) % trial.cfg.text_vocab
    with reader.setting(rule):
        new = prepare(trial, altered, 256, prefix=prefix)
    a, b = reference[3].flatten(1, 2), new[3].flatten(1, 2)
    require(torch.equal(a[:, : cut + 1], b[:, : cut + 1]), "noncausal hidden state")
    active = cut // 32 + 1
    lanes = lambda y: (y[1], *y[2][:5], *y[2][5])
    require(
        all(
            torch.equal(u[:, :active], v[:, :active])
            for u, v in zip(lanes(reference), lanes(new), strict=True)
        ),
        "future read leakage",
    )
    take = torch.zeros((1, 8, 32), dtype=torch.bool)
    take.flatten()[cut] = True

    def distribution(v):
        h = v[3]
        return trial.copy_head.combine(trial.logits(h[take]), h, v[2][5], take)

    require(
        torch.equal(distribution(reference), distribution(new)),
        "future distribution leakage",
    )


@torch.inference_mode()
def policy(net, trial, x, prefix, *, audit=False):
    require(
        not net.training
        and not trial.training
        and x.ndim == 2
        and x.size(0) == 1
        and x.size(1) >= 4096
        and x.size(1) % 4096 == 0,
        "unexpected input",
    )
    control = prepare(net, x, 256, prefix=prefix)
    raw = predict(net, x, control)
    reports = []
    values = []
    for rule in RULES:
        with reader.setting(rule, audit) as checked:
            item = prepare(trial, x, 256, prefix=prefix)
        same = rule == "baseline" or x.size(1) <= 16384
        verify_fixed(control, item, identity=same)
        value = predict(trial, x, item)
        if same:
            require(torch.equal(value, raw), "control likelihood mismatch")
        if audit:
            mutation(trial, x, prefix, item, rule)
            checked["mutated"] = True
        reports.append(checked)
        values.append(value)
    return torch.stack(values), control[1], reports
