"""Diagnose source competition while preserving the intermediate copy gate."""

import math
import torch
from torch.nn import functional as F

from architecture.copy_read import Terms
from data import check
from relay_alignment.mass import cross

from . import block_loss, losses, heads, decode, commitment

CONTROLS = ("intermediate", "second", "unbiased", "unbiased_second")
NAMES = (*decode.MODES, *CONTROLS[1:], *commitment.MODES)


def conditions(term, bias):
    """Evaluate alternative allocations conditional on exactly the same copy mass."""
    check(
        term.pointer.shape == bias.shape and bias.size(-1) == 32, "misaligned evidence"
    )
    result = {"intermediate": term}
    for mode in CONTROLS[1:]:
        x = term.pointer - bias if mode.startswith("unbiased") else term.pointer
        if mode.endswith("second"):
            x = torch.cat([torch.full_like(x[..., :16], -1.0e30), x[..., 16:]], dim=-1)
        result[mode] = Terms(F.log_softmax(x, -1), term.log_keep, term.log_copy)
    return result


def origins(read, ids):
    token = ids[0]
    hit = ((read.ids[0, 0] == token) & read.valid[0, 0]).view(2, 16).any(-1)
    return ("neither", "first", "second", "both")[int(hit[0]) + 2 * int(hit[1])]


@torch.inference_mode()
def generate(m, prepared):
    """Each modified source follows its own generated history, with no forced labels."""
    read = prepared[2][5]
    check(
        not m.training and read.valid.shape == (1, 1, 32) and read.valid.all(),
        "two full pages required",
    )
    paths = {k: () for k in CONTROLS}
    mass = {}
    for slot in range(4):
        for history in sorted(set(paths.values())):
            selected = [k for k in CONTROLS if paths[k] == history]
            y = read.ids.new_full((1, 1, 32), m.cfg.mask_id)
            y[0, 0, :slot] = y.new_tensor(history)
            h, _, normalizer = m.denoise(y, y.new_ones((1, 1)), *prepared)
            active, _, t = heads.channels(m, h, read, y)
            check(bool(active) and torch.isfinite(normalizer).all(), "invalid source")
            raw = F.log_softmax(m.logits(h[:, 0, slot]).float(), dim=-1)
            scores = conditions(heads.at(t, slot), read.bias[:, 0, slot])
            for name in selected:
                token, logp = heads.choose(raw, read, scores[name])
                check(
                    torch.isfinite(logp).all() and 0 <= int(token) < m.cfg.text_vocab,
                    "invalid answer",
                )
                paths[name] = history + (int(token),)
                if slot == 0:
                    mass[name] = float(
                        scores[name].pointer[0, :16].exp().sum().clamp(0.0, 1.0)
                    )
    return paths, {
        key: dict(first_mass=mass[key], emitted=origins(read, ids))
        for key, ids in paths.items()
    }


def teacher(m, prepared, target):
    """Score only the retained answer prefix. All teacher inputs are in-vocabulary."""
    n = len(target)
    check(
        n in (3, 4)
        and target.ndim == 1
        and target.min() >= 0
        and target.max() < m.cfg.text_vocab,
        "wrong linked target",
    )
    y = target.new_zeros((1, 1, 32))
    y[0, 0, :n] = target
    h, _, normalizer = m.denoise(y, y.new_ones((1, 1)), *prepared)
    read = prepared[2][5]
    active, a, b = heads.channels(m, h, read, y)
    check(bool(active) and torch.isfinite(normalizer).all(), "failed cue")
    # Project only the n in-scope tokens. Per-position vocabulary products
    # retain the same shape as the original autoregressive reference.
    raw = [m.logits(h[:, 0, i]) for i in range(n)]
    cost = {}
    for k, term in dict(actual=a, **conditions(b, read.bias)).items():
        # Match the existing CPU scorer, including its finite-precision
        # renormalization after pooling repeated source IDs into the vocabulary.
        logits = torch.cat(
            [
                cross(z, h, read, (slice(None), 0, i), term, term)
                for i, z in enumerate(raw)
            ]
        )
        cost[k] = F.cross_entropy(logits, target, reduction="none")
    z = torch.stack([cost["actual"], cost["intermediate"]], dim=-1)
    cost["posterior"] = losses(z)
    cost["fixed"] = losses(z, fixed=True)
    regret = float(cost["posterior"].double().sum() - z.double().sum(0).amin())
    residual = abs(float(cost["posterior"].sum() - block_loss(z)))
    for name in commitment.MODES:
        term = a if name == "literal" else b
        reduced = Terms(*(t[0, 0, :n] for t in term))
        v, total = commitment.cost(
            cost["actual"],
            reduced,
            read.ids[0, 0],
            read.valid[0, 0],
            target,
            fixed=name == "fixed_commitment",
        )
        cost[name] = v
        if total is not None:
            residual = max(residual, abs(float(v.sum() - total)))
            regret = max(
                regret, float(v.double().sum() - cost["actual"].double().sum())
            )
    check(
        regret <= math.log(2) + 1.0e-4
        and residual <= 1.0e-4
        and all(torch.isfinite(v).all() for v in cost.values()),
        "invalid mixture",
    )
    return cost, regret, residual


@torch.inference_mode()
def score(m, prepared, target):
    # Finish all self-conditioned paths before the target is used.
    decoded = decode.generate(m, prepared)
    decoded.update(commitment.generate(m, prepared))
    sources, first = generate(m, prepared)
    check(
        list(sources["intermediate"]) == decoded["intermediate"]["ids"],
        "intermediate divergence",
    )
    emissions = {k: v["ids"] for k, v in decoded.items()}
    emissions.update({k: list(v) for k, v in sources.items()})
    costs, regret, residual = teacher(m, prepared, target)
    answer = target.tolist()
    outcomes = {}
    for name in NAMES:
        predicted = emissions[name][: len(target)]
        y = costs[name]
        outcomes[name] = dict(
            first=int(predicted[0] == answer[0]),
            exact=int(predicted == answer),
            first_nll=float(y[0]),
            causal_nll=float(y.double().mean()),
        )
    return dict(values=outcomes, source=first, regret=regret, residual=residual)
