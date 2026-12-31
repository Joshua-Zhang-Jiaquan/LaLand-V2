"""Frozen-reader intervention. A remote state is shared by two independent tails."""

import torch
from torch.nn import functional as F

from copy_state.dense import addresses
from remote_cues import intervention
from .members import require, SHORT, REMOTE, CROP, TARGET


def read(m, x, prefix, force=None, disable=False):
    labels = x[:, -TARGET:].reshape(1, -1, 32)
    opts = {}
    if force is not None:
        opts["force"] = force
    if disable:
        opts["no_linear"] = True
    rot = m.rotation(labels, x.size(1) - TARGET)
    plan, bank, chosen, _, _ = m.prepare(
        labels, rot, False, False, prefix, diagnostics=opts
    )
    addresses(x, chosen, bank[5])
    require(force is None or torch.equal(chosen, force), "address mismatch")
    if disable:
        require(
            not bank[0].count_nonzero() and not bank[4].count_nonzero(),
            "residual global state",
        )
    h, _, mass = m.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    require(torch.isfinite(mass).all(), "invalid background")
    if disable:
        # Match the tile shape of the live and pointer-off comparisons.
        loss = torch.cat(
            [
                F.cross_entropy(m.logits(v), y, reduction="none")
                for v, y in zip(
                    h.flatten(0, 2).split(64), labels.flatten().split(64), strict=True
                )
            ]
        )
        return loss
    raw = intervention.losses(
        m, h, bank, labels, torch.ones((1, TARGET // 32), dtype=torch.bool)
    )
    support = (bank[5].ids == labels[:, :, :1]).any(-1).flatten()
    return chosen, raw.reshape(-1, 2).T.contiguous(), support


def local(m, x):
    prefix = m.commit(x[:, :-TARGET])
    near, short, support = read(m, x, prefix)
    zero = read(m, x, prefix, near, True)
    return near, short, support, zero


def longer(m, x, shared, near, *, audit=False):
    prefix = m.commit(x[:, REMOTE:-TARGET], state=shared)
    chosen, long, support = read(m, x, prefix)
    if audit:
        direct = m.commit(x[:, :-TARGET])
        raw = read(m, x, direct)
        require(
            all(
                torch.equal(v, w)
                for v, w in zip(raw, (chosen, long, support), strict=True)
            ),
            "staged prefill mismatch",
        )
        del direct, raw
    translated = near + REMOTE // 16
    replaced = (translated != chosen).any(-1).flatten()
    if replaced.any():
        _, counter, _ = read(m, x, prefix, translated)
        keep = ~replaced.repeat_interleave(32)
        require(
            torch.equal(counter[:, keep], long[:, keep]),
            "changed unmodified predictions",
        )
    else:
        counter = long
    zero = read(m, x, prefix, translated, True)
    return torch.cat((long, counter, zero[None]), 0), torch.stack((replaced, support))


@torch.inference_mode()
def score(m, x, *, audit=False):
    require(
        not m.training
        and m.cfg.correction == "surviving"
        and m.cfg.retrieval == "lexical"
        and m.cfg.alignment
        and m.cfg.location == "local"
        and m.cfg.decoder == "ar"
        and x.shape == (2, CROP)
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and ((0 <= x) & (x < m.cfg.text_vocab)).all(),
        "incorrect model or pair",
    )
    tails = [x[i : i + 1, -SHORT:] for i in (0, 1)]
    short = [local(m, t) for t in tails]
    # Index by target, then by whether the remote prefix is donated.
    output = [[None, None], [None, None]]
    for source in (0, 1):
        pre = x[source : source + 1, :REMOTE]
        shared = m.commit(pre)
        for dest in (source, 1 - source):
            changed = int(source != dest)
            full = torch.cat((pre, tails[dest]), dim=1)
            output[dest][changed] = longer(
                m, full, shared, short[dest][0], audit=audit and source == dest == 0
            )
        del shared
    result = []
    for k, (_, s, support, z) in enumerate(short):
        values = torch.cat([s, z[None], output[k][0][0], output[k][1][0]], 0)
        flags = torch.cat([support[None], output[k][0][1], output[k][1][1]], 0)
        require(
            values.shape == (13, 256)
            and flags.shape == (5, 8)
            and torch.isfinite(values).all()
            and (values >= 0).all(),
            "invalid donor result",
        )
        result.append((values.numpy(), flags.numpy()))
    return result
