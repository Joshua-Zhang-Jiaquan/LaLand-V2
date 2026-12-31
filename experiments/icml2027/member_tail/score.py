"""Directly score native, local and cued addresses at a fixed 16K writer."""

import torch

from cued_gate.development import classify
from donor_65.score import read
from .panel import WIDTH, TARGET, require


def scalar_choice(x, native, local):
    result = []
    for i, (pair, backoff) in enumerate(
        zip(native[0].tolist(), local[0].tolist(), strict=True)
    ):
        end = WIDTH - TARGET + 32 * i
        # With no future input the whole rule works on immutable lists.
        prefix = x[0, :end].tolist()
        recent = prefix[-16:]
        long_keys = {tuple(recent[k : k + 8]) for k in range(9)}
        pages = [prefix[p * 16 : p * 16 + 16] for p in pair if p < (WIDTH - 4096) // 16]
        accepted = any(
            page[k : k + 4] == recent[-4:] for page in pages for k in range(12)
        ) or any(
            tuple(page[k : k + 8]) in long_keys for page in pages for k in range(8)
        )
        result.append(pair if not pages or accepted else backoff)
    return native.new_tensor([result])


@torch.inference_mode()
def score(net, variant, x):
    require(
        x.shape == (1, WIDTH) and not net.training and not variant.training,
        "wrong member",
    )
    short = x[:, -4096:]
    short_state = net.commit(short[:, :-TARGET])
    near, s, _ = read(net, short, short_state)
    translated = near + (WIDTH - 4096) // 16
    prefix = net.commit(x[:, :-TARGET])
    native, l, _ = read(net, x, prefix)
    _, c, _ = read(net, x, prefix, translated)
    pair, g, _ = read(variant, x, prefix)
    group, extended = classify(x, native)
    gate = (group == 2) & ~extended
    require(
        torch.equal(pair, torch.where(gate[..., None], translated, native))
        and torch.equal(pair, scalar_choice(x, native, translated)),
        "wrong causal gate",
    )
    equal = (native == translated).all(-1).flatten().repeat_interleave(32)
    require(torch.equal(l[:, equal], c[:, equal]), "different shared pages")
    mix = torch.where(gate.reshape(1, 8).repeat_interleave(32, -1), c, l)
    require(torch.equal(mix, g), "direct gate differs from intervention")
    values = torch.stack((s, l, c, g))
    require(
        values.shape == (4, 2, 256)
        and torch.isfinite(values).all()
        and (values >= 0).all(),
        "bad likelihoods",
    )
    return values.numpy(), gate[0].tolist()
