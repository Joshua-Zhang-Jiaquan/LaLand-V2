"""Replay true native/crop controls and qualify both single-decoder pointers at 65K."""

import numpy as np
import torch

from copy_state.dense import addresses
from confirmation_training.binding import bind
from window_gain import digest
from donor_65.members import require, REMOTE, TARGET, CROP
from .. import network, scoring


class FixedPrefix:
    """Share the actual writer only for byte-identical chronological prefixes."""

    def __init__(self, net, x):
        require(
            not net.training and x.shape == (1, CROP - TARGET),
            "incorrect writer prefix",
        )
        self.training = False
        self.cfg = net.cfg
        self.tokens = x.clone()
        self.state = net.commit(x)

    def commit(self, x):
        require(
            x.shape == self.tokens.shape
            and x.dtype == self.tokens.dtype
            and torch.equal(self.tokens, x),
            "prefix mismatch",
        )
        return self.state


def ordinary(net, x, state):
    labels = x[:, -TARGET:].reshape(1, 8, 32)
    rot = net.rotation(labels, x.size(1) - TARGET)
    plan, bank, chosen, _, _ = net.prepare(labels, rot, False, False, state)
    addresses(x, chosen, bank[5])
    hidden, _, mass = net.denoise(
        labels, labels.new_ones(labels.shape[:2]), rot, plan, bank
    )
    require(
        torch.isfinite(mass).all() and torch.isfinite(hidden).all(),
        "invalid ordinary state",
    )
    pack = network.Evidence(
        labels,
        hidden,
        hidden,
        bank[5],
        bank[5],
        labels.new_zeros((1, 8), dtype=torch.bool),
        chosen,
        chosen,
    )
    terms = net.copy_head.terms(hidden, bank[5])
    raw = scoring.scores(net, pack, terms, terms)
    require(np.array_equal(raw[0], raw[1]), "ordinary path mismatch")
    return raw[[0, 2]]


def routing(redirect, native, primary):
    require(
        native.shape == primary.shape == (1, 8, 2) and len(redirect) == 8,
        "ordered pages",
    )
    return digest([redirect, native.tolist(), primary.tolist()])


def measured(writer, cued, merged, *, audit):
    observed = []

    def capture(*args, **kwargs):
        item = network.encode(*args, **kwargs)
        observed.append(
            routing(item.redirected[0].tolist(), item.native_pages, item.primary_pages)
        )
        return item

    # Bind only the top-level encode to record the exact addresses returned to the reference.
    call = bind(scoring.score.__wrapped__, encode=capture)
    raw, proof = call(writer, cued, merged, audit=audit)
    require(len(observed) == 1, "unobserved or duplicated pointer")
    return raw, dict(proof, routing=observed[0])


@torch.inference_mode()
def pair(net, cued, docs, q):
    require(q in range(20) and len(docs) == 40, "not a reciprocal pair")
    evidence = []
    output = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for index in (q * 2, q * 2 + 1):
            x = torch.from_numpy(docs[index].astype(np.int64))[None]
            short = x[:, REMOTE:]
            crop = ordinary(net, short, net.commit(short[:, :-TARGET]))
            worlds = []
            for swap in (0, 1):
                other = torch.from_numpy(docs[index ^ swap][:REMOTE].astype(np.int64))[
                    None
                ]
                merged = torch.cat((other, short), dim=1)
                writer = FixedPrefix(net, merged[:, :-TARGET])
                main, report = measured(writer, cued, merged, audit=q in (0, 10))
                native = ordinary(net, merged, writer.commit(merged[:, :-TARGET]))
                evidence.append(report)
                worlds.append(np.concatenate((main, native, crop)))
                del writer
            output.append(np.stack(worlds))
    return np.stack(output), evidence
