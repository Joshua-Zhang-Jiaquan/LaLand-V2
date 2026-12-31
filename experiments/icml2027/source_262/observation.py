"""Single-stream paired prefill with unaltered F1/F2. Only score the final eight blocks."""

from collections import Counter

import torch

from donor_65.members import require
from donor_65.score import read
from source_far.observation import First

from .roster import TARGETS


class Meter:
    """Record committed positions and every actual suffix decoder or logits invocation."""

    def __init__(self, reader):
        self.reader = reader
        self.counts = Counter()

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def commit(self, ids, state=None):
        self.counts["committed"] += ids.numel()
        return self.reader.commit(ids, state=state)

    def denoise(self, *args, **kw):
        self.counts["decodes"] += 1
        return self.reader.denoise(*args, **kw)

    def logits(self, h):
        require(h.shape[0] == 64, "projection tile changed")
        self.counts["tiles"] += 1
        self.counts["vocab_rows"] += len(h)
        return self.reader.logits(h)


def expected(length, reads, audit):
    require(
        type(length) is int
        and length >= 4096
        and length % 256 == 0
        and type(reads) is int
        and reads in (1, 2)
        and type(audit) is bool,
        "wrong measurement geometry",
    )
    calls = reads * (3 if audit else 1) + int(audit and reads == 2)
    return dict(
        committed=(length - TARGETS) * (2 if audit else 1),
        decodes=calls,
        tiles=4 * calls,
        vocab_rows=TARGETS * calls,
    )


def score(m, x, past, *, alternate=False):
    routes, live, support = read(m, x, past)
    outputs = [live]
    if m.cfg.rounds == 2:
        first = read(First(m, "no_feedback"), x, past)
        require(
            torch.equal(routes, first[0]) and torch.equal(support, first[2]),
            "switching the second query changed candidate addresses",
        )
        outputs.append(first[1])
        if alternate:
            replay = read(First(m, "rounds"), x, past)
            require(
                all(torch.equal(a, b) for a, b in zip(first, replay, strict=True)),
                "the two ways to disable the second query disagree",
            )
    return routes, torch.stack(outputs)


@torch.inference_mode()
def measure(net, x, audit=False):
    c = net.cfg
    require(
        not net.training
        and c.rounds in (1, 2)
        and not c.hierarchy
        and c.alignment
        and c.correction == "surviving"
        and c.retrieval == "lexical"
        and c.location == "local"
        and c.decoder == "ar"
        and len(net.encoder) == 1
        and net.encoder[0].window == 256
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and x.ndim == 2
        and x.size(0) == 1
        and x.size(1) <= c.max_seq
        and bool(((0 <= x) & (x < c.text_vocab)).all()),
        "wrong reader or input",
    )
    work = expected(x.size(1), c.rounds, audit)
    m = Meter(net)
    clean = x[:, :-TARGETS]
    first = m.commit(clean[:, :4096])
    past = m.commit(clean[:, 4096:], first) if clean.size(1) > 4096 else first
    routes, losses = score(m, x, past, alternate=audit)
    require(
        losses.shape == (c.rounds, 2, TARGETS)
        and losses.dtype == torch.float32
        and bool(torch.isfinite(losses).all())
        and bool((losses >= 0).all()),
        "invalid NLL",
    )
    if audit:
        other, second = score(m, x, m.commit(clean))
        require(
            torch.equal(routes, other) and torch.equal(losses, second),
            "direct prefill mismatch",
        )
        # Change a label inside a block. Its loss and all later predictions are excluded.
        j = 161
        altered = x.clone()
        altered[:, -TARGETS + j] = (x[:, -TARGETS + j] + 1) % c.text_vocab
        pages, changed = score(m, altered, past)
        end = 1 + j // 32
        require(
            torch.equal(changed[..., :j], losses[..., :j])
            and torch.equal(routes[:, :end], pages[:, :end]),
            "an earlier prediction or block address depends on a future label",
        )
    require(dict(m.counts) == work, "unexpected model work")
    return losses.numpy(), routes[0].tolist(), work
