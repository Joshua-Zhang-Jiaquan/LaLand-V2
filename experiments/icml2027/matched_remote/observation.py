"""Reuse the F2 reader and its ordered interventions on an aligned 524K pair."""

from hashlib import sha256

import torch

from confirmation_training.binding import bind
from cycle_four.model import ResidualReader
from donor_65.members import require
from donor_65.score import read
from scope_pages import from_diagnostics
from source_131 import observation as original

from . import GUARD, LENGTH, SHORT, TARGETS

# The parent measure still checks the real 256-position writer window.
history = bind(original.history, GUARD=GUARD)
_EDIT = 3 * 32 + 11


class _Probe:
    """Inspect one native read without changing model dispatch or retaining logits."""

    def __init__(self, net, length, offset, expected, *, check_scores):
        self.net = net
        self.query = (length - TARGETS) // 16
        self.start = offset // 16
        self.expected = expected
        self.checked = False
        self.scores = sha256() if check_scores else None
        self.seen = 0

    def __getattr__(self, name):
        return getattr(self.net, name)

    def prepare(self, *args, diagnostics, **kwargs):
        require(not self.checked and not diagnostics, "expected one ordinary lexical query")
        result = self.net.prepare(*args, diagnostics=diagnostics, **kwargs)
        full, local = from_diagnostics(diagnostics, offset=self.query, start=self.start)
        require(
            torch.equal(full, result[2])
            and torch.equal(local[:, : self.expected.size(1)], self.expected),
            "changed native or translated crop order",
        )
        self.checked = True
        return result

    @property
    def copy_head(self):
        return self

    def combine(self, raw, hidden, bank, selected):
        combined = self.net.copy_head.combine(raw, hidden, bank, selected)
        if self.scores is not None:
            positions = torch.arange(TARGETS).reshape_as(selected)
            require(
                raw.shape == combined.shape == (64, self.net.cfg.text_vocab)
                and torch.equal(positions[selected], torch.arange(self.seen, self.seen + 64)),
                "unexpected vocabulary tile",
            )
            n = max(0, min(64, _EDIT + 1 - self.seen))
            if n:
                for values in (raw, combined):
                    part = values[:n].contiguous().view(torch.uint8)
                    self.scores.update(memoryview(part.numpy()))
            self.seen += 64
        return combined


def _primary(model, view, prefix, offset, force, mutate):
    probe = _Probe(model, view.size(1), offset, force, check_scores=mutate)
    result = read(probe, view, prefix)
    require(probe.checked, "missing lexical order")
    if mutate:
        # The prediction at the first edit must be unchanged. Its loss may change.
        altered = view.clone()
        future = altered[:, -TARGETS + _EDIT :]
        future.copy_((future + 1) % model.cfg.text_vocab)
        stop = _EDIT // 32 + 1
        other = _Probe(model, view.size(1), offset, force[:, :stop], check_scores=True)
        pages, nll, _ = read(other, altered, prefix)
        require(
            other.checked
            and probe.seen == other.seen == TARGETS
            and other.scores.digest() == probe.scores.digest()
            and torch.equal(pages[:, :stop], result[0][:, :stop])
            and torch.equal(nll[:, :_EDIT], result[1][:, :_EDIT]),
            "current or future target changed its causal prefix",
        )
    return result


@torch.inference_mode()
def _paired(model, x, *, tail, audit):
    require(
        type(audit) is bool
        and torch.get_num_threads() == 1
        and model.bos.device.type == "cpu"
        and isinstance(model.refiner, ResidualReader)
        and original.GUARD == 256
        and original.TARGETS == TARGETS,
        "single-threaded CPU F2 reader required",
    )
    seen = 0

    def full_view(net, view, state, force, verify, offset):
        nonlocal seen
        require(
            force.shape == (1, 8, 2) and offset == x.size(1) - tail and verify is audit,
            "changed paired schedule",
        )
        mutate = audit and seen == 0
        if mutate:
            require(torch.equal(view, x[:1]), "expected first unexchanged recipient")

        def inspect(reader, inputs, prefix):
            nonlocal seen
            if reader is not net:  # native's independent one-round controls
                return read(reader, inputs, prefix)
            seen += 1
            return _primary(net, inputs, prefix, offset, force, mutate)

        native = bind(original.native, read=inspect)
        score = bind(original.full_view, GUARD=GUARD, native=native)
        return score(net, view, state, force, verify, offset)

    run = bind(
        original.measure.__wrapped__,
        LENGTH=LENGTH,
        SHORT=SHORT,
        history=history,
        full_view=full_view,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        result = run(model, x, tail=tail, audit=audit)
    require(seen == 4, "incomplete ordered comparison")
    return result


def measure(model, x, *, audit=False):
    """Return per-direction losses, region and packet flags, and ordered absolute page IDs."""
    require(
        isinstance(x, torch.Tensor) and x.shape == (2, LENGTH),
        "expected one full 524K reciprocal pair",
    )
    return _paired(model, x, tail=SHORT, audit=audit)
