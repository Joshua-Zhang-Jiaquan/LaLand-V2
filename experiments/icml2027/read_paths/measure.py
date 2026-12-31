"""Isolate second-call residual gates on a private inference model. No change to weights."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.nn import functional as F

from copy_state import dense, extract
from cycle_four.model import ResidualReader
from donor_65.members import require
from source_far.observation import First
from stable_copy import LIMIT, combine, select

from . import LENGTHS, PATHS


class View(NamedTuple):
    pages: torch.Tensor
    read: tuple
    h: torch.Tensor
    terms: tuple


@contextmanager
def mask_second(model, subset):
    require(
        type(subset) is int
        and 0 <= subset < 8
        and not model.training
        and type(model.refiner) is ResidualReader
        and torch.is_inference_mode_enabled(),
        "expected a private F2 inference model and one mask",
    )
    gates = model.refiner.gates
    require(not gates._forward_hooks, "preexisting gate hooks")
    calls = 0

    def mask(layer, args, out):
        nonlocal calls
        calls += 1
        require(
            layer is gates
            and calls <= 2
            and out.shape == (1, 8, 32, 3)
            and torch.isfinite(out).all(),
            "unexpected gate call",
        )
        if calls == 2 and subset != 7:
            active = out.new_tensor([bool(subset & b) for b in PATHS], dtype=torch.bool)
            return out.masked_fill(~active, -torch.inf)
        return out

    handle = gates.register_forward_hook(mask)
    try:
        yield
        require(calls == 2, "only a whole residual update can be decomposed")
    finally:
        handle.remove()


def view(model, ids, prefix, subset=None):
    def run():
        _, pages, bank, h, terms = dense.blocks(model, ids, prefix)
        return View(pages, bank[5], h, terms)

    if subset is None:
        return run()
    with mask_second(model, subset):
        return run()


def check_equal(a, b):
    require(
        all(
            torch.equal(x, y)
            for x, y in zip(
                (a.pages, *a.read, a.h, *a.terms),
                (b.pages, *b.read, b.h, *b.terms),
                strict=True,
            )
        ),
        "full or empty subset failed its independent reference",
    )


def verify_path(base, trial, pointer_reference):
    require(
        torch.equal(base.pages, trial.pages)
        and all(
            torch.equal(getattr(base.read, k), getattr(trial.read, k))
            for k in ("ids", "keys", "recent", "valid")
        )
        and torch.equal(trial.read.bias, pointer_reference.read.bias),
        "changed ordered page, address content or pointer correction",
    )


def check_future(model, ids, prefix, subset, ref):
    for cut in (0, 11):
        changed = ids.clone()
        tail = changed[:, -256 + cut :]
        tail.add_(1).remainder_(model.cfg.text_vocab)
        probe = view(model, changed, prefix, subset)
        require(
            torch.equal(probe.pages[:, 0], ref.pages[:, 0])
            and all(
                torch.equal(x[:, 0, : cut + 1], y[:, 0, : cut + 1])
                for x, y in zip(
                    (probe.h, *probe.terms), (ref.h, *ref.terms), strict=True
                )
            ),
            "future token entered an earlier prediction",
        )


def evaluate(model, pair, y, *, audit, native):
    """The pointer bias reaches only the mixing head. Share its vocabulary projection."""
    a, b = pair
    require(torch.equal(a.h, b.h), "pointer correction changed decoder features")
    ordinal = torch.arange(256).view_as(y)
    vocab = []
    legacy = []
    complete = [[], []]
    for start in range(0, 256, 64):
        choose = (ordinal >= start) & (ordinal < start + 64)
        targets = y[choose]
        logits = model.logits(a.h[choose])
        require(torch.isfinite(logits).all(), "nonfinite vocabulary")
        logp = select(logits.double().log_softmax(-1), targets)
        vocab.append(logp)
        if native:
            combined = model.copy_head.combine(logits, b.h, b.read, choose)
            legacy.append(
                torch.stack(
                    [
                        F.cross_entropy(v, targets, reduction="none")
                        for v in (combined, logits)
                    ]
                )
            )
            del combined
        if audit:
            for output, trial in zip(complete, pair, strict=True):
                distribution = combine(
                    model.copy_head, logits, trial.h, trial.read, choose
                )
                require(torch.isfinite(distribution).all(), "invalid mixture")
                output.append(-select(distribution.double().log_softmax(-1), targets))
                del distribution
        del logits
    logp = torch.cat(vocab).view_as(y)
    rows = []
    error = 0.0
    for output, trial in zip(complete, pair, strict=True):
        cost = extract.gather(trial.terms, trial.read, y, logp).cost.flatten()
        if audit:
            error = max(error, float((cost - torch.cat(output)).abs().max()))
            require(error < LIMIT, "independent full-vocabulary assembly mismatch")
        rows.append(torch.stack([cost, -logp.flatten()]))
    return rows, error, torch.cat(legacy, 1) if native else None


@torch.inference_mode()
def measure(model, x, *, audit=False, fixture=False):
    require(
        not model.training
        and model.cfg.rounds == 2
        and not model.cfg.hierarchy
        and model.cfg.decoder == "ar"
        and model.cfg.alignment
        and model.cfg.retrieval == "lexical"
        and model.cfg.correction == "surviving"
        and x.shape[0] == 1
        and x.ndim == 2
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and (x.shape[1] in LENGTHS if not fixture else x.shape[1] in (512, 1024))
        and ((x >= 0) & (x < model.cfg.text_vocab)).all(),
        "wrong reader or source",
    )
    prefix = model.commit(x[:, :-256])
    y = x[:, -256:].reshape(1, 8, 32)
    ordinary = view(model, x, prefix)
    first = view(First(model, "rounds"), x, prefix)
    if audit:
        check_equal(first, view(First(model, "no_feedback"), x, prefix))
    rows = [None] * 8
    error = 0.0
    legacy = None
    for j in range(4):
        pair = [view(model, x, prefix, i) for i in (j, j + 4)]
        for trial, expected in zip(pair, (first, ordinary), strict=True):
            verify_path(ordinary, trial, expected)
        if j == 0:
            check_equal(pair[0], first)
        if j == 3:
            check_equal(pair[1], ordinary)
        if audit:
            for s, trial in zip((j, j + 4), pair, strict=True):
                check_future(model, x, prefix, s, trial)
        results, gap, old = evaluate(model, pair, y, audit=audit, native=j == 3)
        if old is not None:
            legacy = old
        error = max(error, gap)
        rows[j], rows[j + 4] = results
    out = torch.stack(rows)
    require(
        out.shape == (8, 2, 256)
        and out.dtype == torch.float64
        and torch.isfinite(out).all()
        and out.min() >= 0
        and legacy.shape == (2, 256)
        and legacy.dtype == torch.float32
        and torch.isfinite(legacy).all(),
        "bad attribution records",
    )
    return out.numpy(), legacy.numpy(), error, ordinary.pages.flatten().tolist()
