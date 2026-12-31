"""Inference-only edge interventions on state_loop's tied transition."""

from copy import copy as shallow_copy

import torch
from torch import nn

from evaluation.development import _block_scores
from iterative.reader import feedback_enabled
from state_loop.model import StateReader

MODES = ("native", "reset", "skip_only")


def _check(model):
    c = model.cfg
    if (
        type(model.refiner) is not StateReader
        or model.refiner.cfg != c
        or c.rounds not in (1, 2)
        or c.query_mode != "fixed"
        or c.hierarchy
        or not c.alignment
        or len(model.refiner.cells) != 1
        or any(module.training for module in model.modules())
    ):
        raise ValueError("use an unwrapped P1, P2, D1 or D2 in evaluation mode")


class _InitialInput(nn.Module):
    """Per-prepare proxy. The native transition still performs its full skip update."""

    def __init__(self, cell):
        super().__init__()
        self.original = cell
        self.training = False
        self.calls = 0

    def forward(self, state, condition, angle):
        if not self.calls:
            self.initial = state
            self.condition = condition
        if self.calls >= 2 or condition is not self.condition or not feedback_enabled.get():
            raise RuntimeError("expected one fixed read and an intact skip path")
        self.calls += 1
        return self.original(self.initial, condition, angle)


def _replace_child(parent, name, child):
    # PyTorch's shallow copy shares the child registry. Replace the mapping on the
    # private copy before substituting anything. Never rebind a live submodule.
    view = shallow_copy(parent)
    view._modules = {**parent._modules, name: child}
    return view


@torch.no_grad()
def prepare(model, blocks, rot, *, mode, past=None, seeds=None, read_only=False):
    """Like model.prepare with no training labels, no teacher and the model's own depth.

    All three paths use the original StateReader.forward. Reset goes through
    the model's existing no_feedback diagnostic and its scoped ContextVar.
    The skip-only view and its captured initial tensor live for one call.
    """
    _check(model)
    if mode not in MODES:
        raise ValueError("unregistered state intervention")
    active = model
    if mode == "skip_only":
        reader = model.refiner
        proxy = _InitialInput(reader.cells[0])
        cells = _replace_child(reader.cells, "0", proxy)
        active = _replace_child(model, "refiner", _replace_child(reader, "cells", cells))
    result = active.prepare(
        blocks,
        rot,
        training_labels=False,
        past=past,
        seeds=seeds,
        read_only=read_only,
        diagnostics={"no_feedback": True} if mode == "reset" else None,
    )
    if mode == "skip_only" and proxy.calls != model.cfg.rounds:
        raise RuntimeError("unexpected state transition count")
    return result


@torch.no_grad()
def score_suffix(model, seq, *, suffix=256, seeds=None, copy=True):
    """Return per-target NLLs [batch, suffix] for each mode on one shared prefill."""
    _check(model)
    if not (
        seq.ndim == 2
        and seq.dtype == torch.long
        and seq.device == model.bos.device
        and len(seq) > 0
        and type(copy) is bool
        and type(suffix) is int
        and 32 <= suffix < seq.size(1) <= model.cfg.max_seq
        and suffix % 32 == seq.size(1) % 32 == 0
        and (seq >= 0).all()
        and (seq < model.cfg.text_vocab).all()
    ):
        raise ValueError("expected aligned clean text with a nonempty prefix and suffix")
    start = seq.size(1) - suffix
    past = model.commit(seq[:, :start], seeds=seeds)
    x = seq[:, start:].reshape(len(seq), -1, 32)
    rot = model.rotation(x, start)
    result = {}
    reference = None
    for mode in MODES:
        plan, bank, pages = prepare(model, x, rot, mode=mode, past=past, seeds=seeds)[:3]
        # Compare the exact bank, page IDs, projected copy keys, masks, pointer
        # bias and alignment history. Final hidden-dependent logits can differ.
        evidence = (pages, *bank[:5], *bank[5])
        if reference is None:
            reference = evidence
        elif not all(torch.equal(a, b) for a, b in zip(reference, evidence, strict=True)):
            raise RuntimeError("the intervention changed the prefix read")
        h = model.denoise(x, x.new_ones(x.shape[:2]), rot, plan, bank)[0]
        loss = _block_scores(model, h, x, bank, copy=copy)[0].reshape(len(seq), suffix)
        if not torch.isfinite(loss).all():
            raise ValueError("nonfinite suffix loss")
        if model.cfg.rounds == 1 and mode != "native" and not torch.equal(loss, result["native"]):
            raise RuntimeError("one-step intervention must be null")
        result[mode] = loss
    return result


def decompose(losses):
    """Ordered NLL differences. Positive means that enabling the path helps."""
    if set(losses) != set(MODES):
        raise ValueError("need all three paired scores")
    native, reset, skip = (losses[k].double() for k in MODES)
    if not (
        native.shape == reset.shape == skip.shape
        and native.numel() > 0
        and all(torch.isfinite(x).all() and (x >= 0).all() for x in (native, reset, skip))
    ):
        raise ValueError("unmatched or invalid scores")
    return dict(feedback=skip - native, skip=reset - skip, total=reset - native)
