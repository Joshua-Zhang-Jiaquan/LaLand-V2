"""Frozen S30 plan contrasts and the separately trained S29 ordinary-text anchor."""

import torch
from torch.nn import functional as F

from architecture import Model
from confirmation_training.binding import bind
from data import check
from evaluation import development as dev
from loop_effect import scoring as loop
from . import view

LENGTHS = loop.LENGTHS
DIAGNOSTICS = loop.DIAGNOSTICS


def _flat(model, *, recurrent):
    check(
        type(model) is Model
        and not any(m.training for m in model.modules())
        and all(
            p.is_cpu and p.dtype == torch.float32 and not p.requires_grad
            for p in (*model.parameters(), *model.buffers())
        )
        and (
            not torch.is_autocast_enabled("cpu")
            or torch.get_autocast_dtype("cpu") == torch.bfloat16
        ),
        "expected a frozen CPU model in FP32 or BF16 autocast",
    )
    c = model.cfg
    check(
        c.decoder == "ar"
        and not c.hierarchy
        and not len(model.encoder)
        and c.retrieval == "lexical"
        and c.supervision == "none"
        and c.memory == "additive"
        and c.correction == "surviving"
        and c.adjusted
        and c.copy_dim == 64
        and model.copy_head is not None
        and c.tied
        and c.location == "local"
        and c.rounds == (2 if recurrent else 1)
        and c.refinement == ("deterministic" if recurrent else "none")
        and (model.refiner is not None) == recurrent,
        "expected the S30 flat AR loop" if recurrent else "expected the S29 flat AR anchor",
    )


def forced(model, parts, target, predicted, first):
    """Score after all four arms finish greedy decoding. Native AR shifts inputs internally."""
    check(
        model.cfg.decoder == "ar"
        and predicted.shape == (4,)
        and first.shape == (1, model.cfg.text_vocab)
        and torch.equal(first.argmax(-1), predicted[:1]),
        "inconsistent greedy first slot",
    )
    observed = target.new_full((1, 1, 32), model.cfg.mask_id)
    time = observed.new_ones((1, 1))
    logits = [first]
    for k in range(1, len(target)):
        observed[0, 0, k - 1] = target[k - 1]
        h, _, _ = model.denoise(observed, time, *parts)
        logits.append(dev.slot_logits(model, h, parts[2], (slice(None), 0, k)))
    ce = F.cross_entropy(torch.cat(logits), target, reduction="none")
    check(bool(torch.isfinite(ce).all() and (ce >= 0).all()), "invalid causal loss")
    hit = int(predicted[0] == target[0])
    exact = int(torch.equal(predicted[: len(target)], target))
    check(exact <= hit, "greedy exact requires the first ID")
    return dict(loss=float(ce.double().sum()), first=hit, exact=exact), ce


def _ordinary(model, seq, *, verify):
    # The S29 anchor always uses the native function, including its 64-slot copy chunks.
    rows = dev.score_suffix(model, seq, suffix=256)
    check(len(rows) == 2 and all("masked" not in row for row in rows), "expected two AR rows")
    return [dict(loss=row["nll"] * 256, first=row["first"] * 8) for row in rows]


# The original mixed-decoder helpers choose AR via model.cfg.decoder. Keep their
# paired roster, causal page checks, native comparisons and target exposure order.
inputs = bind(loop.inputs, view=view)
natural = bind(loop.natural, inputs=inputs)
answer = bind(loop.answer, inputs=inputs, forced=forced)
_text = bind(loop.text.__wrapped__, natural=natural)
_anchor = bind(loop.text.__wrapped__, natural=_ordinary)
_document = bind(loop.document.__wrapped__, answer=answer)
_single = bind(loop.single.__wrapped__, answer=answer)


@torch.inference_mode()
def text(model, docs, d, j, n):
    _flat(model, recurrent=True)
    return _text(model, docs, d, j, n)


@torch.inference_mode()
def baseline(model, docs, d, j, n):
    _flat(model, recurrent=False)
    return _anchor(model, docs, d, j, n)


@torch.inference_mode()
def document(model, info, tokens, annotations):
    _flat(model, recurrent=True)
    return _document(model, info, tokens, annotations)


@torch.inference_mode()
def single(model, doc, d, j):
    _flat(model, recurrent=True)
    return _single(model, doc, d, j)
