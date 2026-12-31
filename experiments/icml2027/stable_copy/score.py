"""Pure scoring on original training input, no fitting or development access."""

import torch
import numpy as np

from copy_state import check, dense, extract, Record
from . import evaluate_tile, errors


@torch.inference_mode()
def observe(model, x):
    check(
        not model.training
        and model.cfg.alignment
        and model.cfg.retrieval == "lexical"
        and model.cfg.decoder == "ar"
        and model.cfg.correction == "surviving"
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and x.shape in ((1, 16384), (1, 4096))
        and ((x >= 0) & (x < model.cfg.text_vocab)).all(),
        "unexpected training input",
    )
    _, _, bank, h, terms = dense.blocks(model, x)
    read = bank[5]
    labels = x[:, -256:].view(1, 8, 32)
    ordinal = torch.arange(256).reshape_as(labels)
    values = []
    for j in range(8):
        which = (ordinal // 32) == j
        results = evaluate_tile(
            model.copy_head, model.logits(h[which]), h, read, which, labels[which]
        )
        values.append(results)
    exact, vocab, assembled, old = (
        torch.cat(part).view_as(labels) for part in zip(*values, strict=True)
    )
    ref = extract.gather(terms, read, labels, exact)
    target = model.copy_head.loss(h, read, labels, -vocab).double()
    measures = errors(ref.cost, target, assembled, old)
    data = np.stack([v[0].numpy() for v in ref]).astype("<f8", copy=False)
    Record(*data)
    return data, measures
