"""Generated full-vocabulary check of FP32 cross-entropy reduction and mixture precision."""

import math

import torch
from torch.nn import functional as F

from chain_dev import mix, generate
from .answers import SANITY
from evidence_guard.gate import require


@torch.inference_mode()
def check():
    vocab = 248070
    target = torch.tensor([0])
    ids = torch.arange(32).reshape(1, 32)
    value = torch.zeros((1, 4, 32), dtype=torch.double)
    value[0, 0, 0] = 0.9
    mass = mix.Mass(ids, value)
    out = {}
    for dtype in (torch.float32, torch.float64):
        logits = torch.zeros((1, vocab), dtype=dtype)
        logits[0, 0] = 16.0
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = logits.log_softmax(-1)
            prediction = generate.augmented(logits, mass, target)
            native = float(F.cross_entropy(logits, target))
            observed = float(F.cross_entropy(prediction, target))
            expected = -math.log(0.55 * math.exp(-native) + 0.45)
        out[str(dtype)] = dict(
            measured=observed, from_native_ce=expected, absolute_difference=abs(observed - expected)
        )
    require(
        out["torch.float64"]["absolute_difference"] < 1e-9
        and out["torch.float32"]["absolute_difference"] < SANITY,
        "unexpected numerical drift",
    )
    return dict(vocabulary=vocab, peak_logit=16, pressure=0.9, results=out)
