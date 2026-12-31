"""Recreate the native page labels and check an independent oracle on every prefix."""

from pathlib import Path

import numpy as np
import torch

from copy_state import check
from cued_gate import coverage
from donor_65.members import sha
from window_gain import digest


def fingerprint():
    return digest(
        [
            sha(Path(p))
            for p in (
                __file__,
                coverage.__file__,
                coverage.base.__file__,
                coverage._gate.__code__.co_filename,
                coverage.base._gate.__code__.co_filename,
                coverage.base.oracle.__code__.co_filename,
                coverage.base.History.read.__code__.co_filename,
            )
        ]
    )


@torch.inference_mode()
def classify(documents):
    n = len(documents)
    docs = np.asarray(documents)
    check(
        docs.shape == (n, 16384)
        and n > 0
        and docs.dtype.kind in "iu"
        and (docs >= 0).all()
        and (docs < 248070).all(),
        "bad source inventory",
    )
    pos = torch.arange(1008, 1024, 2, dtype=torch.long)
    result = np.empty((n, 8, 2), np.bool_)
    for start in range(0, n, 8):
        part = docs[start : start + 8]
        pages = torch.from_numpy(part.astype(np.int32)).view(-1, 1024, 16)
        info = {}
        native, cued = coverage.decide(pages, pos, info)
        weak = info["redirected"]
        local = info["local_pair"]
        far = (native < 768).any(-1)
        check(
            torch.equal(weak, far & ~info["remote_match"])
            and torch.equal(cued, torch.where(weak[..., None], local, native)),
            "redirected wrong addresses",
        )
        for i, row in enumerate(part):
            for j, end in enumerate(pos.tolist()):
                prior = row[: end * 16]
                a, b, c, bits, redirect = coverage._reference(prior)
                check(
                    tuple(native[i, j].tolist()) == a
                    and tuple(cued[i, j].tolist()) == b
                    and tuple(local[i, j].tolist()) == c
                    and weak[i, j].item() == bool(redirect)
                    and all(0 <= p < end - 1 for p in (*a, *b, *c))
                    and far[i, j].item() == bool(redirect or bits),
                    "prefix check failed",
                )
        result[start : start + len(part)] = torch.stack((far, weak), -1).numpy()
    return result
