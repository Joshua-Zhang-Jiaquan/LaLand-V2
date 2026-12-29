"""Rebuild frequency features from the committed IDs and the raw protected pair."""

import numpy as np
import torch

from chain_dev.mix import Mass
from data import check
from guarded_counts.score import variants
from prefix_counts import address, counter


def features(ids, pairs, pages):
    # The caller passes one whole aligned row. Only the clean prefix through
    # the previous block is visible at each lookup.
    check(
        ids.ndim == 1
        and len(ids) in (4096, 16384)
        and pairs.shape == (8, 2)
        and pages.shape == (8, 32),
        "wrong scoring row",
    )
    table = counter.Prefix()
    result = []
    for k, cut in enumerate(range(len(ids) - 256, len(ids), 32)):
        prefix = ids[:cut]
        table.append(prefix[table.size :])
        observation = (prefix[-16:], pages[k].reshape(2, 16), pairs[k])
        result.append(table.read(prefix, observation))
    return result


def adjusted(seq, index, ready, reader):
    """Use the same 16 queries in the frozen reader without a second historical search."""
    cap = seq.shape[-1]
    check(
        seq.shape == (2, cap)
        and ready.pair.shape == (2, 8, 2)
        and index % 2 == 0
        and 0 <= index <= 254,
        "paired documents expected",
    )
    raw = ready.prepared[2][5].ids
    exposures = []
    for j in (0, 1):
        exposures.extend(features(seq[j].numpy(), ready.pair[j].numpy(), raw[j].numpy()))
    with torch.autocast("cpu", enabled=False):

        class PerDocument:
            count = 0

            def permutation(self, values):
                if self.count % 8 == 0:
                    self.rng = np.random.Generator(
                        np.random.PCG64([26011, cap, index + self.count // 8])
                    )
                self.count += 1
                return self.rng.permutation(values)

        shuffle = PerDocument()
        block = address.prepare(exposures, reader, shuffle)
        check(shuffle.count == 16, "permutation count")
        check(
            torch.equal(block.ids, ready.mass.ids)
            and torch.equal(block.original, ready.top.flatten(0, 1))
            and torch.equal(block.weights / block.scale[..., None], ready.mass.value),
            "original shared address mismatch",
        )
        arms, counts = variants(block, audit=True)
        accepted = {
            k: Mass(block.ids, arms[k] / block.scale[..., None]) for k in ("guarded", "shuffle")
        }
        for k, item in accepted.items():
            check(
                torch.allclose(item.total(), ready.mass.total(), atol=2e-14, rtol=0),
                "copied mass changed",
            )
    return dict(original=ready.mass, **accepted), counts
