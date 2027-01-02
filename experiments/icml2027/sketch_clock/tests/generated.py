"""Generated miniature native vocabulary, already-computed pre-emission states."""

from hashlib import sha256

import numpy as np

from sketch_index import VOCAB
from sketch_trial.projection import Transform
from sketch_clock import LENGTH, N, PROMPT, WIDTH


def trace(words, lp):
    first = np.sort(np.unique(words[:-1], return_index=True)[1]).astype(np.int32)
    top = np.argsort(-lp, axis=1, kind="stable")[:, :16].astype(np.int32)
    values = np.take_along_axis(lp, top, axis=1)
    known = np.searchsorted(first, np.arange(PROMPT, LENGTH)).astype(np.int32)
    table = lp[:, words[first]].astype(np.float32)
    table[np.arange(len(first))[None, :] >= known[:, None]] = np.nan
    y = words[-N:].astype(np.int32)
    pred = top[:, 0].copy()
    pred[0] = lp.shape[1]-1  # tied winner absent from recorded top 16
    pred[1] = top[1, 4]       # tied winner in a different slot
    return dict(first=first, words=words[first].astype(np.int32), dictionary=table,
                nknown=known, fingerprint=sha256(words.astype("<u4").tobytes()).hexdigest(),
                top_lp=values, top_id=top, pred=pred, high=values[:, 0],
                entropy=-np.sum(np.exp(lp)*lp, axis=1), y=y, target=lp[np.arange(N), y])


def fixture():
    rng = np.random.default_rng(815011)
    words = rng.integers(0, 83, LENGTH, dtype=np.uint32)
    words[-N:-N+18] = words[200:218]
    words[-N+20:-N+40] = 4
    words[-N+47:-N+59] = np.arange(83, 95)
    words[-1] = 95
    # The state dictionary is independent of all target IDs. Repeated codes
    # force duplicates, interleaved with independent codes for sparse buckets.
    bank = rng.standard_normal((385, WIDTH), dtype=np.float32)
    bf = (bank.view(np.uint32) >> 16).astype(np.uint16)
    states = bf[rng.integers(0, len(bf), LENGTH)]
    states[-N+20:-N+40] = bf[2]
    x = rng.normal(size=(N, 96))
    x[:2] = 0.
    lp = x - np.log(np.exp(x).sum(1))[:, None]
    transform = Transform(np.zeros(64), np.full(64, 260.), np.linspace(0., 1., VOCAB))
    weights = {k: rng.normal(scale=.15, size=40) for k in "LSFR"}
    return words, states, trace(words, lp), transform, weights, lp


if __name__ == "__main__":
    import json
    from sketch_clock import measure, verify

    args = fixture()[:-1]
    for policy in "LSFR":
        run = measure(*args, policy)
        checked = verify(run, *args)
        print(json.dumps(dict(generated=True, audit=checked, unit="ns",
                              index_bytes=run.index_bytes, index_array_bytes=run.index_array_bytes,
                              fixed_bytes=run.fixed_bytes, resolver_bytes=run.resolver_bytes,
                              dictionary_bytes=run.dictionary_bytes, calls=run.calls,
                              clocks=run.clocks, zero_ticks=run.zero_ticks, totals=run.totals),
                         sort_keys=True, allow_nan=False), flush=True)
