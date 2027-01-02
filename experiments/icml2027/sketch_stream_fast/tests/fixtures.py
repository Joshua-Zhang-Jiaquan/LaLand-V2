"""Synthetic inputs with no fitted reader, corpus, model or external files."""

import numpy as np

from sketch_clock.tests.generated import trace
from sketch_index import VOCAB
from sketch_stream import CUT, LONG, N, PROMPT, SHORT
from sketch_stream.tests.test_stream import generated
from sketch_trial.projection import Transform


def compact():
    """Frozen public duplicate, clipping, first occurrence and tie fixture."""
    return generated()[:-1]


def wide():
    """Many distinct semantic hits and an early lexical hit absent from the crop."""
    rng = np.random.default_rng(916201)
    words = rng.integers(0, 512, LONG, dtype=np.uint32)
    words[107:115] = words[PROMPT-8:PROMPT]
    words[115] = words[PROMPT] = 512
    words[PROMPT+30:PROMPT+35] = np.arange(513, 518)
    words[-1] = 519
    assert 512 not in words[CUT:PROMPT]
    # A negative center biases address bits and increases bucket occupancy
    # without repeating entire states across all eight semantic tables.
    h = rng.standard_normal((SHORT, 640), dtype=np.float32)
    bits = (h.view(np.uint32) >> 16).astype(np.uint16)
    del h
    scores = rng.standard_normal((N, 520))
    scores[:2] = 0.
    scores -= np.log(np.exp(scores).sum(axis=1))[:, None]
    transform = Transform(np.full(64, -23.), np.full(64, 96.), np.linspace(.3, .8, VOCAB))
    weights = {k: rng.normal(scale=.21, size=40) for k in "LSFR"}
    return words, bits, trace(words, scores), transform, weights
