"""Audit the one-row implementation against stored projections and offline probabilities."""

import numpy as np

from confirmation_training.binding import bind
from sketch_clock import rows
from sketch_shared import storage
from sketch_stream import audit
from sketch_trial.projection import require

from .batch import Panel
from .online import LONG, N, PATHS, PROMPT, Reader

# Validate the combined capacity independently of both live Reader implementations.
_search = bind(audit._search, SHORT=N)
EMPTY = np.broadcast_to(np.uint64(0), (LONG,))


def check_step(step, panel, i):
    """Inspect saved proposals and distributions without disclosing any labels."""
    require(isinstance(panel, Panel) and type(i) is int and 0 <= i < N,
            "invalid comparison")
    expected = PATHS if i else ("GL",)
    require(tuple(step.laws) == expected and tuple(step.searches) == expected[:4]
            and step.key == panel.codes[i], "different online paths or key")
    if i:
        require(step.second == panel.revised[i], "wrong refined query")
        audit._composition(step, panel, i)
    else:
        require(step.second is None and step.composition is None
                and panel.codes[0] == panel.revised[0], "unexpected initial feedback")
    for name, q in step.searches.items():
        require(q.law is step.laws[name], "detached component")
        _search(q, panel.addresses[name], panel.proposals[name],
                EMPTY if name == "GL" else panel.codes, i)
    largest = max(audit._row(f, panel.forecasts[name], i) for name, f in step.laws.items())
    if not i:
        # GL carries 40 actual features, already checked above. Composition has
        # a single zero placeholder. Compare supports, scores and laws directly.
        f = step.laws["GL"]
        n = len(f.listed)
        for name in ("GS", "GF", "GR"):
            q = panel.forecasts[name]
            require(q._batch.ptr[1] == n, "different initial support")
            audit._exact(q._batch.X[:n], np.zeros((n, 1), np.float32))
            for key in ("words", "logp", "_top", "_high", "_other", "_other_lp"):
                k = n if key in ("words", "logp") else 1
                audit._exact(getattr(f._batch, key), getattr(q._batch, key)[:k])
            for key in ("listed", "delta", "pred", "residual", "adjustment", "scale", "logz"):
                k = n if key in ("listed", "delta") else 1
                a, b = getattr(f, key), getattr(q, key)[:k]
                if key == "pred":
                    audit._exact(a, b)
                else:
                    largest = max(largest, audit._error(a, b))
    return largest


def replay(words, states, trace, transform, weights, panel, *, fast):
    """Commit accepted IDs chronologically. Only the auditor sees the offline panel."""
    require(words.shape == (LONG,) and words.dtype == np.uint32
            and states.shape == (N, 640) and type(fast) is bool,
            "expected 16K IDs and only 256 continuation states")
    resolver = rows.TraceMap(trace, words[:PROMPT])
    nll, hit, clipped = np.empty(N), np.empty(N, bool), np.empty(N, bool)
    worst = 0.
    size = storage(LONG, N)
    with Reader(transform, weights, fast=fast) as reader:
        reader.prefill(words[:PROMPT])
        require(reader.nbytes == size == 7295576, "different index budget")
        for i in range(N):
            t = PROMPT + i
            require(reader.position == t and reader.pending is None, "misaligned cursor")
            f = reader.forecast(states[i:i+1], resolver.row(trace, i))
            step = reader.pending
            require(f is step.laws["GR" if i else "GL"], "wrong active law")
            worst = max(worst, check_step(step, panel, i))
            y = trace["y"][i:i+1].astype(np.int32, copy=False)
            token = int(words[t])
            require(int(y[0]) == token, "different accepted ID")
            observed = f.observe(y, trace["target"][i:i+1])
            nll[i], hit[i], clipped[i] = observed.nll[0], observed.hit[0], observed.clipped[0]
            reader.accept(token)
            resolver.accept(trace, token, t, i == N-1)
        require(reader.position == LONG and reader.pending is None and reader.nbytes == size,
                "incomplete continuation")
    require(reader.nbytes == 0, "active index after close")
    control = panel.forecasts["GR"].observe(trace["y"].astype(np.int32), trace["target"])
    audit._exact(hit, control.hit)
    audit._exact(clipped, control.clipped)
    error = audit._error(nll, control.nll)
    return dict(index_bytes=size, predictions=N, original_keys=N, second_queries=N-1,
                law_error=worst, loss_error=error)
