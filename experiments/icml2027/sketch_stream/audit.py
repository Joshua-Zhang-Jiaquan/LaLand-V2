"""Independent bulk checks. No part of this file runs in a forecast."""

import numpy as np

from sketch_index import VOCAB
from sketch_intervention import crop
from sketch_local import build
from sketch_shared import storage
from sketch_trial.addresses import lookup
from sketch_trial.features import propose, revise
from sketch_trial.projection import require

from . import LONG, N, PATHS, SHORT

ATOL = 1.e-12


def _exact(a, b):
    require(a.dtype == b.dtype and np.array_equal(a, b), "different candidates or decisions")


def _error(a, b):
    require(a.dtype == b.dtype == np.float64 and a.shape == b.shape, "different law geometry")
    error = float(np.max(np.abs(a - b)))
    require(error <= ATOL, "forecast outside tolerance")
    return error


def _row(law, expected, row):
    actual, ref = law._batch, expected._batch
    a, z = ref.ptr[row:row+2]
    _exact(actual.ptr, np.array([0, z-a], np.int32))
    for field in ("words", "logp", "X"):
        _exact(getattr(actual, field), getattr(ref, field)[a:z])
    for field in ("_top", "_high", "_other", "_other_lp"):
        _exact(getattr(actual, field), getattr(ref, field)[row:row+1])
    _exact(law.pred, expected.pred[row:row+1])
    errors = []
    for field in ("delta", "listed", "residual", "adjustment", "scale", "logz"):
        part = slice(a, z) if field in ("delta", "listed") else slice(row, row+1)
        errors.append(_error(getattr(law, field), getattr(expected, field)[part]))
    require(abs(law.listed.sum() + law.residual[0] - 1.) <= ATOL, "invalid total mass")
    return max(errors)


def _search(search, raw, proposal, keys, row):
    """Check every slot, including duplicates and padding, before testing deduplication."""
    read, item = search.read, search.proposal
    for actual, expected in zip((read.ids, read.positions, read.exact, read.agree,
                                 read.count, read.last),
                                (raw.ids, raw.positions, raw.lengths, raw.agreement,
                                 raw.counts, raw.last), strict=True):
        _exact(actual, expected[row])
    positions = raw.positions[row]
    prior = np.zeros(len(positions), np.uint64)
    live = positions >= 0
    prior[live] = keys[positions[live]]
    _exact(read.prior, prior)
    require(item.batch is search.law._batch and item.capacity_bytes == storage(LONG, SHORT),
            "detached proposal")
    a, z = proposal.batch.ptr[row:row+2]
    _exact(item.representative, proposal.representative[a:z])
    for field in ("reserved", "postings", "unique", "supported"):
        _exact(getattr(item, field), getattr(proposal, field)[row:row+1])


def _composition(step, panel, row):
    """Reconstruct the unclipped changes on the independent bulk union."""
    union = panel.forecasts["GR"]
    a, z = union._batch.ptr[row:row+2]
    words = union._batch.words[a:z]
    raw = np.zeros(len(words))
    for name, sign in (("LR", 1.), ("LL", -1.), ("GL", 1.)):
        part = panel.forecasts[name]
        j, k = part._batch.ptr[row:row+2]
        slots = np.searchsorted(words, part._batch.words[j:k])
        _exact(words[slots], part._batch.words[j:k])
        raw[slots] += sign * part.delta[j:k]
    capped = int((np.abs(raw) > 12.).sum())
    repair = float(union.adjustment[row])
    require(step.composition == dict(rows=1, listed=len(words), max_listed=len(words),
                                     clipped_entries=capped, clipped_rows=int(capped > 0),
                                     adjusted_rows=int(repair > 0.), max_adjustment=repair,
                                     sum_adjustment=repair), "different composition counters")
    _exact(np.clip(raw, -12., 12.), union.delta[a:z])


def compare(run, x, bits, trace, transform, weights):
    """Compare IDs, scores, features, probabilities, ranking, losses and work on all rows."""
    require(len(run.steps) == N, "verification requires retained steps")
    panel = build(x, bits, trace, transform, weights)
    losses, hits, work = panel.observe(x, trace)
    # The offline panel exposes the number of changed codes but not the keys.
    # Reconstruct both queries independently from all local first proposals.
    short, native = crop(x, trace)
    codes, real = transform.apply(bits)
    # Deliberately use the original full index even for global lexical lookup.
    # Neither the instrumented reader nor its shared storage is reused.
    empty = np.broadcast_to(np.uint64(0), (LONG,))
    searches = {}
    second = None
    for name in ("GL", "LL", "LS", "LR"):
        words, keys, scores = (x, empty, trace) if name == "GL" else (short, codes, native)
        mode = name[1]
        query = second if mode == "R" else None
        raw = lookup(words, keys, scores, mode, query)
        proposal = propose(words, keys, scores, transform.frequency, mode, query)
        searches[name] = raw, proposal, keys
        if mode == "S":
            second = revise(proposal, codes, real, weights["S"])
    _exact(np.array([r.key for r in run.steps]), codes[-N:])
    _exact(np.array([r.second for r in run.steps]), second)
    _exact(run.pred, panel.forecasts["GR"].pred)
    _exact(run.hit, hits["GR"])
    worst_score = _error(run.nll, losses["GR"])
    worst_law = 0.
    # Check the exact clipping mask as well as the aggregate count from Panel.observe.
    y, lp = trace["y"].astype(np.int32), trace["target"]
    clips = {k: panel.forecasts[k].observe(y, lp).clipped for k in (*PATHS, "LS")}
    _exact(run.clipped, clips["GR"])
    for i, step in enumerate(run.steps):
        require(tuple(step.forecasts) == PATHS, "incomplete streamed paths")
        y, lp = trace["y"][i:i+1].astype(np.int32), trace["target"][i:i+1]
        require(tuple(step.searches) == tuple(searches), "incomplete search audit")
        for name, expected_search in searches.items():
            search = step.searches[name]
            _search(search, *expected_search, i)
            if name != "LS":
                require(search.law is step.forecasts[name], "detached input to composition")
        _composition(step, panel, i)
        for name, law in dict(step.forecasts, LS=step.searches["LS"].law).items():
            worst_law = max(worst_law, _row(law, panel.forecasts[name], i))
            score = law.observe(y, lp)
            _exact(score.hit, hits[name][i:i+1])
            worst_score = max(worst_score, _error(score.nll, losses[name][i:i+1]))
            _exact(score.clipped, clips[name][i:i+1])

    detail = work["composition"]["GR"]
    expected = {k: work[k] for k in
                ("targets", "projections", "changed_codes", "global_slots", "local_slots")}
    expected.update(index_bytes=storage(LONG, SHORT), resolver_bytes=4*VOCAB,
                    entries=detail["listed"], max_width=detail["max_listed"],
                    clipped_entries=detail["clipped_entries"], clipped_rows=detail["clipped_rows"],
                    adjusted_rows=detail["adjusted_rows"])
    require(run.work == expected, "different work totals")
    return dict(paths=list(PATHS), searches=list(searches), targets=N, max_abs_law=worst_law,
                max_abs_nll=worst_score, index_bytes=expected["index_bytes"])
