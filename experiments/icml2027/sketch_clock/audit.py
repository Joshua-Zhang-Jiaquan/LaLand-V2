"""Independent untimed full-document replay. This path may read all supplied tokens."""

import numpy as np

from sketch_index import VOCAB, storage
from sketch_law import predict
from sketch_trial.features import propose
from sketch_trial.projection import SIGNS, feedback, require

from . import CAP, CHUNK, LENGTH, N, PHASES, PROMPT, _Log, _validate

ATOL = 1.e-12


def _check_times(run):
    counts = dict.fromkeys(PHASES, N)
    batches = (PROMPT + CHUNK - 1)//CHUNK
    counts.update(init=1, trace_setup=1, prompt_projection=batches, prefill=batches, release=1)
    if run.mode != "R":
        counts["feedback"] = 0
    if run.mode in ("L", "S"):
        counts.update(second_retrieval=0, second_features=0, second_prediction=0)
    require(run.calls == counts and all(type(v) is int for v in run.calls.values())
            and set(run.clocks) == set(run.zero_ticks) == {"cpu", "thread", "wall"},
            "missing work or clocks")
    for k, times in run.clocks.items():
        zero = run.zero_ticks[k]
        require(set(times) == set(zero) == set(PHASES) and sum(times.values()) > 0
                and all(type(t) is int and t >= 0 and type(zero[key]) is int
                        and 0 <= zero[key] <= counts[key]
                        and (t == 0) == (counts[key] == zero[key])
                        for key, t in times.items()), "inconsistent phase time")


def _match(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "shape or dtype changed")
    if right.dtype.kind != "f":
        require(np.array_equal(left, right), "different integer decisions or flags")
        return 0.
    error = float(np.max(np.abs(left-right)))
    require(error <= ATOL, "numerical parity failed")
    return error


def _check_pass(actual, mode, proposal, law):
    expected = _Log(CAP[mode])
    for i in range(N):
        expected.add(i, proposal, law, row=i)
    digest = expected.digest.hexdigest()
    require(set(actual) == set(expected.arrays) | {"candidate_sha256"}
            and actual["candidate_sha256"] == digest, "different features or candidates")
    return max(_match(actual[k], v) for k, v in expected.arrays.items())


def compare(run, words, states, trace, transform, weights):
    mode = run.mode
    _validate(words, states, transform, weights, mode)
    _check_times(run)
    constants = (SIGNS, transform.center, transform.spread, transform.frequency, *weights.values())
    require(run.index_bytes == storage(LENGTH) == 7_424_072
            and run.index_array_bytes == run.index_bytes-24
            and run.resolver_bytes == VOCAB*4 and run.dictionary_bytes == trace["dictionary"].nbytes
            and run.fixed_bytes == sum(x.nbytes for x in constants), "invalid byte inventory")
    codes, real = transform.apply(states)
    _match(run.codes, codes[-N:])
    errors, second = [], None
    if mode in ("F", "R"):
        base = propose(words, codes, trace, transform.frequency, "S")
        law = predict(base.batch, weights["S"])
        errors.append(_check_pass(run.first, "S", base, law))
        if mode == "R":
            second = feedback(real, base.batch.ptr, base.representative, codes, law.listed)
        _match(run.second, second if mode == "R" else codes[-N:])
        del base, law
    else:
        require(run.first is None and run.second is None, "unexpected second pass")
    final = propose(words, codes, trace, transform.frequency, mode, second)
    law = predict(final.batch, weights[mode])
    errors.append(_check_pass(run.final, mode, final, law))
    score, flags = final.observe(law, words, trace)
    for field in ("hit", "clipped", "pred"):
        _match(getattr(run, field), getattr(score, field))
    for name in ("offered", "reserved", "repeated"):
        _match(getattr(run, name), flags[name])
    error = _match(run.nll, score.nll)
    return dict(mode=mode, targets=N, passes=len(errors),
                max_abs_law=max(errors), max_abs_nll=error)
