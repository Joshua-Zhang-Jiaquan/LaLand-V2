"""Causal GR forecasts over a 16K lexical history and a short 4K decoder pass."""

from dataclasses import dataclass

import numpy as np

from sketch_clock import rows
from sketch_index import VOCAB
from sketch_law import Forecast, predict
from sketch_compose import compose
from sketch_shared import Index
from sketch_trial.addresses import N
from sketch_trial.features import FEATURES, Proposal
from sketch_trial.projection import Transform, WIDTH, require

__all__ = ["Reader", "Search", "Step", "Run", "replay", "verify", "PATHS", "PHASES"]

LONG, SHORT = 16384, 4096
PROMPT, LOCAL_PROMPT, CUT = LONG - N, SHORT - N, LONG - SHORT
PATHS = ("GL", "LL", "LR", "GR")
PHASES = (
    "init", "trace_setup", "prompt_projection", "global_prefill", "local_prefill",
    "native_row", "query_projection", "global_retrieval", "global_lexical",
    "local_retrieval", "local_lexical", "first_prediction", "feedback",
    "second_retrieval", "second_prediction", "composition", "observe", "commit",
    "trace_commit", "record", "release",
)


def _noop(name):
    pass


def _shape(value, shape, dtypes):
    return (isinstance(value, np.ndarray) and not np.ma.isMaskedArray(value)
            and value.shape == shape and value.dtype in dtypes)


@dataclass(frozen=True, slots=True)
class Search:
    """Private evidence in its own coordinates, paired with the resulting candidate law."""

    read: rows.Read
    proposal: Proposal
    law: Forecast


def _lexical(read, native, transform, t, size, theta):
    # The first 32 postings are lexical in both views. Leading IDs have stats
    # but no posting. Never change the semantic agreements used for feedback.
    subset = rows.Read(read.ids[:47], read.positions[:32], read.prior[:32], read.exact[:32],
                       np.zeros(32, np.int32), read.count[:47], read.last[:47])
    proposal = rows._propose(subset, native, transform.frequency, t, size, False)
    return Search(subset, proposal, predict(proposal.batch, theta))


@dataclass(frozen=True, slots=True)
class Step:
    """Four private target-free laws for one position. The accepted code is key."""

    key: np.uint64
    second: np.uint64
    forecasts: dict
    searches: dict
    composition: dict


class Reader:
    """Consume the fixed prompt once, then alternate forecast and accept."""

    def __init__(self, transform, weights, *, mark=None):
        require(isinstance(transform, Transform) and (transform.frequency >= 0.).all()
                and (transform.frequency <= 1.).all(), "invalid fixed transform")
        require(set(weights) == set("LSFR") and
                all(_shape(w, (len(FEATURES),), (np.float64,)) and np.isfinite(w).all()
                    for w in weights.values()), "invalid frozen heads")
        require(mark is None or callable(mark), "invalid phase callback")
        self._mark = _noop if mark is None else mark
        self._transform = transform
        self._weights = weights
        self._index = Index(LONG, SHORT)
        self._wide = self._index.global_view
        self._crop = self._index.local_view
        self._pending = None
        self._mark("init")

    @property
    def position(self):
        return self._index.position

    @property
    def nbytes(self):
        return self._index.nbytes

    @property
    def pending(self):
        return self._pending

    def prefill(self, prompt, bits):
        """Accept the 16,128-ID prompt and the 3,840 matching local pre-emission states."""
        require(self.position == 0 and _shape(prompt, (PROMPT,), (np.uint32,))
                and prompt.max() < VOCAB and
                _shape(bits, (LOCAL_PROMPT, WIDTH), (np.uint16, np.float32)), "invalid prompt")
        # Project only the accepted local prompt, before mutating the index.
        keys = np.empty(LOCAL_PROMPT, np.uint64)
        for start in range(0, LOCAL_PROMPT, 256):
            part = slice(start, start + 256)
            keys[part] = self._transform.apply(bits[part], suffix=1)[0]
            self._mark("prompt_projection")
        self._index.extend_past(prompt[:CUT])
        self._mark("global_prefill")
        self._index.extend(prompt[CUT:], keys)
        self._mark("local_prefill")

    def forecast(self, state, native, *, dense=False):
        """Return the ranked GR law. Live dense scores must be indexed by word ID."""
        require(type(dense) is bool, "expected a scoring layout flag")
        t = self.position
        p = self._crop.position
        require(self._pending is None and PROMPT <= t < LONG and p == t - CUT,
                "forecast out of sequence")
        require(_shape(state, (1, WIDTH), (np.uint16, np.float32))
                and isinstance(native, rows.Native)
                and _shape(native.top, (1, 16), (np.uint32,))
                and _shape(native.lp, (1, 16), (np.float64,))
                and _shape(native.entropy, (1,), (np.float64,))
                and _shape(native.rank, (VOCAB,), (np.int32,))
                and isinstance(native.scores, np.ndarray) and native.scores.ndim == 1
                and native.scores.dtype == np.float32
                and (len(native.scores) == VOCAB if dense else 0 < len(native.scores) <= t),
                "invalid current state or native row")

        def check_direct(read):
            if dense:
                # Inspect only the bounded retrieved set. Full vocabulary projection
                # and validation belong to the caller that formed this native row.
                require(np.array_equal(native.rank[read.ids], read.ids), "misaligned dense scores")
        mark, transform, weights = self._mark, self._transform, self._weights
        keys, real = transform.apply(state, suffix=1)
        key = keys[0]
        mark("query_projection")

        leading = native.top[0, :15]
        wide = rows._fetch(self._wide, self._wide.lexical(), 0, leading)
        check_direct(wide)
        mark("global_retrieval")
        gl = _lexical(wide, native, transform, t, self.nbytes, weights["L"])
        mark("global_lexical")

        first = rows._fetch(self._crop, self._crop.first(key), key, leading)
        check_direct(first)
        mark("local_retrieval")
        ll = _lexical(first, native, transform, p, self.nbytes, weights["L"])
        mark("local_lexical")
        initial = rows._propose(first, native, transform.frequency, p, self.nbytes, True)
        base = predict(initial.batch, weights["S"])
        mark("first_prediction")
        second = rows._revise(first, initial, base, real, key)
        mark("feedback")
        # Only the address changes. Score all postings against the original key.
        extra = rows._fetch(self._crop, self._crop.second(second), key)
        full = rows.Read(*(np.concatenate(pair) for pair in zip(first, extra, strict=True)))
        check_direct(extra)
        mark("second_retrieval")
        final = rows._propose(full, native, transform.frequency, p, self.nbytes, True)
        lr = predict(final.batch, weights["R"])
        mark("second_prediction")

        gr, details = compose(gl.law, ll.law, lr)
        searches = dict(GL=gl, LL=ll, LS=Search(first, initial, base), LR=Search(full, final, lr))
        laws = dict(GL=gl.law, LL=ll.law, LR=lr, GR=gr)
        self._pending = Step(key, second, laws, searches, details)
        mark("composition")
        return gr

    def accept(self, word):
        """Append one accepted ID with its original local key. No score is needed."""
        require(self._pending is not None, "missing forecast")
        self._index.append(word, self._pending.key)
        self._pending = None
        self._mark("commit")

    def close(self):
        self._index.close()
        self._pending = None

    def __enter__(self):
        self._index.__enter__()
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True, slots=True)
class Run:
    """Private GR scores. With retain=False only the per-step audit laws are dropped."""

    nll: np.ndarray
    hit: np.ndarray
    pred: np.ndarray
    clipped: np.ndarray
    steps: tuple
    work: dict


def replay(x, bits, trace, transform, weights, *, retain=True, mark=None):
    """Replay the last 256 tokens with one global trace resolver. Accept each after scoring."""
    require(type(retain) is bool and _shape(x, (LONG,), (np.uint32,))
            and _shape(bits, (SHORT, WIDTH), (np.uint16, np.float32)), "invalid replay inputs")
    mark = _noop if mark is None else mark
    nll, pred = np.empty(N), np.empty(N, np.int32)
    hit, clipped = np.empty(N, np.bool_), np.empty(N, np.bool_)
    steps = []
    with Reader(transform, weights, mark=mark) as reader:
        resolver = rows.TraceMap(trace, x[:PROMPT])
        work = dict(targets=N, projections=SHORT, index_bytes=reader.nbytes,
                    resolver_bytes=resolver.rank.nbytes, changed_codes=0, global_slots=0,
                    local_slots=0, entries=0, max_width=0, clipped_entries=0,
                    clipped_rows=0, adjusted_rows=0)
        mark("trace_setup")
        reader.prefill(x[:PROMPT], bits[:LOCAL_PROMPT])
        for i in range(N):
            t, p = PROMPT + i, LOCAL_PROMPT + i
            require(reader.position == t, "shifted forecast")
            native = resolver.row(trace, i)
            mark("native_row")
            gr = reader.forecast(bits[p:p+1], native)
            step = reader.pending

            # First access to the outcome at t. No transcript enters forecast().
            token = int(x[t])
            y, lp = trace["y"][i:i+1], trace["target"][i:i+1]
            require(token < VOCAB and y.shape == (1,) and y.dtype.kind in "iu"
                    and int(y[0]) == token, "different accepted word")
            score = gr.observe(y.astype(np.int32, copy=False), lp)
            mark("observe")
            reader.accept(token)
            resolver.accept(trace, token, t, i+1 == N)
            mark("trace_commit")
            nll[i], hit[i], pred[i], clipped[i] = (
                score.nll[0], score.hit[0], score.pred[0], score.clipped[0])
            if retain:
                steps.append(step)
            work["changed_codes"] += int(step.key != step.second)
            work["global_slots"] += int(step.searches["GL"].proposal.postings[0])
            work["local_slots"] += int(step.searches["LR"].proposal.postings[0])
            work["entries"] += step.composition["listed"]
            work["max_width"] = max(work["max_width"], step.composition["max_listed"])
            for field in ("clipped_entries", "clipped_rows", "adjusted_rows"):
                work[field] += step.composition[field]
            del native, gr, step, score
            mark("record")
        require(reader.position == LONG, "uncommitted suffix")
    mark("release")
    return Run(nll, hit, pred, clipped, tuple(steps), work)


def verify(run, x, bits, trace, transform, weights):
    """Untimed comparison with the independent offline reference after all observations."""
    from .audit import compare
    return compare(run, x, bits, trace, transform, weights)
