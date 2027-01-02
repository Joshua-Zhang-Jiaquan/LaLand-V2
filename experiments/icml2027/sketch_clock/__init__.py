"""Serial CPU overhead of the fixed 16K bounded reader, given native model traces."""

from dataclasses import dataclass
from hashlib import sha256
import os
from time import perf_counter_ns, process_time_ns, thread_time_ns

import numpy as np

from sketch_index import Index, _library, array_bytes, storage
from sketch_trial.addresses import N, POLICIES
from sketch_trial.features import FEATURES
from sketch_trial.projection import SIGNS, Transform, WIDTH, require

from .rows import TraceMap, forecast

__all__ = ["measure", "verify", "Run", "PHASES"]
LENGTH, CHUNK = 16384, 256
PROMPT = LENGTH - N
PHASES = ("init", "trace_setup", "prompt_projection", "prefill", "native_row",
          "query_projection", "first_retrieval", "first_features", "first_prediction",
          "feedback", "second_retrieval", "second_features", "second_prediction",
          "observe", "commit", "trace_commit", "record", "release")
CAP = dict(L=47, S=79, F=111, R=111)


class _Timer:
    def __init__(self):
        self.calls = dict.fromkeys(PHASES, 0)
        self.clocks = {c: dict.fromkeys(PHASES, 0) for c in ("cpu", "thread", "wall")}
        self.zero_ticks = {c: dict.fromkeys(PHASES, 0) for c in self.clocks}
        self.thread = thread_time_ns()
        self.cpu = process_time_ns()
        self.wall = perf_counter_ns()

    def mark(self, name):
        thread, cpu, wall = thread_time_ns(), process_time_ns(), perf_counter_ns()
        for k, dt in (("thread", thread-self.thread), ("cpu", cpu-self.cpu),
                      ("wall", wall-self.wall)):
            require(dt >= 0, "clock moved backwards")
            self.clocks[k][name] += dt
            self.zero_ticks[k][name] += dt == 0
        self.calls[name] += 1
        self.thread, self.cpu, self.wall = thread, cpu, wall


class _Log:
    """Private audit output, disjoint from all live search and ranking data."""

    def __init__(self, capacity):
        self.digest = sha256()
        self.arrays = dict(listed=np.zeros((N, capacity)), delta=np.zeros((N, capacity)))
        for name in ("size", "pred", "postings", "unique", "supported", "reserved"):
            self.arrays[name] = np.empty(N, np.int32)
        for name in ("logz", "adjustment", "scale", "residual"):
            self.arrays[name] = np.empty(N, np.float64)

    def add(self, i, proposal, law, row=0):
        b = proposal.batch
        a, z = b.ptr[row:row+2]
        n = int(z-a)
        self.digest.update(n.to_bytes(2, "little"))
        for x in (b.words, b.logp, b.X, proposal.representative):
            self.digest.update(x[a:z].tobytes())
        self.arrays["size"][i] = n
        for k in ("postings", "unique", "supported", "reserved"):
            self.arrays[k][i] = getattr(proposal, k)[row]
        for k in ("logz", "adjustment", "scale", "residual", "pred"):
            self.arrays[k][i] = getattr(law, k)[row]
        for k in ("listed", "delta"):
            self.arrays[k][i, :n] = getattr(law, k)[a:z]

    def finish(self):
        return dict(self.arrays, candidate_sha256=self.digest.hexdigest())


@dataclass(frozen=True, slots=True)
class Run:
    """Private predictions. Only the timing and size fields are aggregate data."""

    mode: str
    nll: np.ndarray
    hit: np.ndarray
    clipped: np.ndarray
    offered: np.ndarray
    reserved: np.ndarray
    repeated: np.ndarray
    codes: np.ndarray
    second: np.ndarray | None
    first: dict | None
    final: dict
    index_bytes: int
    index_array_bytes: int
    resolver_bytes: int
    dictionary_bytes: int
    fixed_bytes: int
    clocks: dict
    calls: dict
    zero_ticks: dict

    @property
    def pred(self):
        return self.final["pred"]

    @property
    def totals(self):
        """Contiguous nanoseconds, including trace adaptation and private recording."""
        return {c: sum(v.values()) for c, v in self.clocks.items()}


def _validate(words, states, transform, weights, mode):
    require(type(mode) is str and mode in POLICIES and
            words.dtype == np.uint32 and words.shape == (LENGTH,) and
            states.dtype in (np.float32, np.uint16) and states.shape == (LENGTH, WIDTH)
            and isinstance(transform, Transform) and (transform.frequency >= 0.).all()
            and (transform.frequency <= 1.).all()
            and set(weights) == set(POLICIES)
            and all(w.dtype == np.float64 and w.shape == (len(FEATURES),)
                    and np.isfinite(w).all() for w in weights.values()), "unexpected request")
    require(all(os.environ.get(key) == "1" for key in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "set the three CPU thread limits to one before starting Python")


def measure(words, states, trace, transform, weights, mode):
    """Replay one authenticated row and one policy. No fitting or neural calls.

    The state and native score row for t must represent strictly earlier tokens.
    Do not modify the inputs during this synchronous call. All clocks are in ns.
    """
    _validate(words, states, transform, weights, mode)
    _library()  # Compile the pinned binding once, outside the request clocks.
    nll, codes = np.empty(N), np.empty(N, np.uint64)
    hit, clipped, offered, reserved, repeated = (np.empty(N, np.bool_) for _ in range(5))
    second = np.empty(N, np.uint64) if mode in ("F", "R") else None
    first = _Log(CAP["S"]) if second is not None else None
    final = _Log(CAP[mode])
    timer = _Timer()
    with Index(LENGTH) as index:
        size, payload = index.nbytes, index.array_bytes
        require((size, payload) == (storage(LENGTH), array_bytes(LENGTH)), "wrong index bytes")
        timer.mark("init")
        resolver = TraceMap(trace, words[:PROMPT])
        timer.mark("trace_setup")
        for start in range(0, PROMPT, CHUNK):
            part = slice(start, min(PROMPT, start+CHUNK))
            keys, _ = transform.apply(states[part], suffix=1)
            timer.mark("prompt_projection")
            index.extend(words[part], keys)
            del keys, _
            timer.mark("prefill")

        for i in range(N):
            t = PROMPT+i
            require(index.position == t, "misaligned index")
            native = resolver.row(trace, i)
            timer.mark("native_row")
            key, next_key, initial, (proposal, law) = forecast(
                index, states[t:t+1], native, transform, weights, mode, timer.mark)
            # First access to the next target. Neither ID nor its exact score
            # is passed into the projection, postings, candidate law or feedback.
            token = int(words[t])
            y, actual = trace["y"][i:i+1], trace["target"][i:i+1]
            require(y.dtype.kind in "iu" and y.shape == (1,) and int(y[0]) == token,
                    "different accepted ID")
            score = law.observe(y.astype(np.int32, copy=False), actual)
            timer.mark("observe")
            index.append(token, key)
            timer.mark("commit")
            repeated[i] = resolver.rank[token] >= 0
            resolver.accept(trace, token, t, i+1 == N)
            timer.mark("trace_commit")
            codes[i] = key
            if first is not None:
                second[i] = next_key
                first.add(i, *initial)
            final.add(i, proposal, law)
            nll[i], hit[i], clipped[i] = score.nll[0], score.hit[0], score.clipped[0]
            offered[i] = np.any(proposal.batch.words == token)
            reserved[i] = token == proposal.reserved[0]
            del score, proposal, law, initial, native
            timer.mark("record")
        require(index.position == LENGTH, "missed commit")
    timer.mark("release")
    constants = (SIGNS, transform.center, transform.spread, transform.frequency, *weights.values())
    return Run(mode, nll, hit, clipped, offered, reserved, repeated, codes, second,
               None if first is None else first.finish(), final.finish(), size, payload,
               resolver.rank.nbytes, trace["dictionary"].nbytes, sum(x.nbytes for x in constants),
               timer.clocks, timer.calls, timer.zero_ticks)


def verify(run, words, states, trace, transform, weights):
    """Separate, untimed comparison with the frozen 256-row reference."""
    from .audit import compare
    return compare(run, words, states, trace, transform, weights)
