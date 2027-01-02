"""Global lexical lookup with semantic keys collected only during continuation."""

from dataclasses import dataclass

import numpy as np

from confirmation_training.binding import bind
from sketch_clock import rows
from sketch_index import VOCAB
from sketch_law import Forecast
import sketch_projection
import sketch_stream as stream
from sketch_stream import LONG, N, PROMPT, Search, _shape
import sketch_stream_fast as accelerated
from sketch_trial.projection import WIDTH, require

__all__ = ("Reader", "Step", "Search", "LONG", "N", "PROMPT", "PATHS", "PHASES")

PATHS = ("GL", "LL", "LS", "LR", "GR")
# Retain caller-side marks such as trace_setup and observe. Neither prompt
# projection nor local prompt insertion is part of this path.
PHASES = tuple(p for p in stream.PHASES if p not in ("prompt_projection", "local_prefill"))


@dataclass(frozen=True, slots=True)
class Step:
    """Private prediction before accepting a word. GL alone exists at local position 0."""

    key: np.uint64
    second: np.uint64 | None
    laws: dict[str, Forecast]
    searches: dict[str, Search]
    composition: dict | None

    @property
    def forecasts(self):
        return self.laws


def _continuation(key, second, forecasts, searches, composition):
    # The frozen stream reports LS in its search record only.
    laws = {name: searches[name].law for name in PATHS[:-1]}
    laws["GR"] = forecasts["GR"]
    return Step(key, second, laws, searches, composition)


# The local cut and local capacity must move together. The original lookup,
# recency, feedback, clipping, commit and logical-byte accounting stay intact.
_initialize = bind(stream.Reader.__init__, SHORT=N)
_ordinary = bind(stream.Reader.forecast, CUT=PROMPT, Step=_continuation)
_fast = bind(accelerated.Reader.forecast, CUT=PROMPT, Step=_continuation)


class Reader(stream.Reader):
    """One writer. Prefill 16,128 IDs and alternate forecast and accept up to 256 times.

    The native score dictionary still spans the global prefix. GL positions
    are absolute. LL, LS and LR positions start at zero at the continuation.
    The index never receives neural states for the prompt.
    """

    def __init__(self, transform, weights, *, fast=False, mark=None):
        require(type(fast) is bool, "expected a Boolean fast flag")
        if fast and type(transform) is stream.Transform:
            transform = sketch_projection.Transform(transform.center, transform.spread,
                                                    transform.frequency)
        _initialize(self, transform, weights, mark=mark)
        self._next = _fast if fast else _ordinary
        self._lexical = accelerated._lexical if fast else stream._lexical
        require(self._index.cut == PROMPT, "incompatible index capacity")

    def prefill(self, prompt):
        """Commit exactly the lexical prompt. The continuation index starts empty."""
        require(self.position == 0 and _shape(prompt, (PROMPT,), (np.uint32,))
                and prompt.max() < VOCAB, "invalid prompt or repeated prefill")
        self._index.extend_past(prompt)
        require(self.position == PROMPT and self._crop.position == 0, "misaligned prefill")
        self._mark("global_prefill")

    def forecast(self, state, native, *, dense=False):
        """Return the active law and retain all available components until accept(word)."""
        if self.position != PROMPT:
            return self._next(self, state, native, dense=dense)

        # There are no eligible local keys or local lexical positions yet.
        # Project the original query now so accept can commit it exactly once.
        require(self.pending is None and self._crop.position == 0, "forecast out of sequence")
        require(type(dense) is bool and _shape(state, (1, WIDTH), (np.uint16, np.float32))
                and isinstance(native, rows.Native)
                and _shape(native.top, (1, 16), (np.uint32,))
                and _shape(native.lp, (1, 16), (np.float64,))
                and _shape(native.entropy, (1,), (np.float64,))
                and _shape(native.rank, (VOCAB,), (np.int32,))
                and isinstance(native.scores, np.ndarray) and native.scores.ndim == 1
                and native.scores.dtype == np.float32
                and (len(native.scores) == VOCAB if dense else 0 < len(native.scores) <= PROMPT),
                "invalid current state or native row")
        keys, _ = self._transform.apply(state, suffix=1)
        self._mark("query_projection")
        wide = rows._fetch(self._wide, self._wide.lexical(), 0, native.top[0, :15])
        if dense:
            require(np.array_equal(native.rank[wide.ids], wide.ids), "misaligned dense scores")
        self._mark("global_retrieval")
        gl = self._lexical(wide, native, self._transform, PROMPT, self.nbytes, self._weights["L"])
        self._pending = Step(keys[0], None, {"GL": gl.law}, {"GL": gl}, None)
        self._mark("global_lexical")
        return gl.law
