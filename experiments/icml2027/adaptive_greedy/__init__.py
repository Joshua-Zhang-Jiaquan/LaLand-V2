"""Serial prefix-only decoding over the native F2 head and three sparse overlays."""

from itertools import islice
from math import isfinite, log
from typing import NamedTuple

import numpy as np

import backoff_state as short
from backoff_state.lookup import Index as ShortIndex
import copy_path as track
from dual_greedy import Projection, _id
from suffix_cache.engine import LN2, check
from suffix_cache.index import Index


class Heads(NamedTuple):
    """Four decisions or four losses on one shared accepted prefix."""

    native: float | int
    posterior: float | int
    keyed: float | int
    adaptive: float | int


class Step(NamedTuple):
    position: int
    id: int
    greedy: Heads
    nll: Heads
    exact: bool
    short: bool
    candidates: int


class _Prediction:
    """Borrow one projection until acceptance. Cache at most 45 candidate scores."""

    def __init__(self, projection, keyed, adaptive):
        self.projection, self.keyed, self.adaptive = projection, keyed, adaptive
        self.log_base = log(adaptive.base)
        self.atoms = dict(adaptive.log_atoms)
        # Outside this union all scores are monotone in the same vocabulary logit.
        ids = {*projection.candidates, *(y for y, _ in keyed.predictive.atoms), *self.atoms}
        self.cache = {y: self._score(y) for y in sorted(ids)}
        self.greedy = Heads(*(min(self.cache, key=lambda y: self.cache[y][j]) for j in range(4)))

    def _score(self, y):
        raw = self.projection.scores(y)
        posterior = max(0., raw.posterior)
        base = self.keyed.predictive.loss(y, posterior)
        common = self.log_base - base
        mass = self.atoms.get(y)
        lp = common if mass is None else short._lse((common, mass))
        check(isfinite(raw.posterior) and raw.posterior >= -1e-12
              and isfinite(lp) and lp <= 1e-12, "invalid predictive mass")
        return Heads(raw.base, posterior, base, max(0., -lp))

    def scores(self, y):
        return self.cache.get(y) or self._score(y)

    def update(self, y, nll):
        p = self.projection
        delta = 0.
        if p.suffix:
            delta = nll.native - p.scores(y).fixed if y in p.suffix else -LN2
        base, tracker = self.keyed.observe(y, nll.posterior)
        loss, adaptive = self.adaptive.observe(y, base)
        check(base == nll.keyed and loss == nll.adaptive, "score changed on acceptance")
        return p.odds + delta, tracker, adaptive


def _prefix(prompt, vocab):
    if isinstance(prompt, np.ndarray):
        check(type(prompt) is np.ndarray and prompt.ndim == 1 and prompt.dtype.kind in "iu"
              and 4 <= len(prompt) <= short.START and prompt.min() >= 0 and prompt.max() < vocab,
              "invalid prompt array")
        return prompt.astype("<u4", copy=True)
    return np.fromiter((_id(y, vocab) for y in islice(prompt, short.START+1)), dtype="<u4")


class Session:
    """One fresh CPU reader and one bounded suffix, with no target IDs at setup.

    Pass a dual_greedy.f2.F2(net). The neural crop and the posterior crop are
    independent absolute offsets. Keyed and short-key lookups use the full prompt.
    """

    def __init__(self, reader, prompt, *, neural_start=0, targets=256, library=None,
                 exact_library=None, posterior_start=0):
        check(reader.position == 0 and type(reader.vocab) is int and 0 < reader.vocab <= track.LIMIT
              and type(targets) is int and 1 <= targets <= short.TARGETS, "reader or target count")
        self._vocab = reader.vocab
        prefix = _prefix(prompt, self._vocab)
        n = len(prefix)
        check(4 <= n <= short.START and type(neural_start) is int and 0 <= neural_start <= n
              and (n-neural_start) % 32 == 0 and type(posterior_start) is int
              and 0 <= posterior_start <= n, "bad prompt or crop")
        if hasattr(reader, "net"):
            check(n-neural_start+targets <= reader.net.cfg.max_seq, "neural capacity exceeded")
        self._offset = neural_start
        self._left = posterior_start
        self._reader = reader
        self._pending = self._exact = self._short = None
        self._odds, self._tracker, self._adaptive = 0., track.State(), short.State()
        self._n, self._targets = n, targets
        self.excess = (0., 0., 0.)
        self.work = dict(neural_prefill=n-neural_start, lexical_prefill=n, emissions=0, accepted=0,
                         exact_queries=0, exact_postings=0, short_queries=0, short_postings=0,
                         candidates=0)
        try:
            horizon = max(16, n+targets)
            if exact_library is None:
                self._exact = Index(horizon)
                for y in prefix:
                    self._exact.append(int(y))
            else:
                from suffix_packed import Index as PackedIndex
                self._exact = PackedIndex(horizon, library=exact_library)
                self._exact.extend(map(int, prefix))
            self._short = ShortIndex(prefix) if library is None else library.index(prefix)
            visible = map(int, prefix[neural_start:])
            if hasattr(reader, "prefill"):
                reader.prefill(visible)
            else:
                for y in visible:
                    reader.append(y)
            self._check()
        except BaseException:
            self.close()
            raise

    @property
    def position(self):
        return self._n + self._adaptive.step

    @property
    def remaining(self):
        return self._targets - self._adaptive.step

    def _check(self):
        check(self._reader is not None and self._reader.vocab == self._vocab
              and self._reader.position + self._offset == self._exact.position
              == self._short.position == self.position, "closed or misaligned reader")

    def predict(self):
        """Return four greedy IDs. Repeated calls reuse the same pending projection."""
        self._check()
        check(self.remaining > 0, "suffix exhausted")
        if self._pending is None:
            row = self._exact.lookup()
            group = short.EMPTY if row else self._short.lookup()
            short.empirical(group, self.position)
            keyed = self._tracker.predict(row, self.position)
            adaptive = self._adaptive.predict(row, group)
            try:
                proj = Projection(self._reader.emit(), self._vocab,
                                  track.restrict(row, self._left), self._odds)
                self._check()
                self._pending = _Prediction(proj, keyed, adaptive)
            except BaseException:
                self.close()
                raise
            self.work["emissions"] += 1
            self.work["exact_queries"] += 1
            self.work["exact_postings"] += len(row)
            self.work["short_queries"] += 0 if row else 3
            self.work["short_postings"] += sum(map(len, group))
            self.work["candidates"] += len(self._pending.cache)
        return self._pending.greedy

    def scores(self, token):
        """Read four conditional NLLs without changing the accepted prefix."""
        self._check()
        check(self._pending is not None, "predict first")
        return self._pending.scores(_id(token, self._vocab))

    def accept(self, token):
        """Score first, update from this observation, then expose its ID to all readers."""
        y = _id(token, self._vocab)
        nll = self.scores(y)
        p = self._pending
        step = Step(self.position, y, p.greedy, nll, bool(p.keyed.parts), bool(p.atoms), len(p.cache))
        state = p.update(y, nll)
        excess = tuple(s + (b-a) for s, a, b in zip(self.excess, nll[:-1], nll[1:], strict=True))
        check(all(isfinite(x) and x <= LN2 + 2e-10 for x in excess), "prefix loss bound")
        try:
            self._reader.append(y)
            self._exact.append(y)
            self._short.append(y)
            self._odds, self._tracker, self._adaptive = state
            self.excess, self._pending = excess, None
            self.work["accepted"] += 1
            self._check()
        except BaseException:
            self.close()
            raise
        return step

    def step(self, id=None):
        greedy = self.predict()
        return self.accept(greedy.adaptive if id is None else id)

    def teacher_forced(self, ids):
        for y in ids:
            yield self.step(_id(y, self._vocab))

    def generate(self, n, rule="adaptive"):
        check(type(n) is int and 0 <= n <= self.remaining and rule in Heads._fields,
              "bad generation length or rule")
        for _ in range(n):
            yield self.accept(getattr(self.predict(), rule))

    def close(self):
        for index in (self._exact, self._short):
            if hasattr(index, "close"):
                index.close()
        self._pending = self._reader = self._exact = self._short = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
