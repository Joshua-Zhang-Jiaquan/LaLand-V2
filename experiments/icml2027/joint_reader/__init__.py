"""Compare two causal continuation rules with one index and one neural emission."""
from math import isfinite, log
from typing import NamedTuple

from adaptive_greedy import _Prediction, _prefix
from backoff_state import State as Backoff, START, TARGETS, empirical
from calibrated_cache import State as Calibrator
from copy_path import State as Tracker, LIMIT
from dual_greedy import Projection, _id
from suffix_cache.engine import LN2, check


class Choices(NamedTuple):
    native: int
    adaptive: int | None
    calibrated: int


class Scores(NamedTuple):
    native: float
    adaptive: float | None
    calibrated: float


class Step(NamedTuple):
    position: int
    token: int
    choices: Choices
    scores: Scores
    candidates: int
    exact: bool
    fallback: bool


class _Pending:
    """All greedy answers come from a subset of at most 45 different IDs."""

    def __init__(self, original, calibration, exact, fallback):
        self.original = original
        self.calibration = calibration
        self.exact = exact
        self.fallback = fallback
        keys = sorted(set(original.cache).union(y for y,_ in calibration.atoms))
        check(0<len(keys)<=45, "invalid support")
        self.cache = {y:self._score(y) for y in keys}
        self.choices = Choices(*(min(keys,key=lambda y:self.cache[y][i]) for i in range(3)))
        check(self.choices.native==original.greedy.native
              and self.choices.adaptive==original.greedy.adaptive,
              "changed greedy support")

    def _score(self,y):
        prior = self.original.scores(y)
        return Scores(prior.native,prior.adaptive,self.calibration.loss(y,prior.native))

    def score(self,y):
        if y in self.cache:
            return self.cache[y]
        return self._score(y)

    def observe(self,y,nll):
        prior = self.original.scores(y)
        state = self.original.update(y,prior)
        value,calibrator = self.calibration.observe(y,prior.native)
        check(nll==Scores(prior.native,prior.adaptive,value), "forecast changed")
        return (*state,calibrator)


class _Compact:
    """Omit the original trajectory, including all inherited address credit."""

    def __init__(self,projection,calibration,exact,fallback):
        self.projection = projection
        self.calibration = calibration
        self.exact = exact
        self.fallback = fallback
        keys = sorted(set(projection.candidates).union(y for y,_ in calibration.atoms))
        check(0<len(keys)<=45 and not projection.suffix,"invalid compact projection")
        self.cache = {y:self._score(y) for y in keys}
        self.choices = Choices(min(keys,key=lambda y:self.cache[y].native),None,
                               min(keys,key=lambda y:self.cache[y].calibrated))

    def _score(self,y):
        prior = self.projection.scores(y).base
        return Scores(prior,None,self.calibration.loss(y,prior))

    def score(self,y):
        if y in self.cache:
            return self.cache[y]
        return self._score(y)

    def observe(self,y,nll):
        value,calibrator = self.calibration.observe(y,nll.native)
        check(nll.adaptive is None and nll.calibrated==value,"compact forecast changed")
        return None,None,None,calibrator


class Session:
    """Own one private index for a fixed history and up to 256 final acceptances.

    The caller supplies a fresh streaming neural reader, plus a validated library
    implementing joint_postings. The neural history can be shorter than the
    common sparse history. Every predictor follows the same accepted stream.
    Set controls=False to skip all original sparse prediction state. The
    adaptive choice and its score will both be None in that mode.
    """

    def __init__(self,reader,prompt,*,library,neural_start=0,targets=TARGETS,controls=True):
        self.reader = self._index = self._pending = None
        check(reader.position==0 and type(reader.vocab) is int and 0<reader.vocab<=LIMIT
              and type(targets) is int and 0<targets<=TARGETS, "invalid reader or length")
        prefix = _prefix(prompt,reader.vocab)
        n = len(prefix)
        check(type(neural_start) is int and 0<=neural_start<=n and 4<=n<=START
              and (n-neural_start)%32==0, "misaligned neural prefix")
        if hasattr(reader,"net"):
            check(n-neural_start+targets<=reader.net.cfg.max_seq,"neural window too long")
        self._offset = neural_start
        self._begin = n
        self._vocab = reader.vocab
        self._targets = targets
        check(type(controls) is bool, "expected controls flag")
        self._controls = controls
        self._odds = 0. if controls else None
        self._tracker = Tracker() if controls else None
        self._backoff = Backoff() if controls else None
        self._calibrator = Calibrator()
        self._excess = (0.,0.)
        self.queries = 0
        self.candidates = 0
        self.reader = reader
        try:
            self._index = library.index(prefix)
            self.array_bytes = self._index.array_bytes
            check(self._index.capacity==n+TARGETS and
                  0<self.array_bytes<=16*(n+TARGETS),"unexpected index capacity")
            visible = map(int,prefix[neural_start:])
            if hasattr(reader,"prefill"):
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
        return self._begin+self._calibrator.step

    @property
    def remaining(self):
        return self._targets-self._calibrator.step

    def _check(self):
        check(self.reader is not None and self.reader.vocab==self._vocab
              and (self._backoff.step==self._calibrator.step if self._controls else
                   self._backoff is self._tracker is self._odds is None)
              and self._index.position==self.position==self.reader.position+self._offset
              and self.queries==self._calibrator.step+int(self._pending is not None),
              "closed or misaligned reader")

    def predict(self):
        """No accepted token or target enters this method."""
        self._check()
        check(self.remaining>0, "suffix exhausted")
        if self._pending is None:
            try:
                rows,short = self._index.lookup()
                check(not (rows and any(short)), "fallback on a hit")
                p = self._calibrator.predict(rows,short,self.position)
                active = any(map(bool,short))
                if self._controls:
                    empirical(short,self.position)
                    keyed = self._tracker.predict(rows,self.position)
                    small = self._backoff.predict(rows,short)
                    projection = Projection(self.reader.emit(),self._vocab,rows,self._odds)
                    basic = _Prediction(projection,keyed,small)
                    self._pending = _Pending(basic,p,bool(rows),active)
                else:
                    projection = Projection(self.reader.emit(),self._vocab,(),0.)
                    self._pending = _Compact(projection,p,bool(rows),active)
                self.queries += 1
                self.candidates += len(self._pending.cache)
                self._check()
            except BaseException:
                self.close()
                raise
        return self._pending.choices

    def scores(self,token):
        """Per-token NLLs at the current prediction, including arbitrary off-list IDs."""
        self._check()
        check(self._pending is not None, "predict first")
        return self._pending.score(_id(token,self._vocab))

    def accept(self,token):
        self._check()
        y = _id(token,self._vocab)
        nll = self.scores(y)
        p = self._pending
        step = Step(self.position,y,p.choices,nll,len(p.cache),p.exact,p.fallback)
        try:
            next_state = p.observe(y,nll)
            excess = (self._excess[0]+nll.adaptive-nll.native if self._controls else 0.,
                      self._excess[1]+nll.calibrated-nll.native)
            check(all(isfinite(x) and x<=bound+2e-10 for x,bound in
                      zip(excess,(3*LN2,log(16)),strict=True)), "prefix excess")
            self.reader.append(y)
            self._index.append(y)
            self._odds,self._tracker,self._backoff,self._calibrator = next_state
            self._excess = excess
            self._pending = None
            self._check()
        except BaseException:
            self.close()
            raise
        return step

    def generate(self,n,*,rule):
        check(type(n) is int and 0<=n<=self.remaining and rule in Choices._fields,
              "specify a legal number of steps and a rule")
        check(self._controls or rule!="adaptive","adaptive control disabled")
        for _ in range(n):
            yield self.accept(getattr(self.predict(),rule))

    def close(self):
        if self._index is not None:
            self._index.close()
        self._index = self.reader = self._pending = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self,*exc):
        self.close()
