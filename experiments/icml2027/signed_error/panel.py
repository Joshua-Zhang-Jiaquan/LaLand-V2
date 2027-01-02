"""Prepare and score one continuation, sharing E's direction with the error read."""

from dataclasses import dataclass

import numpy as np

from prefix_ridge import Memory, _array, _need, _words, scoring
from sketch_law import Forecast

from . import reference, state

FITS = ("D", "L", "W", "Y", "P", "M")


@dataclass(frozen=True)
class Panel:
    """One verified list and its fixed base. Signals are in candidate order."""

    base: Forecast
    signed: dict
    ridge: np.ndarray
    directions: np.ndarray
    labels: np.ndarray
    checks: dict

    def matrix(self, mode):
        _need(mode in FITS, "unknown feature source")
        return scoring.features(self.base, None if mode == "D" else self.signed[mode])

    def examples(self, mode, native_logp):
        """Bind the targets only after assembling the causal features on E."""
        return scoring.Examples.observed(self.base, self.matrix(mode), self.labels, native_logp)

    def forecasts(self, heads):
        """Use P's causal signals with the M head for the fixed-coefficient control."""
        _need(isinstance(heads, dict) and heads.keys() == set(FITS), "expected six heads")
        out = {"E": self.base}
        for name in FITS:
            x = self.matrix(name)
            out[name] = scoring.predict(self.base, x, heads[name])
            if name == "P":
                out["A"] = scoring.predict(self.base, x, heads["M"])
        return out


def prepare(once, keys, words, exact_head):
    """Replay one frozen O forecast and the full aligned normalized key and ID stream.

    E's read uses committed keys only. Error writes use the listed probabilities
    from E, never any of the fitted corrections. No soft targets are required.
    This verification path materializes all five sets of signals.
    """
    _need(isinstance(once, Forecast) and once._batch.X.shape[1] == 40, "expected O")
    keys = _array(keys, np.float64, 2)
    words = _words(words, len(keys))
    b = once._batch
    start = len(words) - b.n
    _need(1 <= b.n <= 256 and 1 <= keys.shape[1] <= 64 and start >= 0
          and np.all(np.diff(b.ptr) <= 79), "invalid episode")
    memory = Memory.prefill(keys[:start], words[:start], b.n)
    ridge = np.empty((len(b.words), 3), np.float64)
    directions = np.empty_like(keys[start:])
    for t in range(b.n):
        q = keys[start + t]
        s = slice(int(b.ptr[t]), int(b.ptr[t+1]))
        directions[t], ridge[s] = memory.read(q, b.words[s], ("full",))["full"]
        memory.append(q, words[start + t])
    base = scoring.predict(once, scoring.features(once, ridge), exact_head)
    labels = words[start:].copy()
    args = keys[start:], directions, labels, b.ptr, b.words, base.listed
    signed = {mode: state.trace(*args, mode) for mode in state.MODES}
    checks = reference.verify(*args, signed)
    for table in (labels, directions, ridge, *signed.values()):
        table.setflags(write=False)
    return Panel(base, signed, ridge, directions, labels, checks)


def shift_check(panel, forecasts):
    """Reconstruct the rows where the shift cannot yet change a single score."""
    b = panel.base._batch
    a, m = forecasts["A"], forecasts["M"]
    _need(all(f._batch is b for f in (a, m)), "different list")
    previous = {}
    locked = np.ones(b.n, dtype=bool)
    eligible = 0
    for row, word in zip(b._row, b.words, strict=True):
        n = previous.get(int(word), 0)
        if n >= 2:
            locked[row] = False
            eligible += 1
        previous[int(word)] = n + 1
    _need(locked[0] and eligible == panel.checks["eligible_entries"]
          and np.count_nonzero(~locked) == panel.checks["eligible_rows"]
          and len(previous) == panel.checks["active"], "inconsistent previous offers")
    _need(all(not table[:b.ptr[1]].any() for table in panel.signed.values()),
          "error memory must start empty")
    _need(a.pred is not None and m.pred is not None
          and np.array_equal(a.pred[locked], m.pred[locked]), "unexpected change to predictions")
    for key in ("delta", "listed", "logz", "residual"):
        keep = locked[b._row] if key in ("delta", "listed") else locked
        _need(np.array_equal(getattr(a, key)[keep], getattr(m, key)[keep]),
              "unexpected shift on a row without two prior offers")
    return int(locked.sum())
