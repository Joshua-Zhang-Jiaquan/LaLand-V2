"""One selected prediction per block. The state update cannot see rejected scores."""

from dataclasses import dataclass

import numpy as np

from contiguous_gate.effects import require


@dataclass(frozen=True)
class ReaderState:
    value: np.ndarray

    @classmethod
    def reset(cls, n):
        require(type(n) is int and n > 0, "empty stream")
        return cls(np.zeros(n, dtype=np.float64))

    def select(self, group):
        require(
            group.shape == self.value.shape
            and group.dtype.kind in "iu"
            and np.isin(group, (0, 1, 2)).all(),
            "unrecognized cue",
        )
        return (group != 2) | (self.value > 0.0)

    def observe(self, group, chosen, *, immediate=False):
        # chosen[:,0] is summed live NLL and [:,1] is vocabulary-only NLL.
        native = self.select(group)
        require(
            chosen.shape == (len(group), 2)
            and np.isfinite(chosen).all()
            and (chosen >= 0).all(),
            "bad chosen losses",
        )
        signal = np.tanh((chosen[:, 1] - chosen[:, 0]) * 0.5)
        signed = np.where(group == 0, 0.0, np.where(native, signal, -signal))
        updated = signed if immediate else 0.5 * (signed + self.value)
        require(np.max(np.abs(updated)) <= 1, "unbounded evidence")
        return ReaderState(updated)


def choices(group, block, *, immediate=False):
    """Resolve each address decision before asking for that block's predictions."""
    require(
        group.ndim == 2
        and 0 not in group.shape
        and block.shape == group.shape + (2, 2),
        "incompatible replay",
    )
    state = ReaderState.reset(len(group))
    selected = []
    for j, g in enumerate(group.T):
        use = state.select(g)
        selected.append(use)
        # Full, then cued. Do not read the rejected score.
        observed = block[np.arange(len(group)), j, (~use).astype(int)]
        state = state.observe(g, observed, immediate=immediate)
    return np.stack(selected, axis=1)


def hindsight(a, b):
    """The information control observes both experts, only after each block."""
    require(a.shape == b.shape and a.ndim == 2, "unmatched branches")
    historical = np.cumsum(b - a, axis=1, dtype=np.float64)
    return np.column_stack([np.zeros(len(a), dtype=bool), historical[:, :-1] > 0])


def mixture(a, b, first_a, first_b):
    """Whole-suffix posterior mixture. Use first-slot losses with past block evidence."""
    require(
        a.shape == b.shape == first_a.shape == first_b.shape
        and a.ndim == 2
        and 0 not in a.shape
        and all(
            np.isfinite(v).all() and (v >= 0).all() for v in (a, b, first_a, first_b)
        )
        and (a + 1e-10 >= first_a).all()
        and (b + 1e-10 >= first_b).all(),
        "bad expert sequence",
    )
    left, right = (np.cumsum(x, 1, dtype=np.float64) for x in (a, b))
    zero = np.zeros(len(a), dtype=np.float64)
    early, other = (np.column_stack([zero, x[:, :-1]]) for x in (left, right))

    def nll(one, two):
        return np.log(2.0) - np.logaddexp(-one, -two)

    old = nll(early, other)
    totals = nll(left, right) - old
    first = nll(early + first_a, other + first_b) - old
    regret = totals.sum(1) - np.minimum(left[:, -1], right[:, -1])
    require(
        (regret >= -1e-10).all()
        and (regret <= np.log(2) + 1e-10).all()
        and np.min(first) > -1e-10
        and np.min(totals - first) > -1e-10,
        "mixture regret or slot calculation failed",
    )
    return totals, first, regret
