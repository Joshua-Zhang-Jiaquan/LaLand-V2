"""Observe the unchanged parent before each intact state transition."""

from types import FunctionType
from typing import NamedTuple

import numpy as np

from confirmation_training.binding import bind
from remote_value import measure as previous, run as replay
from short_report_262 import require

from . import CHECKS, LEVELS, TOL
from .shares import predict, score

# Only per-position counters and probabilities survive the local measurement.
EVENT = np.dtype(
    [
        ("gate", "i1"),
        ("selected_remote", "u1"),
        ("weight", "?"),
        ("mass", "<f8", (4,)),
        ("hit", "<f8"),
        ("local", "<f8"),
        ("previous", "<f8"),
    ]
)


class Trace(NamedTuple):
    loss: np.ndarray
    support: np.ndarray
    events: np.ndarray
    audit: dict


def observe(records, opening, observed, native, rows, groups, loss, support, **options):
    n = len(observed)
    levels = np.empty((len(LEVELS), n), dtype=np.float64)
    hits = np.empty(levels.shape, dtype=bool)
    events = np.zeros(n, dtype=EVENT)
    audit = dict.fromkeys(CHECKS, 0.0)
    count = 0

    def step(state, prefix, row, group, position):
        nonlocal count
        j = count
        require(j == state.step and prefix is opening and j < n, "different intact chronology")
        original = previous.forecasts(state, prefix, row, group, position)
        paths, work, _ = original
        f = predict(paths[0], opening, row, group, position)
        selected = [v for v in f.votes if v.remote]
        require(
            len(selected) == work["selected_remote"] and len(f.votes) == work["selected"],
            "changed multiplicity",
        )
        if not work["weight"]:
            require(f.rotate == paths[3].predictive, "rotation changed without reweighting")
        require(set(dict(f.rotate.atoms)) == set(dict(paths[3].atoms)), "rotated support drift")

        # Read the target only after both counterfactuals have been formed.
        y = observed[j]
        losses, local, remote, moved, error, identity = score(f, y, float(native[j]))
        events["gate"][j] = work["gate"]
        events["selected_remote"][j] = len(selected)
        events["weight"][j] = work["weight"]
        events["hit"][j], events["local"][j] = remote, local
        for vote in selected:
            events["mass"][j, vote.channel - 1] += vote.mass
        levels[:, j] = losses[0]
        hits[:, j] = bool(local or remote)
        if f.votes:
            k = 1 if paths[0].gate == 1 else 3
            for idx in (k, 5):
                levels[idx : idx + 2, j] = losses[1:]
                hits[idx : idx + 2, j] = bool(local), bool(local or moved)
        audit["ledger"] = max(audit["ledger"], f.ledger)
        audit["conservation"] = max(audit["conservation"], f.conservation)
        audit["likelihood"] = max(audit["likelihood"], error)
        audit["probability_identity"] = max(audit["probability_identity"], identity)
        count += 1
        # The original parent alone performs the intact observe/update.
        return original

    captured = bind(previous.episode, forecasts=step)(
        opening, observed, native, rows, groups, loss, support, **options
    )
    require(
        count == n
        and np.array_equal(levels[[0, 4]], captured.loss[[0, 1]])
        and np.array_equal(hits[[0, 2, 4, 6]], captured.support[[0, 2, 1, 3]])
        and np.array_equal(events["weight"], captured.events["weight"])
        and np.array_equal(events["gate"], captured.events["gate"]),
        "wrong intact loss, exact rotation or support",
    )
    unchanged = ~events["weight"]
    events["previous"] = captured.loss[3]
    audit["unchanged_weights"] = float(
        np.max(np.abs(levels[6, unchanged] - captured.loss[3, unchanged]), initial=0.0)
    )
    require(max(audit.values()) <= TOL, "failed audit")
    records.append(Trace(levels, hits, events, audit))
    return captured


def observer(records):
    """Bind one closure as a private copy. Keep its original destination and all other hooks."""

    def follow(parent_records):
        original = replay.observer(parent_records)
        capture = original.__globals__["capture"]
        one = capture.__globals__["one"]
        require(
            "episode" in one.__code__.co_names
            and one.__globals__["episode"] is previous.episode
            and one.__code__.co_freevars == ("records",)
            and one.__closure__[0].cell_contents is parent_records,
            "incompatible checked episode hook",
        )

        def intercept(*args, **kwargs):
            return observe(records, *args, **kwargs)

        bound = FunctionType(
            one.__code__,
            {**one.__globals__, "episode": intercept},
            one.__name__,
            one.__defaults__,
            one.__closure__,
        )
        bound.__kwdefaults__ = one.__kwdefaults__
        return bind(original, capture=bind(capture, one=bound))

    return bind(replay.run, observer=follow)
