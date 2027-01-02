"""Post-observation accounting on three synchronized streams of frozen forecasts."""

from typing import NamedTuple

import numpy as np

from backoff_state import State as Short, empirical
from confirmation_training.binding import bind
from copy_path import State as Tracker
from ordinary_backoff import TOL, check, score
from suffix_cache.engine import LN2, distribution, mix, winners

from . import HISTORY, VIEWS

OPENING = 12288
FIRST = 16128


class Lists(NamedTuple):
    exact: tuple
    short: tuple
    winning: tuple
    signature: tuple

    def classify(self, y, t, seen):
        """Classify only after prediction. Keep all votes when choosing the newest."""
        if self.exact:
            gate = "four"
            votes = [(4, p) for p, token, _ in self.winning if token == y]
        else:
            gate = "short" if any(self.short) else "none"
            votes = [(j, p) for j, group in enumerate(self.short, 1) for p, token in group if token == y]
        if not votes:
            return gate, "unsupported", "missed" if y in seen else "absent"
        check(y in seen, "unseen supporting target")
        length = ("", "one", "two", "three", "four_plus")[max(j for j, _ in votes)]
        p = max(p for _, p in votes)
        distance = ("earlier" if p < OPENING else "local1_32" if t-p <= 32
                    else "local33_256" if t-p <= 256 else "local257_plus")
        return gate, length, distance


def inputs(row, group, t, shift=0):
    """Absolute coordinates keep any p-1 credit meaningful across the two widths."""
    check(shift in (0, OPENING) and not (row and any(group)), "bad origin or gate")
    check(all(4 <= length <= min(p, 16) and p < t-shift for p, _, length in row),
          "invalid exact position")
    mass = empirical(group, t-shift)
    exact = tuple((p+shift, token, length) for p, token, length in row)
    small = tuple(tuple((p+shift, token) for p, token in part) for part in group)
    selected = winners(exact)
    signature = ("four", tuple((p, y) for p, y, _ in selected)) if row else ("short", mass)
    return Lists(exact, small, selected, signature)


class State(NamedTuple):
    odds: float = 0.
    tracker: Tracker = Tracker()
    short: Short = Short()

    def observe(self, lists, t, native, y):
        """The caller discards updates from single-step crossed or reset calculations."""
        track = self.tracker.predict(lists.exact, t)
        small = self.short.predict(lists.exact, lists.short)
        online, delta = native, 0.
        if lists.winning:
            p = dict(distribution(lists.winning)).get(y)
            q = mix(-native, np.log(p), 0.) if p else -native-LN2
            online = max(0., -mix(-native, q, self.odds))
            delta = q + native
        keyed, tracker = track.observe(y, online)
        adaptive, shorter = small.observe(y, keyed)
        return (online, keyed, adaptive), State(self.odds+delta, tracker, shorter)


def _replay(doc, other, native):
    """Tap the exact lists inside the unchanged parent scoring call in a private binding."""
    archive = []
    def policy(ids, baseline):
        packets = []
        def tap(source):
            rows, groups = score.lists(source)
            packets.append((rows, groups))
            return rows, groups
        arr, drift, counts = bind(score.policy, lists=tap)(ids, baseline)
        check(len(packets) == 1 and np.array_equal(ids[-256:], doc[-256:]), "shifted replay")
        archive.append((*packets[0], arr, set(ids[:-256].tolist())))
        return arr, drift, counts
    terms, _, counts = bind(score.one, policy=policy)(doc, other, native)
    check(len(archive) == 3 and np.array_equal(archive[0][2], terms[:5])
          and all(np.array_equal(archive[k][2][4], terms[k+4]) for k in (1,2)),
          "unaligned view order")
    return terms, counts, archive


def explain(doc, other, native, emit):
    """Deliver only signed contributions and categories to a streaming reducer."""
    terms, counts, archive = _replay(doc, other, native)
    states = [State() for _ in VIEWS]
    for i in range(256):
        t = FIRST+i
        current = [inputs(rows[i], groups[i], t, OPENING if not j else 0)
                   for j, (rows, groups, _, _) in enumerate(archive)]
        y, baseline = int(doc[t]), float(native[i])
        updated, classes = [], []
        for state, lists, (_, _, reference, seen) in zip(states, current, archive, strict=True):
            measured, next_state = state.observe(lists, t, baseline, y)
            check(max(abs(z-reference[k,i]) for z,k in zip(measured, (1,2,4), strict=True)) <= TOL,
                  "changed posterior trajectory")
            updated.append(next_state)
            classes.append(lists.classify(y, t, seen))
            seen.add(y)
        local, wide, exchanged = terms[4:, i].tolist()
        for name, left, right, j, control in (
            ("sparse4", baseline, local, 0, State()),
            ("sparse16", baseline, wide, 1, State()),
            ("short_keys", float(terms[2,i]), local, 0, None),
            ("more_history", local, wide, 1, states[0]),
            ("opening", exchanged, wide, 1, states[2]),
        ):
            gate, length, distance = classes[j]
            tags = dict(gate=gate, length=length, distance=distance)
            cross = (float(terms[3,i]) if control is None else
                     control.observe(current[j], t, baseline, y)[0][2])
            if name in HISTORY:
                k = 0 if name == "more_history" else 2
                same = current[k].signature == current[j].signature
                check(not same or abs(left-cross) <= TOL, "current-input identity")
                a, b = classes[k][1] != "unsupported", length != "unsupported"
                tags.update(inputs="same" if same else "changed",
                            support=("neither", "intact_only", "control_only", "both")[2*a+b])
                if same:
                    cross = left  # remove FP64 noise after verifying the identity
            emit(name, tags, (left-right, left-cross, cross-right))
        states = updated
    return terms, counts
