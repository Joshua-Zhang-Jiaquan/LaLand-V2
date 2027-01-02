"""Rebuild each gate on its own visible history. Keep posteriors separate."""

from collections import Counter
from math import log

import numpy as np

from backoff_state import CUT, START, TARGETS, analysis, lookup
from calibrated_cache import State, reference
from copy_path import require, restrict
from suffix_cache import oracle

from . import COUNTS, TOL


def _lists(prefix, donor, observed, streams, cut):
    """Keep absolute coordinates throughout, including the recent crop."""
    intact, swapped = streams
    recent = [restrict(row, cut) for row in intact]
    require(recent == [restrict(row, cut) for row in swapped], "mismatched crop")
    sources = (prefix, prefix[cut:], np.concatenate((donor, prefix[cut:])))
    result = []
    for ids, rows, left in zip(sources, (intact, recent, swapped), (0, cut, 0), strict=True):
        # Recheck even the full rows captured by the two audited parent index builds.
        seq = np.concatenate((ids, np.asarray(observed, dtype=np.uint32)))
        require(len(rows) == len(observed) == TARGETS, "wrong target count")
        for j, row in enumerate(rows):
            direct = oracle._scan(seq[:len(ids)+j])
            require(row == tuple((p+left, y, m) for p, y, m in direct), "wrong exact posting")
        groups, _ = lookup.verified(ids, observed, rows, cut-left)
        if left:
            groups = [tuple(tuple((p+left, y) for p, y in part) for part in group)
                      for group in groups]
        result.append((rows, groups))
    for rows, groups in (result[0], result[2]):
        for j, row in enumerate(rows):
            # A lost exact hit can open a short lookup in the recent view.
            if not row:
                require(lookup.crop(groups[j], cut) == result[1][1][j], "wrong short crop")
    return result


def _episode(native, observed, rows, groups, start, cut):
    direct = reference.products(observed, native.tolist(), rows, groups)
    state = State()
    counts = Counter(dict.fromkeys(COUNTS, 0))
    losses = np.empty(TARGETS)
    support = np.zeros(TARGETS, dtype=bool)
    errors = [0., 0.]
    max_error = exact = short = pair = 0.
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        f = state.predict(row, group, start+i)
        # Every posting removed or clipped by cropping uses the distant opening.
        all_votes = [(p, k) for p, _, k in row]
        small = [(p, k) for k, part in enumerate(group, 1) for p, _ in part]
        for p, length in all_votes + small:
            if p-length < cut:
                require(start+i-p >= start-cut-15, "invalid opening distance")
                counts["opening_votes" if p < cut else "crossing_votes"] += 1
        if row:
            counts["exact"] += 1
            counts["exact_votes"] += len(row)
            best = max(k for _, _, k in row)
            counts["ties_kept"] += sum(k == best for _, _, k in row)
        elif small:
            counts["short"] += 1
            counts["short_votes"] += len(small)
        y = observed[i]
        losses[i], state = f.observe(y, float(native[i]))
        expected, _, regret, _, _, hit = direct[i]
        support[i] = y in dict(f.atoms)
        require(hit == support[i], "wrong target support")
        if hit:
            counts["exact_supported" if row else "short_supported"] += 1
        else:
            require(losses[i] >= native[i] - TOL, "unsupported native improvement")
        if f.gate is not None:
            errors[f.gate] += float(losses[i])-expected
        excess = [r+d for r, d in zip(regret, errors, strict=True)]
        max_error = max(max_error, abs(float(losses[i])-expected), *map(abs, errors), abs(sum(errors)))
        exact, short, pair = max(exact, excess[0]), max(short, excess[1]), max(pair, sum(excess))
    over = max(0., float(np.cumsum(losses-native).max()))
    require(state.step == TARGETS and np.isfinite(losses).all() and max_error <= TOL
            and max(exact, short) <= log(4)+TOL and max(pair, over) <= log(16)+TOL,
            "posterior or prefix bound")
    return losses, support, dict(counts), (max_error, exact, short, pair, over)


def one(prefix, donor, record, native, adaptive):
    observed, keyed, streams, openings = record
    require(len(prefix) == START and len(donor) == CUT and START-CUT-15 == 265969 > 262144
            and np.array_equal(openings[0], prefix[:CUT]) and np.array_equal(openings[1], donor),
            "opening or reciprocal pair")
    lists = _lists(prefix, donor, observed, streams, CUT)
    # Recompute adaptive with this replay's intact short lists, in the same order.
    old = analysis.episode(keyed, observed, *lists[0], CUT)[0][0]
    require(np.array_equal(old, adaptive), "adaptive trajectory changed")
    views = [_episode(native, observed, rows, groups, START, CUT) for rows, groups in lists]
    losses, support, counts, audits = zip(*views, strict=True)
    return np.stack([native, adaptive, *losses]), np.stack(support), counts, audits
