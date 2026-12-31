"""Independent CPU reference using NumPy posting scans and Python set arithmetic."""

from typing import NamedTuple

import numpy as np

from one_index.oracle import _grams, _pairs, _postings


class Decision(NamedTuple):
    first_pass: tuple[int, int]
    ranking: tuple[int, ...]
    attempted: bool
    redirected: bool


def _rank(history, candidates, query):
    # A dictionary retains the weight of a feature's last occurrence.
    units = {x: 16 + i for i, x in enumerate(query)}
    pairs = {x: 2 * (17 + i) for i, x in enumerate(_grams(query, 2))}
    scores = []
    for p in candidates:
        row = history[p].tolist()
        score = sum(units.get(x, 0) for x in set(row))
        score += sum(pairs.get(x, 0) for x in set(_grams(row, 2)))
        if score:
            scores.append((score, p))
    ranked = [p for _, p in sorted(scores, reverse=True)]
    newest = len(history) - 1
    if not ranked:
        ranked.append(newest)
    if len(ranked) == 1:
        ranked.append(newest - 1 if ranked[0] == newest else newest)
    return ranked


def trace(pages):
    x = np.asarray(pages)
    if x.ndim != 2 or x.shape[1] != 16 or len(x) > 1 << 15 or x.dtype.kind not in "iu":
        raise ValueError("expected a committed prefix of complete integer pages")
    if (x < 0).any() or (x >= 1 << 18).any():
        raise ValueError("expected clean 18-bit tokens")
    if len(x) < 2:
        return Decision((-1, -1), (-1,) * 62, False, False)
    history = x[:-1].astype(np.int64, copy=False)
    table = _pairs(history[:, :-1], history[:, 1:])
    query = x[-1].tolist()
    pairs = _grams(query, 2)
    keys = [_pairs(*p) for p in pairs]
    direct = set(_postings(history, query, 2)) | set(_postings(table, keys[8:], 2))
    ranked = _rank(history, direct, query)
    a, b = ranked[:2]
    primary = history[a].tolist()
    blocked = set(pairs)
    visible = set(_grams(query, 3))
    anchor = set(_grams(primary, 3))
    f = len(visible & anchor)
    s = len(visible.intersection(_grams(history[b].tolist(), 3))) if b >= 0 else 0
    valid = {t for t in anchor if t[:2] not in blocked and t[1:] not in blocked}
    attempt = b >= 0 and f >= 2 and f > s and len(valid) >= 2
    redirect = False
    if attempt:
        novel = [p for p in _grams(primary, 2) if p not in blocked][-8:]
        extra = set(_postings(table, (_pairs(*p) for p in novel), 2)) - {a, b}
        r, c = max(
            ((len(valid.intersection(_grams(history[p].tolist(), 3))), p) for p in extra),
            default=(0, -1),
        )
        redirect = min(f, r) >= 2 and min(f, r) > s
        if redirect:
            if c in ranked:
                ranked.remove(c)
            ranked.insert(1, c)
    else:
        ranked = _rank(history, direct | set(_postings(table, keys[:8], 2)), query)
    return Decision((a, b), tuple(ranked + [-1] * (62 - len(ranked))), attempt, redirect)


def direct(pages):
    return trace(pages).first_pass


def select(pages):
    return trace(pages).ranking[:2]
