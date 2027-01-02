"""One matched training-source tail. No file operations or neural inference."""

from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext
from math import isfinite, log, log1p

import numpy as np

from backoff_state import analysis as backoff, lookup
from copy_path import LIMIT, analysis as tracker, require
from dual_history import crop
from short_reader_262 import index
from suffix_cache.engine import LN2, mix

COMMON, TARGETS = 266240, 256
TOL = 2e-10
_KEY = np.dtype([("first", "<u4"), ("last", "<u8")])


def _check_prefix(scores, base):
    require(scores.shape == (TARGETS,) and scores.dtype == np.float64
            and np.isfinite(scores).all() and scores.min() >= 0
            and np.cumsum(scores-base).max() <= LN2 + TOL,
            "invalid sequence likelihood or excess prefix loss")


def _stack(prefix, targets, local, near, recent_rows=None):
    """The four-key and shorter gates are recomputed independently in each history."""
    seq = np.concatenate((prefix, targets))
    start = len(prefix)
    cut = start-COMMON
    rows = index._rows(seq)  # all four-key lookups checked by independent prefix scans
    require([crop(r, start-3840) for r in rows] == near, "changed local history")
    if recent_rows is not None:
        require([crop(r, cut) for r in rows] == recent_rows, "changed common postings")
    y = tuple(targets.tolist())
    keyed = tracker._run(y, local.tolist(), rows, "keyed", start, cut)[0]
    groups, _ = lookup.verified(prefix, y, rows, start-3840)
    adaptive = backoff.episode(keyed, y, rows, groups, cut)[0][0]
    _check_prefix(keyed, local)
    _check_prefix(adaptive, keyed)
    return adaptive, rows


class _Opening:
    """Static index with no append operation. Four 18-bit IDs require 72 bits."""

    def __init__(self, text):
        self.text = text
        self.tables = []
        for j in (1, 2, 3, 4):
            # Starts through len(text)-j-1 have a successor inside this fragment.
            n = len(text)-j
            keys = np.zeros(n, dtype=_KEY)
            if j == 4:
                keys["first"] = text[:n]
            for k in range(int(j==4), j):
                keys["last"] <<= 18
                keys["last"] |= text[k:k+n]
            order = np.argsort(keys, kind="stable")
            self.tables.append((keys[order], (order+j).astype(np.uint32)))

    def votes(self, visible):
        """Query by four already accepted IDs. Return length and newest postings."""
        a, b, c, d = map(int, visible)
        keys = ((0, d), (0, (c<<18)|d), (0, (b<<36)|(c<<18)|d), (a, (b<<36)|(c<<18)|d))
        for j in (4, 3, 2, 1):
            table, order = self.tables[j-1]
            key = np.array(keys[j-1], dtype=_KEY)
            end = table.searchsorted(key, side="right")
            votes = []
            for i in range(end-1, max(-1, end-5), -1):
                if table[i] != key:
                    break
                p = int(order[i])
                votes.append((p, int(self.text[p])))
            if votes:
                return j, tuple(votes)
        return 0, ()


def _scan(text, visible):
    """Grow the match from the right, retaining all candidates until the last step."""
    matches = np.flatnonzero(text[:-1] == visible[-1])+1
    if not len(matches):
        return 0, ()
    j = 1
    for k in (2, 3, 4):
        older = matches[matches >= k]
        older = older[text[older-k] == visible[-k]]
        if not len(older):
            break
        matches, j = older, k
    return j, tuple((p, int(text[p])) for p in matches[:-5:-1].tolist())


def _observe(base, odds, j, row, y):
    """Evaluate with the old odds, then update by the expert log likelihood ratio."""
    if not row:
        return base, base, odds, 0
    hits = sum(token == y for _, token in row)
    w = .5 if j == 4 else 1/32
    keep = log1p(-w)
    atom = log(w*hits/len(row)) if hits else -np.inf
    log_q = float(np.logaddexp(keep-base, atom))
    online = -mix(-base, log_q, odds)
    fixed = -mix(-base, log_q, 0.)
    require(-1e-12 <= online <= base-keep+TOL
            and -1e-12 <= fixed <= base-log1p(-w/2)+TOL, "invalid remote prediction")
    # A miss has exact evidence log(1-w) even deep in the neural tail.
    after = odds + float(np.logaddexp(keep, base+atom))
    require(isfinite(after), "unexpected remote odds")
    return max(0.,online), max(0.,fixed), after, hits


def _remote(text, last, targets, recent):
    """Independent static votes against one immutable recent reference trajectory."""
    table = _Opening(text)
    visible = tuple(last.tolist())
    scores = np.empty((4,TARGETS), dtype=np.float64)
    odds = 0.
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 64, MIN_EMIN, MAX_EMAX
        b_mass = q_mass = Decimal(1)
        for i in range(TARGETS):
            j, row = table.votes(visible)
            k, independent = _scan(text, visible)
            require((j, row) == (k, independent), "isolated opening search differs")
            y, base = int(targets[i]), float(recent[i])
            dynamic, fixed, odds, hits = _observe(base, odds, j, row, y)

            # Unnormalized sequence products in probability space, with independent
            # vote counts and no dependence on the prediction's FP64 log odds.
            b = (-Decimal.from_float(base)).exp()
            q = b
            if k:
                scale = 2 if k == 4 else 32
                votes = [int(text[p]) for p, _ in independent]
                p = Decimal(votes.count(y))/len(votes)
                q = ((scale-1)*b + p) / scale
            before = b_mass + q_mass
            b_mass, q_mass = b_mass*b, q_mass*q
            require(abs(dynamic + float(((b_mass+q_mass)/before).ln())) <= TOL
                    and abs(fixed + float(((b+q)/2).ln())) <= TOL, "remote product mismatch")
            scores[:,i] = dynamic, fixed, j, hits
            visible = (*visible[1:], y)
    _check_prefix(scores[0], recent)
    return scores


def evaluate(opening, donor, common, targets, native):
    """Return seven NLL streams in nats and intact winning lengths and hit counts.

    Caller authenticates sources, the frozen reader and its 3,840-ID neural crop.
    Neither the local posterior nor the remote table learns from future targets.
    """
    for x in (opening, donor, common, targets):
        require(type(x) is np.ndarray and x.dtype == np.uint32 and x.ndim == 1
                and 0 < len(x) <= COMMON and x.max() < LIMIT, "invalid token IDs")
    require(4096 <= len(opening) <= 126976 and len(opening)%4096 == 0
            and len(donor) == len(opening) and len(common) == COMMON and len(targets) == TARGETS,
            "wrong tail geometry")
    require(type(native) is np.ndarray and native.dtype == np.float64
            and native.shape == (TARGETS,) and np.isfinite(native).all() and native.min() >= 0,
            "invalid neural likelihood")

    near = index._rows(np.concatenate((common[-3840:], targets)))
    local = index._posterior(native, targets, near)
    _check_prefix(local, native)
    recent, rows = _stack(common, targets, local, near)
    full, _ = _stack(np.concatenate((opening, common)), targets, local, near, rows)
    exchanged, _ = _stack(np.concatenate((donor, common)), targets, local, near, rows)
    remote, fixed, length, hits = _remote(opening, common[-4:], targets, recent)
    swapped = _remote(donor, common[-4:], targets, recent)[0]
    return dict(native=native.copy(), recent=recent, full=full, exchanged=exchanged,
                remote=remote, swapped=swapped, fixed=fixed, length=length, hits=hits)
