"""Compute all control predictions before aggregating the 20 reciprocal pairs."""
from math import log
import numpy as np

from dual_history import crop
from horizon_oracle import reference
from horizon_posterior import State, NAMES as ORDER
from short_reader_262 import summarize
from window_gain import fractions, STRATA, DRAWS
from . import (ATOL, CONTROLS, DESIGN, GROUPS, LANG, NAMES, PREVIOUS,
               VIEWS, decisions, require)

CUT = 258048
LOCAL = 520192


def rebased(row, start):
    return tuple((p + start, token, n) for p, token, n in crop(row, start))


def strict(row, t):
    require(all(4 <= n <= 16 and n <= p < (524288 - 256) + t
                and 0 <= x < 248070 for p, x, n in row), "invalid posting")


def project(rows, observed, base):
    require(tuple(ORDER) == NAMES and len(observed) == len(base) == 256
            and len(rows) == 3 and all(len(v) == 256 for v in rows), "episode geometry")
    result = []
    state = State()
    bins = [0] * 4
    for t, row in enumerate(rows[2]):
        strict(row, t)
        require(tuple(rows[0][t]) == crop(row, LOCAL)
                and tuple(rows[1][t]) == crop(row, CUT), "cropped posting mismatch")
        p = state.predict(row)
        length = max((n for _, _, n in row), default=0)
        i = int(length >= 4) + int(length >= 8) + int(length == 16)
        require(p.bin == i and state.count == t, "wrong regime or counter")
        bins[i] += 1
        state, losses = p.observe(int(observed[t]), float(base[t]))
        result.append(losses)
    x = np.asarray(result, dtype=np.float64).T
    y = reference(rows, observed, base)
    require(state.count == 256 and x.shape == y.shape == (7, 256)
            and np.isfinite(x).all() and x.min() >= 0
            and np.allclose(x, y, rtol=0, atol=ATOL), "independent cascade disagreement")
    return x, np.asarray(bins, dtype=np.int64), float(np.max(abs(x - y)))


def recipient(seq, truth, old):
    require(len(seq) == 4 and old.shape == (2, 5, 256), "wrong archived controls")
    local, buffer, full, swap = seq
    short = [rebased(row, CUT) for row in full]
    panels, tally, gap = [], [], 0.
    for k, (row, pos) in enumerate(((full, 3), (short, 2), (swap, 4))):
        x, counts, delta = project((local, buffer, row), truth, old[0, 0])
        require(np.allclose(x[:3], old[0, [1, 2, pos]], atol=ATOL, rtol=0),
                "base predictors differ from authenticated trajectory")
        if k:
            require(np.array_equal(panels[0][:2], x[:2]), "local or buffer prediction changed")
        panels.append(x)
        tally.append(counts)
        gap = max(gap, delta)
    return np.stack(panels), np.stack(tally), gap


def bounds(x, base):
    """Bound the cumulative excess in nats. Every recipient starts at zero."""
    require(x.shape == (40, 3, 7, 256) and base.shape == (40, 256), "need complete suffixes")
    loss = np.concatenate((x[:, :, :3], np.broadcast_to(
        base[:, None, None, :], (40, 3, 1, 256))), axis=2)
    excess = np.cumsum(x[:, :, -1:] - loss, axis=-1)
    limits = np.log(np.asarray([27/5, 27/5, 27/5, 2.]))
    require(np.isfinite(excess).all() and (excess <= limits[None, None, :, None] + ATOL).all(),
            "prefix certificate violated")
    # The registered weaker bounds log(6) and log(12) follow immediately.
    return {view: {name: dict(largest=float(r.max()), end=float(r[:, -1].max()),
                             regressions=int((r[:, -1] > ATOL).sum()))
                   for name, r in zip((*NAMES[:3], "neural"), b.transpose(1, 0, 2), strict=True)}
            for view, b in zip(VIEWS, excess.transpose(1, 0, 2, 3), strict=True)}


def effects(x, bases):
    require(STRATA[:2] == LANG and DRAWS == 10000 and x.shape == (40, 3, 7, 256)
            and bases.shape == (40, 2, 256) and np.isfinite(x).all() and x.min() >= 0
            and np.isfinite(bases).all() and bases.min() >= 0, "bad paired scores")
    paths = dict(zip(NAMES, x[:, 0].transpose(1, 0, 2), strict=True))
    paths.update(truncated=x[:, 1, -1], exchanged=x[:, 2, -1],
                 neural_short=bases[:, 0], neural_long=bases[:, 1])
    require(set(paths) == {"final", *CONTROLS}, "wrong control inventory")
    rng = np.random.Generator(np.random.PCG64(42))
    weights = np.stack([fractions(10, rng) for _ in LANG])
    out, dev = {}, {}
    for name in CONTROLS:
        delta = (paths[name] - paths["final"]).reshape(2, 10, 2, 256).mean((2, 3))
        row, samples, values = summarize(delta, weights)
        keep = np.sort(values)
        n = min(3, int((keep > 0).sum()))
        row.update(positive=int((keep > 0).sum()), negative=int((keep < 0).sum()),
                   tied=int((keep == 0).sum()), median=float(np.median(keep)), removed=n,
                   trimmed=float(keep[:20-n].mean()), bands={})
        out[name] = row
        dev[name] = abs(samples - row["mean"])
    for key, members in GROUPS.items():
        margin = float(np.quantile(np.stack([dev[k] for k in members]).max(axis=0), .95))
        for k in members:
            p = out[k]["mean"]
            out[k]["bands"][key] = [p-margin, p+margin]
    return dict(loss={k: float(v.mean()) for k, v in paths.items()},
                contrasts=out, decisions=decisions(out), regret=bounds(x, bases[:, 0]))


def summarize_all(records):
    require(len(records) == 40, "missing histories")
    paths, bins, error = [], [], []
    for rows, y, archived in records:
        x, b, e = recipient(rows, y, archived)
        paths.append(x)
        bins.append(b)
        error.append(e)
    totals = np.stack(bins).sum(axis=0)
    require((totals.sum(axis=1) == 10240).all(), "count mismatch")
    base = np.stack([r[2][:, 0] for r in records])
    return dict(parent=PREVIOUS, design=DESIGN, oracle_max=max(error), seed=42,
                histories=40, selection=False, targets=10240,
                bins=dict(zip(VIEWS, totals.tolist(), strict=True)),
                **effects(np.stack(paths), base))
