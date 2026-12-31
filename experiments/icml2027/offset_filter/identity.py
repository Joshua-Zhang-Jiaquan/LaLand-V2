"""Generated examples only. Inspect whether viable causal alignments can separate."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from math import log

import numpy as np

from suffix_cache.engine import N, check, collect, winners
from . import score

EXAMPLES = {
    "mismatch": ("abcdxA abcdxB abcdyC abcdyD", "abcd", "x"),
    "cutoff": ("abcdxA abcdxB abcdxC abcdxD abcdyE", "abcd", "x"),
    "losers": ("zabcdxA zabcdxB yabcdwC yabcdwD yabcdwE", "zabcd", "x"),
    "inherited": ("zabcdxZA zabcdxZB yabcdwC yabcdwD yabcdwE", "zabcd", "xZ"),
    "clipped": ("abcdefghijklmnopqA zbcdefghijklmnopqB", "abcdefghijklmnop", "q"),
    "pooled": ("abcdxA abcdxB abcdxA abcdxB abcdyC abcdyD", "abcd", "x"),
}


def trace(records, query, revealed):
    """Each character is one synthetic token. Surround records by unique separators."""
    ids = np.arange(4096) + 10000
    for j, word in enumerate(records.split()):
        start = 100 + 64 * j
        ids[start : start + len(word)] = list(map(ord, word))
    ids[-N - len(query) : -N + len(revealed)] = list(map(ord, query + revealed))
    labels = ids[-N:]
    rows = collect(ids)
    got = score(np.full(N, log(2)), labels, rows)
    depths = {}
    posterior = {}
    out = []
    for t in range(len(revealed) + 1):
        win = winners(rows[t])
        depths = {i: 1 + depths.get(i - 1, -1) for i, _, _ in win}
        lengths = list(depths.values())
        carry = {i: F(3, 4) * posterior.get(i - 1, 0) for i in depths}
        c = sum(carry.values(), F(0))
        check(abs(float(c) - got["carry"][t]) < 1e-14, "carry mismatch")
        masses = Counter()
        counts = Counter()
        for i, x, _ in win:
            masses[x] += carry[i]
            counts[x] += 1
            for j in depths:
                check((carry[i] > carry[j]) == (depths[i] > depths[j]), "depth order")
        different = any(len(win) * masses[x] != c * counts[x] for x in counts)
        check(different == got["changed_uniform"][t], "pooled contrast")
        best = win[0][2] if win else 0
        if best < 16:
            check(lengths == sorted(lengths, reverse=True), "uncapped recency")
        prior = rows[t - 1] if t else ()
        prior_best = winners(prior)
        mismatch = any(x != labels[t - 1] for _, x, _ in prior)
        miss_win = any(x != labels[t - 1] for _, x, _ in prior_best)
        cause = "equal"
        if len(set(lengths)) > 1:
            cause = "inherited"
            if min(lengths) == 0:
                previous = {j: m for j, _, m in prior}
                absent = [i - 1 for i in depths if depths[i] == 0]
                cutoff = any(j not in previous for j in absent)
                clipped = any(j in previous for j in absent)
                if cutoff:
                    check(len(prior) == 4 and mismatch, "missing cutoff witness")
                if clipped:
                    check(
                        best == prior_best[0][2] == 16
                        and all(previous[j] == 15 for j in absent if j in previous),
                        "missing clip witness",
                    )
                cause = "both" if cutoff and clipped else "cutoff" if cutoff else "clip"
        out.append(
            dict(
                length=best,
                tokens="".join(chr(x) for _, x, _ in win),
                depths=lengths,
                cause=cause,
                changed=different,
                prior_mismatch=mismatch,
                prior_winner_mismatch=miss_win,
            )
        )
        # Reference posterior using an exact neural likelihood of one half.
        votes = {
            i: m + (1 - c) / (2 * len(win))
            for i, m in carry.items()
            if ids[i] == labels[t]
        }
        total = sum(votes.values()) + ((1 - c) / 4 if win else F(1, 2))
        posterior = {i: m / total for i, m in votes.items()}
    return out


def sweep():
    """All 32 match masks in each of four fixed five-record layouts."""
    counts = Counter()
    for size in (4, 5, 15, 16):
        key = "abcdefghijklmnop"[:size]
        for mask in product("xy", repeat=5):
            records = []
            for j, flag in enumerate(mask):
                left = ("z" + key[1:]) if size > 4 and j % 2 else key
                records.append(left + flag + chr(65 + j))
            row = trace(" ".join(records), key, "x")[-1]
            if row["changed"]:
                counts[row["cause"]] += 1
            else:
                counts["same"] += 1
    return dict(counts)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                examples={k: trace(*v)[-1] for k, v in EXAMPLES.items()}, sweep=sweep()
            ),
            sort_keys=True,
            indent=2,
        )
    )
