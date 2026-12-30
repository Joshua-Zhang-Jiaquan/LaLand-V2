"""Exhaustive test oracle by sign disagreements on each historical page."""

from collections import defaultdict


def brute(policy, codes, margins, scores):
    # Enumerate the legal history. No production index, address generation or bounded rank.
    depth, probes, max_changes = {"exact": (16, 4, 0), "singles": (4, 16, 1), "cube": (2, 32, 3)}[
        policy
    ]
    admitted = defaultdict(list)
    for t, vector in enumerate(margins):
        weakest = {i for _, i in sorted((abs(x), j) for j, x in enumerate(vector))[:3]}
        for i, row in enumerate(codes):
            diff = {bit for bit, x in enumerate(vector) if bool(row[t] & (1 << bit)) != (x >= 0)}
            if len(diff) <= max_changes and diff <= weakest:
                admitted[t, row[t]].append(i)
    entries = [i for pages in admitted.values() for i in pages[-depth:]]
    posted = frozenset(entries)
    chosen = set(posted)
    for i in reversed(range(len(codes))):
        if len(chosen) < 2:
            chosen.add(i)
    ordering = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    ranked = tuple(i for i in ordering if i in chosen)
    return posted, ranked, probes, probes - len(admitted), len(entries)
