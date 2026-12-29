"""Retain four histograms per cut. No case values or labels leave the worker."""

from .rules import need

TASKS = ("span", "related", "math", "update")
CUTS = ("total", *TASKS, "first")
LEVELS = ("repeat", "page", "selected", "raw")


class Table:
    def __init__(self, size):
        self.size = size
        self.hist = {cut: {k: [0] * size for k in LEVELS} for cut in CUTS}
        self.rows = {cut: set() for cut in CUTS}

    def add(self, row_id, task, first, patterns):
        need(
            task in TASKS
            and type(first) is bool
            and set(patterns) == set(LEVELS)
            and type(row_id) is int
            and 0 <= row_id < 1024,
            "invalid case",
        )
        values = [patterns[k] for k in LEVELS]
        need(
            all(type(t) is int and 1 <= t <= self.size for t in values)
            and values == sorted(values),
            "invalid distinct pattern count",
        )
        for cut in ("total", task, "first") if first else ("total", task):
            self.rows[cut].add(row_id)
            for k, d in patterns.items():
                self.hist[cut][k][d - 1] += 1

    def report(self, scope):
        groups = {}
        for key, counts in self.hist.items():
            cover = scope[key]
            rows = len(self.rows[key])
            n = cover["questions"]
            need(
                rows == cover["rows"] and all(sum(h) == n for h in counts.values()),
                "different eligible coverage",
            )
            limits = {}
            for name, hist in counts.items():
                successes = sum(j * t for j, t in enumerate(hist, 1))
                limits[name] = dict(
                    distinct=hist,
                    movable=n - hist[0],
                    upper_count=successes,
                    upper_fraction=successes / (n * self.size) if n else None,
                )
            groups[key] = dict(questions=n, rows=rows, views=self.size * n, levels=limits)
        return groups
