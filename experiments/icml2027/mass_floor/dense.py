"""Independent probability-space comparator for the generated greedy workload."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

import numpy as np

from confirmation_training.binding import bind
from guard_greedy import diagnostic
from suffix_cache.engine import check
from .greedy import Session

CAP = math.log(2) / 4


def _weight(near, full, remaining):
    """Each vector contains one P coefficient followed by all successor masses."""
    used = near > 0
    deficit = max(0.0, float(((near[used] - full[used]) / near[used]).max()))
    half = -math.expm1(-remaining) / 2
    return 1.0 if deficit <= half else half / deficit


class Dense:
    """Rescan literal tokens and maintain two pairs of sequence likelihoods."""

    def __init__(self, prefix, start):
        self.seen = list(prefix)
        self.start = start
        self.log_weights = np.zeros((2, 2), dtype=np.float64)
        self.excess = 0.0
        self.changed = False

    def predict(self, e):
        p = diagnostic._base(e)
        # The independent literal scans already combine repeated successor IDs.
        children = []
        components = []
        for history, row in zip((self.seen[self.start :], self.seen), self.log_weights, strict=True):
            length, votes = diagnostic._scan(history, len(p))
            q = (p + votes) / 2 if length else p
            w = np.exp(row - row.max())
            w /= w.sum()
            children.append((q, w[0] * p + w[1] * q))
            mass = w[1] / 2 if length else 0.0
            components.append(np.concatenate(([1 - mass], mass * votes)))

        (near, b), (full, f) = children
        remaining = max(0.0, CAP - self.excess)
        alpha = _weight(*components, remaining)
        mixed = (1 - alpha) * b + alpha * f
        floor = (1 + math.exp(-remaining)) / 2
        check(
            all(abs(v.sum() - 1) < 1e-11 and v.min() >= 0 for v in (p, b, f, mixed))
            and (mixed >= (floor - 1e-12) * b).all(),
            "dense distribution or pointwise floor",
        )
        self.changed |= bool(np.max(np.abs(mixed - b)) > 1e-12)
        self.pending = p, near, full, b, mixed
        return np.stack((p, mixed))

    def observe(self, token):
        p, near, full, b, mixed = (float(x[token]) for x in self.pending)
        check(min(p, near, full, b, mixed) > 0, "dense reference underflow")
        self.log_weights += np.log([[p, near], [p, full]])
        self.log_weights -= self.log_weights.max(axis=1, keepdims=True)
        # Largest excess over all spans ending at this token, including the empty span.
        delta = math.log1p((b - mixed) / mixed) if b >= mixed / 2 else math.log(b) - math.log(mixed)
        self.excess = max(0.0, self.excess + delta)
        check(self.excess <= CAP + 1e-9, "dense span limit")
        self.seen.append(token)
        self.pending = None


def compare(net, queries=2):
    """Reuse the 12-decision greedy/replay harness and require an active intervention."""
    references = []

    def reference(prefix, start):
        references.append(Dense(prefix, start))
        return references[-1]

    out = bind(diagnostic.compare, Dense=reference, Session=Session)(net, queries)
    check(
        len(references) == 1
        and references[0].changed
        and out["admitted"] > 0
        and out["greedy_mismatches"] == 0
        and out["replay_equal"]
        and out["native_base_id_match"]
        and out["max_dense_nats"] < 1e-10
        and out["max_normalization_error"] < 1e-11,
        "inactive mass floor or wrong greedy prediction or probability",
    )
    return out


def run(root):
    from guard_greedy import trained

    out = bind(trained.run, compare=compare)(root)
    return dict(out, method="mass-floor-v1")


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    print(json.dumps(run(cli.parse_args().root), allow_nan=False, indent=2, sort_keys=True))
