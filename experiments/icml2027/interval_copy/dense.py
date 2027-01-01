"""Generated inputs only. Reuse the original greedy workload with an independent dense reader."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from confirmation_training.binding import bind
from guard_greedy import diagnostic, trained
from suffix_cache.engine import check
from .greedy import Session


class Dense:
    """Compute probabilities directly, including a full-vocabulary update for every prediction."""

    def __init__(self, prefix, start):
        self.seen = list(prefix)
        self.start = start
        self.a = 1.0
        self.limit = self.b = 2**0.25 - 1

    def predict(self, e):
        p = diagnostic._base(e)
        recent, local = diagnostic._scan(self.seen[self.start :], len(p))
        best, all_votes = diagnostic._scan(self.seen, len(p))
        hits = [
            i for i in range(len(self.seen) - 1, 3, -1) if self.seen[i - 4 : i] == self.seen[-4:]
        ][:4]
        active = (
            best >= 8
            and best > recent
            and all(
                i < self.start or i < best or self.seen[i - best : i] != self.seen[-best:]
                for i in hits
            )
        )
        q = (p + local) / 2 if recent else p
        base = (p + self.a * q) / (1 + self.a)
        alt = (base + all_votes) / 2 if active else base
        self.components = p, q, base, alt
        return np.stack((p, (base + self.b * alt) / (1 + self.b)))

    def observe(self, token):
        p, q, base, alt = self.components
        self.a *= q[token] / p[token]
        self.b = min(self.limit, self.b * (alt[token] / base[token]))
        self.seen.append(token)


compare = bind(diagnostic.compare, Dense=Dense, Session=Session)


def run(root):
    out = bind(trained.run, compare=compare)(root)
    for r in out["results"]:
        check(
            r["greedy_mismatches"] == 0
            and r["replay_equal"]
            and r["native_base_id_match"]
            and r["admitted"] > 0
            and r["max_dense_nats"] < 1e-10
            and r["max_normalization_error"] < 1e-11,
            "wrong greedy prediction or probability",
        )
    return dict(out, method="interval-copy-v1")


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    print(json.dumps(run(cli.parse_args().root), allow_nan=False, indent=2, sort_keys=True))
