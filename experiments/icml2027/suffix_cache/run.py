"""Score the preregistered F2 continuation cache on the same 40 suffixes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from .engine import HORIZONS, N, census, check, collect, distribution, score, winners
from .analysis import panel
from .material import SHORT, material
from .oracle import audit

HERE = Path(__file__).resolve().parent
PIN = "6e724f756c062d85f2bc6d31b13577af9822d5f6662e9337fb568d0d875675f5"


def hashfile(path):
    check(path.is_file() and not path.is_symlink(), "wrong source")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(ids, i):
    x = ids[i]
    other = np.concatenate([ids[i ^ 1, :-16384], x[-16384:]])
    check(
        not np.array_equal(x, other)
        and all(np.array_equal(x[-n:], other[-n:]) for n in HORIZONS[:2]),
        "bad donation",
    )
    return [x[-n:] for n in HORIZONS] + [other]


def assignment(ids, bases):
    check(ids.shape == (40, 65536) and bases.shape == (2, 40, N), "wrong count")
    audit_stats = [Counter() for _ in range(4)]
    changed = 0
    decisions = 0
    gap = 0.0
    worst = 0.0
    correct = np.zeros((40, N), dtype=bool)
    results = np.empty((2, 40, 4, 3, N), dtype=np.float64)
    for i in range(40):
        views = pair(ids, i)
        y = ids[i, -N:]
        previous = None
        for h, seq in enumerate(views):
            rows = collect(seq)
            counts, hits = census(rows, len(seq), y)
            audit_stats[h].update(counts)
            if h == 1:
                previous = rows
            if h == 2:
                correct[i] = hits
                for a, b in zip(previous, rows, strict=True):
                    changed += int(
                        dict(distribution(winners(a))) != dict(distribution(winners(b)))
                    )
                    decisions += int(
                        tuple((k + 49152, s, n) for k, s, n in winners(a)) != winners(b)
                    )
            for j in range(2):
                loss, err = score(bases[j, i], y, rows)
                original, ref = audit(seq, bases[j, i])
                check(original == rows, "postings differ from independent scan")
                worst = max(worst, float(np.max(np.abs(loss - ref))))
                gap = max(gap, float(err))
                check(
                    np.allclose(loss, ref, rtol=0, atol=1e-10),
                    "loss differs from independent scan",
                )
                results[j, i, h] = loss
            if i in (0, 1, 20, 21):
                pivot = 107
                mutated = seq.copy()
                mutated[-N + pivot :] = (mutated[-N + pivot :] + 1) % 248070
                counter = collect(mutated)
                check(counter[: pivot + 1] == rows[: pivot + 1], "noncausal lookup")
                for j in range(2):
                    other, _ = score(bases[j, i], mutated[-N:], counter)
                    check(
                        np.array_equal(results[j, i, h, :, :pivot], other[:, :pivot]),
                        "outcome leakage",
                    )
    periods = ("4K", "16K", "65K", "donation")
    return dict(
        controls=dict(
            distribution_changes=changed,
            ordered_winner_changes=decisions,
            independent_cache_traces=160,
            independent_score_trajectories=320,
            max_abs_score_disagreement=worst,
            max_abs_log_product_residual=gap,
            lookahead_checks=16,
        ),
        activity={
            k: dict(value) for k, value in zip(periods, audit_stats, strict=True)
        },
        comparisons={
            f"neural_{w}": panel(b, r, correct)
            for w, b, r in zip(HORIZONS[1:], bases, results, strict=True)
        },
    )


def run(**kwargs):
    check(hashfile(HERE / "DESIGN.md") == PIN, "changed protocol")
    import torch

    torch.set_num_threads(1)
    ids, bases, pin = material(**kwargs)
    return dict(
        arm="F2",
        step=8954,
        seed=42,
        split="development",
        model=pin,
        plan=PIN,
        crop=SHORT,
        implementation={p.name: hashfile(p) for p in sorted(HERE.glob("*.py"))},
        numpy=np.__version__,
        pairs=20,
        targets=10240,
        draws=10000,
        prior="neural_16384.posterior_length",
        **assignment(ids, bases),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "archive", "short", "long"):
        p.add_argument("--" + key, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
