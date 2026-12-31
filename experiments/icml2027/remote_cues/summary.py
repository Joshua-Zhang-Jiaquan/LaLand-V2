"""Whole-document resampling within each of the four fixed domains."""

import numpy as np

from data import check

DOMAINS = ("english", "chinese", "math", "qa")
GROUPS = ("local", "cue", "other_remote")
N = 59
DRAWS = 10000


def packed(groups, changed, scores):
    """Store per-block scalar losses privately, no tokens, addresses or logits."""
    values = scores.double()
    check(
        groups.shape == (1, 8)
        and changed.shape == groups.shape
        and values.shape == (1, 8, 3, 32, 2),
        "wrong dimensions",
    )
    return dict(
        group=groups[0].tolist(),
        changed=changed[0].tolist(),
        mean=values.mean(-2)[0].tolist(),
        first=values[:, :, :, 0, :][0].tolist(),
    )


def checked(data):
    check(
        set(data) == {"mean", "first", "group", "changed"}
        and len(data["group"]) == len(data["changed"]) == 8
        and all(type(i) is int and i in range(3) for i in data["group"])
        and all(type(v) is bool for v in data["changed"])
        and all(
            g == 0 or changed
            for g, changed in zip(data["group"], data["changed"], strict=True)
        ),
        "invalid grouping or substitution",
    )
    for col in ("mean", "first"):
        a = np.asarray(data[col])
        check(
            a.shape == (8, 3, 2)
            and a.dtype.kind == "f"
            and np.isfinite(a).all()
            and (a >= 0).all()
            and np.array_equal(
                a[~np.asarray(data["changed"]), 1], a[~np.asarray(data["changed"]), 2]
            ),
            "invalid paired losses",
        )


def contrasts(a):
    short, long, sub = (a[:, :, i] for i in range(3))
    address = sub - long
    total = short - long
    return dict(
        short=short[:, :, 0],
        full=long[:, :, 0],
        substitution=sub[:, :, 0],
        context=total[:, :, 0],
        address=address[:, :, 0],
        remaining=(short - sub)[:, :, 0],
        context_without_pointer=total[:, :, 1],
        address_without_pointer=address[:, :, 1],
        pointer_difference=address[:, :, 0] - address[:, :, 1],
    )


def describe(rows):
    check(len(rows) == N * len(DOMAINS), "incomplete panel")
    for r in rows:
        checked(r)
    g = np.asarray([r["group"] for r in rows])
    changed = np.asarray([r["changed"] for r in rows])
    raw = {
        key: contrasts(np.asarray([r[key] for r in rows])) for key in ("mean", "first")
    }
    # The multinomial counts are exactly a nonparametric bootstrap of intact
    # documents. Use the same counts for every paired column and stratum.
    rng = np.random.default_rng(42)
    weights = rng.multinomial(N, np.full(N, 1 / N), size=(DRAWS, len(DOMAINS))).reshape(
        DRAWS, -1
    )
    result = {}
    for i, label in enumerate(("all", *GROUPS), -1):
        mask = np.ones_like(g, dtype=bool) if i < 0 else g == i
        counts = mask.sum(1)
        n = int(counts.sum())
        groups = int((counts > 0).sum())
        valid = weights @ counts
        active = valid > 0
        bucket = dict(
            blocks=n,
            documents=groups,
            replacements=int(changed[mask].sum()),
            valid_draws=int(active.sum()),
        )
        if n:
            for key, cols in raw.items():
                sums = np.stack([(v * mask).sum(1) for v in cols.values()], -1)
                pairs = sums.sum(0) / n
                bands = None
                if groups >= 10 and active.sum() >= DRAWS * 0.99:
                    dist = (weights @ sums)[active] / valid[active, None]
                    bands = np.quantile(dist, [0.025, 0.975], axis=0)
                one = {}
                for j, name in enumerate(cols):
                    strata = {}
                    for index, d in enumerate(DOMAINS):
                        take = slice(index * N, (index + 1) * N)
                        k = int(counts[take].sum())
                        strata[d] = float(sums[take, j].sum() / k) if k else None
                    one[name] = dict(
                        estimate=float(pairs[j]),
                        domains=strata,
                        interval=None if bands is None else bands[:, j].tolist(),
                    )
                bucket[key] = one
        result[label] = bucket
    return result
