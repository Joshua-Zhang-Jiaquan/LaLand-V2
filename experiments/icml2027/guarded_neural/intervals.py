"""Paired stratified document estimates on two lengths. No neural imports."""

import numpy as np

ARMS = ("neural", "original", "guarded", "shuffle")
LENGTHS = ("4096", "16384")
DOMAINS = ("english", "chinese", "math", "qa")
DRAWS = 10000
SEED = 20261229


def need(ok, why):
    if not ok:
        raise ValueError(why)


def captures(records):
    need(len(records) == 128 and all(r["unit"] == n for n, r in enumerate(records)), "missing pair")
    value = np.zeros((2, 256, 4))
    inactive = np.empty((2, 256))
    stats = {}
    for j, cap in enumerate(LENGTHS):
        docs = [item for row in records for item in row[cap]["results"]]
        need(len(docs) == 256, "paired inventory")
        value[j] = np.array([doc["active"] for doc in docs])
        inactive[j] = [doc["inactive"] for doc in docs]
        largest = 0.0
        top = {}
        for k, arm in enumerate(ARMS):
            names = ("hits", "wins", "losses", "changed")
            for doc in docs:
                x = doc["top"][arm]
                before = doc["top"]["original"]["hits"]
                need(
                    set(x) == set(names)
                    and all(type(v) is int and 0 <= v <= 32 for v in x.values())
                    and x["hits"] - before == x["wins"] - x["losses"]
                    and x["wins"] <= 32 - before
                    and x["losses"] <= before
                    and x["wins"] + x["losses"] <= x["changed"] <= 32 - (before - x["losses"])
                    and (arm != "original" or not x["changed"]),
                    "invalid top counters",
                )
                need(0 <= doc["max_dense_error"] <= 5e-5, "dense mismatch")
                largest = max(largest, doc["max_dense_error"])
            top[arm] = {name: sum(doc["top"][arm][name] for doc in docs) for name in names}
        counts = {}
        for name in ("guarded", "shuffle"):
            r = [unit[cap]["reverts"][name] for unit in records]
            need(all(type(x) is int and 0 <= x <= 64 for x in r), "wrong reversion count")
            counts[name] = sum(r)
        stats[cap] = dict(top=top, max_dense_error=largest, reverts=counts)
    need(
        np.isfinite(value).all()
        and np.isfinite(inactive).all()
        and (value > 0).all()
        and (inactive > 0).all(),
        "nonfinite or missing loss",
    )
    return value, inactive, stats


def paired(value, weights):
    need(
        value.shape[0] == weights.shape[1] and value.ndim == 2 and value.shape[1] == 4,
        "unaligned cells",
    )
    sample = weights @ value / len(value)
    average = value.mean(0)

    def interval(mean, draws):
        return dict(
            change=float(mean),
            interval95=np.quantile(draws, [0.025, 0.975], method="linear").tolist(),
        )

    return dict(
        means=dict(zip(ARMS, average.tolist(), strict=True)),
        guarded_minus={
            arm: interval(average[2] - average[k], sample[:, 2] - sample[:, k])
            for k, arm in enumerate(ARMS)
            if k != 2
        },
    )


def group(active, inactive, weights):
    full = (active + inactive[:, None]) / 256
    return dict(
        tokens=256 * len(active),
        active_tokens=32 * len(active),
        inactive=float(inactive.mean() / 224),
        active=paired(active / 32, weights),
        all=paired(full, weights),
    )


def summarize(records):
    x, idle, stats = captures(records)
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(0, 64, size=(4, DRAWS, 64))
    # Accumulate one multiplicity table per domain. Match each document on all cells and lengths.
    weights = np.zeros((DRAWS, 256), dtype=np.float64)
    for k, index in enumerate(draw):
        np.add.at(weights, (np.arange(DRAWS)[:, None], index + 64 * k), 1)
    need((weights.reshape(DRAWS, 4, 64).sum(2) == 64).all(), "invalid resampling stratum")
    for j, cap in enumerate(LENGTHS):
        stats[cap]["overall"] = group(x[j], idle[j], weights)
        stats[cap]["domains"] = {}
        for k, name in enumerate(DOMAINS):
            cut = slice(64 * k, 64 * (k + 1))
            stats[cap]["domains"][name] = group(x[j, cut], idle[j, cut], weights[:, cut])
    full = (x + idle[:, :, None]) / 256
    delta = full[0] - full[1]
    samples = weights @ delta / 256
    shift = {
        key: dict(
            change=float(delta[:, k].mean()),
            interval95=np.quantile(samples[:, k], [0.025, 0.975], method="linear").tolist(),
        )
        for k, key in enumerate(ARMS)
    }
    primary = stats["16384"]["overall"]["all"]["guarded_minus"]
    positive = all(primary[k]["interval95"][1] < 0 for k in ("original", "shuffle"))
    eligible = positive and all(
        x["overall"]["all"]["guarded_minus"]["neural"]["interval95"][1] <= 0.001
        and x["top"]["guarded"]["hits"] >= x["top"]["original"]["hits"]
        for x in stats.values()
    )
    return dict(
        lengths=stats,
        draws=DRAWS,
        seed=SEED,
        short_minus_full=shift,
        primary_passed=positive,
        consider_generation=eligible,
    )
