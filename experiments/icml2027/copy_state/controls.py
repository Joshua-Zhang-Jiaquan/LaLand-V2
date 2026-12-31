"""Registered secondary controls with the same base coefficients and one extra scalar."""

import numpy as np

from . import Record, check, fit, sigmoid, solve, state

ALT = ("Last", "Gate", "Slot")
ALL = ("A", "B", "C", "D", "D_zero", *ALT)
CONTRASTS = (
    ("C", "D"),
    ("A", "D"),
    ("B", "D"),
    ("C", "D_zero"),
    ("D_zero", "D"),
    ("A", "C"),
    ("A", "B"),
    *((mode, "D") for mode in ALT),
)
DRAWS = 10000


def controls(r):
    base = r.features()[..., :3]
    g = sigmoid(r.u)
    q = sigmoid(r.z)
    last = np.zeros_like(g)
    last[..., 1:] = (q[..., :-1] - g[..., :-1]) / 8.0
    gate = state(np.zeros_like(g), g)
    slot = np.broadcast_to(np.arange(32) / 31.0, g.shape)
    return {
        tag: np.concatenate((base, item[..., None]), axis=-1)
        for tag, item in zip(ALT, (last, gate, slot), strict=True)
    }


def fit_all(train):
    result = fit(train)
    for tag, x in controls(train).items():
        result[tag] = solve(train, x)
    return result


def predict(r, fits):
    check(set(fits) == {"B", "C", "D", *ALT}, "unexpected fit")
    shifts = r.shifts({tag: fits[tag]["weights"] for tag in ("B", "C", "D")})
    for tag, x in controls(r).items():
        shifts[tag] = x @ np.asarray(fits[tag]["weights"], dtype=np.float64)
    # Reuse the common part at the first slot to avoid order-of-sum noise.
    check(
        np.array_equal(shifts["D"][..., 0], shifts["D_zero"][..., 0]),
        "first-slot change",
    )
    return {tag: r.changed(shifts[tag]) for tag in ALL}


def summarize(values):
    columns = {}
    for width, methods in values.items():
        for method in ALL:
            costs = methods[method]
            check(costs.shape == (128, 8, 32), "incomplete packet")
            for part, block in (
                ("all", costs),
                ("first", costs[..., :1]),
                ("later", costs[..., 1:]),
            ):
                columns[width, part, method] = block.mean(axis=(1, 2))
    for part in ("all", "first", "later"):
        for width in ("16K", "4K"):
            for a, b in CONTRASTS:
                columns[width, part, a + "_minus_" + b] = (
                    columns[width, part, a] - columns[width, part, b]
                )
            check(
                np.allclose(
                    columns[width, part, "C_minus_D"],
                    columns[width, part, "C_minus_D_zero"]
                    + columns[width, part, "D_zero_minus_D"],
                    atol=1e-12,
                    rtol=0.0,
                ),
                "state decomposition failed",
            )
        for a, b in CONTRASTS:
            key = a + "_minus_" + b
            columns["16K_minus_4K", part, key] = (
                columns["16K", part, key] - columns["4K", part, key]
            )

    x = np.stack(list(columns.values()), axis=1)
    rng = np.random.default_rng(42)
    bootstrap = np.empty((DRAWS, len(columns)))
    for i in range(0, DRAWS, 250):
        w = rng.multinomial(128, np.full(128, 1 / 128), size=250)
        bootstrap[i : i + 250] = w @ x / 128
    ci = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    summary = {}
    for j, (width, part, key) in enumerate(columns):
        summary.setdefault(width, {}).setdefault(part, {})[key] = dict(
            mean=float(x[:, j].mean()),
            ci95=ci[:, j].tolist(),
            positive=int((x[:, j] > 0).sum()),
            negative=int((x[:, j] < 0).sum()),
        )
    return summary


def analyze(train, early, short):
    check(
        all(isinstance(r, Record) for r in (train, early, short)), "wrong measurements"
    )
    check(
        train.u.shape == (256, 8, 32)
        and early.u.shape == short.u.shape == (128, 8, 32),
        "incorrect cohort sizes",
    )
    fits = fit_all(train)
    result = summarize({"16K": predict(early, fits), "4K": predict(short, fits)})
    full = result["16K"]["all"]
    return dict(
        fits=fits,
        effects=result,
        draws=DRAWS,
        seed=42,
        eligible_development=(
            full["C_minus_D"]["ci95"][0] > 0 and full["A_minus_D"]["mean"] > 0
        ),
    )
