"""Paired ordinary-text effects under a fixed, prefix-only admission decision."""

import numpy as np

DOMAINS = ("english", "chinese", "math", "qa")
N = 59
DRAWS = 10000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def from_counterfactual(row):
    """Select previously scored readouts only at the blocks the rule would redirect."""
    group = np.asarray(row["group"])
    change = np.asarray(row["changed"])
    require(
        group.shape == change.shape == (8,)
        and group.dtype.kind in "iu"
        and np.isin(group, (0, 1, 2)).all()
        and change.dtype.kind == "b"
        and np.array_equal(change, group != 0),
        "unexpected address changes",
    )
    result = dict(group=group.tolist(), redirected=(group == 2).tolist())
    for k in ("first", "mean"):
        a = np.asarray(row[k], dtype=np.float64).copy()
        require(
            a.shape == (8, 3, 2)
            and np.isfinite(a).all()
            and (a >= 0).all()
            and np.array_equal(a[~change, 1], a[~change, 2]),
            "invalid source losses",
        )
        a[group != 2, 2] = a[group != 2, 1]
        result[k] = a.tolist()
    validate(result)
    return result


def validate(row):
    require(
        set(row) == {"group", "redirected", "first", "mean"}
        and len(row["group"]) == len(row["redirected"]) == 8
        and all(
            type(g) is int and g in (0, 1, 2) and type(on) is bool and on == (g == 2)
            for g, on in zip(row["group"], row["redirected"], strict=True)
        ),
        "wrong group, routing or query count",
    )
    unchanged = ~np.asarray(row["redirected"])
    for field in ("first", "mean"):
        a = np.asarray(row[field])
        require(
            a.shape == (8, 3, 2)
            and a.dtype.kind == "f"
            and np.isfinite(a).all()
            and (a >= 0).all()
            and np.array_equal(a[unchanged, 1], a[unchanged, 2]),
            "unpaired losses",
        )
    require(
        (np.asarray(row["first"]) <= 32 * np.asarray(row["mean"]) + 1.0e-10).all(),
        "first loss exceeds total",
    )


def columns(x):
    require(x.shape == (4 * N, 8, 3, 2), "incomplete panel")
    short, native, gate = (x[:, :, j] for j in range(3))
    return dict(
        short=short[:, :, 0],
        native=native[:, :, 0],
        gated=gate[:, :, 0],
        gain_over_native=(native - gate)[:, :, 0],
        gain_over_short=(short - gate)[:, :, 0],
        native_over_short=(short - native)[:, :, 0],
        gain_over_native_without_copy=(native - gate)[:, :, 1],
        gain_over_short_without_copy=(short - gate)[:, :, 1],
        copy_interaction=(native - gate)[:, :, 0] - (native - gate)[:, :, 1],
    )


def summarize(rows):
    require(len(rows) == 4 * N, "all documents required")
    for row in rows:
        validate(row)
    groups = np.asarray([row["group"] for row in rows])
    first, all_slots = (np.asarray([r[k] for r in rows]) for k in ("first", "mean"))
    weights = np.random.default_rng(42).multinomial(
        N, np.full(N, 1 / N), size=(DRAWS, 4)
    )
    out = {}
    for name, values in (
        ("all", all_slots),
        ("first", first),
        ("later", (32.0 * all_slots - first) / 31.0),
    ):
        data = columns(values)
        # Equal target counts. Resample paired document contributions before
        # computing the four-domain mean, retaining unchanged blocks as zeros.
        docs = np.stack([t.mean(1) for t in data.values()], -1)
        by_domain = docs.reshape(4, N, -1)
        draws = np.zeros((DRAWS, len(data)))
        for d in range(4):
            draws += (weights[:, d, :] @ by_domain[d]) / (4 * N)
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
        out[name] = {
            k: dict(
                mean=float(docs[:, j].mean()),
                interval=ci[:, j].tolist(),
                domains={
                    v: float(by_domain[i, :, j].mean()) for i, v in enumerate(DOMAINS)
                },
                positive=int((docs[:, j] > 0).sum()),
                negative=int((docs[:, j] < 0).sum()),
            )
            for j, k in enumerate(data)
        }
    for key in out["all"]:
        expected = (out["first"][key]["mean"] + 31 * out["later"][key]["mean"]) / 32
        require(abs(expected - out["all"][key]["mean"]) < 1.0e-10, "denominator drift")
    return dict(
        documents=4 * N,
        blocks=groups.size,
        targets=groups.size * 32,
        draws=DRAWS,
        local=int((groups == 0).sum()),
        kept_remote=int((groups == 1).sum()),
        redirected=int((groups == 2).sum()),
        changed_documents=int((groups == 2).any(-1).sum()),
        effects=out,
    )
