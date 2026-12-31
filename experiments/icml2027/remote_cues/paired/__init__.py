"""Second implementation of the paired language effects, including CPU/GPU drift."""

import numpy as np

from data import check
from remote_cues import summary as s

N = s.N * len(s.DOMAINS)


def strict(row):
    s.checked(row)
    # A local address survives cropping. Every more recent matching local
    # posting is unchanged, and local ties use the same relative order.
    check(
        all((g != 0) == c for g, c in zip(row["group"], row["changed"], strict=True)),
        "unexpected reroute within the local window",
    )
    check(
        (np.asarray(row["first"]) <= 32.0 * np.asarray(row["mean"]) + 1.0e-10).all(),
        "first-position loss cannot exceed total block loss",
    )


def drift(rows, reference):
    cpu = np.asarray([row["mean"] for row in rows]).mean(axis=1)[:, :2, 0]
    gpu = np.asarray(reference, dtype=np.float64)
    check(
        cpu.shape == gpu.shape == (N, 2) and np.isfinite(gpu).all(),
        "missing native results",
    )
    context = (cpu[:, 0] - cpu[:, 1]) - (gpu[:, 0] - gpu[:, 1])
    return dict(
        mean=float(context.mean()),
        absolute_mean=float(np.abs(context).mean()),
        absolute_max=float(np.abs(context).max()),
        sign_changes=int(((cpu[:, 0] - cpu[:, 1]) * (gpu[:, 0] - gpu[:, 1]) < 0).sum()),
    )


def features(x):
    """[arm, document, block, condition, mode]. Return improvements in nats."""
    short, full, forced = (x[:, :, :, i, :] for i in range(3))
    gain = short - full
    address = forced - full
    other = short - forced
    out = {}
    for idx, arm in enumerate(("F1", "F2")):
        out[arm + "_context"] = gain[idx, ..., 0]
        out[arm + "_address"] = address[idx, ..., 0]
        out[arm + "_without_pointer"] = address[idx, ..., 1]
        out[arm + "_remaining"] = other[idx, ..., 0]
    out.update(
        F2_over_F1_4k=short[0, ..., 0] - short[1, ..., 0],
        F2_over_F1_16k=full[0, ..., 0] - full[1, ..., 0],
        extra_context=gain[1, ..., 0] - gain[0, ..., 0],
        extra_address=address[1, ..., 0] - address[0, ..., 0],
        extra_address_without_pointer=address[1, ..., 1] - address[0, ..., 1],
        extra_remaining=other[1, ..., 0] - other[0, ..., 0],
    )
    check(
        np.allclose(
            out["extra_context"],
            out["extra_remaining"] + out["extra_address"],
            atol=1e-11,
            rtol=0.0,
        )
        and np.allclose(
            out["extra_context"],
            out["F2_over_F1_16k"] - out["F2_over_F1_4k"],
            atol=1e-11,
            rtol=0.0,
        ),
        "inconsistent decomposition",
    )
    return out


def compare(one, two):
    check(len(one) == len(two) == N, "missing paired documents")
    for a, b in zip(one, two, strict=True):
        strict(a)
        strict(b)
        check(
            a["group"] == b["group"] and a["changed"] == b["changed"],
            "unmatched groups",
        )
    groups = np.asarray([row["group"] for row in one])
    # Sample the actual document IDs. This is independent of the multinomial
    # implementation used in the two reports. All contrasts share each draw.
    rng = np.random.default_rng(42)
    sampled = rng.integers(0, s.N, size=(s.DRAWS, len(s.DOMAINS), s.N), dtype=np.int32)
    sampled += np.arange(len(s.DOMAINS))[None, :, None] * s.N
    indices = sampled.reshape(s.DRAWS, N)
    results = {}
    for j, label in enumerate(("all", *s.GROUPS), start=-1):
        use = np.ones_like(groups, dtype=bool) if j == -1 else groups == j
        counts = use.sum(1)
        denominator = counts[indices].sum(1)
        kept = denominator > 0
        documents = int(use.any(1).sum())
        blocks = int(counts.sum())
        item = dict(documents=documents, blocks=blocks, valid_draws=int(kept.sum()))
        if blocks:
            for key in ("mean", "first"):
                raw = np.asarray([[r[key] for r in rows] for rows in (one, two)])
                cols = features(raw)
                averages = np.stack([(use * v).sum(1) for v in cols.values()], -1)
                means = averages.sum(0) / blocks
                band = None
                if documents >= 10 and kept.sum() >= 0.99 * s.DRAWS:
                    # Limit the working set by resampling 128 groups at a time.
                    numerator = np.concatenate(
                        [
                            averages[indices[i : i + 128]].sum(1)
                            for i in range(0, s.DRAWS, 128)
                        ]
                    )
                    band = np.quantile(
                        numerator[kept] / denominator[kept, None],
                        [0.025, 0.975],
                        axis=0,
                    )
                item[key] = {
                    name: dict(
                        estimate=float(means[i]),
                        interval=None if band is None else band[:, i].tolist(),
                    )
                    for i, name in enumerate(cols)
                }
        results[label] = item
    return results
