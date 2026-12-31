"""One draw per document, shared by all contrasts. Only aggregates leave this module."""

import numpy as np

from data import check
from evaluation.development import DOMAINS
from state_intervention import MODES

from . import HEADS, N, POLICIES


def _intervals(values):
    # Same random stream as evaluation.score_checkpoint._head_effect with
    # 58 draws per stratum. Multiplicities avoid a draws x docs x columns cube.
    rng = np.random.default_rng(42)
    weights = np.zeros((10000, 4, 58), dtype=np.uint8)
    for d in range(4):
        picks = rng.integers(58, size=(10000, 58))
        np.add.at(weights[:, d], (np.arange(10000)[:, None], picks), 1)
    samples = (weights.reshape(10000, N) @ values) / N
    return np.quantile(samples, [0.025, 0.975], axis=0).T


def summarize(loss):
    """NLL axes are document, width, noise, head, state path and suffix token."""
    check(
        isinstance(loss, np.ndarray)
        and loss.dtype in (np.float32, np.float64)
        and loss.ndim == 6
        and loss.shape[:4] == (N, 2, 3, 2)
        and loss.shape[4] in (1, 3)
        and loss.shape[5] == 256
        and np.isfinite(loss).all()
        and (loss >= 0).all()
        and np.array_equal(loss[:, 1, 0], loss[:, 1, 1]),
        "invalid or unpaired state scores",
    )
    slots = loss.reshape(*loss.shape[:-1], 8, 32).mean(axis=-2, dtype=np.float64)
    x = np.stack((slots.mean(-1), slots[..., 0], slots[..., 1:].mean(-1)), -1)
    columns = {}
    for p, policy in enumerate(POLICIES):
        for h, head in enumerate(HEADS):
            short, full = x[:, 0, p, h], x[:, 1, p, h]
            prefix = f"{policy}.{head}."
            for name, v in (("4k", short), ("16k", full), ("context", short - full)):
                columns[prefix + name] = v[:, 0]
                if v.shape[1] == 3:
                    live, reset, skip = (
                        v[:, MODES.index(k)] for k in ("native", "reset", "skip_only")
                    )
                    columns[prefix + name + ".feedback"] = skip - live
                    columns[prefix + name + ".skip"] = reset - skip
                    columns[prefix + name + ".total"] = reset - live
            if policy != "native":
                columns[prefix + "sensitivity"] = (
                    columns[prefix + "context"] - columns[f"native.{head}.context"]
                )
        for name in ("4k", "16k", "context"):
            columns[f"{policy}.pointer.{name}"] = (
                columns[f"{policy}.head_off.{name}"] - columns[f"{policy}.live.{name}"]
            )
    intervals = _intervals(np.stack([v[:, 0] for v in columns.values()], axis=1))
    out = {}
    for (name, values), ci in zip(columns.items(), intervals, strict=True):
        overall, first, later = values.mean(0).tolist()
        means = values[:, 0].reshape(4, 58).mean(1).tolist()
        out[name] = dict(
            mean=overall,
            ci95=ci.tolist(),
            first=first,
            later=later,
            domains=dict(zip(DOMAINS, means, strict=True)),
        )
    return dict(
        documents=N,
        per_domain=58,
        targets=N * 256,
        feedback=loss.shape[4] == 3,
        bootstrap=dict(seed=42, draws=10000, unit="document within domain"),
        signs=dict(
            context="4k - 16k",
            pointer="head_off - live",
            sensitivity="aligned context - native context",
            feedback="skip_only - native",
            skip="reset - skip_only",
            total="reset - native",
        ),
        nats_per_token=out,
    )
