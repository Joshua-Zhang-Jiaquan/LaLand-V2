"""Post hoc pair and domain sensitivity of the registered continuous 65K contrast."""

import argparse
import json
from pathlib import Path

import numpy as np

from donor_65.members import read, require
from source_65 import recheck

PIN = "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073"
EVIDENCE = (
    Path(__file__).resolve().parents[1] / "source_65" / "evidence" / "step-8954.json"
)
COUNTS = recheck.COUNTS
DOMAINS = recheck.DOMAINS
N = sum(COUNTS)
METRICS = ("gain_4", "gain_16", "identity", "donated_minus_4", "gain_4_to_16")


def vector(x):
    """Last dimension is condition. Positive gains reduce loss. Penalties raise it."""
    a = recheck.contrasts(x)
    y = np.stack(
        [
            a["gain_4"],
            a["gain_16"],
            a["identity"],
            x[..., 5] - x[..., 0],
            x[..., 0] - x[..., 1],
        ],
        axis=-1,
    )
    require(
        np.allclose(y[..., 2], y[..., 0] + y[..., 3], rtol=0, atol=2e-14)
        and np.allclose(y[..., 0], y[..., 1] + y[..., 4], rtol=0, atol=2e-14),
        "contrast decomposition",
    )
    return y


def resamples():
    groups = np.repeat(DOMAINS, COUNTS)
    rows = recheck.draws()
    require(
        rows.shape == (10000, N)
        and np.array_equal(groups[rows], np.tile(groups, (len(rows), 1))),
        "resamples must retain pair strata",
    )
    counts = np.zeros_like(rows)
    np.add.at(counts, (np.arange(len(rows))[:, None], rows), 1)
    for label in ("all", *DOMAINS):
        keep = groups != label
        weights = counts[:, keep] / float(keep.sum())
        require(
            np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-14),
            "broken resampling weights",
        )
        yield label, keep, weights


def describe(values, weights):
    require(
        values.ndim == 2
        and values.shape[1] == len(METRICS)
        and values.shape[0] == weights.shape[1]
        and len(values) > 1
        and np.isfinite(values).all(),
        "bad pair values",
    )
    interval = np.quantile(weights @ values, [0.025, 0.975], axis=0)
    loo = (values.sum(axis=0) - values) / (len(values) - 1)
    return {
        key: dict(
            mean=float(col.mean()),
            ci95=interval[:, i].tolist(),
            median=float(np.median(col)),
            positive_pairs=int((col > 0).sum()),
            equal_pairs=int((col == 0).sum()),
            drop_one_range=[float(loo[:, i].min()), float(loo[:, i].max())],
        )
        for i, (key, col) in enumerate(zip(METRICS, values.T, strict=True))
    }


def analyze(data):
    require(
        data.shape == (2, N, 2, 8, 2, 8, 32)
        and np.isfinite(data).all()
        and (data >= 0).all(),
        "invalid input scores",
    )
    # Aggregate directions, blocks and positions using equal weight inside each pair.
    x = data.mean(axis=(2, 5, 6), dtype=np.float64)
    live = vector(x[..., 0])
    off = vector(x[..., 1])
    out = {}
    for label, mask, weights in resamples():
        summary = {}
        for mode, values in (
            ("live", live),
            ("off", off),
            ("live_minus_off", live - off),
        ):
            # Keep all contrasts paired *before* bootstrapping, including F2 minus F1.
            stats = {
                name: describe(v[mask], weights)
                for name, v in zip(
                    (*recheck.READERS, "F2_minus_F1"),
                    (*values, values[0] - values[1]),
                    strict=True,
                )
            }
            summary[mode] = stats
        out[label] = dict(pairs=int(mask.sum()), statistics=summary)
    return out


def run(folder, report=EVIDENCE):
    locked = read(report, PIN)
    raw = recheck.load(folder, locked)
    verification = recheck.verify(raw, locked["results"]["readers"])
    result = analyze(raw)
    for mode in ("live", "off"):
        for reader in (*recheck.READERS, "F2_minus_F1"):
            series = result["all"]["statistics"][mode][reader]
            original = locked["results"]["readers"][reader.replace("_minus_", "_vs_")][
                mode
            ]["all"]
            for k in METRICS[:3]:
                require(
                    abs(series[k]["mean"] - original[k]["mean"]) < 1e-12
                    and np.allclose(
                        series[k]["ci95"], original[k]["ci95"], atol=1e-12, rtol=0
                    ),
                    "original interval did not reproduce",
                )
    return dict(
        post_hoc=True,
        aggregate=PIN,
        original_recheck=verification,
        step=8954,
        seed=42,
        replications=10000,
        full=result.pop("all"),
        omitted=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", required=True, type=Path)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
