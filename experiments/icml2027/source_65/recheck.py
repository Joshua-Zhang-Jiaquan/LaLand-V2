"""Independently regrade original and donated likelihoods from authenticated arrays."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from donor_65.members import read, require

COUNTS = (16, 7, 16, 16)
READERS = ("F2", "F1")
DOMAINS = ("en", "zh", "math", "qa")


def draws():
    # Direct sampling of pairs, without multiplying by a matrix of frequencies.
    rng = np.random.default_rng(42)
    start = 0
    groups = []
    for n in COUNTS:
        groups.append(start + rng.integers(n, size=(10000, n)))
        start += n
    return np.concatenate(groups, axis=1)


def load(folder, report):
    chain = sha256()
    records = []
    for i, name in enumerate(
        ["bind.json"] + [f"pair-{j:03d}.json" for j in range(110)]
    ):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "missing pair")
        raw = path.read_bytes()
        chain.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
        x = json.loads(raw)
        if i == 0:
            require(x == report["binding"], "wrong registration")
        else:
            require(x["index"] == i - 1, "wrong order")
            records.append(x)
    require(chain.hexdigest() == report["receipt"], "wrong archive checksum")
    data = np.stack(
        [
            np.frombuffer(b64decode(r["likelihood"], validate=True), dtype="<f4")
            for r in records
        ]
    ).reshape(2, 55, 2, 8, 2, 8, 32)
    flags = np.array([r["redirects"] for r in records]).reshape(2, 55, 2, 2, 8)
    require(
        np.isfinite(data).all()
        and (data >= 0).all()
        and flags.dtype == np.bool_
        and np.array_equal(flags[0], flags[1]),
        "nonfinite input or different redirects",
    )
    for origin in (0, 1):
        k = 2 + origin * 3
        require(
            np.array_equal(
                data[:, :, :, k + 2],
                np.where(
                    flags[:, :, :, origin, None, :, None],
                    data[:, :, :, k + 1],
                    data[:, :, :, k],
                ),
            ),
            "mismatched branch selection",
        )
    return data


def contrasts(x):
    short, mid, native, local, cued, donated, fixed, donated_cued = np.moveaxis(
        x, -1, 0
    )
    return dict(
        short=short,
        mid=mid,
        long=native,
        gain_4=short - native,
        gain_16=mid - native,
        identity=donated - native,
        address=local - native,
        repair=native - cued,
        local_identity=fixed - local,
        cued_gain_4=short - cued,
        cued_gain_16=mid - cued,
        cued_identity=donated_cued - cued,
    )


def verify(data, stats):
    indices = draws()
    worst = 0
    count = 0
    for slot, sl in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        for m, mode in enumerate(("live", "off")):
            # Collapse both directions, then the chosen positions, inside a pair.
            x = data[:, :, :, :, m, :, sl].mean(axis=(2, 4, 5), dtype=np.float64)
            by = {key: contrasts(v) for key, v in zip(READERS, x, strict=True)}
            by["F2_vs_F1"] = {
                k: (
                    by["F1"][k] - v
                    if k in ("short", "mid", "long")
                    else v - by["F1"][k]
                )
                for k, v in by["F2"].items()
            }
            for reader, series in by.items():
                for key, values in series.items():
                    reference = stats[reader][mode][slot][key]
                    interval = np.quantile(values[indices].mean(1), [0.025, 0.975])
                    errors = [
                        abs(values.mean() - reference["mean"]),
                        *np.abs(interval - reference["ci95"]),
                    ]
                    cursor = 0
                    for group, n in zip(DOMAINS, COUNTS, strict=True):
                        errors.append(
                            abs(
                                values[cursor : cursor + n].mean()
                                - reference["by_domain"][group]
                            )
                        )
                        cursor += n
                    worst = max(worst, *errors)
                    count += 1
    require(worst < 1e-12, "resampling discrepancy")
    return dict(intervals=count, max_abs=float(worst))


def run(folder, report, expected):
    agg = read(report, expected)
    data = load(folder, agg)
    return dict(aggregate=expected, **verify(data, agg["results"]["readers"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--expected", required=True)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, indent=2))
