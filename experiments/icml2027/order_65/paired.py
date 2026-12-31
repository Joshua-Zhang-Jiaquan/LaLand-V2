"""Independent integer resampling of the two completed revision readers."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

from restart_audit import check, read, file_hash
from . import data, OPTIONS, OUTCOMES, LANGUAGES

HERE = Path(__file__).resolve().parent
PIN = "74552bd8fb0c11b6d68a1bf5d0a0e8ff044cc4ed4afc4206b38bda76bedaeeb4"


def paired(delta):
    check(
        delta.shape == (40,) and delta.dtype.kind == "i" and np.max(np.abs(delta)) <= 2,
        "unexpected paired sample",
    )
    generator = np.random.default_rng(42)
    totals = sum(
        delta[i + generator.integers(20, size=(10000, 20))].sum(axis=1) for i in (0, 20)
    )
    return dict(
        mean=float(delta.sum() / 40),
        ci95=(np.percentile(totals, (2.5, 97.5)) / 40).tolist(),
        by_domain=dict(
            zip(LANGUAGES, delta.reshape(2, 20).mean(axis=1).tolist(), strict=True)
        ),
        increased=int((delta > 0).sum()),
        decreased=int((delta < 0).sum()),
        tied=int((delta == 0).sum()),
    )


def compare(row, delta):
    actual = paired(delta)
    check(
        row.keys() == actual.keys()
        and all(
            row[k] == actual[k]
            for k in ("mean", "by_domain", "increased", "decreased", "tied")
        )
        and np.allclose(row["ci95"], actual["ci95"], rtol=0, atol=1e-12),
        "inconsistent interval",
    )


def verify(private):
    full = read(HERE / "evidence/both-8954.json", PIN)
    p = read(HERE / "evidence/f2-8954.json")
    result = full["results"]
    check(
        full["binding"] == p["binding"]
        and p["statistics"] == result["readers"]["F2"]
        and result["matched_native"]
        and not result["primary_descriptive_criteria_met"],
        "primary changed",
    )
    paths = [private / "bind.json"] + [
        private / f"record-{i:02d}.json" for i in range(80)
    ]
    check(
        private.resolve(strict=True) == private
        and set(private.iterdir()) == set(paths),
        "different archive",
    )
    h = hashlib.sha256()
    obs = []
    for i, path in enumerate(paths):
        stamp = file_hash(path)
        h.update(f"{stamp}  {path.name}\n".encode())
        obs.append(read(path, stamp))
        if i == 40:
            check(h.hexdigest() == p["receipt"], "wrong F2 receipt")
    check(
        h.hexdigest() == full["receipt"] and obs[0] == full["binding"],
        "wrong paired archive",
    )
    scores = []
    for arm, rows in (("F2", obs[1:41]), ("H2", obs[41:])):
        values, edits = data(rows)
        values = values.astype(np.int64)
        x = result["readers"][arm]
        for i, name in enumerate(OPTIONS):
            check(
                dict(zip(OUTCOMES, values[:, i].sum(axis=0).tolist(), strict=True))
                == x["counts"][name]
                and dict(
                    zip(OUTCOMES[:4], edits[:, i].sum(axis=0).tolist(), strict=True)
                )
                == x["changes"][name],
                "changed count",
            )
        check(
            len(x["paired"]) == 7 and not any(x["native_mismatches"].values()),
            "incomplete contrast",
        )
        for contrast, record in x["paired"].items():
            a, b = (OPTIONS.index(s) for s in contrast.split("_minus_"))
            for j, outcome in enumerate(OUTCOMES):
                compare(record[outcome], values[:, a, j] - values[:, b, j])
        scores.append(values[:, :, OUTCOMES.index("latest")])
    f, h = scores
    compare(result["F2_minus_H2_increment"], (f[:, 3] - f[:, 0]) - (h[:, 3] - h[:, 0]))
    check(
        np.all(f[:, 1] == f[:, 0]) and np.all(h[:, 1] == h[:, 0]),
        "cue-only changed updates",
    )
    return dict(
        scope="exploratory paired H2 minus F2 on latest values",
        report=PIN,
        seed=42,
        draws=10000,
        receipt=full["receipt"],
        h2_minus_f2={name: paired(h[:, i] - f[:, i]) for i, name in enumerate(OPTIONS)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--private", type=Path, required=True)
    print(
        json.dumps(
            verify(p.parse_args().private), sort_keys=True, indent=2, allow_nan=False
        )
    )
