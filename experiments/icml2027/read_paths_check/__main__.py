"""Fail closed on archive drift. Only output aggregate audit statistics."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import PAIRS, STRATA, TOL, WIDTHS, reconstruct, require

ROOT = Path(__file__).resolve().parents[1]
AUDITED = (0, 16, 23, 39)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def code(paths):
    return digest([sha((ROOT / file).read_bytes()) for file in paths.split()])


def compare(a, b):
    """Maximum absolute numerical difference. Compare discrete fields exactly."""
    require(type(a) is type(b), "type mismatch")
    if isinstance(a, dict):
        require(a.keys() == b.keys(), "field mismatch")
        return max((compare(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list):
        require(len(a) == len(b), "size mismatch")
        return max((compare(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, float):
        require(math.isfinite(a) and math.isfinite(b), "non-finite summary")
        return abs(a - b)
    require(a == b, "metadata mismatch")
    return 0.0


STUDY = {
    8954: "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073",
    10882: "3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee",
}


def binding(prior, pin, step=8954):
    require(
        type(step) is int and step in STUDY and STUDY[step] == pin,
        "wrong prior checkpoint",
    )
    header = prior["binding"]
    require(
        header["step"] == step
        and header["not_before"] == 10883
        and header["split"] == "training"
        and header["seed"] == 42
        and prior["results"]["domains"] == {d: 2 * n for d, n in STRATA.items()},
        "primary study mismatch",
    )
    inputs = sha((ROOT / "source_65/inputs.json").read_bytes())
    profile = sha((ROOT / f"window_gain/evidence/windows-{step}.json").read_bytes())
    require(
        inputs == header["inputs"] and profile == header["profile"],
        "prior binding drift",
    )
    common = dict(
        seed=42,
        split="training",
        step=step,
        inputs=inputs,
        checkpoint=header["checkpoints"]["F2"],
    )
    attached = dict(
        **common,
        version="isolated-16k-swap-v1",
        study=pin,
        receipts=prior["receipt"],
        retained=16384,
        paired=PAIRS,
        source=code(
            """source_far/run.py source_far/DESIGN.md source_far/FEEDBACK.md
        source_far/BOUNDARY.md source_far/observation.py source_far/__init__.py
        source_65/run.py donor_65/score.py source_65/analysis.py confirmation_training/binding.py"""
        ),
    )
    return dict(
        **common,
        version="f2-second-query-v1",
        arm="F2",
        prior=pin,
        pilot=profile,
        precision="cpu-bf16-fp64",
        attached=digest(attached),
        audited_pairs=len(AUDITED),
        torch=header["torch"],
        numpy=header["numpy"],
        source=code(
            """read_paths/run.py read_paths/DESIGN.md read_paths/__init__.py
        read_paths/measure.py source_far/run.py source_far/observation.py copy_state/dense.py
        copy_state/extract.py stable_copy/__init__.py source_65/run.py source_65/analysis.py
        distant_sums/custody.py"""
        ),
    )


def pair(j, item):
    require(
        set(item) == {"index", "addresses", "checked", "worst", "values", "native"}
        and type(item["index"]) is int
        and item["index"] == j
        and item["checked"] is (j in AUDITED)
        and type(item["worst"]) is float
        and 0 <= item["worst"] < 0.00002
        and (j in AUDITED or item["worst"] == 0),
        "invalid archived pair",
    )
    pages = np.asarray(item["addresses"])
    require(pages.shape == (2, 2, 16) and pages.dtype.kind in "iu", "bad routes")
    p = pages.reshape(2, 2, 8, 2)
    limits = (np.array(WIDTHS, dtype=int)[:, None] - 256) // 16 + 2 * np.arange(8) - 1
    require(
        (p >= 0).all()
        and (p < limits[..., None]).all()
        and (p[..., 0] != p[..., 1]).all(),
        "unavailable or repeated page",
    )
    x = np.frombuffer(base64.b64decode(item["values"], validate=True), "<f8")
    n = np.frombuffer(base64.b64decode(item["native"], validate=True), "<f4")
    require(np.isfinite(n).all() and n.min() >= 0, "bad reference NLL")
    return x.reshape(2, 2, 8, 2, 256), n.reshape(2, 2, 2, 256)


def audit(private, report, expected, step=8954, *, include_scores=False):
    require(type(step) is int and step in STUDY, "unknown checkpoint")
    raw = report.read_bytes()
    require(sha(raw) == expected, "wrong summary digest")
    target = json.loads(raw)
    prev = (ROOT / f"source_65/evidence/step-{step}.json").read_bytes()
    prior = json.loads(prev)
    meta = binding(prior, sha(prev), step)
    names = ["bind.json"] + [f"pair-{j:02d}.json" for j in range(PAIRS)]
    require(
        private.resolve() == private
        and {f.name for f in private.iterdir()} == set(names),
        "bad file inventory",
    )
    chain = hashlib.sha256()

    def consume(name):
        file = private / name
        require(file.is_file() and not file.is_symlink(), "not an ordinary file")
        data = file.read_bytes()
        chain.update(f"{sha(data)}  {name}\n".encode())
        return json.loads(data)

    compare(meta, consume(names[0]))
    x = np.empty((PAIRS, 2, 2, 8, 2, 256))
    native = np.empty((PAIRS, 2, 2, 2, 256), dtype="<f4")
    routes, errors = [], []
    for j, name in enumerate(names[1:]):
        item = consume(name)
        x[j], native[j] = pair(j, item)
        routes.append(digest(item["addresses"]))
        errors.append(item["worst"])
    require(
        chain.hexdigest() == target["receipt"] and digest(routes) == target["routes"],
        "receipt mismatch",
    )
    diff = np.abs(x[:, :, :, 7] - native)
    checks = dict(
        checked_parents=2 * len(AUDITED),
        checked_dense_terms=2 * len(AUDITED) * 2 * 8 * 256,
        checked_original_terms=diff.size,
        assembly_max_abs=max(errors),
        native_fp32_max_abs=float(diff.max()),
        native_fp32_mean_abs=float(diff.mean()),
        native_over_0_0002=int((diff > 0.0002).sum()),
    )
    results, reference, residual = reconstruct(x, native)
    error = compare(
        dict(
            binding=meta,
            receipt=chain.hexdigest(),
            routes=digest(routes),
            audit=checks,
            results=results,
        ),
        target,
    )
    old = prior["results"]["readers"]["F2"]
    previous = max(
        compare(row, old[h][s][k])
        for h, parts in reference.items()
        for s, metrics in parts.items()
        for k, row in metrics.items()
    )
    require(max(error, previous) <= TOL, "numerical disagreement")
    summary = dict(
        report_max_abs=error,
        prior_max_abs=previous,
        additivity_max_abs=residual,
        criterion_met=results["linear_length_criterion_met"],
        primary={
            key: results["attribution"][key]["all"]["linear"]
            for key in ("live_65536", "live_extra")
        },
    )
    return (summary, x) if include_scores else summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--step", type=int, choices=tuple(STUDY), default=8954)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--expected", required=True, help="trusted SHA-256 of the summary file"
    )
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False, indent=2))
